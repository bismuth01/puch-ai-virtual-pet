import asyncio
from typing import Annotated, Literal
import os
import json
import time
import base64
import io
from datetime import datetime, timedelta
from dotenv import load_dotenv
from fastmcp import FastMCP
from fastmcp.server.auth.providers.bearer import BearerAuthProvider, RSAKeyPair
from mcp import ErrorData, McpError
from mcp.server.auth.provider import AccessToken
from mcp.types import TextContent, ImageContent, INVALID_PARAMS, INTERNAL_ERROR
from pydantic import BaseModel, Field
import httpx
import random

# For fallback simple image generation
from PIL import Image, ImageDraw, ImageFont

# --- Load environment variables ---
load_dotenv()

TOKEN = os.environ.get("AUTH_TOKEN")
MY_NUMBER = os.environ.get("MY_NUMBER")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")

assert TOKEN is not None, "Please set AUTH_TOKEN in your .env file"
assert MY_NUMBER is not None, "Please set MY_NUMBER in your .env file"

# OpenAI is optional - will fallback to simple graphics if not provided
USE_OPENAI_IMAGES = OPENAI_API_KEY is not None

if USE_OPENAI_IMAGES:
    print("🎨 Using OpenAI DALL-E for image generation")
else:
    print("🎨 Using simple PIL graphics (add OPENAI_API_KEY for AI-generated images)")

# --- Auth Provider ---
class SimpleBearerAuthProvider(BearerAuthProvider):
    def __init__(self, token: str):
        k = RSAKeyPair.generate()
        super().__init__(public_key=k.public_key, jwks_uri=None, issuer=None, audience=None)
        self.token = token

    async def load_access_token(self, token: str) -> AccessToken | None:
        if token == self.token:
            return AccessToken(
                token=token,
                client_id="virtual-pet-client",
                scopes=["*"],
                expires_at=None,
            )
        return None

# --- Rich Tool Description model ---
class RichToolDescription(BaseModel):
    description: str
    use_when: str
    side_effects: str | None = None

# --- Pet Models ---
class PetStats(BaseModel):
    hunger: int = Field(default=100, ge=0, le=100)
    thirst: int = Field(default=100, ge=0, le=100)
    playfulness: int = Field(default=100, ge=0, le=100)
    love: int = Field(default=100, ge=0, le=100)
    last_updated: str = Field(default_factory=lambda: datetime.now().isoformat())

class Pet(BaseModel):
    name: str
    species: str
    description: str
    color: str = "brown"
    stats: PetStats = Field(default_factory=PetStats)
    created_at: str = Field(default_factory=lambda: datetime.now().isoformat())
    
class PetData(BaseModel):
    pets: dict[str, Pet] = Field(default_factory=dict)
    active_pet: str | None = None

# --- Pet Storage Manager ---
class PetStorage:
    def __init__(self, filename: str = "pets.json"):
        self.filename = filename
        self.user_data = self.load_data()
    
    def load_data(self) -> dict[str, PetData]:
        """Load all user data from file"""
        try:
            if os.path.exists(self.filename):
                with open(self.filename, 'r') as f:
                    data_dict = json.load(f)
                    # Convert to dict of PetData objects per user
                    user_data = {}
                    for user_id, pet_data in data_dict.items():
                        user_data[user_id] = PetData.model_validate(pet_data)
                    return user_data
            return {}
        except Exception:
            return {}
    
    def save_data(self):
        """Save all user data to file"""
        data_to_save = {}
        for user_id, pet_data in self.user_data.items():
            data_to_save[user_id] = pet_data.model_dump()
        
        with open(self.filename, 'w') as f:
            json.dump(data_to_save, f, indent=2)
    
    def get_user_data(self, puch_user_id: str) -> PetData:
        """Get or create PetData for a specific user"""
        if not puch_user_id:
            raise McpError(ErrorData(code=INVALID_PARAMS, message="puch_user_id is required"))
        
        if puch_user_id not in self.user_data:
            self.user_data[puch_user_id] = PetData()
        
        return self.user_data[puch_user_id]
    
    def get_active_pet(self, puch_user_id: str) -> Pet | None:
        """Get the active pet for a specific user"""
        user_data = self.get_user_data(puch_user_id)
        if user_data.active_pet and user_data.active_pet in user_data.pets:
            return user_data.pets[user_data.active_pet]
        return None
    
    def update_pet_stats(self, puch_user_id: str):
        """Decrease pet stats over time based on last update for a specific user"""
        pet = self.get_active_pet(puch_user_id)
        if not pet:
            return
        
        last_update = datetime.fromisoformat(pet.stats.last_updated)
        now = datetime.now()
        hours_passed = (now - last_update).total_seconds() / 3600
        
        # Decrease stats based on time passed (roughly 1 point per hour)
        decay_rate = max(1, int(hours_passed))
        
        pet.stats.hunger = max(0, pet.stats.hunger - decay_rate)
        pet.stats.thirst = max(0, pet.stats.thirst - decay_rate * 2)  # Thirst decreases faster
        pet.stats.playfulness = max(0, pet.stats.playfulness - decay_rate)
        pet.stats.love = max(0, pet.stats.love - decay_rate // 2)  # Love decreases slower
        pet.stats.last_updated = now.isoformat()
        
        self.save_data()

# --- Image Generator ---
class PetImageGenerator:
    @staticmethod
    async def create_pet_action_image(pet: Pet, action: str) -> str:
        """Generate an image representing the pet and action using OpenAI or fallback to simple graphics"""
        
        if USE_OPENAI_IMAGES:
            try:
                return await PetImageGenerator._generate_openai_image(pet, action)
            except Exception as e:
                print(f"⚠️ OpenAI image generation failed: {e}, falling back to simple graphics")
                return PetImageGenerator._generate_simple_image(pet, action)
        else:
            return PetImageGenerator._generate_simple_image(pet, action)
    
    @staticmethod
    async def _generate_openai_image(pet: Pet, action: str) -> str:
        """Generate image using OpenAI DALL-E"""
        
        # Create detailed prompt based on pet and action
        base_prompt = f"A cute, friendly {pet.color} {pet.species} named {pet.name}. {pet.description}"
        
        action_prompts = {
            "create": f"{base_prompt}. Digital art style, welcoming pose, clean background",
            "status": f"{base_prompt}. Portrait style, showing the pet's current mood, soft lighting",
            "feed": f"{base_prompt} happily eating from a food bowl, tail wagging, excited expression",
            "water": f"{base_prompt} drinking water from a bowl, refreshed and happy",
            "play": f"{base_prompt} playing with a colorful ball or toy, energetic and joyful, action pose",
            "pet": f"{base_prompt} being petted by a gentle hand, content expression, hearts floating around, cozy atmosphere"
        }
        
        prompt = action_prompts.get(action, base_prompt)
        
        # Add style and quality modifiers
        full_prompt = f"{prompt}. Kawaii style, adorable, high quality digital art, vibrant colors, clean composition, family-friendly"
        
        async with httpx.AsyncClient() as client:
            response = await client.post(
                "https://api.openai.com/v1/images/generations",
                headers={
                    "Authorization": f"Bearer {OPENAI_API_KEY}",
                    "Content-Type": "application/json"
                },
                json={
                    "model": "dall-e-3",
                    "prompt": full_prompt,
                    "size": "1024x1024",
                    "quality": "standard",
                    "response_format": "b64_json",
                    "n": 1
                },
                timeout=60
            )
            
            if response.status_code != 200:
                raise Exception(f"OpenAI API error: {response.status_code} - {response.text}")
            
            result = response.json()
            return result["data"][0]["b64_json"]
    
    @staticmethod
    def _generate_simple_image(pet: Pet, action: str) -> str:
        """Generate a simple image using PIL (fallback method)"""
        width, height = 400, 300
        img = Image.new('RGB', (width, height), color='lightblue')
        draw = ImageDraw.Draw(img)
        
        # Draw pet body (circle)
        pet_color = pet.color if hasattr(pet, 'color') else 'brown'
        center_x, center_y = width // 2, height // 2
        radius = 80
        
        # Pet body
        draw.ellipse([center_x - radius, center_y - radius, 
                     center_x + radius, center_y + radius], 
                    fill=pet_color, outline='black', width=3)
        
        # Pet eyes
        eye_offset = 25
        eye_radius = 8
        draw.ellipse([center_x - eye_offset - eye_radius, center_y - 20 - eye_radius,
                     center_x - eye_offset + eye_radius, center_y - 20 + eye_radius], 
                    fill='white', outline='black', width=2)
        draw.ellipse([center_x + eye_offset - eye_radius, center_y - 20 - eye_radius,
                     center_x + eye_offset + eye_radius, center_y - 20 + eye_radius], 
                    fill='white', outline='black', width=2)
        
        # Eye pupils
        pupil_radius = 3
        draw.ellipse([center_x - eye_offset - pupil_radius, center_y - 20 - pupil_radius,
                     center_x - eye_offset + pupil_radius, center_y - 20 + pupil_radius], 
                    fill='black')
        draw.ellipse([center_x + eye_offset - pupil_radius, center_y - 20 - pupil_radius,
                     center_x + eye_offset + pupil_radius, center_y - 20 + pupil_radius], 
                    fill='black')
        
        # Action-specific elements
        if action == "feed":
            # Draw food bowl
            draw.ellipse([center_x + 100, center_y + 40, center_x + 140, center_y + 60], 
                        fill='red', outline='darkred', width=2)
            # Happy expression
            draw.arc([center_x - 30, center_y + 10, center_x + 30, center_y + 50], 
                    start=0, end=180, fill='black', width=3)
        elif action == "water":
            # Draw water bowl
            draw.ellipse([center_x + 100, center_y + 40, center_x + 140, center_y + 60], 
                        fill='blue', outline='darkblue', width=2)
            # Content expression
            draw.arc([center_x - 20, center_y + 15, center_x + 20, center_y + 35], 
                    start=0, end=180, fill='black', width=2)
        elif action == "play":
            # Draw ball
            draw.ellipse([center_x - 120, center_y + 30, center_x - 90, center_y + 60], 
                        fill='yellow', outline='orange', width=2)
            # Very happy expression
            draw.arc([center_x - 35, center_y + 5, center_x + 35, center_y + 55], 
                    start=0, end=180, fill='black', width=4)
        elif action == "pet":
            # Draw hand
            draw.ellipse([center_x - 50, center_y - 120, center_x - 20, center_y - 100], 
                        fill='peachpuff', outline='black', width=2)
            # Blissful expression
            draw.line([center_x - 25, center_y - 15, center_x - 15, center_y - 25], fill='black', width=3)
            draw.line([center_x + 15, center_y - 25, center_x + 25, center_y - 15], fill='black', width=3)
            # Hearts
            for i in range(3):
                x = center_x + random.randint(-60, 60)
                y = center_y - random.randint(80, 120)
                # Simple heart shape
                draw.ellipse([x-5, y-3, x+1, y+3], fill='red')
                draw.ellipse([x-1, y-3, x+5, y+3], fill='red')
                draw.polygon([(x-5, y), (x, y+6), (x+5, y)], fill='red')
        
        # Pet name and action
        try:
            font = ImageFont.load_default()
        except:
            font = None
        
        draw.text((10, 10), f"{pet.name} the {pet.species}", fill='black', font=font)
        draw.text((10, height - 30), f"Action: {action.title()}", fill='darkgreen', font=font)
        
        # Convert to base64
        buffer = io.BytesIO()
        img.save(buffer, format='PNG')
        img_data = buffer.getvalue()
        return base64.b64encode(img_data).decode('utf-8')

# --- Global Storage ---
storage = PetStorage()

# --- Helper Functions ---
def _error(code, msg):
    raise McpError(ErrorData(code=code, message=msg))

# --- MCP Server Setup ---
mcp = FastMCP(
    "Virtual Pet MCP Server",
    auth=SimpleBearerAuthProvider(TOKEN),
)

@mcp.tool
async def about() -> dict:
    return {"name": mcp.name, "description": "A Virtual Pet MCP Server where you can care for digital pets"}

@mcp.tool
async def validate() -> str:
    return MY_NUMBER

# --- Pet Management Tools ---

CREATE_PET_DESCRIPTION = RichToolDescription(
    description="Create a new virtual pet with custom name, species, and description",
    use_when="Use when user wants to create a new pet or start their first pet",
    side_effects="Creates a new pet and saves it to storage. Sets as active pet if none exists.",
)

@mcp.tool(description=CREATE_PET_DESCRIPTION.model_dump_json())
async def create_pet(
    puch_user_id: Annotated[str, Field(description="Puch User Unique Identifier")],
    name: Annotated[str, Field(description="Name for your pet")],
    species: Annotated[str, Field(description="Type of animal (dog, cat, dragon, etc.)")],
    description: Annotated[str, Field(description="Describe your pet's appearance and personality")],
    color: Annotated[str, Field(description="Primary color of your pet")] = "brown"
) -> list[TextContent | ImageContent]:
    """Create a new virtual pet"""
    
    try:
        user_data = storage.get_user_data(puch_user_id)
        
        if name.lower() in [pet_name.lower() for pet_name in user_data.pets.keys()]:
            _error(INVALID_PARAMS, f"Pet named '{name}' already exists!")
        
        new_pet = Pet(
            name=name,
            species=species,
            description=description,
            color=color
        )
        
        user_data.pets[name] = new_pet
        
        # Set as active pet if no active pet
        if not user_data.active_pet:
            user_data.active_pet = name
        
        storage.save_data()
        
        # Generate welcome image
        img_data = await PetImageGenerator.create_pet_action_image(new_pet, "create")
        
        return [
            TextContent(
                type="text", 
                text=f"🎉 **{name} the {species} has been created!**\n\n"
                     f"📝 **Description**: {description}\n"
                     f"🎨 **Color**: {color}\n\n"
                     f"✨ **Starting Stats:**\n"
                     f"• Hunger: {new_pet.stats.hunger}/100\n"
                     f"• Thirst: {new_pet.stats.thirst}/100\n"
                     f"• Playfulness: {new_pet.stats.playfulness}/100\n"
                     f"• Love: {new_pet.stats.love}/100\n\n"
                     f"{'🌟 This is now your active pet!' if user_data.active_pet == name else ''}"
            ),
            ImageContent(type="image", mimeType="image/png", data=img_data)
        ]
    except McpError:
        raise
    except Exception as e:
        _error(INTERNAL_ERROR, str(e))

SELECT_PET_DESCRIPTION = RichToolDescription(
    description="Select which pet to interact with from your collection",
    use_when="Use when user wants to switch between multiple pets",
    side_effects="Changes the active pet for all interactions",
)

@mcp.tool(description=SELECT_PET_DESCRIPTION.model_dump_json())
async def select_pet(
    puch_user_id: Annotated[str, Field(description="Puch User Unique Identifier")],
    pet_name: Annotated[str, Field(description="Name of the pet to select")]
) -> str:
    """Select a pet to interact with"""
    
    try:
        user_data = storage.get_user_data(puch_user_id)
        
        if pet_name not in user_data.pets:
            available_pets = ", ".join(user_data.pets.keys()) if user_data.pets else "None"
            _error(INVALID_PARAMS, f"Pet '{pet_name}' not found. Available pets: {available_pets}")
        
        user_data.active_pet = pet_name
        storage.save_data()
        
        pet = user_data.pets[pet_name]
        return f"🐾 **{pet_name} the {pet.species} is now your active pet!**\n\n" \
               f"📝 {pet.description}"
    except McpError:
        raise
    except Exception as e:
        _error(INTERNAL_ERROR, str(e))

PET_STATUS_DESCRIPTION = RichToolDescription(
    description="Check your active pet's current status, stats, and needs",
    use_when="Use to see how your pet is doing and what they need",
    side_effects="Updates pet stats based on time passed since last check",
)

@mcp.tool(description=PET_STATUS_DESCRIPTION.model_dump_json())
async def pet_status(
    puch_user_id: Annotated[str, Field(description="Puch User Unique Identifier")]
) -> list[TextContent | ImageContent]:
    """Check your pet's current status"""
    
    try:
        user_data = storage.get_user_data(puch_user_id)
        
        if not user_data.active_pet:
            _error(INVALID_PARAMS, "No active pet! Create one first with create_pet.")
        
        # Update stats based on time
        storage.update_pet_stats(puch_user_id)
        
        pet = storage.get_active_pet(puch_user_id)
        if not pet:
            _error(INTERNAL_ERROR, "Active pet not found")
        
        # Generate status image
        img_data = await PetImageGenerator.create_pet_action_image(pet, "status")
        
        # Determine pet's mood
        avg_stat = (pet.stats.hunger + pet.stats.thirst + pet.stats.playfulness + pet.stats.love) / 4
        if avg_stat >= 80:
            mood = "😊 Very Happy"
        elif avg_stat >= 60:
            mood = "🙂 Content"
        elif avg_stat >= 40:
            mood = "😐 Okay"
        elif avg_stat >= 20:
            mood = "😟 Unhappy"
        else:
            mood = "😢 Very Sad"
        
        # Generate needs recommendations
        needs = []
        if pet.stats.hunger < 30:
            needs.append("🍖 Needs food!")
        if pet.stats.thirst < 30:
            needs.append("💧 Needs water!")
        if pet.stats.playfulness < 30:
            needs.append("🎾 Wants to play!")
        if pet.stats.love < 30:
            needs.append("❤️ Needs affection!")
        
        needs_text = "\n".join(f"• {need}" for need in needs) if needs else "• All needs satisfied! 🌟"
        
        last_updated = datetime.fromisoformat(pet.stats.last_updated)
        time_since = datetime.now() - last_updated
        hours_since = int(time_since.total_seconds() / 3600)
        
        status_text = f"🐾 **{pet.name} the {pet.species}**\n" \
                      f"📝 {pet.description}\n\n" \
                      f"😊 **Mood**: {mood}\n\n" \
                      f"📊 **Stats**:\n" \
                      f"• Hunger: {'🟩' * (pet.stats.hunger // 10)}{'⬜' * (10 - pet.stats.hunger // 10)} {pet.stats.hunger}/100\n" \
                      f"• Thirst: {'🟦' * (pet.stats.thirst // 10)}{'⬜' * (10 - pet.stats.thirst // 10)} {pet.stats.thirst}/100\n" \
                      f"• Playfulness: {'🟨' * (pet.stats.playfulness // 10)}{'⬜' * (10 - pet.stats.playfulness // 10)} {pet.stats.playfulness}/100\n" \
                      f"• Love: {'🟥' * (pet.stats.love // 10)}{'⬜' * (10 - pet.stats.love // 10)} {pet.stats.love}/100\n\n" \
                      f"🔔 **Current Needs**:\n{needs_text}\n\n" \
                      f"⏰ Last checked: {hours_since}h ago"
        
        return [
            TextContent(type="text", text=status_text),
            ImageContent(type="image", mimeType="image/png", data=img_data)
        ]
    except McpError:
        raise
    except Exception as e:
        _error(INTERNAL_ERROR, str(e))

# --- Pet Care Actions ---

FEED_PET_DESCRIPTION = RichToolDescription(
    description="Feed your pet to restore their hunger",
    use_when="Use when pet's hunger is low or as regular care",
    side_effects="Increases hunger stat by 20-30 points",
)

@mcp.tool(description=FEED_PET_DESCRIPTION.model_dump_json())
async def feed_pet(
    puch_user_id: Annotated[str, Field(description="Puch User Unique Identifier")]
) -> list[TextContent | ImageContent]:
    """Feed your pet"""
    
    try:
        user_data = storage.get_user_data(puch_user_id)
        
        if not user_data.active_pet:
            _error(INVALID_PARAMS, "No active pet! Create one first.")
        
        storage.update_pet_stats(puch_user_id)
        pet = storage.get_active_pet(puch_user_id)
        
        # Increase hunger
        hunger_gain = random.randint(20, 30)
        pet.stats.hunger = min(100, pet.stats.hunger + hunger_gain)
        pet.stats.love = min(100, pet.stats.love + 5)  # Small love boost
        pet.stats.last_updated = datetime.now().isoformat()
        
        storage.save_data()
        
        img_data = await PetImageGenerator.create_pet_action_image(pet, "feed")
        
        return [
            TextContent(
                type="text",
                text=f"🍖 **Fed {pet.name}!**\n\n"
                     f"Hunger increased by {hunger_gain} points!\n"
                     f"Current hunger: {pet.stats.hunger}/100\n\n"
                     f"{'😋 *munch munch* Your pet is satisfied!' if pet.stats.hunger >= 80 else '🐕 Your pet is still a bit hungry...'}"
            ),
            ImageContent(type="image", mimeType="image/png", data=img_data)
        ]
    except McpError:
        raise
    except Exception as e:
        _error(INTERNAL_ERROR, str(e))

WATER_PET_DESCRIPTION = RichToolDescription(
    description="Give water to your pet to restore their thirst",
    use_when="Use when pet's thirst is low or as regular care",
    side_effects="Increases thirst stat by 25-35 points",
)

@mcp.tool(description=WATER_PET_DESCRIPTION.model_dump_json())
async def water_pet(
    puch_user_id: Annotated[str, Field(description="Puch User Unique Identifier")]
) -> list[TextContent | ImageContent]:
    """Give water to your pet"""
    
    try:
        user_data = storage.get_user_data(puch_user_id)
        
        if not user_data.active_pet:
            _error(INVALID_PARAMS, "No active pet! Create one first.")
        
        storage.update_pet_stats(puch_user_id)
        pet = storage.get_active_pet(puch_user_id)
        
        # Increase thirst
        thirst_gain = random.randint(25, 35)
        pet.stats.thirst = min(100, pet.stats.thirst + thirst_gain)
        pet.stats.love = min(100, pet.stats.love + 3)
        pet.stats.last_updated = datetime.now().isoformat()
        
        storage.save_data()
        
        img_data = await PetImageGenerator.create_pet_action_image(pet, "water")
        
        return [
            TextContent(
                type="text",
                text=f"💧 **Gave water to {pet.name}!**\n\n"
                     f"Thirst increased by {thirst_gain} points!\n"
                     f"Current thirst: {pet.stats.thirst}/100\n\n"
                     f"{'😌 *glub glub* Your pet is well hydrated!' if pet.stats.thirst >= 80 else '💦 Your pet could use more water...'}"
            ),
            ImageContent(type="image", mimeType="image/png", data=img_data)
        ]
    except McpError:
        raise
    except Exception as e:
        _error(INTERNAL_ERROR, str(e))

PLAY_WITH_PET_DESCRIPTION = RichToolDescription(
    description="Play with your pet to boost their playfulness and happiness",
    use_when="Use when pet's playfulness is low or to bond with them",
    side_effects="Increases playfulness and love stats significantly",
)

@mcp.tool(description=PLAY_WITH_PET_DESCRIPTION.model_dump_json())
async def play_with_pet(
    puch_user_id: Annotated[str, Field(description="Puch User Unique Identifier")]
) -> list[TextContent | ImageContent]:
    """Play with your pet"""
    
    try:
        user_data = storage.get_user_data(puch_user_id)
        
        if not user_data.active_pet:
            _error(INVALID_PARAMS, "No active pet! Create one first.")
        
        storage.update_pet_stats(puch_user_id)
        pet = storage.get_active_pet(puch_user_id)
        
        # Increase playfulness and love
        play_gain = random.randint(15, 25)
        love_gain = random.randint(10, 15)
        pet.stats.playfulness = min(100, pet.stats.playfulness + play_gain)
        pet.stats.love = min(100, pet.stats.love + love_gain)
        
        # Playing makes them a bit thirsty
        pet.stats.thirst = max(0, pet.stats.thirst - 5)
        pet.stats.last_updated = datetime.now().isoformat()
        
        storage.save_data()
        
        img_data = await PetImageGenerator.create_pet_action_image(pet, "play")
        
        activities = ["fetch", "tug-of-war", "chase", "hide-and-seek", "tricks"]
        activity = random.choice(activities)
        
        return [
            TextContent(
                type="text",
                text=f"🎾 **Played {activity} with {pet.name}!**\n\n"
                     f"Playfulness increased by {play_gain} points!\n"
                     f"Love increased by {love_gain} points!\n"
                     f"Current playfulness: {pet.stats.playfulness}/100\n"
                     f"Current love: {pet.stats.love}/100\n\n"
                     f"😸 Your pet had a great time!"
            ),
            ImageContent(type="image", mimeType="image/png", data=img_data)
        ]
    except McpError:
        raise
    except Exception as e:
        _error(INTERNAL_ERROR, str(e))

PET_ANIMAL_DESCRIPTION = RichToolDescription(
    description="Give affection to your pet to boost their love and emotional well-being",
    use_when="Use when pet's love is low or to strengthen your bond",
    side_effects="Significantly increases love stat and slightly boosts other stats",
)

@mcp.tool(description=PET_ANIMAL_DESCRIPTION.model_dump_json())
async def pet_animal(
    puch_user_id: Annotated[str, Field(description="Puch User Unique Identifier")]
) -> list[TextContent | ImageContent]:
    """Pet and show affection to your pet"""
    
    try:
        user_data = storage.get_user_data(puch_user_id)
        
        if not user_data.active_pet:
            _error(INVALID_PARAMS, "No active pet! Create one first.")
        
        storage.update_pet_stats(puch_user_id)
        pet = storage.get_active_pet(puch_user_id)
        
        # Increase love significantly, small boost to other stats
        love_gain = random.randint(15, 25)
        pet.stats.love = min(100, pet.stats.love + love_gain)
        pet.stats.playfulness = min(100, pet.stats.playfulness + 5)
        pet.stats.last_updated = datetime.now().isoformat()
        
        storage.save_data()
        
        img_data = await PetImageGenerator.create_pet_action_image(pet, "pet")
        
        affection_responses = [
            "*purrs contentedly*", "*tail wagging intensifies*", "*nuzzles against you*",
            "*happy chirps*", "*closes eyes blissfully*", "*gentle head bump*"
        ]
        response = random.choice(affection_responses)
        
        return [
            TextContent(
                type="text",
                text=f"❤️ **Showed affection to {pet.name}!**\n\n"
                     f"Love increased by {love_gain} points!\n"
                     f"Current love: {pet.stats.love}/100\n\n"
                     f"🥰 {response}\n"
                     f"Your pet feels loved and cherished!"
            ),
            ImageContent(type="image", mimeType="image/png", data=img_data)
        ]
    except McpError:
        raise
    except Exception as e:
        _error(INTERNAL_ERROR, str(e))

LIST_PETS_DESCRIPTION = RichToolDescription(
    description="View all your pets and their current status",
    use_when="Use to see all pets you've created and select between them",
    side_effects="None - just displays information",
)

@mcp.tool(description=LIST_PETS_DESCRIPTION.model_dump_json())
async def list_pets(
    puch_user_id: Annotated[str, Field(description="Puch User Unique Identifier")]
) -> str:
    """List all your pets"""
    
    try:
        user_data = storage.get_user_data(puch_user_id)
        
        if not user_data.pets:
            return "🐾 You don't have any pets yet! Create one with create_pet."
        
        result = "🐾 **Your Pet Collection**\n\n"
        
        for name, pet in user_data.pets.items():
            # Quick stat update
            last_update = datetime.fromisoformat(pet.stats.last_updated)
            hours_since = int((datetime.now() - last_update).total_seconds() / 3600)
            
            is_active = "⭐ " if name == user_data.active_pet else ""
            avg_stat = (pet.stats.hunger + pet.stats.thirst + pet.stats.playfulness + pet.stats.love) / 4
            
            if avg_stat >= 80:
                status = "😊 Great"
            elif avg_stat >= 60:
                status = "🙂 Good"
            elif avg_stat >= 40:
                status = "😐 Okay"
            else:
                status = "😟 Needs Care"
            
            result += f"{is_active}**{name}** the {pet.species}\n"
            result += f"   Status: {status} | Last seen: {hours_since}h ago\n\n"
        
        result += f"\n💡 Active pet: {user_data.active_pet or 'None'}\n"
        result += "Use select_pet to switch between pets!"
        
        return result
    except McpError:
        raise
    except Exception as e:
        _error(INTERNAL_ERROR, str(e))

# --- Run MCP Server ---
async def main():
    print("🐾 Starting Virtual Pet MCP Server on http://0.0.0.0:8086")
    print("Available commands:")
    print("  - create_pet: Create a new virtual pet")
    print("  - select_pet: Choose which pet to interact with")
    print("  - pet_status: Check your pet's current status")
    print("  - feed_pet: Give food to your pet")
    print("  - water_pet: Give water to your pet")
    print("  - play_with_pet: Play games with your pet")
    print("  - pet_animal: Show affection to your pet")
    print("  - list_pets: View all your pets")
    await mcp.run_async("streamable-http", host="0.0.0.0", port=8086)

if __name__ == "__main__":
    asyncio.run(main())