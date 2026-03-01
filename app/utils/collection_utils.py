import os
import json
import uuid
import time

# Directory where collection maps will be stored
DATA_DIR = os.path.join(os.getcwd(), ".data")
os.makedirs(DATA_DIR, exist_ok=True)

# Default mapping file path
COLLECTION_MAP_FILE = os.path.join(DATA_DIR, "collections_map.json")


def load_collection_map():
    """Load the JSON mapping of collection names to IDs."""
    if os.path.exists(COLLECTION_MAP_FILE):
        with open(COLLECTION_MAP_FILE, "r") as f:
            return json.load(f)
    return {}


def save_collection_map(mapping):
    """Save the collection name → ID mapping to JSON."""
    with open(COLLECTION_MAP_FILE, "w") as f:
        json.dump(mapping, f, indent=4)


def generate_collection_name(base_path) -> str:
    """
    Generate a unique, readable collection name based on the folder name, timestamp, and short UUID.
    Example: 'autobotAI-integrations_20251027_165232_2f1a4e9c'
    """
    # Convert Path object to string if needed
    base_path_str = str(base_path) if not isinstance(base_path, str) else base_path
    folder_name = os.path.basename(base_path_str.rstrip("/\\")) or "repo"
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    short_id = str(uuid.uuid4())[:8]
    return f"{folder_name}_{timestamp}_{short_id}"


def resolve_collection_id(name_or_id: str) -> str:
    """
    Resolve a user-provided name or ID into a valid collection ID.
    Returns the mapped ID if a name exists in the map; otherwise, returns the input directly.
    """
    mapping = load_collection_map()
    return mapping.get(name_or_id, name_or_id)
