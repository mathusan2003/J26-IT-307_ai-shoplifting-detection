
import json
from pathlib import Path


CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "shelf_config.json"


def load_shelf_config(config_path=CONFIG_PATH):
    """Load the shelf configuration from the JSON file."""

    if not config_path.exists():
        raise FileNotFoundError(
            f"Shelf configuration file not found: {config_path}"
        )

    with open(config_path, "r", encoding="utf-8") as file:
        config = json.load(file)

    validate_shelf_config(config)

    return config


def validate_shelf_config(config):
    """Validate shelf IDs, aisle mappings and camera configuration."""

    if not isinstance(config, dict):
        raise ValueError("Configuration must be a JSON object")

    aisles = config.get("aisles")
    shelf_zones = config.get("shelf_zones")

    if not isinstance(aisles, list) or not isinstance(shelf_zones, list):
        raise ValueError("Aisles and shelf_zones must be lists")

    if len(aisles) != 2:
        raise ValueError("Configuration must contain exactly 2 aisles")

    if len(shelf_zones) != 10:
        raise ValueError("Configuration must contain exactly 10 shelves")

    aisle_ids = [aisle.get("aisle_id") for aisle in aisles]

    if len(set(aisle_ids)) != len(aisle_ids):
        raise ValueError("Duplicate aisle IDs found")

    shelf_ids = [shelf.get("shelf_id") for shelf in shelf_zones]

    if len(set(shelf_ids)) != len(shelf_ids):
        raise ValueError("Duplicate shelf IDs found")

    if any(not shelf_id for shelf_id in shelf_ids):
        raise ValueError("Shelf ID cannot be empty")

    aisle_shelf_ids = []

    for aisle in aisles:
        shelves = aisle.get("shelves")

        if not isinstance(shelves, list):
            raise ValueError("Each aisle must contain a shelf list")

        aisle_shelf_ids.extend(shelves)

    if len(set(aisle_shelf_ids)) != len(aisle_shelf_ids):
        raise ValueError("Duplicate shelf mapping found in aisles")

    if set(aisle_shelf_ids) != set(shelf_ids):
        raise ValueError("Aisle and shelf zone mappings do not match")

    for shelf in shelf_zones:
        if shelf.get("aisle_id") not in aisle_ids:
            raise ValueError(
                f"Invalid aisle mapping for {shelf.get('shelf_id')}"
            )

    return True


def get_all_shelves():
    """Return all configured shelf records."""

    config = load_shelf_config()
    return config["shelf_zones"]


def get_shelves_by_aisle(aisle_id):
    """Return shelves belonging to a particular aisle."""

    config = load_shelf_config()

    for aisle in config["aisles"]:
        if aisle["aisle_id"] == aisle_id:
            return [
                shelf for shelf in config["shelf_zones"]
                if shelf["aisle_id"] == aisle_id
            ]

    raise ValueError(f"Aisle not found: {aisle_id}")
