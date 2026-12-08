
from src.shelf_config import (
    load_shelf_config,
    get_all_shelves,
    get_shelves_by_aisle,
    validate_shelf_config,
)


def test_total_shelves():
    shelves = get_all_shelves()
    assert len(shelves) == 10


def test_total_aisles():
    config = load_shelf_config()
    assert len(config["aisles"]) == 2


def test_aisle_01_has_five_shelves():
    shelves = get_shelves_by_aisle("AISLE_01")
    assert len(shelves) == 5


def test_aisle_02_has_five_shelves():
    shelves = get_shelves_by_aisle("AISLE_02")
    assert len(shelves) == 5


def test_unknown_aisle_raises_error():
    try:
        get_shelves_by_aisle("AISLE_99")
    except ValueError:
        assert True
    else:
        assert False, "Unknown aisle should raise ValueError"


def test_duplicate_shelf_ids_are_rejected():
    config = load_shelf_config()
    config["shelf_zones"][1]["shelf_id"] = (
        config["shelf_zones"][0]["shelf_id"]
    )

    try:
        validate_shelf_config(config)
    except ValueError:
        assert True
    else:
        assert False, "Duplicate shelf IDs should be rejected"
