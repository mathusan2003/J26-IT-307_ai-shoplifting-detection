
import pytest

from src.shelf_config import load_shelf_config
from src.incident_schema import (
    validate_incident_record,
    validate_incident_records,
    get_verified_incidents,
)


@pytest.fixture
def config():
    return load_shelf_config()


@pytest.fixture
def valid_incident():
    return {
        "incident_id": "INC_001",
        "timestamp": "2026-11-26T14:30:00",
        "camera_id": "CAM_01",
        "shelf_id": "SHELF_03",
        "incident_type": "confirmed_shoplifting",
        "verification_status": "verified",
        "source": "staff_verified",
    }


def test_valid_incident_record(config, valid_incident):
    assert validate_incident_record(valid_incident, config) is True


def test_missing_required_field_is_rejected(config, valid_incident):
    valid_incident.pop("incident_id")

    with pytest.raises(ValueError):
        validate_incident_record(valid_incident, config)


def test_invalid_timestamp_is_rejected(config, valid_incident):
    valid_incident["timestamp"] = "invalid-date"

    with pytest.raises(ValueError):
        validate_incident_record(valid_incident, config)


def test_unknown_shelf_id_is_rejected(config, valid_incident):
    valid_incident["shelf_id"] = "SHELF_99"

    with pytest.raises(ValueError):
        validate_incident_record(valid_incident, config)


def test_unknown_camera_id_is_rejected(config, valid_incident):
    valid_incident["camera_id"] = "CAM_99"

    with pytest.raises(ValueError):
        validate_incident_record(valid_incident, config)


def test_duplicate_incident_ids_are_rejected(config, valid_incident):
    second_incident = valid_incident.copy()

    with pytest.raises(ValueError):
        validate_incident_records(
            [valid_incident, second_incident],
            config,
        )


def test_verified_incidents_filter():
    records = [
        {
            "incident_id": "INC_001",
            "verification_status": "verified",
        },
        {
            "incident_id": "INC_002",
            "verification_status": "unverified",
        },
    ]

    verified = get_verified_incidents(records)

    assert len(verified) == 1
    assert verified[0]["incident_id"] == "INC_001"
