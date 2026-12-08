
from datetime import datetime


VALID_INCIDENT_TYPES = {
    "confirmed_shoplifting",
    "attempted_shoplifting",
}

VALID_VERIFICATION_STATUSES = {
    "verified",
    "unverified",
}

REQUIRED_FIELDS = {
    "incident_id",
    "timestamp",
    "camera_id",
    "shelf_id",
    "incident_type",
    "verification_status",
    "source",
}


def validate_incident_record(record, config):
    """Validate one incident record."""

    if not isinstance(record, dict):
        raise ValueError("Incident record must be a dictionary")

    missing_fields = REQUIRED_FIELDS - set(record.keys())

    if missing_fields:
        raise ValueError(
            f"Missing required fields: {sorted(missing_fields)}"
        )

    for field in REQUIRED_FIELDS:
        value = record.get(field)

        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field} cannot be empty")

    # Validate timestamp
    try:
        timestamp = record["timestamp"]

        if timestamp.endswith("Z"):
            timestamp = timestamp[:-1] + "+00:00"

        datetime.fromisoformat(timestamp)

    except ValueError:
        raise ValueError("Invalid timestamp format")

    # Validate incident type
    if record["incident_type"] not in VALID_INCIDENT_TYPES:
        raise ValueError("Invalid incident type")

    # Validate verification status
    if record["verification_status"] not in VALID_VERIFICATION_STATUSES:
        raise ValueError("Invalid verification status")

    # Validate shelf ID
    configured_shelves = {
        shelf["shelf_id"]
        for shelf in config["shelf_zones"]
    }

    if record["shelf_id"] not in configured_shelves:
        raise ValueError("Unknown shelf ID")

    # Validate camera ID
    configured_camera_id = config["camera"]["camera_id"]

    if record["camera_id"] != configured_camera_id:
        raise ValueError("Unknown camera ID")

    return True


def validate_incident_records(records, config):
    """Validate a list of incident records."""

    if not isinstance(records, list):
        raise ValueError("Incident records must be a list")

    incident_ids = []

    for record in records:
        validate_incident_record(record, config)
        incident_ids.append(record["incident_id"])

    if len(incident_ids) != len(set(incident_ids)):
        raise ValueError("Duplicate incident IDs found")

    return True


def get_verified_incidents(records):
    """Return only verified incident records."""

    return [
        record
        for record in records
        if record["verification_status"] == "verified"
    ]
