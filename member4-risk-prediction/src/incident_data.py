
import json
from pathlib import Path


# Project data file location
DATA_FILE = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "incidents.json"
)


def load_incident_records():
    """
    Load incident records from incidents.json.
    """

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Incident data file not found: {DATA_FILE}"
        )

    with open(DATA_FILE, "r", encoding="utf-8") as file:
        records = json.load(file)

    if not isinstance(records, list):
        raise ValueError(
            "Incident data must be a JSON list."
        )

    return records


def get_verified_incident_records():
    """
    Return only verified incident records.
    """

    records = load_incident_records()

    verified_records = [
        record
        for record in records
        if record.get("verification_status") == "verified"
    ]

    return verified_records
