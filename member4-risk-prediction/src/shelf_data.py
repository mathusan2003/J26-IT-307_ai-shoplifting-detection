
import csv
from pathlib import Path


# Shelf dataset location
DATA_FILE = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "shelf_dataset.csv"
)


def load_shelf_records():
    """
    Load shelf-level historical records from CSV.
    """

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Shelf dataset not found: {DATA_FILE}"
        )

    with open(DATA_FILE, "r", encoding="utf-8-sig", newline="") as file:
        records = list(csv.DictReader(file))

    if not records:
        raise ValueError("Shelf dataset is empty.")

    return records


def get_all_shelf_records():
    """
    Return all shelf records from the dataset.
    """

    return load_shelf_records()


def get_shelf_records(shelf_id):
    """
    Return records belonging to a specific shelf.
    """

    records = load_shelf_records()

    return [
        record
        for record in records
        if record.get("shelf_id") == shelf_id
    ]


def get_dataset_info():
    """
    Return basic information about the shelf dataset.
    """

    records = load_shelf_records()

    return {
        "record_count": len(records),
        "dataset_type": "synthetic_test_data",
        "shelf_count": len({
            record["shelf_id"] for record in records
        }),
        "date_range": {
            "start": min(record["date"] for record in records),
            "end": max(record["date"] for record in records),
        },
    }



def get_shelf_incident_summary():
    """
    Calculate total incident counts for each shelf.
    """

    records = load_shelf_records()
    summary = {}

    for record in records:
        shelf_id = record["shelf_id"]

        if shelf_id not in summary:
            summary[shelf_id] = {
                "shelf_id": shelf_id,
                "total_days": 0,
                "total_incidents": 0,
                "incident_days": 0,
                "zero_incident_days": 0,
            }

        summary[shelf_id]["total_days"] += 1

        count = int(record["incident_count"])

        summary[shelf_id]["total_incidents"] += count

        if count > 0:
            summary[shelf_id]["incident_days"] += 1
        else:
            summary[shelf_id]["zero_incident_days"] += 1

    return list(summary.values())



def calculate_shelf_risk(summary):
    """
    Calculate an experimental 0-100 shelf risk score.
    """

    results = []

    for shelf in summary:
        total_days = shelf["total_days"]
        total_incidents = shelf["total_incidents"]
        incident_days = shelf["incident_days"]
        zero_incident_days = shelf["zero_incident_days"]

        # Reject negative values
        if any(
            value < 0
            for value in [
                total_days,
                total_incidents,
                incident_days,
                zero_incident_days,
            ]
        ):
            raise ValueError(
                "Incident counts and days cannot be negative."
            )

        # Validate day counts
        if incident_days + zero_incident_days != total_days:
            raise ValueError(
                "Incident days and zero-incident days must equal total days."
            )

        if total_incidents < incident_days:
            raise ValueError(
                "Total incidents cannot be less than incident days."
            )

        if total_days == 0:
            risk_score = 0
        else:
            incident_frequency = (
                total_incidents / total_days
            ) * 100

            incident_day_frequency = (
                incident_days / total_days
            ) * 100

            risk_score = (
                incident_frequency * 0.6
                + incident_day_frequency * 0.4
            )

        risk_score = round(min(risk_score, 100), 2)

        if risk_score >= 60:
            risk_level = "HIGH"
        elif risk_score >= 30:
            risk_level = "MEDIUM"
        else:
            risk_level = "LOW"

        results.append({
            **shelf,
            "risk_score": risk_score,
            "risk_level": risk_level,
            "data_source": "synthetic_test_data"
        })

    return results

    