
from datetime import datetime

from src.incident_data import get_verified_incident_records
from src.historical_features import calculate_historical_features
from src.shelf_config import load_shelf_config, get_all_shelves


def generate_historical_analysis(target_time=None):
    """
    Automatically generate historical analysis
    for all configured shelves.
    """

    # Automatically use current date and time
    if target_time is None:
        target_time = datetime.now().astimezone()

    # Load verified incident records
    incidents = get_verified_incident_records()

    # Load shelf configuration
    config = load_shelf_config()

    # Get all configured shelves
    shelves = get_all_shelves()

    results = []

    # Analyze every shelf automatically
    for shelf in shelves:

        shelf_id = shelf["shelf_id"]

        features = calculate_historical_features(
            incident_records=incidents,
            shelf_id=shelf_id,
            target_time=target_time,
        )

        results.append(features)

    return {
        "analysis_time": target_time.isoformat(),
        "total_shelves": len(shelves),
        "total_verified_incidents": len(incidents),
        "shelf_analysis": results,
    }


def print_historical_analysis(report):
    """
    Display historical analysis in the terminal.
    """

    print("\nHISTORICAL INCIDENT ANALYSIS")
    print("=" * 40)

    print(f"Analysis time: {report['analysis_time']}")
    print(f"Total shelves: {report['total_shelves']}")
    print(
        "Verified incidents: "
        f"{report['total_verified_incidents']}"
    )

    print("\nSHELF-WISE INCIDENT COUNTS")
    print("-" * 40)

    for shelf in report["shelf_analysis"]:

        print(f"\nShelf: {shelf['shelf_id']}")

        print(
            "Last 7 days: "
            f"{shelf['incidents_last_7_days']}"
        )

        print(
            "Same weekday: "
            f"{shelf['same_weekday_incidents_last_7_days']}"
        )

        print(
            "Same hour: "
            f"{shelf['same_hour_incidents_last_7_days']}"
        )

        print(
            "Same shelf: "
            f"{shelf['same_shelf_incidents_last_7_days']}"
        )


if __name__ == "__main__":

    report = generate_historical_analysis()

    print_historical_analysis(report)
