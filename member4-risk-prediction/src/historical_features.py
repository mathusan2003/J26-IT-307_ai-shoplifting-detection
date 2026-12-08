
from datetime import datetime, timedelta


def calculate_historical_features(
    incident_records,
    shelf_id,
    target_time=None,
):
    """
    Calculate historical incident features automatically.

    Normal application:
        target_time is None
        -> current date and time are used.

    Testing:
        target_time can be provided manually.

    Only verified incidents are considered.
    """

    # Automatically use current date and time
    if target_time is None:
        target_time = datetime.now().astimezone()

    # Convert string datetime to datetime object
    if isinstance(target_time, str):
        target_time = datetime.fromisoformat(target_time)

    # Make datetime timezone-aware
    if target_time.tzinfo is None:
        target_time = target_time.astimezone()

    # Previous 7 days
    start_time = target_time - timedelta(days=7)

    verified_incidents = [
        incident
        for incident in incident_records
        if incident.get("verification_status") == "verified"
    ]

    recent_incidents = []

    for incident in verified_incidents:

        incident_time = datetime.fromisoformat(
            incident["timestamp"]
        )

        # Convert incident time to target timezone
        if incident_time.tzinfo is None:
            incident_time = incident_time.astimezone()

        else:
            incident_time = incident_time.astimezone(
                target_time.tzinfo
            )

        # Select incidents from previous 7 days
        if start_time <= incident_time < target_time:

            recent_incidents.append(
                (incident, incident_time)
            )

    # Incidents on the selected shelf
    shelf_incidents = [
        incident
        for incident, incident_time in recent_incidents
        if incident.get("shelf_id") == shelf_id
    ]

    # Incidents on the same weekday
    same_weekday_incidents = [
        incident
        for incident, incident_time in recent_incidents
        if incident_time.weekday() == target_time.weekday()
    ]

    # Incidents during the same hour
    same_hour_incidents = [
        incident
        for incident, incident_time in recent_incidents
        if incident_time.hour == target_time.hour
    ]

    return {
        "target_time": target_time.isoformat(),

        "shelf_id": shelf_id,

        "incidents_last_7_days": len(
            recent_incidents
        ),

        "same_weekday_incidents_last_7_days": len(
            same_weekday_incidents
        ),

        "same_hour_incidents_last_7_days": len(
            same_hour_incidents
        ),

        "same_shelf_incidents_last_7_days": len(
            shelf_incidents
        ),
    }
