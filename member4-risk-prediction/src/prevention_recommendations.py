
def generate_prevention_recommendations(shelf):
    recommendations = []

    shelf_id = shelf.get("shelf_id", "Unknown shelf")

    same_shelf = shelf.get(
        "same_shelf_incidents_last_7_days", 0
    )

    if same_shelf > 0:
        recommendations.append(
            f"Increase staff monitoring near {shelf_id}."
        )

        recommendations.append(
            f"Review camera coverage and visibility around {shelf_id}."
        )

    else:
        recommendations.append(
            f"Continue normal monitoring at {shelf_id}."
        )

    return recommendations
