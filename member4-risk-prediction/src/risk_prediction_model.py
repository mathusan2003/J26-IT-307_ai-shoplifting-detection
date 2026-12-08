
from src.incident_data import get_verified_incident_records
from src.historical_features import calculate_historical_features
from src.shelf_config import get_all_shelves
from src.prevention_recommendations import (
    generate_prevention_recommendations,
)


# --------------------------------------------------
# RISK SCORE CALCULATION
# --------------------------------------------------

def calculate_risk_score(shelf):
    same_shelf = shelf.get(
        "same_shelf_incidents_last_7_days", 0
    )

    same_weekday = shelf.get(
        "same_weekday_incidents_last_7_days", 0
    )

    same_hour = shelf.get(
        "same_hour_incidents_last_7_days", 0
    )

    total_incidents = shelf.get(
        "incidents_last_7_days", 0
    )

    risk_score = (
        same_shelf * 0.50
        + same_weekday * 0.20
        + same_hour * 0.20
        + total_incidents * 0.10
    )

    return round(risk_score, 2)


# --------------------------------------------------
# RISK LEVEL CLASSIFICATION
# --------------------------------------------------

def classify_risk_level(risk_score):
    if risk_score >= 5:
        return "HIGH"

    elif risk_score >= 2:
        return "MEDIUM"

    else:
        return "LOW"


# --------------------------------------------------
# RISK EXPLANATION
# --------------------------------------------------

def generate_risk_explanation(shelf):
    reasons = []

    shelf_id = shelf.get(
        "shelf_id", "Unknown shelf"
    )

    same_shelf = shelf.get(
        "same_shelf_incidents_last_7_days", 0
    )

    same_weekday = shelf.get(
        "same_weekday_incidents_last_7_days", 0
    )

    same_hour = shelf.get(
        "same_hour_incidents_last_7_days", 0
    )

    if same_shelf > 0:
        reasons.append(
            f"{same_shelf} verified incident(s) "
            f"were recorded on {shelf_id}."
        )

    else:
        reasons.append(
            f"No verified incident was recorded "
            f"on {shelf_id} during the last 7 days."
        )

    if same_weekday > 0:
        reasons.append(
            f"{same_weekday} verified incident(s) "
            "were recorded across the shop on "
            "the same weekday."
        )

    if same_hour > 0:
        reasons.append(
            f"{same_hour} verified incident(s) "
            "were recorded across the shop during "
            "the same hour."
        )

    return " ".join(reasons)


# --------------------------------------------------
# FUTURE RISK PREDICTION
# --------------------------------------------------

def predict_future_risk():
    incident_records = get_verified_incident_records()

    shelves = get_all_shelves()

    predictions = []

    for shelf in shelves:
        shelf_id = shelf["shelf_id"]

        historical_features = (
            calculate_historical_features(
                incident_records,
                shelf_id
            )
        )

        risk_score = calculate_risk_score(
            historical_features
        )

        risk_level = classify_risk_level(
            risk_score
        )

        explanation = generate_risk_explanation(
            historical_features
        )

        shelf_result = {
    **historical_features,
    "shelf_id": shelf_id,
    "risk_score": risk_score,
    "risk_level": risk_level,
    "explanation": explanation,
}

        recommendations = (
            generate_prevention_recommendations(
                shelf_result
            )
        )

        shelf_result["recommendations"] = (
            recommendations
        )

        predictions.append(shelf_result)

    return predictions


# --------------------------------------------------
# PRINT PREDICTIONS
# --------------------------------------------------

def print_predictions(predictions):
    print("\nFUTURE INCIDENT RISK PREDICTION")
    print("=" * 45)

    print("Prediction type: experimental_historical_risk")

    print("\nSHELF-WISE RISK")
    print("-" * 45)

    for prediction in predictions:
        print(f"\nShelf: {prediction['shelf_id']}")

        print(
            f"Score: {prediction['risk_score']}"
        )

        print(
            f"Risk level: {prediction['risk_level']}"
        )

        print(
            f"Explanation: {prediction['explanation']}"
        )

        print("Recommendations:")

        for recommendation in prediction[
            "recommendations"
        ]:
            print(f"- {recommendation}")


# --------------------------------------------------
# MAIN
# --------------------------------------------------

if __name__ == "__main__":
    predictions = predict_future_risk()

    print_predictions(predictions)
