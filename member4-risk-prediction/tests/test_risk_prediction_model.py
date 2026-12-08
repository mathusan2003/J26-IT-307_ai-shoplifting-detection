
import pytest

from src.risk_prediction_model import (
    calculate_risk_score,
    classify_risk_level,
    generate_risk_explanation,
)

from src.prevention_recommendations import (
    generate_prevention_recommendations,
)


# -----------------------------------------
# TEST 1: Risk score calculation
# -----------------------------------------

def test_risk_score_calculation():
    shelf = {
        "same_shelf_incidents_last_7_days": 2,
        "same_weekday_incidents_last_7_days": 1,
        "same_hour_incidents_last_7_days": 1,
        "incidents_last_7_days": 3,
    }

    result = calculate_risk_score(shelf)

    assert result == pytest.approx(1.7)


# -----------------------------------------
# TEST 2: Empty historical features
# -----------------------------------------

def test_empty_historical_features():
    result = calculate_risk_score({})

    assert result == 0.0


# -----------------------------------------
# TEST 3: LOW risk classification
# -----------------------------------------

def test_low_risk_classification():
    assert classify_risk_level(0.5) == "LOW"


# -----------------------------------------
# TEST 4: MEDIUM risk classification
# -----------------------------------------

def test_medium_risk_classification():
    assert classify_risk_level(2.0) == "MEDIUM"


# -----------------------------------------
# TEST 5: HIGH risk classification
# -----------------------------------------

def test_high_risk_classification():
    assert classify_risk_level(5.0) == "HIGH"


# -----------------------------------------
# TEST 6: Risk boundary below MEDIUM
# -----------------------------------------

def test_risk_below_medium_threshold():
    assert classify_risk_level(1.99) == "LOW"


# -----------------------------------------
# TEST 7: Risk boundary below HIGH
# -----------------------------------------

def test_risk_below_high_threshold():
    assert classify_risk_level(4.99) == "MEDIUM"


# -----------------------------------------
# TEST 8: Shelf-specific explanation
# -----------------------------------------

def test_shelf_specific_explanation():
    shelf = {
        "shelf_id": "SHELF_03",
        "same_shelf_incidents_last_7_days": 1,
        "same_weekday_incidents_last_7_days": 0,
        "same_hour_incidents_last_7_days": 0,
    }

    result = generate_risk_explanation(shelf)

    assert "SHELF_03" in result
    assert "1 verified incident" in result


# -----------------------------------------
# TEST 9: No incident explanation
# -----------------------------------------

def test_no_incident_explanation():
    shelf = {
        "shelf_id": "SHELF_01",
        "same_shelf_incidents_last_7_days": 0,
        "same_weekday_incidents_last_7_days": 0,
        "same_hour_incidents_last_7_days": 0,
    }

    result = generate_risk_explanation(shelf)

    assert "SHELF_01" in result
    assert "No verified incident" in result


# -----------------------------------------
# TEST 10: Missing shelf ID
# -----------------------------------------

def test_missing_shelf_id_explanation():
    result = generate_risk_explanation({})

    assert "Unknown shelf" in result


# -----------------------------------------
# TEST 11: Shelf-specific recommendation
# -----------------------------------------

def test_shelf_specific_recommendation():
    shelf = {
        "shelf_id": "SHELF_03",
        "same_shelf_incidents_last_7_days": 1,
    }

    recommendations = (
        generate_prevention_recommendations(
            shelf
        )
    )

    assert any(
        "Increase staff monitoring"
        in recommendation
        for recommendation in recommendations
    )

    assert any(
        "camera coverage"
        in recommendation.lower()
        for recommendation in recommendations
    )


# -----------------------------------------
# TEST 12: No incident recommendation
# -----------------------------------------

def test_no_incident_recommendation():
    shelf = {
        "shelf_id": "SHELF_01",
        "same_shelf_incidents_last_7_days": 0,
    }

    recommendations = (
        generate_prevention_recommendations(
            shelf
        )
    )

    assert any(
        "normal monitoring"
        in recommendation.lower()
        for recommendation in recommendations
    )


# -----------------------------------------
# TEST 13: Missing shelf ID recommendation
# -----------------------------------------

def test_missing_shelf_id_recommendation():
    recommendations = (
        generate_prevention_recommendations({})
    )

    assert any(
        "Unknown shelf" in recommendation
        for recommendation in recommendations
    )
