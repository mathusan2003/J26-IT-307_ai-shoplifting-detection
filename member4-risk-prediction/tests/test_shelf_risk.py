
import pytest

from src.shelf_data import calculate_shelf_risk


def make_shelf(
    total_days=30,
    total_incidents=0,
    incident_days=0,
    zero_incident_days=30,
):
    return {
        "shelf_id": "TEST_SHELF",
        "total_days": total_days,
        "total_incidents": total_incidents,
        "incident_days": incident_days,
        "zero_incident_days": zero_incident_days,
    }


def test_zero_incidents_returns_low_risk():
    result = calculate_shelf_risk([make_shelf()])[0]

    assert result["risk_score"] == 0
    assert result["risk_level"] == "LOW"


def test_high_incidents_returns_high_risk():
    shelf = make_shelf(
        total_incidents=120,
        incident_days=30,
        zero_incident_days=0,
    )

    result = calculate_shelf_risk([shelf])[0]

    assert result["risk_score"] == 100
    assert result["risk_level"] == "HIGH"


def test_medium_risk_classification():
    shelf = make_shelf(
        total_incidents=10,
        incident_days=10,
        zero_incident_days=20,
    )

    result = calculate_shelf_risk([shelf])[0]

    assert result["risk_score"] == 33.33
    assert result["risk_level"] == "MEDIUM"


def test_zero_total_days_returns_low_risk():
    shelf = make_shelf(
        total_days=0,
        total_incidents=0,
        incident_days=0,
        zero_incident_days=0,
    )

    result = calculate_shelf_risk([shelf])[0]

    assert result["risk_score"] == 0
    assert result["risk_level"] == "LOW"


def test_negative_values_are_rejected():
    shelf = make_shelf(
        total_incidents=-5,
        incident_days=-2,
        zero_incident_days=32,
    )

    with pytest.raises(ValueError):
        calculate_shelf_risk([shelf])


def test_inconsistent_day_counts_are_rejected():
    shelf = make_shelf(
        total_incidents=10,
        incident_days=10,
        zero_incident_days=15,
    )

    with pytest.raises(ValueError):
        calculate_shelf_risk([shelf])


def test_incidents_less_than_incident_days_are_rejected():
    shelf = make_shelf(
        total_incidents=5,
        incident_days=10,
        zero_incident_days=20,
    )

    with pytest.raises(ValueError):
        calculate_shelf_risk([shelf])


def test_data_source_is_identified():
    result = calculate_shelf_risk([make_shelf()])[0]

    assert result["data_source"] == "synthetic_test_data"
