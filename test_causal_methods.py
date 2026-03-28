"""Test script for CausalEcon causal inference methods."""

import pandas as pd
import numpy as np
from causal import (
    DifferenceInDifferences,
    RegressionDiscontinuity,
    InstrumentalVariables,
    PropensityScoreMatching,
    PanelDataModels,
)


def generate_did_data():
    """Generate sample data for DiD analysis."""
    np.random.seed(42)
    n = 1000

    treatment = np.random.choice([0, 1], n)
    time = np.random.choice([0, 1], n)

    outcome = 10 + 2 * time + 3 * treatment + 5 * treatment * time + np.random.randn(n)

    data = pd.DataFrame(
        {
            "unit": list(range(n)),
            "time": time,
            "treatment": treatment,
            "outcome": outcome,
        }
    )
    return data


def generate_rdd_data():
    """Generate sample data for RDD analysis."""
    np.random.seed(42)
    n = 500

    data = pd.DataFrame(
        {
            "score": np.random.uniform(-1, 1, n),
            "treatment": (np.random.uniform(-1, 1, n) >= 0).astype(int),
            "outcome": (
                10
                + 3 * (np.random.uniform(-1, 1, n) >= 0).astype(int)
                + 2 * np.random.uniform(-1, 1, n)
                + np.random.randn(n)
            ),
        }
    )
    return data


def generate_iv_data():
    """Generate sample data for IV analysis."""
    np.random.seed(42)
    n = 500

    instrument = np.random.normal(0, 1, n)
    treatment = 0.5 * instrument + np.random.normal(0, 0.5, n)
    outcome = 2 * treatment + 1.5 * instrument + np.random.normal(0, 1, n)

    data = pd.DataFrame(
        {
            "z": instrument,
            "d": treatment,
            "y": outcome,
        }
    )
    return data


def generate_psm_data():
    """Generate sample data for PSM analysis."""
    np.random.seed(42)
    n = 1000

    data = pd.DataFrame(
        {
            "treatment": np.zeros(n),
            "outcome": np.zeros(n),
            "x1": np.random.normal(0, 1, n),
            "x2": np.random.normal(0, 1, n),
            "x3": np.random.normal(0, 1, n),
        }
    )

    prob = 0.5 + 0.2 * data["x1"] + 0.15 * data["x2"]
    data["treatment"] = (np.random.random(n) < prob).astype(int)

    data["outcome"] = (
        10
        + 3 * data["treatment"]
        + 1.5 * data["x1"]
        + data["x2"]
        + np.random.normal(0, 1, n)
    )

    return data


def generate_panel_data():
    """Generate sample panel data."""
    np.random.seed(42)
    n_units = 50
    n_periods = 10

    data = []
    for unit in range(n_units):
        for period in range(n_periods):
            treatment = 1 if period >= 5 else 0
            outcome = 10 + unit + period + 2 * treatment + np.random.normal(0, 1)
            data.append(
                {
                    "unit": unit,
                    "time": period,
                    "treatment": treatment,
                    "outcome": outcome,
                }
            )

    return pd.DataFrame(data)


def test_did():
    """Test Difference-in-Differences."""
    print("\n" + "=" * 50)
    print("Testing Difference-in-Differences")
    print("=" * 50)

    data = generate_did_data()
    result = DifferenceInDifferences.analyze(
        data,
        treatment_col="treatment",
        time_col="time",
        outcome_col="outcome",
    )
    print(result.summary)


def test_rdd():
    """Test Regression Discontinuity Design."""
    print("\n" + "=" * 50)
    print("Testing Regression Discontinuity Design")
    print("=" * 50)

    data = generate_rdd_data()
    result = RegressionDiscontinuity.analyze(
        data,
        running_var="score",
        treatment_col="treatment",
        outcome_col="outcome",
        cutoff=0,
        bandwidth=0.5,
    )
    print(result.summary)


def test_iv():
    """Test Instrumental Variables."""
    print("\n" + "=" * 50)
    print("Testing Instrumental Variables (2SLS)")
    print("=" * 50)

    data = generate_iv_data()
    result = InstrumentalVariables.analyze(
        data,
        treatment="d",
        outcome="y",
        instruments=["z"],
    )
    print(result.summary)


def test_psm():
    """Test Propensity Score Matching."""
    print("\n" + "=" * 50)
    print("Testing Propensity Score Matching")
    print("=" * 50)

    data = generate_psm_data()
    result = PropensityScoreMatching.analyze(
        data,
        treatment_col="treatment",
        outcome_col="outcome",
        covariates=["x1", "x2", "x3"],
    )
    print(result.summary)


def test_panel():
    """Test Panel Data Models."""
    print("\n" + "=" * 50)
    print("Testing Panel Data (Fixed Effects)")
    print("=" * 50)

    data = generate_panel_data()
    result = PanelDataModels.analyze(
        data,
        treatment_col="treatment",
        outcome_col="outcome",
        unit_col="unit",
        time_col="time",
        model_type="fe",
    )
    print(result.summary)


if __name__ == "__main__":
    print("CausalEcon - Testing Causal Inference Methods")
    print("=" * 50)

    test_did()
    test_rdd()
    test_iv()
    test_psm()
    test_panel()

    print("\n" + "=" * 50)
    print("All tests completed!")
    print("=" * 50)
