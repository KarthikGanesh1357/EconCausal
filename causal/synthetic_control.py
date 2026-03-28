import pandas as pd
import numpy as np
from dataclasses import dataclass
from typing import Optional


@dataclass
class SCResult:
    treatment_effect: float
    synthetic_control_weights: dict[str, float]
    donor_weights: dict[str, float]
    post_treatment_effects: list[float]
    pre_treatment_mspe: float
    ratio_pre_post_mspe: float
    n_donor_units: int
    n_treated_unit: int
    summary: str


class SyntheticControl:
    """Synthetic Control Method for causal inference.

    Use when: Single treated unit, multiple control units, comparative case study.
    Example: Effect of California's Proposition 99 on tobacco consumption.
    """

    @staticmethod
    def analyze(
        df: pd.DataFrame,
        treated_unit: str,
        outcome_col: str,
        time_col: str,
        treatment_period: int,
        donor_pool: Optional[list[str]] = None,
        control_variables: Optional[list[str]] = None,
    ) -> SCResult:
        """Run Synthetic Control analysis.

        Args:
            df: DataFrame in long format (unit, time, outcome)
            treated_unit: Name of the treated unit
            outcome_col: Outcome variable column
            time_col: Time period column
            treatment_period: When treatment started
            donor_pool: List of control unit names (auto-detected if None)
            control_variables: Variables to match on

        Returns:
            SCResult with treatment effect and donor weights
        """
        df = df.copy()

        if donor_pool is None:
            donor_pool = (
                df[df[time_col] == df[time_col].min()][
                    treated_unit.replace("_treated", "_control")
                    if treated_unit.endswith("_treated")
                    else treated_unit + "_control"
                ]
                .unique()
                .tolist()
                if treated_unit in df.columns
                else [
                    c
                    for c in df.columns
                    if c not in [outcome_col, time_col] and c != treated_unit
                ]
            )

        donor_pool = [u for u in donor_pool if u != treated_unit]

        pre_period = df[df[time_col] < treatment_period]
        post_period = df[df[time_col] >= treatment_period]

        Y_treated_pre = pre_period[
            pre_period[treated_unit] == treated_unit
            if treated_unit in pre_period.columns
            else pre_period.iloc[:, 0] == treated_unit
        ][outcome_col].values
        Y_donors_pre = pre_period.set_index(time_col)[donor_pool].values

        if len(Y_donors_pre) == 0 or len(Y_treated_pre) == 0:
            raise ValueError("Insufficient pre-treatment data")

        Y_treated_pre = (
            np.array(Y_treated_pre[: len(Y_donors_pre)])
            if len(Y_treated_pre) > len(Y_donors_pre)
            else np.tile(
                Y_treated_pre, (len(Y_donors_pre[0]) // len(Y_treated_pre) + 1,)
            )[: len(Y_donors_pre[0])]
        )

        try:
            weights, _, _, _ = np.linalg.lstsq(Y_donors_pre, Y_treated_pre, rcond=None)
            weights = np.maximum(weights, 0)
            weights = (
                weights / weights.sum()
                if weights.sum() > 0
                else np.ones(len(weights)) / len(weights)
            )
        except:
            weights = np.ones(len(donor_pool)) / len(donor_pool)

        Y_synthetic_pre = Y_donors_pre @ weights

        mspe_pre = np.mean((Y_treated_pre - Y_synthetic_pre) ** 2)

        Y_treated_post = post_period[
            post_period[treated_unit] == treated_unit
            if treated_unit in post_period.columns
            else post_period.iloc[:, 0] == treated_unit
        ][outcome_col].values
        Y_donors_post = post_period.set_index(time_col)[donor_pool].values

        post_effects = []
        for i in range(min(len(Y_treated_post), len(Y_donors_post))):
            synthetic = sum(
                w * Y_donors_post[i, j] if j < len(Y_donors_post[i]) else 0
                for j, w in enumerate(weights)
            )
            if len(Y_treated_post) > i:
                post_effects.append(float(Y_treated_post[i] - synthetic))

        treatment_effect = np.mean(post_effects) if post_effects else 0

        Y_synthetic_post = Y_donors_post @ weights
        mspe_post = (
            np.mean((Y_treated_post[: len(Y_synthetic_post)] - Y_synthetic_post) ** 2)
            if len(Y_treated_post) > 0 and len(Y_synthetic_post) > 0
            else 1
        )
        ratio = mspe_post / mspe_pre if mspe_pre > 0 else 0

        donor_weights = {
            donor_pool[i]: float(weights[i])
            for i in range(len(donor_pool))
            if weights[i] > 0.001
        }

        summary = f"""
Synthetic Control Analysis Results:
- Treatment Effect (average post-treatment): {treatment_effect:.4f}
- Pre-treatment MSPE: {mspe_pre:.4f}
- Post-treatment MSPE: {mspe_post:.4f}
- Ratio (Post/Pre MSPE): {ratio:.4f}

Donor Unit Weights:
{chr(10).join([f"  - {unit}: {weight:.4f}" for unit, weight in sorted(donor_weights.items(), key=lambda x: x[1], reverse=True)[:5]])}

Post-Treatment Effects by Period:
{chr(10).join([f"  - Period {i + 1}: {effect:.4f}" for i, effect in enumerate(post_effects[:5])])}

Interpretation:
- Good fit if pre-period synthetic closely matches treated
- Large post-period gap indicates treatment effect
- Ratio > 25 suggests substantial effect (Abadie et al., 2010)
- Weights should sum to 1 and be non-negative
"""

        return SCResult(
            treatment_effect=float(treatment_effect),
            synthetic_control_weights={"total": float(weights.sum())},
            donor_weights=donor_weights,
            post_treatment_effects=post_effects,
            pre_treatment_mspe=float(mspe_pre),
            ratio_pre_post_mspe=float(ratio),
            n_donor_units=int(len(donor_pool)),
            n_treated_unit=1,
            summary=summary.strip(),
        )
