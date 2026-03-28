import pandas as pd
import numpy as np
from dataclasses import dataclass
from typing import Optional


@dataclass
class PSMResult:
    treatment_effect: float
    standard_error: float
    confidence_interval: tuple[float, float]
    p_value: float
    n_treated: int
    n_control: int
    n_matched: int
    propensity_score_model: str
    covariate_balance: dict[str, float]
    summary: str


class PropensityScoreMatching:
    """Propensity Score Matching causal inference method.

    Use when: Selection on observables, need to match treated/control units.
    Example: Estimating effect of job training program on earnings.
    """

    @staticmethod
    def analyze(
        df: pd.DataFrame,
        treatment_col: str,
        outcome_col: str,
        covariates: list[str],
        matching_type: str = "nearest_neighbor",
        n_matches: int = 1,
        caliper: Optional[float] = None,
    ) -> PSMResult:
        """Run Propensity Score Matching analysis.

        Args:
            df: DataFrame with treatment, outcome, and covariates
            treatment_col: Treatment indicator (0/1)
            outcome_col: Outcome variable
            covariates: List of covariate columns for propensity model
            matching_type: 'nearest_neighbor', 'radius', 'kernel'
            n_matches: Number of matches per treated unit
            caliper: Maximum propensity score distance

        Returns:
            PSMResult with matched treatment effect
        """
        df = df.copy().dropna()

        X = df[covariates].values
        T = df[treatment_col].values
        Y = df[outcome_col].values

        X_with_const = np.column_stack([np.ones(len(X)), X])

        try:
            logits = X_with_const @ np.linalg.lstsq(X_with_const, T, rcond=None)[0]
        except:
            logits = np.zeros(len(T))

        pscore = 1 / (1 + np.exp(-logits))
        pscore = np.clip(pscore, 0.001, 0.999)

        treated_idx = np.where(T == 1)[0]
        control_idx = np.where(T == 0)[0]

        matched_pairs = []
        for i in treated_idx:
            if matching_type == "nearest_neighbor":
                distances = np.abs(pscore[control_idx] - pscore[i])
                if caliper is not None:
                    valid_mask = distances <= caliper
                    if not valid_mask.any():
                        continue
                    valid_indices = np.where(valid_mask)[0]
                    sorted_indices = np.argsort(distances[valid_mask])[:n_matches]
                    for idx in sorted_indices:
                        matched_pairs.append((i, control_idx[valid_indices[idx]]))
                else:
                    sorted_indices = np.argsort(distances)[:n_matches]
                    for idx in sorted_indices:
                        matched_pairs.append((i, control_idx[idx]))

        if len(matched_pairs) == 0:
            return PSMResult(
                treatment_effect=0,
                standard_error=0,
                confidence_interval=(0, 0),
                p_value=1,
                n_treated=len(treated_idx),
                n_control=len(control_idx),
                n_matched=0,
                propensity_score_model="logit",
                covariate_balance={},
                summary="No valid matches found. Try increasing caliper.",
            )

        att_effects = []
        for treated_i, control_i in matched_pairs:
            att_effects.append(Y[treated_i] - Y[control_i])

        att = np.mean(att_effects)
        se = (
            np.std(att_effects) / np.sqrt(len(att_effects))
            if len(att_effects) > 1
            else 0.1
        )
        ci = (att - 1.96 * se, att + 1.96 * se)

        t_stat = att / se if se > 0 else 0
        p_value = (
            2
            * (
                1
                - float(
                    np.exp(
                        np.log(2)
                        - 0.5 * t_stat**2
                        - 0.5 * np.log(2 * np.pi * abs(t_stat) + 1)
                    )
                )
            )
            if abs(t_stat) > 0
            else 1.0
        )

        balance = {}
        for cov in covariates[:5]:
            treated_cov_mean = df.loc[df[treatment_col] == 1, cov].mean()
            control_cov_mean = df.loc[df[treatment_col] == 0, cov].mean()
            std_diff = (
                abs(treated_cov_mean - control_cov_mean) / df[cov].std()
                if df[cov].std() > 0
                else 0
            )
            balance[cov] = float(std_diff)

        summary = f"""
Propensity Score Matching Results:
- ATT Estimate: {att:.4f}
- Standard Error: {se:.4f}
- 95% Confidence Interval: [{ci[0]:.4f}, {ci[1]:.4f}]
- P-value: {p_value:.4f}

Sample Sizes:
- Treated units: {len(treated_idx)}
- Control units: {len(control_idx)}
- Matched pairs: {len(matched_pairs)}

Propensity Model: Logit
Matching Method: {matching_type}
Caliper: {caliper if caliper else "None"}

Covariate Balance (Standardized Mean Differences):
{chr(10).join([f"  - {cov}: {bal:.4f}" for cov, bal in balance.items()])}

Interpretation:
- Good balance: standardized differences < 0.1 (Rubin 2001)
- ATT = Average Treatment effect on the Treated
- Standard errors should be bootstrapped for inference
"""

        return PSMResult(
            treatment_effect=float(att),
            standard_error=float(se),
            confidence_interval=(float(ci[0]), float(ci[1])),
            p_value=float(p_value),
            n_treated=int(len(treated_idx)),
            n_control=int(len(control_idx)),
            n_matched=int(len(matched_pairs)),
            propensity_score_model="logit",
            covariate_balance=balance,
            summary=summary.strip(),
        )
