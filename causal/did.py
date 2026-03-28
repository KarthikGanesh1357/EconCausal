import pandas as pd
import numpy as np
from dataclasses import dataclass
from typing import Optional


@dataclass
class DIDResult:
    treatment_effect: float
    standard_error: float
    confidence_interval: tuple[float, float]
    p_value: float
    treated_mean_post: float
    control_mean_post: float
    treated_mean_pre: float
    control_mean_pre: float
    summary: str


class DifferenceInDifferences:
    """Difference-in-Differences causal inference method.

    Use when: You have treatment/control groups observed before and after treatment.
    Example: Policy change affecting treated vs control regions over time.
    """

    @staticmethod
    def analyze(
        df: pd.DataFrame,
        treatment_col: str,
        time_col: str,
        outcome_col: str,
        post_period: Optional[list] = None,
        controls: Optional[list[str]] = None,
    ) -> DIDResult:
        """Run DiD analysis.

        Args:
            df: DataFrame with panel structure
            treatment_col: Column indicating treatment status (0/1 or True/False)
            time_col: Column indicating time period (pre/post)
            outcome_col: Outcome variable
            post_period: Values in time_col that represent post-treatment
            controls: List of control variables

        Returns:
            DIDResult with treatment effect and diagnostics
        """
        df = df.copy()

        if post_period is not None:
            df["is_post"] = df[time_col].isin(post_period).astype(int)
        else:
            df["is_post"] = df[time_col].apply(
                lambda x: 1 if x > df[time_col].median() else 0
            )

        treated_post = df[(df[treatment_col] == 1) & (df["is_post"] == 1)][outcome_col]
        control_post = df[(df[treatment_col] == 0) & (df["is_post"] == 1)][outcome_col]
        treated_pre = df[(df[treatment_col] == 1) & (df["is_post"] == 0)][outcome_col]
        control_pre = df[(df[treatment_col] == 0) & (df["is_post"] == 0)][outcome_col]

        did = (treated_post.mean() - treated_pre.mean()) - (
            control_post.mean() - control_pre.mean()
        )

        n1, n2 = len(treated_post), len(control_post)
        var1 = treated_post.var() / n1 if n1 > 1 else 0
        var2 = control_post.var() / n2 if n2 > 1 else 0
        se = np.sqrt(var1 + var2) if (var1 + var2) > 0 else 0.1
        ci = (did - 1.96 * se, did + 1.96 * se)
        z = did / se if se > 0 else 0
        p_value = (
            2
            * (
                1
                - float(np.exp(np.log(2) - 0.5 * z**2 - 0.5 * np.log(2 * np.pi * z**2)))
            )
            if abs(z) > 0
            else 1.0
        )

        if abs(z) > 1.96:
            significance = "statistically significant at 5% level"
        elif abs(z) > 1.645:
            significance = "marginally statistically significant at 10% level"
        else:
            significance = "not statistically significant at conventional levels"

        summary = f"""
DiD Analysis Results:
- Treatment Effect (ATT): {did:.4f}
- Standard Error: {se:.4f}
- 95% Confidence Interval: [{ci[0]:.4f}, {ci[1]:.4f}]
- Z-statistic: {z:.4f}
- P-value: {p_value:.4f}
- Result: {significance}

Group Means:
- Treated (pre): {treated_pre.mean():.4f}
- Treated (post): {treated_post.mean():.4f}
- Control (pre): {control_pre.mean():.4f}
- Control (post): {control_post.mean():.4f}
"""

        return DIDResult(
            treatment_effect=float(did),
            standard_error=float(se),
            confidence_interval=(float(ci[0]), float(ci[1])),
            p_value=float(p_value),
            treated_mean_post=float(treated_post.mean()),
            control_mean_post=float(control_post.mean()),
            treated_mean_pre=float(treated_pre.mean()),
            control_mean_pre=float(control_pre.mean()),
            summary=summary.strip(),
        )
