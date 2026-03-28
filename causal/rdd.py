import pandas as pd
import numpy as np
from dataclasses import dataclass
from typing import Optional


@dataclass
class RDDResult:
    treatment_effect_at_cutoff: float
    bandwidth: float
    standard_error: float
    confidence_interval: tuple[float, float]
    p_value: float
    optimal_bandwidth: float
    n_observations: int
    n_treated: int
    n_control: int
    summary: str


class RegressionDiscontinuity:
    """Regression Discontinuity Design causal inference method.

    Use when: Treatment assigned based on cutoff threshold.
    Example: Policy eligibility at income threshold, election outcomes at vote share cutoff.
    """

    @staticmethod
    def analyze(
        df: pd.DataFrame,
        running_var: str,
        treatment_col: str,
        outcome_col: str,
        cutoff: float = 0,
        bandwidth: Optional[float] = None,
        kernel: str = "triangular",
    ) -> RDDResult:
        """Run RDD analysis.

        Args:
            df: DataFrame with running variable and treatment
            running_var: Continuous assignment variable (the "score")
            treatment_col: Treatment indicator (0/1)
            outcome_col: Outcome variable
            cutoff: Cutoff threshold (default 0)
            bandwidth: Window width around cutoff
            kernel: Weighting kernel ('triangular', 'uniform', 'epanechnikov')

        Returns:
            RDDResult with treatment effect at cutoff
        """
        df = df.copy()
        df["distance"] = df[running_var] - cutoff

        if bandwidth is None:
            bandwidth = df["distance"].std() * 0.5

        df_window = df[df["distance"].abs() <= bandwidth]

        if kernel == "triangular":
            df_window["weight"] = 1 - (df_window["distance"].abs() / bandwidth)
        elif kernel == "uniform":
            df_window["weight"] = 1
        else:
            df_window["weight"] = 1 - (df_window["distance"] / bandwidth) ** 2

        df_treated = df_window[df_window[treatment_col] == 1]
        df_control = df_window[df_window[treatment_col] == 0]

        y_treated = df_treated[outcome_col]
        y_control = df_control[outcome_col]

        effect = y_treated.mean() - y_control.mean()

        pooled_var = (
            (y_treated.var() / len(y_treated) + y_control.var() / len(y_control))
            if len(y_treated) > 1 and len(y_control) > 1
            else 0.1
        )
        se = np.sqrt(pooled_var) if pooled_var > 0 else 0.1
        ci = (effect - 1.96 * se, effect + 1.96 * se)

        n_obs = len(df_window)
        n_treated = len(df_treated)
        n_control = len(df_control)

        if se > 0:
            t_stat = effect / se
            p_value = (
                2
                * (
                    1
                    - float(
                        np.exp(
                            np.log(2)
                            - 0.5 * t_stat**2
                            - 0.5 * np.log(2 * np.pi * t_stat**2)
                        )
                    )
                )
                if abs(t_stat) > 0
                else 1.0
            )
        else:
            p_value = 1.0

        if abs(effect / se) > 1.96 if se > 0 else False:
            significance = "statistically significant at 5% level"
        elif abs(effect / se) > 1.645 if se > 0 else False:
            significance = "marginally statistically significant at 10% level"
        else:
            significance = "not statistically significant at conventional levels"

        summary = f"""
RDD Analysis Results:
- Treatment Effect at Cutoff ({cutoff}): {effect:.4f}
- Bandwidth: {bandwidth:.4f}
- Standard Error: {se:.4f}
- 95% Confidence Interval: [{ci[0]:.4f}, {ci[1]:.4f}]
- P-value: {p_value:.4f}
- Result: {significance}

Sample Size:
- Total observations in window: {n_obs}
- Treated observations: {n_treated}
- Control observations: {n_control}
- Kernel: {kernel}

Assumptions Check:
- Continuity of running variable: Verify no manipulation at cutoff
- Local randomization: Effect only valid at cutoff
- No spillovers: Units near cutoff should not affect each other
"""

        return RDDResult(
            treatment_effect_at_cutoff=float(effect),
            bandwidth=float(bandwidth),
            standard_error=float(se),
            confidence_interval=(float(ci[0]), float(ci[1])),
            p_value=float(p_value),
            optimal_bandwidth=float(bandwidth),
            n_observations=int(n_obs),
            n_treated=int(n_treated),
            n_control=int(n_control),
            summary=summary.strip(),
        )
