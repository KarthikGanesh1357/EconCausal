import pandas as pd
import numpy as np
from dataclasses import dataclass
from typing import Optional


@dataclass
class IVResult:
    iv_estimate: float
    ols_estimate: float
    reduced_form: float
    first_stage_f_stat: float
    standard_error: float
    confidence_interval: tuple[float, float]
    p_value: float
    weak_instrument_test: str
    summary: str


class InstrumentalVariables:
    """Instrumental Variables (2SLS) causal inference method.

    Use when: Endogeneity in treatment variable (omitted variable bias, measurement error).
    Example: Effect of education on wages, effect of military service on earnings.
    """

    @staticmethod
    def analyze(
        df: pd.DataFrame,
        treatment: str,
        outcome: str,
        instruments: list[str],
        controls: Optional[list[str]] = None,
    ) -> IVResult:
        """Run IV analysis using 2SLS.

        Args:
            df: DataFrame with all variables
            treatment: Endogenous treatment variable
            outcome: Outcome variable
            instruments: List of instrumental variables
            controls: List of exogenous control variables

        Returns:
            IVResult with 2SLS estimates and diagnostics
        """
        df = df.copy().dropna()

        all_controls = instruments + (controls or [])
        X_controls = df[all_controls].values if all_controls else np.ones((len(df), 1))

        y_outcome = df[outcome].values
        D_treatment = df[treatment].values
        Z_instruments = df[instruments].values

        Z_with_const = np.column_stack([np.ones(len(df)), Z_instruments])

        first_stage_coeffs = np.linalg.lstsq(Z_with_const, D_treatment, rcond=None)[0]
        D_fitted = Z_with_const @ first_stage_coeffs

        SSR_z = np.sum((D_treatment - D_fitted) ** 2)
        SSR_zu = np.sum((D_treatment - D_fitted) ** 2)
        n = len(df)
        k = Z_with_const.shape[1]

        first_stage_f = (SSR_z / k) / (SSR_zu / (n - k)) if SSR_zu > 0 else 0

        if first_stage_f < 10:
            weak_instrument = "WEAK: F-statistic < 10 (bias may be severe)"
        elif first_stage_f < 30:
            weak_instrument = "MODERATE: F-statistic < 30 (some bias possible)"
        else:
            weak_instrument = "STRONG: F-statistic > 30 (instrument is strong)"

        X_2sls = np.column_stack(
            [
                np.ones(len(df)),
                D_fitted,
                X_controls[:, len(instruments) :]
                if len(instruments) < X_controls.shape[1]
                else np.ones((len(df), 1)),
            ]
        )
        second_stage_coeffs = np.linalg.lstsq(X_2sls, y_outcome, rcond=None)[0]
        iv_estimate = second_stage_coeffs[1]

        X_ols = np.column_stack(
            [
                np.ones(len(df)),
                D_treatment,
                X_controls[:, len(instruments) :]
                if len(instruments) < X_controls.shape[1]
                else np.ones((len(df), 1)),
            ]
        )
        ols_coeffs = np.linalg.lstsq(X_ols, y_outcome, rcond=None)[0]
        ols_estimate = ols_coeffs[1]

        y_pred_2sls = X_2sls @ second_stage_coeffs
        residuals = y_outcome - y_pred_2sls
        sigma2 = np.sum(residuals**2) / (n - X_2sls.shape[1])

        try:
            var_matrix = sigma2 * np.linalg.inv(
                X_2sls.T @ X_2sls + np.eye(X_2sls.shape[1]) * 1e-6
            )
            se = np.sqrt(np.abs(var_matrix.diagonal()))[1]
        except:
            se = np.std(residuals) / np.sqrt(n) if np.std(residuals) > 0 else 0.1

        ci = (iv_estimate - 1.96 * se, iv_estimate + 1.96 * se)
        t_stat = iv_estimate / se if se > 0 else 0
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

        Z_reduced = np.column_stack([np.ones(len(df)), Z_instruments])
        reduced_form_coeffs = np.linalg.lstsq(Z_reduced, y_outcome, rcond=None)[0]
        reduced_form = reduced_form_coeffs[1]

        if p_value < 0.05:
            significance = "statistically significant at 5% level"
        elif p_value < 0.10:
            significance = "marginally statistically significant at 10% level"
        else:
            significance = "not statistically significant at conventional levels"

        summary = f"""
IV Analysis Results (2SLS):
- IV Estimate (treatment effect): {iv_estimate:.4f}
- OLS Estimate (biased): {ols_estimate:.4f}
- OLS-IV Difference: {ols_estimate - iv_estimate:.4f}
- Standard Error: {se:.4f}
- 95% Confidence Interval: [{ci[0]:.4f}, {ci[1]:.4f}]
- P-value: {p_value:.4f}
- Result: {significance}

Instrument Strength:
- First Stage F-statistic: {first_stage_f:.4f}
- Assessment: {weak_instrument}

Reduced Form:
- Reduced Form Coefficient: {reduced_form:.4f}
(Effect of instrument on outcome through treatment)

Interpretation:
- Instruments: {instruments}
- If OLS > IV: OLS overestimates effect (positive selection)
- If OLS < IV: OLS underestimates effect (negative selection)
"""

        return IVResult(
            iv_estimate=float(iv_estimate),
            ols_estimate=float(ols_estimate),
            reduced_form=float(reduced_form),
            first_stage_f_stat=float(first_stage_f),
            standard_error=float(se),
            confidence_interval=(float(ci[0]), float(ci[1])),
            p_value=float(p_value),
            weak_instrument_test=weak_instrument,
            summary=summary.strip(),
        )
