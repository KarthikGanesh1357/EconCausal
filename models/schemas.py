from pydantic import BaseModel, Field
from typing import Optional
from enum import Enum


class CausalMethod(str, Enum):
    DID = "difference_in_differences"
    RDD = "regression_discontinuity"
    IV = "instrumental_variables"
    SYNTHETIC_CONTROL = "synthetic_control"
    PSM = "propensity_score_matching"
    PANEL_FE = "panel_fixed_effects"
    PANEL_RE = "panel_random_effects"


class DataFormat(str, Enum):
    CSV = "csv"
    URL = "url"
    WEB_SEARCH = "web_search"


class StudyDesignRequest(BaseModel):
    research_question: str = Field(
        description="The economic research question to address"
    )
    available_data: str = Field(
        description="Description of available data or data needs"
    )
    prior_knowledge: Optional[str] = Field(
        default=None, description="Any prior knowledge about the context"
    )


class AnalysisRequest(BaseModel):
    method: CausalMethod = Field(description="Causal inference method to use")
    data: str = Field(description="Data in CSV format or URL to data source")
    treatment_var: str = Field(description="Name of treatment/endogenous variable")
    outcome_var: str = Field(description="Name of outcome variable")
    unit_var: Optional[str] = Field(
        default=None, description="Unit identifier for panel data"
    )
    time_var: Optional[str] = Field(
        default=None, description="Time identifier for panel data"
    )
    controls: Optional[list[str]] = Field(default=None, description="Control variables")
    additional_params: Optional[dict] = Field(
        default=None, description="Method-specific parameters"
    )


class InterpretationRequest(BaseModel):
    method: CausalMethod = Field(description="Method used for analysis")
    results: dict = Field(description="Statistical results to interpret")
    context: str = Field(description="Economic context and research question")
    prior_studies: Optional[str] = Field(
        default=None, description="Any prior related studies"
    )


class DataFetchRequest(BaseModel):
    query: str = Field(description="What data or information to fetch")
    source_type: DataFormat = Field(description="Type of data source")
    source_url: Optional[str] = Field(
        default=None, description="URL if source_type is url"
    )
    format_needed: str = Field(default="csv", description="Desired format for the data")


class AnalysisResult(BaseModel):
    method: str
    treatment_effect: float
    standard_error: float
    confidence_interval: tuple[float, float]
    p_value: float
    is_significant: bool
    diagnostics: dict
    summary: str


class StudyDesignResponse(BaseModel):
    recommended_method: CausalMethod
    rationale: str
    required_variables: list[str]
    identification_assumptions: list[str]
    potential_threats: list[str]
    robustness_checks: list[str]
    workflow: str


class InterpretationResponse(BaseModel):
    executive_summary: str
    economic_interpretation: str
    validity_assessment: str
    limitations: list[str]
    comparison_to_literature: Optional[str]
    policy_implications: Optional[str]
    recommended_sensitivity: list[str]
