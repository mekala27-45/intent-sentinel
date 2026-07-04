"""Request/response contracts for the prediction API.

Field names match the dataset columns exactly so a validated request maps
straight onto a one-row DataFrame the model pipeline can consume. ``Month`` is
intentionally absent — it defines the training split and is not a model feature.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

_EXAMPLE_SESSION: dict[str, Any] = {
    "Administrative": 2,
    "Administrative_Duration": 80.0,
    "Informational": 0,
    "Informational_Duration": 0.0,
    "ProductRelated": 31,
    "ProductRelated_Duration": 1200.5,
    "BounceRates": 0.01,
    "ExitRates": 0.03,
    "PageValues": 12.4,
    "SpecialDay": 0.0,
    "OperatingSystems": 2,
    "Browser": 2,
    "Region": 1,
    "TrafficType": 3,
    "VisitorType": "Returning_Visitor",
    "Weekend": False,
}


class SessionFeatures(BaseModel):
    """One e-commerce browsing session."""

    model_config = ConfigDict(json_schema_extra={"example": _EXAMPLE_SESSION})

    Administrative: int = Field(ge=0)
    Administrative_Duration: float = Field(ge=0)
    Informational: int = Field(ge=0)
    Informational_Duration: float = Field(ge=0)
    ProductRelated: int = Field(ge=0)
    ProductRelated_Duration: float = Field(ge=0)
    BounceRates: float = Field(ge=0, le=1)
    ExitRates: float = Field(ge=0, le=1)
    PageValues: float = Field(ge=0)
    SpecialDay: float = Field(ge=0, le=1)
    OperatingSystems: int
    Browser: int
    Region: int
    TrafficType: int
    VisitorType: str
    Weekend: bool


class PredictionResponse(BaseModel):
    purchase_probability: float = Field(description="P(purchase) for this session, in [0, 1].")
    will_purchase: bool = Field(description="probability >= decision threshold")
    threshold: float
    model_version: str

    model_config = ConfigDict(protected_namespaces=())


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str | None

    model_config = ConfigDict(protected_namespaces=())
