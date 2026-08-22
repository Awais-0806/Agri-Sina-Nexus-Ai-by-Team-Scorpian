from pydantic import BaseModel, Field, ConfigDict
from typing import List, Optional, Dict, Any
from datetime import datetime

class UserCreate(BaseModel):
    phone: str
    password: str
    full_name: str
    district: str
    language: str = "urdu"

class UserOut(BaseModel):
    id: int
    phone: str
    full_name: str
    district: str
    language: str

    model_config = ConfigDict(from_attributes=True)

class LoginForm(BaseModel):
    phone: str
    password: str

class Token(BaseModel):
    access_token: str
    token_type: str

class CropDiagnosticResponse(BaseModel):
    detected_anomaly: Optional[str] = None
    confidence_score: Optional[float] = None
    status: str = "ok"
    message: Optional[str] = None
    recommendation_urdu: str
    recommendation_sindhi: str
    organic_alternative: Optional[str] = None
    image_path: str
    crop_type: Optional[str] = None

class MarketPredictionQuery(BaseModel):
    crop_name: str = Field(..., example="Cotton")
    district: str = Field(..., example="Sukkur")
    historical_weeks: int = Field(12, ge=4, le=52)

class MarketForecastResponse(BaseModel):
    # Suppress Pydantic warning about "model_" prefix
    model_config = ConfigDict(protected_namespaces=())

    crop: str
    target_district: str
    model_used: str
    seasonality_applied: bool
    current_spot_market_average: float
    four_week_forward_projection: List[Dict[str, Any]]
    trend_direction: str
    strategic_action_advisory_urdu: str
    data_source_note: str

class IrrigationRequest(BaseModel):
    crop_type: str
    soil_moisture: float
    weather_data: Optional[Dict[str, Any]] = None

class FarmerProfile(BaseModel):
    id: int
    user_id: int
    land_size_acres: float
    crop_type: str
    soil_type: str
    irrigation_type: str

    model_config = ConfigDict(from_attributes=True)

class TransactionLog(BaseModel):
    farmer_id: int
    buyer_id: int
    crop: str
    quantity_kg: float
    price_per_kg: float
    timestamp: datetime