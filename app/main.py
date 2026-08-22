import os
import time
import logging
from typing import Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, UploadFile, HTTPException, Depends, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from sqlalchemy.orm import Session

from .config import settings
from .database import SessionLocal
from . import models, schemas, auth
from .ai_models import (
    crop_diagnosis_inference,
    market_forecast_inference,
    voice_process_and_respond,
    irrigation_recommendation
)
from .blockchain import log_transaction

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("AgriSina")

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Create upload directory at startup
    os.makedirs(settings.upload_dir, exist_ok=True)
    logger.info(f"Upload directory ensured at {settings.upload_dir}")
    yield
    # Cleanup (if any) on shutdown

app = FastAPI(
    title="AgriSina Nexus AI Core Engine",
    description="Production-grade backend for Smart Agriculture in Pakistan",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)

# CORS (restrict in production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins.split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

security = HTTPBearer()

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

@app.get("/health", tags=["System"])
def health_check():
    return {"status": "online", "timestamp": time.time()}

@app.post("/api/v1/auth/register", response_model=schemas.UserOut, tags=["Authentication"])
def register_user(user: schemas.UserCreate, db: Session = Depends(get_db)):
    return auth.create_user(db, user)

@app.post("/api/v1/auth/token", response_model=schemas.Token, tags=["Authentication"])
def login_user(form_data: schemas.LoginForm, db: Session = Depends(get_db)):
    return auth.authenticate_user(db, form_data)

@app.post("/api/v1/diagnose-crop", response_model=schemas.CropDiagnosticResponse, tags=["AI Vision"])
def diagnose_crop_leaf(
    file: UploadFile = File(...),
    crop_type: str = Form(None),
    credentials: HTTPAuthorizationCredentials = Depends(security),
    db: Session = Depends(get_db)
):
    user = auth.get_current_user(db, credentials.credentials)

    result = crop_diagnosis_inference(file, crop_type)

    # "Model not trained yet" is a valid, honest response — not an error.
    if result.get("status") == "model_unavailable":
        return result

    required_keys = ["detected_anomaly", "confidence_score", "recommendation_urdu",
                     "recommendation_sindhi", "organic_alternative", "image_path"]
    for key in required_keys:
        if key not in result or result[key] is None:
            raise HTTPException(status_code=500, detail=f"AI model output missing field: {key}")

    diag = models.CropDiagnosis(
        user_id=user.id,
        image_path=result["image_path"],
        detected_anomaly=result["detected_anomaly"],
        confidence_score=result["confidence_score"],
        recommendation_urdu=result["recommendation_urdu"],
        recommendation_sindhi=result["recommendation_sindhi"],
        organic_alternative=result["organic_alternative"],
        crop_type=result.get("crop_type")
    )
    db.add(diag)
    db.commit()
    db.refresh(diag)
    return result

@app.post("/api/v1/market-forecast", response_model=schemas.MarketForecastResponse, tags=["GNN Supply Chain"])
def forecast_market_pricing(
    query: schemas.MarketPredictionQuery,
    credentials: HTTPAuthorizationCredentials = Depends(security),
    db: Session = Depends(get_db)
):
    user = auth.get_current_user(db, credentials.credentials)

    result = market_forecast_inference(query)

    forecast = models.MarketForecast(
        user_id=user.id,
        crop_name=query.crop_name,
        district=query.district,
        forecast_data=result
    )
    db.add(forecast)
    db.commit()
    return result

@app.post("/api/v1/voice/process", tags=["AgroLisan Voice"])
def process_voice_query(
    audio_file: UploadFile = File(...),
    language: Optional[str] = "urdu",
    credentials: HTTPAuthorizationCredentials = Depends(security),
    db: Session = Depends(get_db)
):
    user = auth.get_current_user(db, credentials.credentials)

    response = voice_process_and_respond(audio_file, language)
    return {"audio_response": response}

@app.post("/api/v1/irrigation/recommend", tags=["Pani-Yab"])
def get_irrigation_recommendation(
    request: schemas.IrrigationRequest,
    credentials: HTTPAuthorizationCredentials = Depends(security),
    db: Session = Depends(get_db)
):
    user = auth.get_current_user(db, credentials.credentials)

    recommendation = irrigation_recommendation(request)
    return recommendation

@app.get("/api/v1/farmers/{farmer_id}", response_model=schemas.FarmerProfile, tags=["Farmers"])
def get_farmer_profile(
    farmer_id: int,
    credentials: HTTPAuthorizationCredentials = Depends(security),
    db: Session = Depends(get_db)
):
    user = auth.get_current_user(db, credentials.credentials)
    farmer = db.query(models.FarmerProfile).filter(models.FarmerProfile.id == farmer_id).first()
    if not farmer:
        raise HTTPException(status_code=404, detail="Farmer profile not found")
    return farmer

@app.post("/api/v1/transactions/log", tags=["Blockchain"])
def log_transaction_endpoint(
    transaction: schemas.TransactionLog,
    credentials: HTTPAuthorizationCredentials = Depends(security),
    db: Session = Depends(get_db)
):
    user = auth.get_current_user(db, credentials.credentials)
    tx_hash = log_transaction(transaction.dict())
    return {"transaction_hash": tx_hash, "status": "confirmed"}