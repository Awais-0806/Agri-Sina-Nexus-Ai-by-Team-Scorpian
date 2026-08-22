from sqlalchemy import Column, Integer, String, Float, DateTime, JSON, ForeignKey
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
from .database import Base

class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True, index=True)
    phone = Column(String, unique=True, index=True)
    hashed_password = Column(String)
    full_name = Column(String)
    district = Column(String)
    language = Column(String, default="urdu")
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    is_active = Column(Integer, default=1)

    # Relationship back-reference to FarmerProfile
    farmer_profile = relationship("FarmerProfile", back_populates="user", uselist=False)

class FarmerProfile(Base):
    __tablename__ = "farmer_profiles"
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"))
    land_size_acres = Column(Float)
    crop_type = Column(String)
    soil_type = Column(String)
    irrigation_type = Column(String)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    # Relationship to User with back_populates
    user = relationship("User", back_populates="farmer_profile")

class CropDiagnosis(Base):
    __tablename__ = "crop_diagnoses"
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"))
    image_path = Column(String)
    detected_anomaly = Column(String)
    confidence_score = Column(Float)
    recommendation_urdu = Column(String)
    recommendation_sindhi = Column(String)
    organic_alternative = Column(String)
    crop_type = Column(String, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

class MarketForecast(Base):
    __tablename__ = "market_forecasts"
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"))
    crop_name = Column(String)
    district = Column(String)
    forecast_data = Column(JSON)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

class IrrigationLog(Base):
    __tablename__ = "irrigation_logs"
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"))
    crop_type = Column(String)
    soil_moisture = Column(Float)
    weather_data = Column(JSON)
    recommendation = Column(JSON)
    created_at = Column(DateTime(timezone=True), server_default=func.now())