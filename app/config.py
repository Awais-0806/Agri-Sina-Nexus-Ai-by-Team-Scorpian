import os
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    app_name: str = "AgriSina Nexus AI"
    api_version: str = "v1"
    database_url: str = os.getenv("DATABASE_URL", "postgresql://agrisina:agrisina@localhost:5432/agrisina")
    redis_url: str = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    secret_key: str = os.getenv("SECRET_KEY", "your-secret-key-change-in-production")
    algorithm: str = "HS256"
    access_token_expire_minutes: int = 30
    allowed_origins: str = os.getenv("ALLOWED_ORIGINS", "*")
    oss_access_key: str = os.getenv("OSS_ACCESS_KEY", "")
    oss_secret_key: str = os.getenv("OSS_SECRET_KEY", "")
    oss_bucket_name: str = os.getenv("OSS_BUCKET_NAME", "agrisina-data")
    whatsapp_api_url: str = os.getenv("WHATSAPP_API_URL", "")
    whatsapp_token: str = os.getenv("WHATSAPP_TOKEN", "")
    upload_dir: str = os.getenv("UPLOAD_DIR", "/workspace/storage/uploads")
    crop_model_path: str = os.getenv("CROP_MODEL_PATH", "")

    class Config:
        env_file = ".env"

settings = Settings()