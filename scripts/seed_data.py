from app.database import SessionLocal
from app import models
from app.auth import get_password_hash

def seed():
    db = SessionLocal()
    try:
        # Create demo user
        user = models.User(
            phone="03001234567",
            hashed_password=get_password_hash("password123"),
            full_name="Test Farmer",
            district="Faisalabad",
            language="urdu"
        )
        db.add(user)
        db.commit()
        db.refresh(user)
        print(f"Created user: {user.full_name}")
    finally:
        db.close()

if __name__ == "__main__":
    seed()