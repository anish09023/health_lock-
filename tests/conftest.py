import pytest
from app import create_app
from app.extensions import db, bcrypt
from app.models import User, Patient, Doctor
from config import TestingConfig


@pytest.fixture
def app(tmp_path):
    class TestConfig(TestingConfig):
        UPLOAD_FOLDER = str(tmp_path / "encrypted_storage")
        CRYPTO_KEY_DIRECTORY = str(tmp_path / "crypto_keys")
        AI_MODEL_DIRECTORY = str(tmp_path / "models")

    application = create_app(TestConfig)
    with application.app_context():
        db.create_all()
        yield application
        db.session.remove()
        db.drop_all()


@pytest.fixture
def client(app):
    return app.test_client()


@pytest.fixture
def make_user(app):
    def factory(full_name, email, role="PATIENT", active=True):
        user = User(full_name=full_name, email=email, password_hash=bcrypt.generate_password_hash("ValidPassword123!").decode("utf-8"), role=role, is_active=active)
        db.session.add(user)
        db.session.flush()
        if role == "PATIENT":
            patient = Patient(user_id=user.id)
            db.session.add(patient)
        elif role == "DOCTOR":
            doctor = Doctor(user_id=user.id, specialization="General", qualification="MD", license_number=f"LIC-{email}", department="General", experience_years=5)
            db.session.add(doctor)
        db.session.commit()
        return user
    return factory


def login(client, email, password="ValidPassword123!"):
    return client.post("/auth/login", data={"email": email, "password": password}, follow_redirects=False)
