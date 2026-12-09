
import os
from pathlib import Path
from dotenv import load_dotenv
from sqlalchemy import URL

load_dotenv()


def build_database_url():
    return URL.create(
        drivername="mysql+pymysql",
        username=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        host=os.getenv("DB_HOST", "127.0.0.1"),
        port=int(os.getenv("DB_PORT", "3306")),
        database=os.getenv("DB_NAME")
    )


class BaseConfig:
    SECRET_KEY = os.getenv("SECRET_KEY")
    SQLALCHEMY_DATABASE_URI = build_database_url()
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    RATELIMIT_STORAGE_URI = os.getenv("RATELIMIT_STORAGE_URI", "memory://")

    UPLOAD_FOLDER = os.getenv("UPLOAD_FOLDER", "encrypted_storage")
    MAX_CONTENT_LENGTH = int(os.getenv("MAX_CONTENT_LENGTH", "10485760"))
    CRYPTO_KEY_DIRECTORY = os.getenv("CRYPTO_KEY_DIRECTORY", "instance/keys")
    CRYPTO_KEY_PASSPHRASE = os.getenv("CRYPTO_KEY_PASSPHRASE", "")
    CRYPTO_AUTO_GENERATE_KEYS = (
        os.getenv("CRYPTO_AUTO_GENERATE_KEYS", "false").lower() == "true"
    )
    CRYPTO_KEY_PROVIDER = None

    PROJECT_ROOT = Path(__file__).resolve().parent
    AI_MODEL_DIRECTORY = os.getenv(
        "AI_MODEL_DIRECTORY", str(PROJECT_ROOT / "trained_models")
    )
    AI_DATASET_PATH = os.getenv(
        "AI_DATASET_PATH",
        str(PROJECT_ROOT / "datasets" / "raw" / "synthetic_access_logs.csv"),
    )
    AI_MODEL_SIGNING_KEY = os.getenv("AI_MODEL_SIGNING_KEY", "")
    AI_PSEUDONYM_KEY = os.getenv("AI_PSEUDONYM_KEY", "")
    AI_RANDOM_SEED = int(os.getenv("AI_RANDOM_SEED", "42"))
    AI_ISOLATION_CONTAMINATION = float(
        os.getenv("AI_ISOLATION_CONTAMINATION", "0.08")
    )
    AI_RISK_THRESHOLDS = {
        "medium": float(os.getenv("AI_RISK_MEDIUM_THRESHOLD", "0.25")),
        "high": float(os.getenv("AI_RISK_HIGH_THRESHOLD", "0.50")),
        "critical": float(os.getenv("AI_RISK_CRITICAL_THRESHOLD", "0.75")),
    }
    AI_RISK_WEIGHTS = {
        "anomaly": 0.30,
        "failed_login": 0.15,
        "unusual_hours": 0.10,
        "bulk_access": 0.15,
        "unauthorized": 0.25,
        "frequency": 0.05,
    }
    AI_RISK_SCORE_THRESHOLDS = {
        "medium": float(os.getenv("AI_RISK_SCORE_MEDIUM_THRESHOLD", "25")),
        "high": float(os.getenv("AI_RISK_SCORE_HIGH_THRESHOLD", "50")),
        "critical": float(os.getenv("AI_RISK_SCORE_CRITICAL_THRESHOLD", "75")),
    }
    AI_RISK_SCORE_WEIGHTS = {
        "model_anomaly": float(os.getenv("AI_RISK_WEIGHT_MODEL_ANOMALY", "30")),
        "failed_login": float(os.getenv("AI_RISK_WEIGHT_FAILED_LOGIN", "20")),
        "unauthorized": float(os.getenv("AI_RISK_WEIGHT_UNAUTHORIZED", "25")),
        "access_volume": float(os.getenv("AI_RISK_WEIGHT_ACCESS_VOLUME", "15")),
        "unusual_hour": float(os.getenv("AI_RISK_WEIGHT_UNUSUAL_HOUR", "5")),
        "access_frequency": float(os.getenv("AI_RISK_WEIGHT_ACCESS_FREQUENCY", "5")),
    }
    AI_RISK_ANOMALY_SCORE_SCALE = float(
        os.getenv("AI_RISK_ANOMALY_SCORE_SCALE", "0.2")
    )
    AI_AUTO_ANALYZE = os.getenv("AI_AUTO_ANALYZE", "true").lower() == "true"

    WTF_CSRF_ENABLED = True
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    REMEMBER_COOKIE_HTTPONLY = True

    REMEMBER_COOKIE_SECURE = (
        os.getenv("SESSION_COOKIE_SECURE", "false").lower() == "true"
    )

    PERMANENT_SESSION_LIFETIME = 1800

    @classmethod
    def validate(cls):
        if not cls.SECRET_KEY or cls.SECRET_KEY == "change-this":
            raise RuntimeError(
                "SECRET_KEY must be set to a strong environment value"
            )

        if not os.getenv("DB_USER") or not os.getenv("DB_PASSWORD"):
            raise RuntimeError("DB_USER and DB_PASSWORD must be set")

        if not os.getenv("DB_NAME"):
            raise RuntimeError("DB_NAME must be set")


class DevelopmentConfig(BaseConfig):
    DEBUG = True
    CRYPTO_AUTO_GENERATE_KEYS = (
        os.getenv("CRYPTO_AUTO_GENERATE_KEYS", "true").lower() == "true"
    )

    SESSION_COOKIE_SECURE = (
        os.getenv("SESSION_COOKIE_SECURE", "false").lower() == "true"
    )


class TestingConfig(BaseConfig):
    TESTING = True
    WTF_CSRF_ENABLED = False
    SQLALCHEMY_DATABASE_URI = os.getenv(
        "TEST_DATABASE_URL", "sqlite:///:memory:"
    )
    SECRET_KEY = "test-secret-key"
    SESSION_COOKIE_SECURE = False
    CRYPTO_KEY_PASSPHRASE = "test-only-key-passphrase"
    CRYPTO_AUTO_GENERATE_KEYS = True


class ProductionConfig(BaseConfig):
    DEBUG = False
    SESSION_COOKIE_SECURE = True

    @classmethod
    def validate(cls):
        if not isinstance(cls.RATELIMIT_STORAGE_URI, str) or not cls.RATELIMIT_STORAGE_URI.startswith(
            ("redis://", "rediss://")
        ):
            raise RuntimeError(
                "Production requires RATELIMIT_STORAGE_URI configured with Redis"
            )
        super().validate()
        if cls.CRYPTO_KEY_PROVIDER is None:
            raise RuntimeError(
                "Production requires CRYPTO_KEY_PROVIDER backed by a managed KMS/HSM"
            )
        if not cls.AI_MODEL_SIGNING_KEY or not cls.AI_PSEUDONYM_KEY:
            raise RuntimeError(
                "Production requires distinct AI_MODEL_SIGNING_KEY and AI_PSEUDONYM_KEY values"
            )
