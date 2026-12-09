import time

from flask import Flask, g, render_template
from flask_login import LoginManager
from flask_migrate import Migrate
from flask_wtf import CSRFProtect
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address

from config import DevelopmentConfig, ProductionConfig
from app.extensions import db, bcrypt
from app.models import User

migrate = Migrate()
csrf = CSRFProtect()
limiter = Limiter(key_func=get_remote_address, default_limits=[])
login_manager = LoginManager()
login_manager.login_view = "auth.login"
login_manager.login_message_category = "warning"


@login_manager.user_loader
def load_user(user_id):
    user = db.session.get(User, int(user_id))
    return user if user and user.is_active else None


def create_app(config_object=None):
    import os
    import click
    app = Flask(
        __name__,
        template_folder="../frontend/templates",
        static_folder="../frontend/static",
    )
    if config_object is not None:
        app.config.from_object(config_object)
    elif os.getenv("FLASK_ENV", "development").lower() == "production":
        app.config.from_object(ProductionConfig)
    else:
        app.config.from_object(DevelopmentConfig)
    if not app.config.get("TESTING", False):
        if config_object is None:
            app.config.from_object(ProductionConfig if os.getenv("FLASK_ENV", "development").lower() == "production" else DevelopmentConfig)
            if os.getenv("FLASK_ENV", "development").lower() == "production":
                ProductionConfig.validate()
            else:
                DevelopmentConfig.validate()
        if not app.config.get("SECRET_KEY"):
            raise RuntimeError("SECRET_KEY must be set")
    db.init_app(app)
    bcrypt.init_app(app)
    migrate.init_app(app, db)
    csrf.init_app(app)
    limiter.init_app(app)
    login_manager.init_app(app)

    @app.before_request
    def start_request_timer():
        g.healthlock_request_started_at = time.perf_counter()

    from app.authentication.routes import auth_bp
    from app.patients.routes import patients_bp
    from app.doctors.routes import doctors_bp
    from app.medical_records.routes import medical_records_bp
    from app.audit.routes import audit_bp
    from app.dashboard.routes import dashboard_bp, admin_ai_api_bp

    app.register_blueprint(auth_bp)
    app.register_blueprint(patients_bp)
    app.register_blueprint(doctors_bp)
    app.register_blueprint(medical_records_bp)
    app.register_blueprint(audit_bp)
    app.register_blueprint(dashboard_bp)
    app.register_blueprint(admin_ai_api_bp)

    @app.route("/")
    def index():
        return render_template("index.html")

    @app.errorhandler(403)
    def forbidden(error):
        return render_template("errors/403.html"), 403

    @app.errorhandler(404)
    def not_found(error):
        return render_template("errors/404.html"), 404

    @app.errorhandler(500)
    def internal_error(error):
        db.session.rollback()
        return render_template("errors/500.html"), 500

    import click

    @app.cli.command("create-admin")
    def create_admin():
        """Interactively create the first administrator account."""
        from app.authentication.services import create_admin

        full_name = click.prompt("Admin name", type=str).strip()
        email = click.prompt("Email", type=str).strip().lower()
        password = click.prompt(
            "Password",
            hide_input=True,
            confirmation_prompt=True,
        )
        try:
            create_admin(full_name, email, password)
            click.echo("Administrator account created successfully.")
        except ValueError as exc:
            raise click.ClickException(str(exc)) from exc

    @app.cli.command("promote-admin")
    @click.argument("email")
    def promote_admin(email):
        """Promote exactly one existing account after interactive confirmation."""
        from sqlalchemy import func
        from sqlalchemy.exc import SQLAlchemyError

        normalized_email = email.strip().lower()
        if not normalized_email:
            raise click.ClickException("An existing user's email is required.")

        matches = (
            User.query.filter(func.lower(User.email) == normalized_email)
            .limit(2)
            .all()
        )
        if not matches:
            raise click.ClickException("No account matches that email.")
        if len(matches) != 1:
            raise click.ClickException(
                "More than one account matches that email; no changes were made."
            )

        user = matches[0]
        if user.role == "ADMIN":
            click.echo("This account is already ADMIN; no changes were made.")
            return

        click.confirm(
            f"Promote {user.email} from {user.role} to ADMIN?",
            abort=True,
        )
        user.role = "ADMIN"
        try:
            db.session.commit()
            db.session.refresh(user)
        except SQLAlchemyError as exc:
            db.session.rollback()
            raise click.ClickException(
                "Promotion could not be committed; no success was reported."
            ) from exc

        if user.role != "ADMIN":
            raise click.ClickException(
                "The database did not confirm the ADMIN role after commit."
            )
        click.echo(f"Verified {user.email} now has role ADMIN.")

    @app.cli.command("init-crypto-keys")
    def init_crypto_keys():
        """Provision encrypted private keys and public-key metadata."""
        from app.models import User
        from app.medical_records.services import initialize_user_keys
        from app.security.runtime import get_key_manager, server_encryption_key_id

        manager = get_key_manager()
        manager.allow_generation = True
        manager.ensure_key(
            server_encryption_key_id(),
            "KEY_ENCRYPTION",
            "RSA-3072-OAEP-SHA256",
        )
        manager.ensure_key(
            "healthlock-system-migration-signing",
            "DIGITAL_SIGNING",
            "RSA-3072-PSS-SHA256",
        )
        for user in User.query.filter_by(is_active=True).all():
            initialize_user_keys(user.id)
        db.session.commit()
        print("Cryptographic keys provisioned. Protect and back up the key directory.")

    @app.cli.command("migrate-legacy-records")
    def migrate_legacy_records():
        """Encrypt Phase 1 plaintext records in place without dropping rows."""
        from app.models import MedicalRecord
        from app.medical_records.services import (
            MedicalRecordService,
            RecordSecurityError,
        )
        from app.security.key_management import KeyManagementError

        records = MedicalRecord.query.filter(
            MedicalRecord.encryption_algorithm.is_(None)
        ).order_by(MedicalRecord.id).all()
        completed = 0
        for record in records:
            try:
                MedicalRecordService.migrate_legacy_record(record)
            except (RecordSecurityError, KeyManagementError, OSError, ValueError) as exc:
                raise click.ClickException(
                    f"Legacy record {record.id} was not migrated: {exc}"
                ) from exc
            completed += 1
        print(f"Encrypted {completed} legacy medical record(s).")

    @app.cli.command("train-ai-models")
    @click.option("--seed", type=int, default=None, help="Reproducible model seed.")
    @click.option(
        "--no-db",
        is_flag=True,
        help="Save signed local artifacts without writing ModelMetadata rows.",
    )
    def train_ai_models(seed, no_db):
        """Train and evaluate models from the synthetic CSV dataset."""
        from app.ai_engine.model_service import train_models

        result = train_models(
            random_state=seed if seed is not None else app.config["AI_RANDOM_SEED"],
            contamination=app.config["AI_ISOLATION_CONTAMINATION"],
            persist_to_database=not no_db,
        )
        print(f"Model version: {result['model_version']}")
        print(f"Evaluation report: {app.config['AI_MODEL_DIRECTORY']}\\evaluation_report.json")
        print(f"Explainability report: {app.config['AI_MODEL_DIRECTORY']}\\explainability_report.json")
        print("Evaluation uses synthetic held-out user groups only.")

    @app.cli.command("rotate-crypto-key")
    @click.argument("key_id")
    def rotate_crypto_key(key_id):
        """Rotate one active key by key ID."""
        from app.models import CryptoKey
        from app.audit.logger import log_activity
        from app.security.runtime import get_key_manager

        key_record = CryptoKey.query.filter_by(
            key_id=key_id, key_status="ACTIVE"
        ).first()
        if key_record is None:
            raise click.ClickException("No active key exists with that ID.")
        rotated_key, _ = get_key_manager().rotate(key_record)
        db.session.commit()
        log_activity(None, "KEY_ROTATED", "CryptoKey", key_record.id, "SUCCESS")
        print(f"Rotated {key_id} to version {rotated_key.key_version}.")

    with app.app_context():
        os_path = app.config["UPLOAD_FOLDER"]
        if not os_path:
            os_path = "encrypted_storage"
        import os
        os.makedirs(os_path, exist_ok=True)

    return app

