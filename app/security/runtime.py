"""Database-indexed key provisioning backed by an external private-key provider."""

from datetime import datetime, timezone

from flask import current_app
from cryptography.hazmat.primitives.asymmetric import rsa

from app.extensions import db
from app.models import CryptoKey
from app.security.key_management import (
    EncryptedFileKeyProvider,
    KeyManagementError,
    KeyProvider,
    generate_rsa_key_pair,
    serialize_public_key,
)


class DatabaseKeyManager:
    """Resolve immutable public-key versions and external private-key material."""

    def __init__(self, provider: KeyProvider, allow_generation: bool):
        self.provider = provider
        self.allow_generation = allow_generation

    def ensure_key(
        self,
        key_id: str,
        key_type: str,
        algorithm: str,
        owner_user_id: int | None = None,
    ) -> tuple[CryptoKey, rsa.RSAPrivateKey]:
        existing = CryptoKey.query.filter_by(
            key_id=key_id, key_status="ACTIVE"
        ).order_by(CryptoKey.key_version.desc()).first()
        if existing:
            return existing, self.load_private_key(existing)
        if not self.allow_generation:
            raise KeyManagementError(
                f"Key {key_id} is not provisioned. Run `flask init-crypto-keys`."
            )
        return self._create_key(
            key_id, key_type, algorithm, owner_user_id, version=1
        )

    def _create_key(
        self,
        key_id: str,
        key_type: str,
        algorithm: str,
        owner_user_id: int | None,
        version: int,
    ) -> tuple[CryptoKey, rsa.RSAPrivateKey]:
        private_key, public_key = generate_rsa_key_pair()
        self.provider.store_private_key(key_id, version, private_key)
        model = CryptoKey(
            key_id=key_id,
            key_type=key_type,
            algorithm=algorithm,
            key_version=version,
            public_key=serialize_public_key(public_key),
            key_status="ACTIVE",
            owner_user_id=owner_user_id,
        )
        db.session.add(model)
        db.session.flush()
        return model, private_key

    def load_private_key(self, key_record: CryptoKey) -> rsa.RSAPrivateKey:
        private_key = self.provider.load_private_key(
            key_record.key_id, key_record.key_version
        )
        if serialize_public_key(private_key.public_key()) != key_record.public_key:
            raise KeyManagementError(
                f"Trusted public key mismatch for {key_record.key_id} "
                f"version {key_record.key_version}."
            )
        return private_key

    def rotate(
        self, key_record: CryptoKey
    ) -> tuple[CryptoKey, rsa.RSAPrivateKey]:
        """Create a new key version while retaining old private key material."""
        key_record.key_status = "ROTATED"
        key_record.rotated_at = datetime.now(timezone.utc).replace(tzinfo=None)
        db.session.flush()
        return self._create_key(
            key_record.key_id,
            key_record.key_type,
            key_record.algorithm,
            key_record.owner_user_id,
            key_record.key_version + 1,
        )


def get_key_manager() -> DatabaseKeyManager:
    """Return the configured KMS adapter or encrypted development file provider."""
    provider = current_app.config.get("CRYPTO_KEY_PROVIDER")
    if provider is None:
        provider = EncryptedFileKeyProvider(
            current_app.config["CRYPTO_KEY_DIRECTORY"],
            current_app.config.get("CRYPTO_KEY_PASSPHRASE", ""),
        )
    if not isinstance(provider, KeyProvider):
        raise KeyManagementError(
            "CRYPTO_KEY_PROVIDER must implement the KeyProvider interface."
        )
    return DatabaseKeyManager(
        provider=provider,
        allow_generation=bool(current_app.config.get("CRYPTO_AUTO_GENERATE_KEYS")),
    )


def server_encryption_key_id() -> str:
    return "healthlock-server-encryption"


def user_encryption_key_id(user_id: int) -> str:
    return f"healthlock-user-{user_id}-encryption"


def user_signing_key_id(user_id: int) -> str:
    return f"healthlock-user-{user_id}-signing"
