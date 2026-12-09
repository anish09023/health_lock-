"""RSA-OAEP key wrapping and encrypted private-key storage abstractions."""

from abc import ABC, abstractmethod
import os
from pathlib import Path
import re
import shutil
import tempfile
from typing import TypeAlias

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa


RSA_KEY_SIZE = 3072
OAEP_LABEL = b"HealthLock-AES-256-key-v1"
RSAPublicKey: TypeAlias = rsa.RSAPublicKey
RSAPrivateKey: TypeAlias = rsa.RSAPrivateKey


class KeyManagementError(RuntimeError):
    """Raised when key material cannot be safely loaded or used."""


def generate_rsa_key_pair() -> tuple[RSAPrivateKey, RSAPublicKey]:
    """Generate an independent 3072-bit RSA private/public key pair."""
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=RSA_KEY_SIZE)
    return private_key, private_key.public_key()


def serialize_public_key(public_key: RSAPublicKey) -> bytes:
    """Serialize an RSA public key in SubjectPublicKeyInfo PEM format."""
    return public_key.public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )


def load_public_key(encoded: bytes) -> RSAPublicKey:
    """Load an RSA public key and reject non-RSA key material."""
    key = serialization.load_pem_public_key(encoded)
    if not isinstance(key, rsa.RSAPublicKey) or key.key_size != RSA_KEY_SIZE:
        raise KeyManagementError("The configured public key must be RSA-3072.")
    return key


def serialize_private_key(private_key: RSAPrivateKey, passphrase: bytes) -> bytes:
    """Serialize private key material using authenticated password encryption."""
    if not passphrase:
        raise KeyManagementError("A non-empty key-storage passphrase is required.")
    return private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.BestAvailableEncryption(passphrase),
    )


def load_private_key(encoded: bytes, passphrase: bytes) -> RSAPrivateKey:
    """Load an encrypted PEM private key and ensure it is RSA."""
    try:
        key = serialization.load_pem_private_key(encoded, password=passphrase)
    except (TypeError, ValueError) as exc:
        raise KeyManagementError("Unable to load encrypted private key.") from exc
    if not isinstance(key, rsa.RSAPrivateKey) or key.key_size != RSA_KEY_SIZE:
        raise KeyManagementError("The configured private key must be RSA-3072.")
    return key


def wrap_aes_key(public_key: RSAPublicKey, aes_key: bytes) -> bytes:
    """Wrap a 256-bit AES key using RSA-OAEP with SHA-256/MGF1-SHA-256."""
    if len(aes_key) != 32:
        raise KeyManagementError("Only 256-bit AES keys may be wrapped.")
    return public_key.encrypt(
        aes_key,
        padding.OAEP(
            mgf=padding.MGF1(algorithm=hashes.SHA256()),
            algorithm=hashes.SHA256(),
            label=OAEP_LABEL,
        ),
    )


def unwrap_aes_key(private_key: RSAPrivateKey, wrapped_key: bytes) -> bytes:
    """Unwrap an AES key; reject wrong RSA keys and malformed envelopes."""
    try:
        aes_key = private_key.decrypt(
            wrapped_key,
            padding.OAEP(
                mgf=padding.MGF1(algorithm=hashes.SHA256()),
                algorithm=hashes.SHA256(),
                label=OAEP_LABEL,
            ),
        )
    except (ValueError, TypeError) as exc:
        raise KeyManagementError("Unable to unwrap the AES key.") from exc
    if len(aes_key) != 32:
        raise KeyManagementError("The unwrapped AES key has an invalid size.")
    return aes_key


class KeyProvider(ABC):
    """Backend contract for private keys; production can supply an HSM/KMS adapter."""

    @abstractmethod
    def store_private_key(self, key_id: str, version: int, key: RSAPrivateKey) -> None:
        """Persist private key material without placing it in the application DB."""

    @abstractmethod
    def load_private_key(self, key_id: str, version: int) -> RSAPrivateKey:
        """Load private key material for the requested immutable version."""


class EncryptedFileKeyProvider(KeyProvider):
    """Development key provider storing password-encrypted PEM files on disk.

    Production deployments should inject a KeyProvider backed by a managed KMS/HSM.
    """

    def __init__(self, directory: str | Path, passphrase: str | bytes):
        self.directory = Path(directory).expanduser().resolve()
        self.passphrase = (
            passphrase.encode("utf-8") if isinstance(passphrase, str) else passphrase
        )
        if not self.passphrase:
            raise KeyManagementError(
                "Set CRYPTO_KEY_PASSPHRASE before using the cryptographic services."
            )
        self.directory.mkdir(parents=True, exist_ok=True)

    def _path(self, key_id: str, version: int) -> Path:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,120}", key_id) or version < 1:
            raise KeyManagementError("Invalid key identifier or version.")
        return self.directory / f"{key_id}-v{version}-private.pem"

    def store_private_key(
        self, key_id: str, version: int, key: RSAPrivateKey
    ) -> None:
        target = self._path(key_id, version)
        if target.exists():
            raise KeyManagementError("Refusing to overwrite an existing private key.")
        encoded = serialize_private_key(key, self.passphrase)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=".key-", dir=str(self.directory)
        )
        try:
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(encoded)
                stream.flush()
                os.fsync(stream.fileno())
            try:
                os.chmod(temporary_name, 0o600)
            except OSError:
                # Windows permissions are managed by the containing directory ACL.
                pass
            os.replace(temporary_name, target)
        finally:
            if os.path.exists(temporary_name):
                os.remove(temporary_name)

    def load_private_key(self, key_id: str, version: int) -> RSAPrivateKey:
        path = self._path(key_id, version)
        try:
            encoded = path.read_bytes()
        except OSError as exc:
            raise KeyManagementError(
                f"Private key {key_id} version {version} is unavailable."
            ) from exc
        return load_private_key(encoded, self.passphrase)

    def backup_private_key(
        self, key_id: str, version: int, destination: str | Path
    ) -> None:
        """Copy an already encrypted private-key file to a protected backup path."""
        source = self._path(key_id, version)
        target = Path(destination).expanduser().resolve()
        if not source.is_file():
            raise KeyManagementError("The requested private key does not exist.")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        try:
            os.chmod(target, 0o600)
        except OSError:
            pass

    def restore_private_key(
        self, key_id: str, version: int, backup_path: str | Path
    ) -> None:
        """Restore encrypted key bytes only when the target version is absent."""
        target = self._path(key_id, version)
        if target.exists():
            raise KeyManagementError("Refusing to overwrite an existing private key.")
        encoded = Path(backup_path).expanduser().read_bytes()
        load_private_key(encoded, self.passphrase)
        target.write_bytes(encoded)
        try:
            os.chmod(target, 0o600)
        except OSError:
            pass
