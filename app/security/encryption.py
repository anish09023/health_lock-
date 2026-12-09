"""AES-256-GCM encryption primitives for medical documents."""

from dataclasses import dataclass
import os

from cryptography.hazmat.primitives.ciphers.aead import AESGCM


AES_KEY_SIZE = 32
GCM_NONCE_SIZE = 12
GCM_TAG_SIZE = 16


class EncryptionError(ValueError):
    """Raised when an encryption input is invalid."""


@dataclass(frozen=True)
class EncryptedData:
    ciphertext: bytes
    nonce: bytes
    tag: bytes


def generate_aes_key() -> bytes:
    """Return a cryptographically random 256-bit AES key."""
    return AESGCM.generate_key(bit_length=256)


def encrypt_document(
    plaintext: bytes, key: bytes, aad: bytes = b""
) -> EncryptedData:
    """Encrypt bytes using AES-256-GCM and return ciphertext, nonce, and tag."""
    if not isinstance(plaintext, bytes):
        raise EncryptionError("Plaintext must be bytes.")
    if len(key) != AES_KEY_SIZE:
        raise EncryptionError("AES-256 keys must contain exactly 32 bytes.")
    nonce = os.urandom(GCM_NONCE_SIZE)
    encrypted = AESGCM(key).encrypt(nonce, plaintext, aad or None)
    return EncryptedData(
        ciphertext=encrypted[:-GCM_TAG_SIZE],
        nonce=nonce,
        tag=encrypted[-GCM_TAG_SIZE:],
    )
