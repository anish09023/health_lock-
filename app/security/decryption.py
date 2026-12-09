"""Authenticated AES-256-GCM decryption primitives."""

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from app.security.encryption import (
    AES_KEY_SIZE,
    GCM_NONCE_SIZE,
    GCM_TAG_SIZE,
)


class DecryptionError(ValueError):
    """Raised when ciphertext cannot be authenticated and decrypted."""


def decrypt_document(
    ciphertext: bytes, key: bytes, nonce: bytes, tag: bytes, aad: bytes = b""
) -> bytes:
    """Authenticate and decrypt bytes; never return unauthenticated plaintext."""
    if len(key) != AES_KEY_SIZE:
        raise DecryptionError("AES-256 keys must contain exactly 32 bytes.")
    if len(nonce) != GCM_NONCE_SIZE:
        raise DecryptionError("AES-GCM nonces must contain exactly 12 bytes.")
    if len(tag) != GCM_TAG_SIZE:
        raise DecryptionError("AES-GCM authentication tags must contain 16 bytes.")
    try:
        return AESGCM(key).decrypt(nonce, ciphertext + tag, aad or None)
    except (InvalidTag, ValueError) as exc:
        raise DecryptionError("Ciphertext authentication failed.") from exc
