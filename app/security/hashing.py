"""SHA-256 hashing and constant-time integrity comparison helpers."""

import hashlib
import hmac
from pathlib import Path
from typing import BinaryIO


def sha256_hash(data: bytes) -> bytes:
    """Return the raw 32-byte SHA-256 digest of ``data``."""
    return hashlib.sha256(data).digest()


def sha256_hex(data: bytes) -> str:
    """Return the hexadecimal SHA-256 digest of ``data``."""
    return hashlib.sha256(data).hexdigest()


def sha256_stream(stream: BinaryIO, chunk_size: int = 1024 * 1024) -> bytes:
    """Hash a binary stream in bounded-memory chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    digest = hashlib.sha256()
    while True:
        chunk = stream.read(chunk_size)
        if not chunk:
            break
        digest.update(chunk)
    return digest.digest()


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> bytes:
    """Stream a file into SHA-256 without loading it fully into memory."""
    with open(path, "rb") as stream:
        return sha256_stream(stream, chunk_size)


def verify_hash(data: bytes, expected_digest: bytes) -> bool:
    """Compare a calculated SHA-256 digest with an expected raw digest."""
    return hmac.compare_digest(sha256_hash(data), expected_digest)


def verify_hash_hex(data: bytes, expected_hex: str) -> bool:
    """Compare a calculated SHA-256 hex digest in constant time."""
    try:
        expected = bytes.fromhex(expected_hex)
    except ValueError:
        return False
    return hmac.compare_digest(sha256_hash(data), expected)
