import io

import pytest
from cryptography.hazmat.primitives.asymmetric import rsa

from app.security.decryption import DecryptionError, decrypt_document
from app.security.digital_signature import sign_data, verify_signature
from app.security.encryption import encrypt_document, generate_aes_key
from app.security.hashing import sha256_hex, sha256_stream, verify_hash_hex
from app.security.key_management import (
    KeyManagementError,
    generate_rsa_key_pair,
    unwrap_aes_key,
    wrap_aes_key,
)


def test_aes_gcm_round_trip_and_aad():
    key = generate_aes_key()
    plaintext = b"%PDF-1.7 protected content"
    encrypted = encrypt_document(plaintext, key, b"record-aad")

    assert decrypt_document(
        encrypted.ciphertext, key, encrypted.nonce, encrypted.tag, b"record-aad"
    ) == plaintext


def test_aes_gcm_rejects_wrong_key_and_tampering():
    key = generate_aes_key()
    encrypted = encrypt_document(b"protected document", key)

    with pytest.raises(DecryptionError):
        decrypt_document(encrypted.ciphertext, generate_aes_key(), encrypted.nonce, encrypted.tag)
    with pytest.raises(DecryptionError):
        decrypt_document(bytes([encrypted.ciphertext[0] ^ 1]) + encrypted.ciphertext[1:], key, encrypted.nonce, encrypted.tag)
    with pytest.raises(DecryptionError):
        decrypt_document(encrypted.ciphertext, key, bytes([encrypted.nonce[0] ^ 1]) + encrypted.nonce[1:], encrypted.tag)
    with pytest.raises(DecryptionError):
        decrypt_document(encrypted.ciphertext, key, encrypted.nonce, encrypted.tag[:-1] + bytes([encrypted.tag[-1] ^ 1]))
    with pytest.raises(DecryptionError):
        decrypt_document(encrypted.ciphertext, key, encrypted.nonce[:-1], encrypted.tag)


def test_sha256_hashing_and_stream_verification():
    original = b"original medical document"
    modified = b"modified medical document"
    assert sha256_hex(original) != sha256_hex(modified)
    assert verify_hash_hex(original, sha256_hex(original))
    assert not verify_hash_hex(modified, sha256_hex(original))
    assert sha256_stream(io.BytesIO(original), chunk_size=4).hex() == sha256_hex(original)


def test_rsa_oaep_wrap_unwrap_and_wrong_key_rejection():
    private_key, public_key = generate_rsa_key_pair()
    wrong_private_key, _ = generate_rsa_key_pair()
    aes_key = generate_aes_key()
    wrapped = wrap_aes_key(public_key, aes_key)

    assert unwrap_aes_key(private_key, wrapped) == aes_key
    with pytest.raises(KeyManagementError):
        unwrap_aes_key(wrong_private_key, wrapped)


def test_rsa_pss_signatures_detect_modified_data_and_wrong_key():
    private_key, public_key = generate_rsa_key_pair()
    wrong_private_key, wrong_public_key = generate_rsa_key_pair()
    manifest = b'{"document_hash":"abc"}'
    signature = sign_data(private_key, manifest)

    assert verify_signature(public_key, manifest, signature)
    assert not verify_signature(public_key, b'{"document_hash":"def"}', signature)
    assert not verify_signature(wrong_public_key, manifest, signature)
    assert isinstance(wrong_private_key, rsa.RSAPrivateKey)
