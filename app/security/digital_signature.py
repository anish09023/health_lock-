"""RSA-PSS/SHA-256 digital signature helpers."""

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import padding, rsa


SIGNATURE_ALGORITHM = "RSA-PSS-SHA256"


def sign_data(private_key: rsa.RSAPrivateKey, data: bytes) -> bytes:
    """Create an RSA-PSS signature with SHA-256 and a digest-sized salt."""
    return private_key.sign(
        data,
        padding.PSS(
            mgf=padding.MGF1(hashes.SHA256()),
            salt_length=padding.PSS.MAX_LENGTH,
        ),
        hashes.SHA256(),
    )


def verify_signature(
    public_key: rsa.RSAPublicKey, data: bytes, signature: bytes
) -> bool:
    """Return whether ``signature`` authenticates ``data``."""
    try:
        public_key.verify(
            signature,
            data,
            padding.PSS(
                mgf=padding.MGF1(hashes.SHA256()),
                salt_length=padding.PSS.MAX_LENGTH,
            ),
            hashes.SHA256(),
        )
    except InvalidSignature:
        return False
    return True
