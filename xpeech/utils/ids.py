import re
from uuid import UUID

from uuid6 import uuid7

MAX_ID_LENGTH = 128
_USER_ID_PATTERN = re.compile(rf"[A-Za-z0-9 _-]{{1,{MAX_ID_LENGTH}}}")


def validate_user_id(user_id: str) -> str:
    if not isinstance(user_id, str) or _USER_ID_PATTERN.fullmatch(user_id) is None:
        raise ValueError(
            f"User ID must be 1-{MAX_ID_LENGTH} characters long and contain only "
            "ASCII letters, digits, hyphens, underscores, or spaces"
        )
    return user_id


def validate_session_id(session_id: str) -> str:
    """Validate a canonical lowercase UUIDv7."""
    error = "Session ID must be a canonical UUIDv7"
    if not isinstance(session_id, str):
        raise ValueError(error)
    try:
        parsed = UUID(session_id)
    except (ValueError, AttributeError, TypeError):
        raise ValueError(error) from None
    canonical = str(parsed)
    if parsed.version != 7 or session_id != canonical:
        raise ValueError(error)
    return canonical


def generate_session_id() -> str:
    """Generate a canonical UUIDv7 session ID as defined by RFC 9562."""
    return str(uuid7())
