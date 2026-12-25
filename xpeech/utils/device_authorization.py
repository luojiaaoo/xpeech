from yarl import URL


def _https_url(value: str) -> URL | None:
    if not value or any(c.isspace() or ord(c) < 32 or c == "\\" for c in value):
        return None
    try:
        url = URL(value)
        if url.scheme == "https" and url.host and url.user is None:
            return url
    except ValueError:
        return None
    return None


def device_authorization_link(complete: str, verification_uri: str, user_code: str) -> dict[str, str]:
    """Prefer the provider's complete URL, which may carry an opaque token instead of a literal code."""
    if not all(isinstance(value, str) for value in (complete, verification_uri, user_code)):
        raise TypeError("complete, verification_uri and user_code must be strings")

    full_url = _https_url(complete)
    plain_url = _https_url(verification_uri)
    if full_url and full_url != plain_url:
        return {"authorization_url": complete}
    if plain_url and user_code.strip():
        return {"authorization_url": verification_uri, "user_code": user_code.strip()}
    return {}
