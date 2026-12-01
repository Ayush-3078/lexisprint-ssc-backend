from rest_framework.authentication import SessionAuthentication


class CookieSessionAuthentication(SessionAuthentication):
    """SessionAuthentication that returns HTTP 401 (not 403) when unauthenticated."""

    def authenticate_header(self, request) -> str:
        return "Session"
