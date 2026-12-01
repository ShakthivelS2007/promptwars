"""Security middleware and rate limiting for the FastAPI application.

This module wires defensive HTTP controls into the application:

* :func:`create_limiter` builds an IP-keyed slowapi :class:`~slowapi.Limiter`.
* :func:`install_rate_limiting` attaches slowapi to a FastAPI app (middleware +
  exception handler) and stores the limiter on ``app.state.limiter``.
* :func:`security_headers_middleware` adds defensive response headers to every
  HTTP response (clickjacking, MIME sniffing, referrer, HSTS, CSP).

Leaflet (and its stylesheet) are loaded from cdnjs.cloudflare.com, so the CSP
explicitly allows that origin for scripts and styles while keeping the default
posture restrictive.

Route handlers opt into rate limiting with the standard slowapi decorator::

    @app.state.limiter.limit(DEFAULT_RATE_LIMIT)
    def my_route(request: Request, ...) -> ...:
        ...
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable

from fastapi import FastAPI, Request, Response
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
from slowapi.util import get_remote_address

LOGGER = logging.getLogger(__name__)

DEFAULT_RATE_LIMIT = "100/minute"


def create_limiter() -> Limiter:
    """Create a slowapi Limiter keyed by the client's IP address."""
    return Limiter(key_func=get_remote_address)


def install_rate_limiting(app: FastAPI, limiter: Limiter) -> None:
    """Attach rate limiting to ``app`` and store the limiter on app state.

    Registers the slowapi exception handler and middleware, and stores the
    limiter on ``app.state.limiter`` so route handlers can decorate themselves
    with ``@app.state.limiter.limit(...)``.
    """
    app.state.limiter = limiter
    app.add_middleware(SlowAPIMiddleware)
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

    LOGGER.info("Rate limiting installed (default limit: %s)", DEFAULT_RATE_LIMIT)


async def security_headers_middleware(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    """Add defensive HTTP security headers to every response.

    Leaflet (and its stylesheet) are loaded from cdnjs.cloudflare.com, so the
    CSP explicitly allows that origin for scripts and styles while keeping the
    default posture restrictive.
    """
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; script-src 'self' https://cdnjs.cloudflare.com; "
        "style-src 'self' https://cdnjs.cloudflare.com; img-src 'self' data: "
        "https://*.basemaps.cartocdn.com https://*.tile.openstreetmap.org; "
        "connect-src 'self'"
    )
    return response
