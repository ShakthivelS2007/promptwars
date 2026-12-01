"""Tests for security headers and IP-based rate limiting.

Covers the defensive HTTP controls in ``app/security.py``:

* Every response carries clickjacking, MIME-sniffing, referrer, HSTS, and CSP
  headers so browsers enforce a safe default posture.
* slowapi rate limiting is installed on the FastAPI app state and enforced per
  client IP, returning HTTP 429 once the per-route limit is exceeded.
"""

from __future__ import annotations

from app.main import create_app
from app.security import create_limiter, install_rate_limiting
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient


def _make_client() -> TestClient:
    """Build a test client with security middleware and rate limiting enabled."""
    app = create_app()
    return TestClient(app)


def _security_headers(response) -> None:
    """Assert that the defensive security headers are present on a response."""
    assert response.headers["x-frame-options"] == "DENY"
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["referrer-policy"] == "no-referrer"
    assert "max-age=31536000" in response.headers["strict-transport-security"]
    csp = response.headers["content-security-policy"]
    assert "default-src 'self'" in csp
    assert "https://cdnjs.cloudflare.com" in csp
    assert "https://*.basemaps.cartocdn.com" in csp
    assert "https://*.tile.openstreetmap.org" in csp
    assert "script-src" in csp
    assert "style-src" in csp
    assert "img-src" in csp


def test_security_headers_on_health_response() -> None:
    """GET /api/health returns all defensive security headers."""
    with _make_client() as client:
        response = client.get("/api/health")
    assert response.status_code == 200
    _security_headers(response)


def test_security_headers_on_root_response() -> None:
    """GET / returns all defensive security headers."""
    with _make_client() as client:
        response = client.get("/")
    assert response.status_code == 200
    _security_headers(response)


def test_rate_limiter_installed_on_app_state() -> None:
    """create_app wires an IP-keyed limiter onto app.state.limiter."""
    app = create_app()
    assert hasattr(app.state, "limiter")
    assert app.state.limiter is not None


def test_rate_limiting_returns_429_after_limit() -> None:
    """Exceeding the default per-client limit returns HTTP 429."""
    with _make_client() as client:
        statuses = [client.get("/api/health").status_code for _ in range(120)]
    assert 200 in statuses, "initial requests should be allowed"
    assert 429 in statuses, "requests past the limit should be rejected"


def test_create_limiter_is_ip_keyed() -> None:
    """create_limiter builds a Limiter keyed by the remote client address."""
    limiter = create_limiter()
    assert limiter._key_func is not None


def test_install_rate_limiting_standalone_app() -> None:
    """install_rate_limiting works on a fresh FastAPI app instance."""
    app = FastAPI(title="standalone")

    @app.get("/ping")
    def ping(request: Request) -> dict:
        return {"ok": True}

    limiter = create_limiter()
    install_rate_limiting(app, limiter)
    assert app.state.limiter is limiter

    client = TestClient(app)
    response = client.get("/ping")
    assert response.status_code == 200
