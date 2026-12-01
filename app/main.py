"""FastAPI application factory, lifespan management, and core routes."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.jobs import JobStore
from app.api.jobs import router as jobs_router
from app.config import Settings, get_settings
from app.core import adapters, spatial
from app.core.detection import OnnxYoloDetector, load_detector_at_startup
from app.core.logging import configure_logging
from app.schemas import HealthResponse
from app.security import (
    DEFAULT_RATE_LIMIT,
    create_limiter,
    install_rate_limiting,
    security_headers_middleware,
)

LOGGER = logging.getLogger(__name__)
DEMO_GRAPH_FILENAME = "roads_demo.graphml"


def _resolve_settings(app: FastAPI) -> Settings:
    """Retrieve settings stored on app state or load defaults."""
    stored = getattr(app.state, "settings", None)
    if isinstance(stored, Settings):
        return stored
    return get_settings()


def _load_road_network_at_startup(settings: Settings) -> adapters.RoadNetwork | None:
    """Load pre-downloaded OSMnx road graph once at startup if present."""
    graph_path = settings.data_dir / DEMO_GRAPH_FILENAME
    if not graph_path.is_file():
        LOGGER.warning(
            "Road graph missing at %s; routes will fall back to straight-line", graph_path
        )
        return None
    network = adapters.RoadNetwork.from_graph(spatial.load_road_graph(graph_path))
    LOGGER.info(
        "Loaded road network from %s (%d nodes)", graph_path, network.graph.number_of_nodes()
    )
    return network


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize logging, SQLite store, ONNX detector, and road graph for app lifecycle."""
    settings = _resolve_settings(app)
    app.state.settings = settings
    configure_logging(settings.log_level)
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    app.state.job_store = JobStore(settings.sqlite_db_path)
    app.state.detector = load_detector_at_startup(settings)
    app.state.road_network = _load_road_network_at_startup(settings)
    LOGGER.info("Application started: %s (%s)", settings.app_name, settings.environment)
    yield
    app.state.detector = None
    app.state.road_network = None
    app.state.job_store.close()
    LOGGER.info("Application shutting down: %s", settings.app_name)


def get_app_settings(request: Request) -> Settings:
    """Dependency providing immutable application settings from app state."""
    return _resolve_settings(request.app)


def get_detector(request: Request) -> OnnxYoloDetector | None:
    """Dependency returning the startup-loaded ONNX detector if available."""
    return getattr(request.app.state, "detector", None)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    resolved_settings = settings or get_settings()
    app = FastAPI(
        title=resolved_settings.app_name,
        version=resolved_settings.app_version,
        lifespan=lifespan,
    )
    app.state.settings = resolved_settings

    # Defensive security headers on every response.
    app.middleware("http")(security_headers_middleware)

    # IP-based rate limiting. Installed before route registration so handlers
    # can decorate themselves with ``@app.state.limiter.limit(...)``.
    _limiter = create_limiter()
    install_rate_limiting(app, _limiter)

    _register_routes(app, resolved_settings)
    return app


def _register_routes(app: FastAPI, settings: Settings) -> None:
    """Register API endpoints and static file serving on the FastAPI app."""
    app.include_router(jobs_router)

    @app.get(
        "/api/health",
        response_model=HealthResponse,
        tags=["system"],
        summary="Service health check",
        description="Service health status and runtime metadata for monitoring.",
    )
    @app.state.limiter.limit(DEFAULT_RATE_LIMIT)
    def health_check(
        request: Request,
        active_settings: Settings = Depends(get_app_settings),
    ) -> HealthResponse:
        """Return service health status and runtime metadata."""
        return HealthResponse(
            status="ok",
            app_name=active_settings.app_name,
            version=active_settings.app_version,
            environment=active_settings.environment,
            timestamp_utc=datetime.now(tz=UTC),
        )

    @app.get(
        "/",
        include_in_schema=False,
        summary="Serve frontend placeholder",
        description="Serve the static Leaflet placeholder page for the disaster assessment UI.",
    )
    @app.state.limiter.limit(DEFAULT_RATE_LIMIT)
    def serve_index(
        request: Request,
        active_settings: Settings = Depends(get_app_settings),
    ) -> FileResponse:
        """Serve the static Leaflet placeholder page."""
        index_path = Path(active_settings.static_dir) / "index.html"
        if not index_path.is_file():
            raise HTTPException(status_code=404, detail="Frontend index.html not found")
        return FileResponse(index_path)

    static_dir = Path(settings.static_dir)
    if static_dir.is_dir():
        app.mount("/static", StaticFiles(directory=static_dir), name="static")
