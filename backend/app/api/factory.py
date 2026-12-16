"""Application factory. Tests pass their own Services; production builds the defaults."""

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware

from app import __version__
from app.api.routes import router
from app.api.services import Services, build_services
from app.gateway.routes import gateway_router, validation_error_handler

# Origins of the local React dev server. Deployed origins come from CORS_ORIGINS.
ALLOWED_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173"]


def create_app(services: Services | None = None) -> FastAPI:
    services = services or build_services()
    app = FastAPI(title="Agent Model Router", version=__version__)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[*ALLOWED_ORIGINS, *services.settings.cors_origin_list],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.services = services
    app.include_router(router)
    app.include_router(gateway_router)
    app.add_exception_handler(RequestValidationError, validation_error_handler)
    return app