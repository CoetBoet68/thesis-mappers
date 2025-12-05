from .inference import router as inference_router
from .training import router as training_router
from .auth import router as auth_router
from .health import router as health_router

__all__ = [
    "inference_router",
    "training_router",
    "auth_router",
    "health_router",
]
