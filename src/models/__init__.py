from typing import Any

from src.models.baseline import PopularityBaseline

_KERAS_EXPORTS = {
    "build_keras_recommender_nn",
}

__all__ = [
    "PopularityBaseline",
    "build_keras_recommender_nn",
]


def __getattr__(name: str) -> Any:
    if name in _KERAS_EXPORTS:
        from src.models import keras_nn

        return getattr(keras_nn, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
