# src/models/registry.py

from src.models.mobilenet_v3 import build_mobilenet_v3

MODEL_REGISTRY = {
    "mobilenet_v3_small": lambda **kwargs: build_mobilenet_v3(
        variant="small", **kwargs
    ),
    "mobilenet_v3_large": lambda **kwargs: build_mobilenet_v3(
        variant="large", **kwargs
    ),
}