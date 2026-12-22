"""Compact, language-neutral encoding of design fields inside JSON results."""

from __future__ import annotations

import base64
from typing import Any

import numpy as np
from numpy.typing import NDArray

ENCODING = "float32-le-base64"


def encode_field(values: NDArray[np.float64], shape: tuple[int, ...] | None = None,
                 order: str = "element_id") -> dict[str, Any]:
    arr = np.asarray(values, dtype="<f4")
    return {
        "encoding": ENCODING,
        "dtype": "float32",
        "shape": list(shape) if shape is not None else [int(arr.size)],
        "order": order,
        "data": base64.b64encode(arr.tobytes()).decode("ascii"),
    }


def decode_field(payload: dict[str, Any]) -> NDArray[np.float32]:
    if payload.get("encoding") != ENCODING:
        raise ValueError(f"Unsupported field encoding {payload.get('encoding')!r}")
    arr = np.frombuffer(base64.b64decode(payload["data"]), dtype="<f4")
    return arr.reshape(payload["shape"])
