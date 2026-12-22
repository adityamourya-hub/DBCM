"""Optional plotting helpers (requires the ``viz`` extra: matplotlib)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from dbcm.pipeline.results import decode_field


def _plt() -> Any:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Plotting requires matplotlib: pip install 'dbcm[viz]'") from exc
    return plt


def field_image(candidate: dict[str, Any]) -> np.ndarray:
    arr = decode_field(candidate["field"])  # shape (nelx, nely), element id = ex*nely + ey
    return np.asarray(arr).T[::-1, :]


def plot_candidates(result: dict[str, Any], path: str | Path, max_candidates: int = 6) -> Path:
    plt = _plt()
    cands = [c for c in result["candidates"] if "encoding" in c.get("field", {})][:max_candidates]
    if not cands:
        raise ValueError("No field candidates to plot.")
    n = len(cands)
    cols = min(n, 3)
    rows = int(np.ceil(n / cols))
    g = result["grid"]
    aspect = g["nely"] / g["nelx"]
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 4.2 * cols * aspect / cols * rows + 0.9 * rows),
                             squeeze=False)
    angle = cands[0]["field_name"] == "fiber_angle_rad"
    for ax in axes.ravel():
        ax.axis("off")
    for ax, c in zip(axes.ravel(), cands, strict=False):
        img = field_image(c)
        if angle:
            ax.imshow(np.degrees(img), cmap="twilight", vmin=-90, vmax=90, interpolation="nearest")
        else:
            ax.imshow(1 - img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        st = c["verification"]["status"].replace("_", " ").lower()
        ax.set_title(f"#{c['rank']}  {c['objective_name']} = {c['objective_physical']:.4g}\n{st}", fontsize=9)
    fig.suptitle(result["job_name"], fontsize=11)
    fig.tight_layout()
    out = Path(path)
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def plot_history(result: dict[str, Any], path: str | Path) -> Path:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for c in result["candidates"]:
        h = c["optimization"]["history_f"]
        if h:
            ax.plot(h, lw=1.4, label=f"#{c['rank']}")
    ax.set_xlabel("recorded iteration")
    ax.set_ylabel("normalized objective")
    ax.set_yscale("log")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    out = Path(path)
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out
