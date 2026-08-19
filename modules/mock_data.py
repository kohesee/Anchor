"""Mock / placeholder data generators for the ANCHOR demo system.

Allows the entire Streamlit demo to run end-to-end without real Colab
exports, trained checkpoints, or downloaded datasets.  Every generator
accepts a **seed** parameter for full reproducibility and uses the modern
:class:`numpy.random.Generator` API (not the legacy ``np.random`` module).

Typical usage::

    from anchor_demo.modules.mock_data import generate_full_mock_gallery

    gallery = generate_full_mock_gallery(dataset="ben", n=200)
    print(gallery["embeddings"].shape)   # (200, 512)
    print(len(gallery["images"]))        # 200
"""

from __future__ import annotations

from typing import Dict, List, Union

import numpy as np

# ---------------------------------------------------------------------------
# FAISS — optional dependency
# ---------------------------------------------------------------------------
try:
    import faiss
except ImportError:  # pragma: no cover
    faiss = None  # type: ignore[assignment]

# =========================================================================
# Class catalogues
# =========================================================================

BEN_CLASSES: List[str] = [
    "Agro-forestry areas",
    "Beaches, dunes, sands",
    "Broad-leaved forest",
    "Burnt areas",
    "Coastal lagoons",
    "Complex cultivation patterns",
    "Coniferous forest",
    "Construction sites",
    "Continuous urban fabric",
    "Discontinuous urban fabric",
    "Fruit trees and berry plantations",
    "Industrial or commercial units",
    "Inland marshes",
    "Land principally occupied by agriculture",
    "Mixed forest",
    "Natural grasslands",
    "Olive groves",
    "Pastures",
    "Vineyards",
]

DSRSID_CLASSES: List[str] = [
    "Airport",
    "Beach",
    "Bridge",
    "Commercial",
    "Desert",
    "Farmland",
    "Forest",
    "Industrial",
    "Meadow",
    "Mountain",
    "Park",
    "Parking",
    "Pond",
    "Port",
    "Residential",
]

# =========================================================================
# Terrain palette – used for synthetic gallery thumbnails
# =========================================================================

# Each entry: (base_rgb, jitter_scale)
_TERRAIN_PALETTE: Dict[str, tuple] = {
    "forest":  ((34, 120, 40),   15),
    "water":   ((30, 80, 160),   12),
    "desert":  ((190, 170, 110), 18),
    "urban":   ((130, 130, 135), 20),
    "farm":    ((100, 155, 60),  14),
    "snow":    ((220, 225, 235), 10),
    "marsh":   ((70, 110, 75),   16),
}

_TERRAIN_NAMES = list(_TERRAIN_PALETTE.keys())


# =========================================================================
# Core generators
# =========================================================================


def generate_mock_embeddings(
    n: int = 200,
    dim: int = 512,
    seed: int = 42,
) -> np.ndarray:
    """Return *n* random unit-normalised vectors of dimension *dim*.

    Parameters
    ----------
    n : int
        Number of embedding vectors to generate.
    dim : int
        Dimensionality of each vector (must match model output, typically 512).
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    np.ndarray
        Float32 array of shape ``(n, dim)`` where each row has unit L2 norm.
    """
    rng = np.random.default_rng(seed)
    vecs = rng.standard_normal((n, dim)).astype(np.float32)
    # L2-normalise each row
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms = np.clip(norms, 1e-8, None)  # avoid division by zero
    vecs /= norms
    return vecs


def generate_mock_labels(
    n: int = 200,
    dataset: str = "ben",
    seed: int = 42,
) -> List[Union[List[str], str]]:
    """Generate random class labels for *n* gallery samples.

    Parameters
    ----------
    n : int
        Number of label entries.
    dataset : {"ben", "dsrsid"}
        Which dataset's class catalogue to draw from.

        * ``"ben"``   — each entry is a **list** of 1–4 class-name strings
          (multi-label).
        * ``"dsrsid"`` — each entry is a **single** class-name string
          (single-label).
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    list
        List of length *n*.
    """
    rng = np.random.default_rng(seed)
    dataset_lower = dataset.strip().lower()

    if dataset_lower == "ben":
        labels: list = []
        for _ in range(n):
            k = int(rng.integers(1, 5))  # 1 to 4 inclusive
            chosen = rng.choice(len(BEN_CLASSES), size=k, replace=False)
            labels.append([BEN_CLASSES[i] for i in chosen])
        return labels

    if dataset_lower == "dsrsid":
        indices = rng.integers(0, len(DSRSID_CLASSES), size=n)
        return [DSRSID_CLASSES[i] for i in indices]

    raise ValueError(
        f"Unknown dataset '{dataset}'. Expected 'ben' or 'dsrsid'."
    )


def generate_mock_ndvi(
    n: int = 200,
    seed: int = 42,
) -> np.ndarray:
    """Generate *n* NDVI values in the realistic range [-0.1, 0.9].

    The distribution is a clipped Beta-like shape so that values cluster
    around 0.3–0.6 (typical vegetated areas) with tails reaching the
    extremes, mirroring real Sentinel-2 NDVI histograms.

    Parameters
    ----------
    n : int
        Number of values to generate.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    np.ndarray
        Float32 array of shape ``(n,)`` with values in ``[-0.1, 0.9]``.
    """
    rng = np.random.default_rng(seed)
    # Beta(2, 3) gives a nice right-skewed shape in [0, 1]
    raw = rng.beta(2.0, 3.0, size=n).astype(np.float32)
    # Rescale [0, 1] → [-0.1, 0.9]
    ndvi = raw * 1.0 - 0.1
    return ndvi


def generate_mock_faiss_index(
    embeddings: np.ndarray,
) -> "faiss.IndexFlatIP":
    """Build a FAISS inner-product index from the given embeddings.

    Parameters
    ----------
    embeddings : np.ndarray
        Float32 array of shape ``(n, dim)``, ideally unit-normalised so
        inner-product search is equivalent to cosine similarity.

    Returns
    -------
    faiss.IndexFlatIP
        Populated FAISS index ready for ``.search()``.

    Raises
    ------
    RuntimeError
        If ``faiss`` is not installed.
    """
    if faiss is None:
        raise RuntimeError(
            "faiss-cpu (or faiss-gpu) is required but not installed. "
            "Install it with: pip install faiss-cpu"
        )
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    # Ensure contiguous float32
    emb = np.ascontiguousarray(embeddings, dtype=np.float32)
    index.add(emb)
    return index


# =========================================================================
# Synthetic satellite-like thumbnails
# =========================================================================


def _draw_rect(
    img: np.ndarray,
    rng: np.random.Generator,
    color: tuple,
    size: int,
) -> None:
    """Draw a random axis-aligned filled rectangle onto *img* (in-place)."""
    h = int(rng.integers(size // 8, size // 3))
    w = int(rng.integers(size // 8, size // 3))
    y0 = int(rng.integers(0, size - h))
    x0 = int(rng.integers(0, size - w))
    img[y0 : y0 + h, x0 : x0 + w] = color


def _draw_circle(
    img: np.ndarray,
    rng: np.random.Generator,
    color: tuple,
    size: int,
) -> None:
    """Draw a random filled circle onto *img* (in-place)."""
    radius = int(rng.integers(size // 10, size // 4))
    cy = int(rng.integers(radius, size - radius))
    cx = int(rng.integers(radius, size - radius))
    yy, xx = np.ogrid[:size, :size]
    mask = (yy - cy) ** 2 + (xx - cx) ** 2 <= radius ** 2
    img[mask] = color


def _draw_diagonal_line(
    img: np.ndarray,
    rng: np.random.Generator,
    color: tuple,
    size: int,
) -> None:
    """Draw a random diagonal line (road-like) onto *img* (in-place)."""
    thickness = int(rng.integers(1, 4))
    # Random start/end edges
    y_start = int(rng.integers(0, size))
    y_end = int(rng.integers(0, size))
    for t in range(-thickness, thickness + 1):
        xs = np.arange(size)
        ys = np.linspace(y_start, y_end, size).astype(int) + t
        valid = (ys >= 0) & (ys < size)
        img[ys[valid], xs[valid]] = color


def _synthesise_thumbnail(
    size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Create a single synthetic satellite-like thumbnail.

    The algorithm:
    1. Pick a random terrain type → base colour.
    2. Fill the canvas with jittered base colour (per-pixel noise).
    3. Overlay 1–3 geometric primitives (rects / circles / lines) in
       a contrasting shade to simulate buildings, water bodies, roads.

    Returns
    -------
    np.ndarray
        ``uint8`` array of shape ``(size, size, 3)``.
    """
    terrain = _TERRAIN_NAMES[int(rng.integers(0, len(_TERRAIN_NAMES)))]
    base_rgb, jitter = _TERRAIN_PALETTE[terrain]

    # Fill canvas with jittered base colour
    canvas = np.empty((size, size, 3), dtype=np.float64)
    for c in range(3):
        canvas[:, :, c] = base_rgb[c] + rng.normal(0, jitter, (size, size))

    # Overlay primitives -----------------------------------------------
    num_features = int(rng.integers(1, 4))  # 1 to 3
    drawers = [_draw_rect, _draw_circle, _draw_diagonal_line]

    for _ in range(num_features):
        drawer = drawers[int(rng.integers(0, len(drawers)))]
        # Contrasting overlay colour
        overlay_rgb = tuple(
            int(np.clip(base_rgb[c] + rng.integers(-60, 61), 0, 255))
            for c in range(3)
        )
        drawer(canvas, rng, overlay_rgb, size)

    return np.clip(canvas, 0, 255).astype(np.uint8)


def generate_mock_gallery_images(
    n: int = 200,
    size: int = 128,
    seed: int = 42,
) -> List[np.ndarray]:
    """Generate *n* synthetic satellite-like thumbnail images.

    Each image has a randomly chosen terrain base colour (forest green,
    water blue, desert tan, urban grey, …) with overlaid geometric
    features (rectangles → buildings, circles → ponds, diagonals → roads)
    and per-pixel colour jitter so thumbnails look visually distinct.

    Parameters
    ----------
    n : int
        Number of images to generate.
    size : int
        Height and width in pixels (images are square).
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    list[np.ndarray]
        List of ``uint8`` arrays, each of shape ``(size, size, 3)``.
    """
    rng = np.random.default_rng(seed)
    return [_synthesise_thumbnail(size, rng) for _ in range(n)]


# =========================================================================
# Convenience: full gallery bundle
# =========================================================================


def generate_full_mock_gallery(
    dataset: str = "ben",
    n: int = 200,
) -> Dict[str, object]:
    """One-call convenience that builds a complete mock gallery dict.

    Parameters
    ----------
    dataset : {"ben", "dsrsid"}
        Which dataset to emulate.
    n : int
        Number of gallery samples.

    Returns
    -------
    dict
        Keys:

        * ``"embeddings"`` — ``np.ndarray`` of shape ``(n, 512)``
        * ``"labels"``     — list of class labels
        * ``"ndvi"``       — ``np.ndarray`` of shape ``(n,)``
          *(only when dataset="ben")*
        * ``"images"``     — list of ``(128, 128, 3)`` uint8 arrays
        * ``"faiss_index"``— ``faiss.IndexFlatIP`` (or ``None`` if faiss
          is unavailable)
    """
    embeddings = generate_mock_embeddings(n=n)
    labels = generate_mock_labels(n=n, dataset=dataset)
    images = generate_mock_gallery_images(n=n)

    gallery: Dict[str, object] = {
        "embeddings": embeddings,
        "labels": labels,
        "images": images,
    }

    # NDVI is only meaningful for Sentinel-2 (BEN dataset)
    if dataset.strip().lower() == "ben":
        gallery["ndvi"] = generate_mock_ndvi(n=n)

    # FAISS index — build if library is available, else None
    try:
        gallery["faiss_index"] = generate_mock_faiss_index(embeddings)
    except RuntimeError:
        gallery["faiss_index"] = None

    return gallery
