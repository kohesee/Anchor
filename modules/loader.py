"""
ANCHOR Demo â€” System Loader
============================

One-time startup module that loads (or mock-generates) every resource the
demo needs:

* Model checkpoints (``ANCHORBenModel``, ``ANCHORDSRSIDModel``)
* Pre-computed gallery embeddings + FAISS indices
* Sample gallery thumbnail images

All heavy objects are cached via :func:`streamlit.cache_resource` so that
subsequent ``get_system()`` calls are essentially free.

Design principle
----------------
**Never crash on missing files.**  If a real asset is absent the loader
falls back to :mod:`modules.mock_data` and records the event in
:attr:`SystemState.load_errors` so the UI can display a gentle warning.

Typical usage::

    from modules.loader import get_system

    state = get_system()
    ben_model = state.ben_model          # ready for inference
    gallery   = state.ben_gallery        # dict with 'embeddings', etc.
    print(state.using_mock_data)         # True when real assets are absent
"""

from __future__ import annotations

import glob
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import streamlit as st
import torch

from modules.models import ANCHORBenModel, ANCHORDSRSIDModel
from modules.mock_data import generate_full_mock_gallery, BEN_CLASSES

DSRSID_CLASSES = ["aquafarm", "cloud", "forest", "high building", "low building", "farm land", "river", "water"]

# ---------------------------------------------------------------------------
# FAISS â€” optional dependency
# ---------------------------------------------------------------------------
try:
    import faiss
except ImportError:  # pragma: no cover
    faiss = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Path constants
# ---------------------------------------------------------------------------

# anchor_demo/modules/loader.py  â†’  anchor_demo/assets/
ASSETS_DIR: Path = (Path(__file__).resolve().parent.parent / "assets")

# ---------------------------------------------------------------------------
# System state container
# ---------------------------------------------------------------------------


@dataclass
class SystemState:
    """Immutable snapshot of everything the demo needs at runtime.

    Attributes
    ----------
    ben_model : ANCHORBenModel | None
        BEN-14K model (may have random weights if checkpoint was absent).
    dsrsid_model : ANCHORDSRSIDModel | None
        DSRSID model (same caveat).
    ben_gallery : dict | None
        Gallery dict for BEN â€” keys: ``'embeddings'``, ``'labels'``,
        ``'ndvi'``, ``'images'``, ``'faiss_index'``.
    dsrsid_gallery : dict | None
        Gallery dict for DSRSID â€” same keys minus ``'ndvi'``.
    using_mock_data : bool
        ``True`` when at least one real asset was not found and mock data
        was substituted.
    load_errors : list[str]
        Human-readable log of every warning / error encountered during
        loading.  Displayed in the sidebar by the Streamlit app.
    device : str
        PyTorch device string (``'cuda'`` or ``'cpu'``).
    """

    ben_model: Optional[ANCHORBenModel] = None
    dsrsid_model: Optional[ANCHORDSRSIDModel] = None
    ben_gallery: Optional[Dict[str, Any]] = None
    dsrsid_gallery: Optional[Dict[str, Any]] = None
    using_mock_data: bool = False
    load_errors: List[str] = field(default_factory=list)
    device: str = "cpu"


# ---------------------------------------------------------------------------
# Image-loading helper
# ---------------------------------------------------------------------------

def _load_gallery_images(directory: Path, suffix: str = "") -> List[np.ndarray]:
    """Load all PNG/JPG images from *directory* as numpy arrays.

    Parameters
    ----------
    directory : Path
        Directory containing image files.

    Returns
    -------
    list[np.ndarray]
        List of uint8 arrays of shape ``(H, W, 3)``.

    Raises
    ------
    FileNotFoundError
        If the directory does not exist or contains no images.
    """
    from PIL import Image  # local import â€” only needed when real images exist

    if not directory.is_dir():
        raise FileNotFoundError(f"Image directory not found: {directory}")

    image_paths = sorted(
        p
        for p in directory.iterdir()
        if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
        and (not suffix or p.stem.endswith(suffix))
    )
    image_paths.sort(key=lambda p: int(p.stem.removesuffix(suffix)))
    if not image_paths:
        raise FileNotFoundError(f"No images found in {directory}")

    images: List[np.ndarray] = []
    for p in image_paths:
        img = Image.open(p).convert("RGB")
        images.append(np.asarray(img, dtype=np.uint8))
    return images


def _load_ben_images_by_modality(directory: Path, n: int) -> Dict[str, List[Optional[np.ndarray]]]:
    """Load sparse BEN previews into row-aligned modality arrays."""
    from PIL import Image
    result = {key: [None] * n for key in ("sar", "ms", "optical")}
    pattern = re.compile(r"^(\d+)_(sar|ms|optical)$", re.IGNORECASE)
    for path in directory.iterdir():
        match = pattern.match(path.stem)
        if not match:
            continue
        row, modality = int(match.group(1)), match.group(2).lower()
        if 0 <= row < n:
            with Image.open(path) as image:
                result[modality][row] = np.asarray(image.convert("RGB"), dtype=np.uint8)
    return result

# ---------------------------------------------------------------------------
# Model loader
# ---------------------------------------------------------------------------


def load_models(device: str = "auto") -> Dict[str, Any]:
    """Instantiate ANCHOR models, loading real checkpoints when available.

    Parameters
    ----------
    device : str, optional
        ``'cuda'``, ``'cpu'``, or ``'auto'`` (the default).  When
        ``'auto'``, CUDA is used if available.

    Returns
    -------
    dict
        ``{'ben': ANCHORBenModel | None,
          'dsrsid': ANCHORDSRSIDModel | None,
          'device': str,
          'errors': list[str],
          'used_real_checkpoint': bool}``
    """
    # --- resolve device ---------------------------------------------------
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("Using device: %s", device)

    errors: List[str] = []
    used_real_checkpoint = False

    # Project checkpoints include training metadata around model weights.
    # Load their nested state dictionaries before legacy asset fallback path.
    project_dir = Path(__file__).resolve().parent.parent
    try:
        ben_checkpoint = torch.load(
            project_dir / 'benv2_epoch9.pt', map_location=device, weights_only=True
        )
        dsrsid_checkpoint = torch.load(
            project_dir / 'dsrsid_epoch14.pt', map_location=device, weights_only=True
        )

        ben_model = ANCHORBenModel(embed_dim=512, num_classes=19, use_optical=True)
        ben_model.load_state_dict(ben_checkpoint['model_state_dict'], strict=True)
        ben_model.to(device).eval()

        dsrsid_model = ANCHORDSRSIDModel(embed_dim=512, num_classes=8)
        dsrsid_model.load_state_dict(dsrsid_checkpoint['model_state_dict'], strict=True)
        dsrsid_model.to(device).eval()

        logger.info('Loaded BEN and DSRSID trained checkpoints from %s', project_dir)
        return {
            'ben': ben_model,
            'dsrsid': dsrsid_model,
            'device': device,
            'errors': errors,
            'used_real_checkpoint': True,
        }
    except Exception as exc:  # noqa: BLE001
        msg = f'Failed to load trained checkpoints: {exc}'
        logger.error(msg, exc_info=True)
        errors.append(msg)

    # --- BEN model --------------------------------------------------------
    ben_model: Optional[ANCHORBenModel] = None
    ben_ckpt = ASSETS_DIR / "ben_model.pt"
    try:
        ben_model = ANCHORBenModel(embed_dim=512, num_classes=19, use_optical=True)
        if ben_ckpt.is_file():
            state_dict = torch.load(ben_ckpt, map_location=device, weights_only=True)
            ben_model.load_state_dict(state_dict)
            used_real_checkpoint = True
            logger.info("Loaded BEN checkpoint from %s", ben_ckpt)
        else:
            msg = f"BEN checkpoint not found at {ben_ckpt} â€” using random weights"
            logger.warning(msg)
            errors.append(msg)
        ben_model.to(device)
        ben_model.eval()
    except Exception as exc:  # noqa: BLE001
        msg = f"Failed to load BEN model: {exc}"
        logger.error(msg, exc_info=True)
        errors.append(msg)
        ben_model = None

    # --- DSRSID model -----------------------------------------------------
    dsrsid_model: Optional[ANCHORDSRSIDModel] = None
    dsrsid_ckpt = ASSETS_DIR / "dsrsid_model.pt"
    try:
        dsrsid_model = ANCHORDSRSIDModel(embed_dim=512, num_classes=15)
        if dsrsid_ckpt.is_file():
            state_dict = torch.load(
                dsrsid_ckpt, map_location=device, weights_only=True
            )
            dsrsid_model.load_state_dict(state_dict)
            used_real_checkpoint = True
            logger.info("Loaded DSRSID checkpoint from %s", dsrsid_ckpt)
        else:
            msg = (
                f"DSRSID checkpoint not found at {dsrsid_ckpt} "
                "â€” using random weights"
            )
            logger.warning(msg)
            errors.append(msg)
        dsrsid_model.to(device)
        dsrsid_model.eval()
    except Exception as exc:  # noqa: BLE001
        msg = f"Failed to load DSRSID model: {exc}"
        logger.error(msg, exc_info=True)
        errors.append(msg)
        dsrsid_model = None

    return {
        "ben": ben_model,
        "dsrsid": dsrsid_model,
        "device": device,
        "errors": errors,
        "used_real_checkpoint": used_real_checkpoint,
    }


# ---------------------------------------------------------------------------
# Gallery loader
# ---------------------------------------------------------------------------


def load_gallery(dataset: str) -> Dict[str, Any]:
    """Load a pre-computed gallery, falling back to mock data on failure.

    Attempts to load the following real assets (all paths relative to
    ``ASSETS_DIR``):

    * ``{dataset}_gallery_embeddings.npz`` â€” expects keys ``'embeddings'``,
      ``'labels'``, and optionally ``'ndvi'``.
    * ``{dataset}_faiss_*.index`` â€” a serialised FAISS index.
    * ``sample_gallery_images/`` â€” thumbnail images for display.

    If **any** of the above are missing or unreadable the function
    substitutes the entire gallery with
    :func:`modules.mock_data.generate_full_mock_gallery`.

    Parameters
    ----------
    dataset : {"ben", "dsrsid"}
        Which dataset gallery to load.

    Returns
    -------
    dict
        Keys: ``'embeddings'`` (ndarray), ``'labels'`` (list),
        ``'ndvi'`` (ndarray, BEN only), ``'images'`` (list[ndarray]),
        ``'faiss_index'``, ``'is_mock'`` (bool),
        ``'errors'`` (list[str]).
    """
    dataset = dataset.strip().lower()
    errors: List[str] = []
    is_mock = False

    # ------------------------------------------------------------------
    # 1.  Try loading real embeddings
    # ------------------------------------------------------------------
    export_name = "ben14k" if dataset == "ben" else "dsrsid"
    export_dir = ASSETS_DIR / export_name
    npz_path = export_dir / "embeddings.npz"
    embeddings: Optional[np.ndarray] = None
    labels: Optional[Any] = None
    ndvi: Optional[np.ndarray] = None

    try:
        if not npz_path.is_file():
            raise FileNotFoundError(f"Embeddings file not found: {npz_path}")
        data = np.load(str(npz_path), allow_pickle=True)
        modality_keys = (["sar", "ms", "optical"] if dataset == "ben" else ["pan", "ms"])
        embeddings_by_modality = {key: data[key].astype(np.float32) for key in modality_keys if key in data.files}
        if not embeddings_by_modality:
            raise KeyError(f"No modality embedding matrices found; keys={data.files}")
        embeddings = next(iter(embeddings_by_modality.values()))
        raw_labels = data["labels"] if "labels" in data else None
        if dataset == "ben" and raw_labels is not None:
            labels = [[BEN_CLASSES[i] for i, enabled in enumerate(row) if enabled] for row in np.asarray(raw_labels)]
        else:
            labels = ([DSRSID_CLASSES[int(value)] for value in np.asarray(raw_labels).ravel()] if dataset == "dsrsid" and raw_labels is not None else (raw_labels.tolist() if raw_labels is not None else None))
        if "ndvi" in data:
            ndvi = data["ndvi"].astype(np.float32)
        logger.info(
            "Loaded %d gallery embeddings from %s", len(embeddings), npz_path
        )
    except Exception as exc:  # noqa: BLE001
        msg = f"[{dataset}] Could not load embeddings: {exc}"
        logger.warning(msg)
        errors.append(msg)

    # ------------------------------------------------------------------
    # 2.  Try loading FAISS index
    # ------------------------------------------------------------------
    faiss_index: Any = None
    faiss_pattern = str(export_dir / "faiss_*.index")
    faiss_matches = sorted(glob.glob(faiss_pattern))
    # Also check for an exact-name variant
    faiss_exact = ASSETS_DIR / f"{dataset}_faiss.index"
    if faiss_exact.is_file():
        faiss_matches = [str(faiss_exact)] + faiss_matches

    if faiss_matches and faiss is not None:
        try:
            faiss_index = faiss.read_index(faiss_matches[0])
            logger.info(
                "Loaded FAISS index from %s (%d vectors)",
                faiss_matches[0],
                faiss_index.ntotal,
            )
        except Exception as exc:  # noqa: BLE001
            msg = f"[{dataset}] Failed to read FAISS index: {exc}"
            logger.warning(msg)
            errors.append(msg)
    else:
        if faiss is None:
            msg = f"[{dataset}] faiss not installed â€” cannot load real index"
        else:
            msg = f"[{dataset}] No FAISS index file matching {faiss_pattern}"
        logger.warning(msg)
        errors.append(msg)

    # ------------------------------------------------------------------
    # 3.  Try loading gallery images
    # ------------------------------------------------------------------
    images: Optional[List[np.ndarray]] = None
    images_by_modality: Dict[str, List[np.ndarray]] = {}
    images_dir = export_dir / "images"
    try:
        if dataset == "dsrsid":
            images_by_modality["pan"] = _load_gallery_images(images_dir, "_pan")
            images_by_modality["ms"] = _load_gallery_images(images_dir, "_ms")
            images = images_by_modality["ms"]
        else:
            # BEN previews are sparse by modality; preserve row alignment.
            images_by_modality = _load_ben_images_by_modality(images_dir, len(embeddings))
            images = [
                next(
                    (image for image in (
                        images_by_modality["optical"][i],
                        images_by_modality["sar"][i],
                        images_by_modality["ms"][i],
                    ) if image is not None),
                    None,
                )
                for i in range(len(embeddings))
            ]
        logger.info("Loaded gallery previews by modality from %s", images_dir)
    except Exception as exc:  # noqa: BLE001
        msg = f"[{dataset}] Could not load gallery images: {exc}"
        logger.warning(msg)
        errors.append(msg)
    # ------------------------------------------------------------------
    # 4.  Decide: use real or mock
    # ------------------------------------------------------------------
    if embeddings is not None and labels is not None and faiss_index is not None:
        # Trim or pad images list to match embeddings length
        n = len(embeddings)
        if images is None:
            images = []
        if len(images) < n:
            # Repeat-pad images so the UI always has something to show
            if images:
                images = (images * ((n // len(images)) + 1))[:n]
            else:
                # No images at all â€” generate mock thumbnails for display
                from modules.mock_data import generate_mock_gallery_images

                images = generate_mock_gallery_images(n=n)

        gallery: Dict[str, Any] = {
            "embeddings": embeddings,
            "labels": labels,
            "images": images[:n],
            "images_by_modality": {key: value[:n] for key, value in images_by_modality.items()},
            "faiss_index": faiss_index,
            "embeddings_by_modality": embeddings_by_modality,
            "faiss_indices": {key: faiss.read_index(str(export_dir / ("faiss_" + key + ".index"))) for key in ("sar", "ms", "optical", "pan") if (export_dir / ("faiss_" + key + ".index")).is_file()} if faiss is not None else {},
            "is_mock": False,
            "errors": errors,
        }
        if dataset == "ben" and ndvi is not None:
            gallery["ndvi"] = ndvi
        return gallery

    # --- fallback to mock data ----------------------------------------
    is_mock = True
    msg = (
        f"[{dataset}] Falling back to mock gallery data "
        "(one or more real assets missing)"
    )
    logger.warning(msg)
    errors.append(msg)

    mock = generate_full_mock_gallery(dataset=dataset, n=200)
    mock["is_mock"] = True  # type: ignore[assignment]
    mock["errors"] = errors  # type: ignore[assignment]
    return mock  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Cached top-level entry-point
# ---------------------------------------------------------------------------


@st.cache_resource
def get_system() -> SystemState:
    """Load (or generate) every resource the ANCHOR demo requires.

    This is the **single entry-point** that the Streamlit app calls on
    startup.  Heavy objects (PyTorch models, FAISS indices, numpy
    arrays) are cached by ``@st.cache_resource`` so the cost is paid
    only once per process lifetime.

    Returns
    -------
    SystemState
        Fully-populated dataclass describing models, galleries, device,
        and any warnings accumulated during loading.
    """
    logger.info("=" * 60)
    logger.info("ANCHOR Demo â€” system loader starting")
    logger.info("Assets directory: %s  (exists=%s)", ASSETS_DIR, ASSETS_DIR.is_dir())
    logger.info("=" * 60)

    all_errors: List[str] = []
    using_mock = False

    # --- Models -----------------------------------------------------------
    model_result = load_models(device="auto")
    ben_model: Optional[ANCHORBenModel] = model_result["ben"]
    dsrsid_model: Optional[ANCHORDSRSIDModel] = model_result["dsrsid"]
    device: str = model_result["device"]
    all_errors.extend(model_result["errors"])

    if not model_result["used_real_checkpoint"]:
        using_mock = True

    # --- Galleries --------------------------------------------------------
    ben_gallery = load_gallery("ben")
    ben_gallery_errors: List[str] = ben_gallery.pop("errors", [])  # type: ignore[arg-type]
    all_errors.extend(ben_gallery_errors)
    if ben_gallery.get("is_mock", False):
        using_mock = True
    ben_gallery.pop("is_mock", None)

    dsrsid_gallery = load_gallery("dsrsid")
    dsrsid_gallery_errors: List[str] = dsrsid_gallery.pop("errors", [])  # type: ignore[arg-type]
    all_errors.extend(dsrsid_gallery_errors)
    if dsrsid_gallery.get("is_mock", False):
        using_mock = True
    dsrsid_gallery.pop("is_mock", None)

    # --- Summary log ------------------------------------------------------
    if using_mock:
        summary = (
            "System loaded with MOCK / placeholder data.  Upload real "
            "assets to anchor_demo/assets/ for production results."
        )
        logger.warning(summary)
        all_errors.append(summary)
    else:
        logger.info("All real assets loaded successfully.")

    logger.info(
        "Models: BEN=%s  DSRSID=%s  |  Device: %s  |  Mock: %s",
        "OK" if ben_model is not None else "FAIL",
        "OK" if dsrsid_model is not None else "FAIL",
        device,
        using_mock,
    )

    return SystemState(
        ben_model=ben_model,
        dsrsid_model=dsrsid_model,
        ben_gallery=ben_gallery,
        dsrsid_gallery=dsrsid_gallery,
        using_mock_data=using_mock,
        load_errors=all_errors,
        device=device,
    )









