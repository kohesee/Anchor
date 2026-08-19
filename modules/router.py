"""
router.py — Modality detection and pipeline routing for ANCHOR demo.

Detects the modality of an uploaded satellite image based on its channel
count and routes it to the correct processing pipeline (BEN-14K or DSRSID).

Supported modalities
--------------------
Pipeline BEN-14K:
    s1       — Sentinel-1 SAR          (2 channels: VV, VH)
    s2       — Sentinel-2 multispectral (10-13 channels)
    optical  — Optical RGB             (3 channels)

Pipeline DSRSID:
    pan      — Panchromatic            (1 channel)
    ms       — Multispectral           (4 channels: R, G, B, NIR)

The module is intentionally lightweight — only numpy and PIL are required.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModalityInfo:
    """Immutable descriptor for a satellite image modality.

    Attributes
    ----------
    modality : str
        Short key — one of ``'s1'``, ``'s2'``, ``'optical'``, ``'pan'``,
        ``'ms'``.
    pipeline : str
        Target pipeline — ``'ben'`` (BEN-14K) or ``'dsrsid'``.
    display_name : str
        Human-readable name shown in the UI (e.g. ``'Sentinel-1 SAR'``).
    channels : int
        Expected number of input channels for this modality.
    description : str
        Brief prose description of the modality.
    """

    modality: str
    pipeline: str
    display_name: str
    channels: int
    description: str


# ---------------------------------------------------------------------------
# Registry of known modalities
# ---------------------------------------------------------------------------

_MODALITY_REGISTRY: Dict[str, ModalityInfo] = {
    "s1": ModalityInfo(
        modality="s1",
        pipeline="ben",
        display_name="Sentinel-1 SAR",
        channels=2,
        description=(
            "Sentinel-1 C-band Synthetic Aperture Radar with dual "
            "polarisation (VV + VH). Captures surface texture and "
            "structural information independent of illumination."
        ),
    ),
    "s2": ModalityInfo(
        modality="s2",
        pipeline="ben",
        display_name="Sentinel-2 Multispectral",
        channels=12,  # canonical; detection accepts 10-13
        description=(
            "Sentinel-2 multispectral imagery covering visible, red-edge, "
            "NIR, and SWIR bands at 10–60 m resolution."
        ),
    ),
    "optical": ModalityInfo(
        modality="optical",
        pipeline="ben",
        display_name="Optical RGB",
        channels=3,
        description=(
            "Standard three-channel RGB optical image. Can originate from "
            "various high-resolution satellite sensors."
        ),
    ),
    "pan": ModalityInfo(
        modality="pan",
        pipeline="dsrsid",
        display_name="Panchromatic",
        channels=1,
        description=(
            "Single-band panchromatic image capturing broadband visible "
            "light at high spatial resolution."
        ),
    ),
    "ms": ModalityInfo(
        modality="ms",
        pipeline="dsrsid",
        display_name="Multispectral (DSRSID)",
        channels=4,
        description=(
            "Four-band multispectral image (R, G, B, NIR) typically from "
            "high-resolution commercial satellites."
        ),
    ),
}

# Cross-modal retrieval targets for each modality.
_CROSS_MODAL_TARGETS: Dict[str, List[str]] = {
    "s1": ["s2", "optical"],
    "s2": ["s1", "optical"],
    "optical": ["s1", "s2"],
    "pan": ["ms"],
    "ms": ["pan"],
}

# Modality → pipeline mapping (convenience).
_PIPELINE_MAP: Dict[str, str] = {k: v.pipeline for k, v in _MODALITY_REGISTRY.items()}

# Valid modality keys (used for fast membership checks).
_VALID_MODALITIES: frozenset[str] = frozenset(_MODALITY_REGISTRY.keys())


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _infer_num_channels(image: np.ndarray) -> int:
    """Infer the number of spectral channels from a numpy array.

    Supports the three common satellite-image memory layouts:

    * **HWC** — ``(height, width, channels)``  (most common for RGB/PIL)
    * **CHW** — ``(channels, height, width)``   (PyTorch convention)
    * **HW**  — ``(height, width)``             (single-band / grayscale)

    The heuristic distinguishes HWC from CHW by assuming that the spatial
    dimensions are always larger than the channel count.  This holds for
    every realistic satellite image (spatial dims ≥ 32 while channels ≤ 13).

    Parameters
    ----------
    image : np.ndarray
        Image array with 2 or 3 dimensions.

    Returns
    -------
    int
        Number of spectral channels.

    Raises
    ------
    ValueError
        If the array has fewer than 2 or more than 3 dimensions.
    """
    ndim = image.ndim

    if ndim == 2:
        # (H, W) — single band / grayscale
        return 1

    if ndim == 3:
        d0, d1, d2 = image.shape

        # --- HWC detection ---
        # If the last axis is small relative to the first two, treat as HWC.
        if d2 <= 13 and d0 > d2 and d1 > d2:
            return int(d2)

        # --- CHW detection ---
        # If the first axis is small relative to the other two, treat as CHW.
        if d0 <= 13 and d1 > d0 and d2 > d0:
            return int(d0)

        # Ambiguous — could be a tiny spatial patch.  Fall back to HWC
        # convention which is more common for uploaded images.
        logger.warning(
            "Ambiguous array shape %s — falling back to HWC interpretation "
            "(channels = %d). If this is wrong, reshape your array to an "
            "unambiguous layout before calling detect().",
            image.shape,
            d2,
        )
        return int(d2)

    raise ValueError(
        f"Expected a 2-D or 3-D image array, got {ndim}-D array with "
        f"shape {image.shape}."
    )


def _channels_to_modality_info(num_channels: int) -> ModalityInfo:
    """Map a channel count to the corresponding :class:`ModalityInfo`.

    Parameters
    ----------
    num_channels : int
        Number of spectral channels detected in the image.

    Returns
    -------
    ModalityInfo

    Raises
    ------
    ValueError
        If the channel count does not match any known modality.
    """
    if num_channels == 1:
        return _MODALITY_REGISTRY["pan"]
    if num_channels == 2:
        return _MODALITY_REGISTRY["s1"]
    if num_channels == 3:
        return _MODALITY_REGISTRY["optical"]
    if num_channels == 4:
        return _MODALITY_REGISTRY["ms"]
    if 10 <= num_channels <= 13:
        return _MODALITY_REGISTRY["s2"]

    supported = (
        "  • 1 channel  → Panchromatic (DSRSID)\n"
        "  • 2 channels → Sentinel-1 SAR (BEN)\n"
        "  • 3 channels → Optical RGB (BEN)\n"
        "  • 4 channels → Multispectral (DSRSID)\n"
        "  • 10–13 ch.  → Sentinel-2 Multispectral (BEN)"
    )
    raise ValueError(
        f"Cannot determine modality for an image with {num_channels} "
        f"channel(s).\n\nSupported channel counts:\n{supported}"
    )


def _load_image_as_array(filepath: Union[str, Path]) -> np.ndarray:
    """Load an image file into a numpy array.

    For standard formats (PNG, JPEG, BMP, …) we use PIL.  For GeoTIFF
    files that may carry many bands we first attempt ``rasterio``; if it
    is not installed we fall back to ``tifffile``, then to PIL.

    Parameters
    ----------
    filepath : str or Path
        Absolute or relative path to the image file.

    Returns
    -------
    np.ndarray
        Image pixel data.

    Raises
    ------
    FileNotFoundError
        If *filepath* does not exist.
    RuntimeError
        If the file cannot be read by any available backend.
    """
    filepath = Path(filepath)
    if not filepath.is_file():
        raise FileNotFoundError(f"Image file not found: {filepath}")

    suffix = filepath.suffix.lower()

    # ---- GeoTIFF / multi-band TIFF -----------------------------------
    if suffix in {".tif", ".tiff"}:
        # Try rasterio first (most robust for geospatial data).
        try:
            import rasterio  # type: ignore[import-untyped]

            with rasterio.open(str(filepath)) as src:
                # rasterio reads as (bands, H, W)
                data = src.read()  # shape: (C, H, W)
            logger.debug(
                "Loaded %s via rasterio — shape %s", filepath.name, data.shape
            )
            return data
        except ImportError:
            pass
        except Exception as exc:
            logger.debug("rasterio failed for %s: %s", filepath.name, exc)

        # Try tifffile.
        try:
            import tifffile  # type: ignore[import-untyped]

            data = tifffile.imread(str(filepath))
            logger.debug(
                "Loaded %s via tifffile — shape %s", filepath.name, data.shape
            )
            return data
        except ImportError:
            pass
        except Exception as exc:
            logger.debug("tifffile failed for %s: %s", filepath.name, exc)

    # ---- Fallback: PIL (works for PNG, JPEG, single-band TIFF, …) ----
    try:
        from PIL import Image  # type: ignore[import-untyped]

        with Image.open(str(filepath)) as img:
            data = np.asarray(img)
        logger.debug("Loaded %s via PIL — shape %s", filepath.name, data.shape)
        return data
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load image '{filepath}'. Tried rasterio, tifffile, "
            f"and PIL.  Last error: {exc}"
        ) from exc


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------


class ModalityRouter:
    """Detect satellite image modality and route to the correct pipeline.

    The router inspects the number of spectral channels in an image and
    maps it to one of the five supported modalities.  It also provides
    helper methods to query cross-modal retrieval targets and pipeline
    assignments.

    Examples
    --------
    >>> import numpy as np
    >>> router = ModalityRouter()
    >>> info = router.detect(np.random.rand(256, 256, 2))
    >>> info.modality
    's1'
    >>> info.pipeline
    'ben'
    >>> router.get_cross_modal_targets('s1')
    ['s2', 'optical']
    """

    # Expose the registry so callers can iterate over all modalities.
    MODALITIES: Dict[str, ModalityInfo] = _MODALITY_REGISTRY

    # ------------------------------------------------------------------
    # Detection
    # ------------------------------------------------------------------

    def detect(self, image: np.ndarray) -> ModalityInfo:
        """Detect the modality of a satellite image.

        Parameters
        ----------
        image : np.ndarray
            Image pixel data in any of the common layouts (HW, HWC, CHW).
            PIL images should be converted to numpy via ``np.asarray(img)``
            before calling this method (or use :meth:`detect_from_file`).

        Returns
        -------
        ModalityInfo
            Descriptor for the detected modality.

        Raises
        ------
        TypeError
            If *image* is not a numpy array.
        ValueError
            If the channel count does not match any known modality, or the
            array has an unsupported number of dimensions.
        """
        if not isinstance(image, np.ndarray):
            # Accept PIL images transparently.
            try:
                from PIL import Image as _PILImage  # type: ignore[import-untyped]

                if isinstance(image, _PILImage.Image):
                    image = np.asarray(image)
                else:
                    raise TypeError(
                        f"Expected np.ndarray or PIL.Image.Image, got "
                        f"{type(image).__name__}."
                    )
            except ImportError:
                raise TypeError(
                    f"Expected np.ndarray, got {type(image).__name__}."
                )

        num_channels = _infer_num_channels(image)
        info = _channels_to_modality_info(num_channels)
        logger.info(
            "Detected modality '%s' (%s) — %d channel(s), pipeline '%s'.",
            info.modality,
            info.display_name,
            num_channels,
            info.pipeline,
        )
        return info

    def detect_from_file(self, filepath: Union[str, Path]) -> ModalityInfo:
        """Load an image file and detect its modality.

        Supports PNG, JPEG, BMP, single- and multi-band TIFF/GeoTIFF.

        Parameters
        ----------
        filepath : str or Path
            Path to the image file.

        Returns
        -------
        ModalityInfo
            Descriptor for the detected modality.

        Raises
        ------
        FileNotFoundError
            If *filepath* does not exist.
        ValueError
            If the channel count does not match any known modality.
        """
        image = _load_image_as_array(filepath)
        return self.detect(image)

    # ------------------------------------------------------------------
    # Cross-modal & pipeline queries
    # ------------------------------------------------------------------

    @staticmethod
    def get_cross_modal_targets(modality: str) -> List[str]:
        """Return the modalities available for cross-modal retrieval.

        Parameters
        ----------
        modality : str
            Source modality key (e.g. ``'s1'``).

        Returns
        -------
        list[str]
            List of target modality keys that can be cross-searched.

        Raises
        ------
        KeyError
            If *modality* is not recognised.

        Examples
        --------
        >>> ModalityRouter.get_cross_modal_targets('optical')
        ['s1', 's2']
        """
        modality = modality.lower().strip()
        if modality not in _CROSS_MODAL_TARGETS:
            raise KeyError(
                f"Unknown modality '{modality}'. "
                f"Valid keys: {sorted(_VALID_MODALITIES)}"
            )
        return list(_CROSS_MODAL_TARGETS[modality])  # return a copy

    @staticmethod
    def get_same_modal_target(modality: str) -> str:
        """Return the same modality string (identity mapping).

        Useful for code that generically asks "which target modality
        should I use?" — for same-modal retrieval the answer is simply
        the input modality itself.

        Parameters
        ----------
        modality : str
            Source modality key.

        Returns
        -------
        str
            The same modality key, validated.

        Raises
        ------
        KeyError
            If *modality* is not recognised.
        """
        modality = modality.lower().strip()
        if modality not in _VALID_MODALITIES:
            raise KeyError(
                f"Unknown modality '{modality}'. "
                f"Valid keys: {sorted(_VALID_MODALITIES)}"
            )
        return modality

    @staticmethod
    def get_pipeline(modality: str) -> str:
        """Return the pipeline name for a given modality.

        Parameters
        ----------
        modality : str
            Modality key.

        Returns
        -------
        str
            ``'ben'`` or ``'dsrsid'``.

        Raises
        ------
        KeyError
            If *modality* is not recognised.
        """
        modality = modality.lower().strip()
        if modality not in _PIPELINE_MAP:
            raise KeyError(
                f"Unknown modality '{modality}'. "
                f"Valid keys: {sorted(_VALID_MODALITIES)}"
            )
        return _PIPELINE_MAP[modality]

    @staticmethod
    def get_all_modalities() -> List[ModalityInfo]:
        """Return a list of all supported :class:`ModalityInfo` objects.

        Returns
        -------
        list[ModalityInfo]
        """
        return list(_MODALITY_REGISTRY.values())

    @staticmethod
    def get_modality_info(modality: str) -> ModalityInfo:
        """Look up the :class:`ModalityInfo` for a modality key.

        Parameters
        ----------
        modality : str
            Modality key.

        Returns
        -------
        ModalityInfo

        Raises
        ------
        KeyError
            If *modality* is not recognised.
        """
        modality = modality.lower().strip()
        if modality not in _MODALITY_REGISTRY:
            raise KeyError(
                f"Unknown modality '{modality}'. "
                f"Valid keys: {sorted(_VALID_MODALITIES)}"
            )
        return _MODALITY_REGISTRY[modality]

    # ------------------------------------------------------------------
    # Convenience / display helpers
    # ------------------------------------------------------------------

    @staticmethod
    def get_retrieval_options(modality: str) -> Dict[str, List[str]]:
        """Return both same-modal and cross-modal target lists.

        Parameters
        ----------
        modality : str
            Source modality key.

        Returns
        -------
        dict[str, list[str]]
            ``{"same": [modality], "cross": [<targets>]}``
        """
        modality = modality.lower().strip()
        return {
            "same": [ModalityRouter.get_same_modal_target(modality)],
            "cross": ModalityRouter.get_cross_modal_targets(modality),
        }

    def __repr__(self) -> str:
        mods = ", ".join(sorted(_VALID_MODALITIES))
        return f"ModalityRouter(modalities=[{mods}])"


# ---------------------------------------------------------------------------
# Module-level convenience instance
# ---------------------------------------------------------------------------

#: A pre-instantiated router ready to use.
router = ModalityRouter()
