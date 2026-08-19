"""
ANCHOR Demo — Model Definitions
================================

PyTorch model classes for the ANCHOR physics-grounded cross-modal satellite
retrieval system.  These are **inference-only** definitions (no training
logic).  Every modality encoder projects inputs into a shared 512-d embedding
space so that cross-modal nearest-neighbour search is meaningful.

Supported datasets
------------------
* **BEN-14K** — Sentinel-1 SAR (2-ch), Sentinel-2 multispectral (12-ch),
  Optical RGB (3-ch)
* **DSRSID** — Panchromatic (1-ch), Multispectral (4-ch)
"""

from __future__ import annotations

import logging
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18

logger = logging.getLogger(__name__)

__all__ = [
    "ModalityEncoder",
    "ANCHORBenModel",
    "ANCHORDSRSIDModel",
]


# ---------------------------------------------------------------------------
# Building block — per-modality encoder
# ---------------------------------------------------------------------------

class ModalityEncoder(nn.Module):
    """ResNet-18-based encoder that accepts an arbitrary number of input
    channels and produces L2-normalised embeddings of a given dimension.

    Parameters
    ----------
    in_channels : int
        Number of input channels (e.g. 2 for SAR, 12 for S2, 3 for RGB).
    embed_dim : int, optional
        Dimensionality of the output embedding vector.  Default ``512``.
    """

    def __init__(self, in_channels: int, embed_dim: int = 512) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.embed_dim = embed_dim

        # --- backbone ---------------------------------------------------
        backbone = resnet18(weights=None)

        # Replace the first conv layer to accept `in_channels` instead of 3.
        # Copy pretrained weights for channels that overlap; initialise the
        # rest with Kaiming-uniform (the torchvision default).
        old_conv: nn.Conv2d = backbone.conv1
        new_conv = nn.Conv2d(
            in_channels,
            old_conv.out_channels,
            kernel_size=old_conv.kernel_size,  # type: ignore[arg-type]
            stride=old_conv.stride,            # type: ignore[arg-type]
            padding=old_conv.padding,          # type: ignore[arg-type]
            bias=False,
        )

        # Weight initialisation: copy pretrained weights for the first
        # min(in_channels, 3) channels, leave the rest at their Kaiming init.
        with torch.no_grad():
            copy_channels = min(in_channels, 3)
            new_conv.weight[:, :copy_channels, :, :] = old_conv.weight[
                :, :copy_channels, :, :
            ]
            if in_channels > 3:
                # Kaiming init for the extra channels (already done by default
                # nn.Conv2d constructor, but be explicit for clarity).
                nn.init.kaiming_normal_(
                    new_conv.weight[:, 3:, :, :],
                    mode="fan_out",
                    nonlinearity="relu",
                )

        backbone.conv1 = new_conv

        # Remove the original FC layer — we will attach our own projection.
        resnet_feat_dim: int = backbone.fc.in_features  # typically 512
        backbone.fc = nn.Identity()  # type: ignore[assignment]

        self.backbone = backbone

        # --- projection head -------------------------------------------
        self.proj = nn.Linear(resnet_feat_dim, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode a batch of images into L2-normalised embeddings.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape ``(B, in_channels, H, W)``.

        Returns
        -------
        torch.Tensor
            L2-normalised embeddings of shape ``(B, embed_dim)``.
        """
        features: torch.Tensor = self.backbone(x)       # (B, resnet_feat_dim)
        embeddings: torch.Tensor = self.proj(features)  # (B, embed_dim)
        return F.normalize(embeddings, p=2, dim=-1)


# ---------------------------------------------------------------------------
# Dataset-specific composite models
# ---------------------------------------------------------------------------

class ANCHORBenModel(nn.Module):
    """ANCHOR model for the **BEN-14K** dataset.

    Holds separate :class:`ModalityEncoder` instances for each Sentinel
    modality and exposes a unified ``encode`` interface for cross-modal
    retrieval.

    Parameters
    ----------
    embed_dim : int, optional
        Shared embedding dimensionality.  Default ``512``.
    num_classes : int, optional
        Number of land-cover classes (kept for checkpoint compatibility).
        Default ``19``.
    use_optical : bool, optional
        Whether to instantiate the optical-RGB encoder.  Default ``True``.
    """

    MODALITY_CHANNELS: Dict[str, int] = {
        "s1": 2,
        "s2": 12,
        "optical": 3,
    }

    def __init__(
        self,
        embed_dim: int = 512,
        num_classes: int = 19,
        use_optical: bool = True,
    ) -> None:
        super().__init__()
        self.MODALITY_CHANNELS = {'s1': 4, 's2': 14, 'optical': 3}
        self.embed_dim = embed_dim
        self.num_classes = num_classes
        self.use_optical = use_optical

        # Sentinel-1 SAR (2-channel: VV + VH)
        self.enc_s1 = ModalityEncoder(in_channels=4, embed_dim=embed_dim)

        # Sentinel-2 multispectral (12 of 13 bands — band 10 typically
        # excluded following BigEarthNet convention)
        self.enc_s2 = ModalityEncoder(in_channels=14, embed_dim=embed_dim)

        # Optical RGB (3-channel)
        self.enc_optical: Optional[ModalityEncoder] = None
        if use_optical:
            self.enc_optical = ModalityEncoder(
                in_channels=3, embed_dim=embed_dim
            )

        self.classifier = nn.Linear(embed_dim, num_classes)

        logger.info(
            "ANCHORBenModel initialised  (embed_dim=%d, use_optical=%s)",
            embed_dim,
            use_optical,
        )

    # ---- routing helpers -----------------------------------------------

    def _get_encoder(self, modality: str) -> ModalityEncoder:
        """Return the encoder for *modality*, raising on bad input."""
        modality = modality.lower().strip()
        if modality == "s1":
            return self.enc_s1
        if modality == "s2":
            return self.enc_s2
        if modality == "optical":
            if self.enc_optical is None:
                raise ValueError(
                    "Optical encoder was not instantiated "
                    "(use_optical=False at construction time)."
                )
            return self.enc_optical
        raise ValueError(
            f"Unknown BEN modality '{modality}'. "
            f"Expected one of {list(self.MODALITY_CHANNELS.keys())}."
        )

    # ---- public API ----------------------------------------------------

    def encode(self, x: torch.Tensor, modality: str) -> torch.Tensor:
        """Encode a batch of images from a single modality.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor.  If 3-d ``(C, H, W)`` it is automatically
            unsqueezed to ``(1, C, H, W)``.
        modality : str
            One of ``'s1'``, ``'s2'``, ``'optical'``.

        Returns
        -------
        torch.Tensor
            L2-normalised embeddings ``(B, embed_dim)``.
        """
        if x.ndim == 3:
            x = x.unsqueeze(0)
        return self._get_encoder(modality)(x)

    @torch.no_grad()
    def encode_numpy(
        self,
        x_np: np.ndarray,
        modality: str,
        device: Optional[torch.device] = None,
    ) -> np.ndarray:
        """Convenience: numpy-in → numpy-out encoding.

        Parameters
        ----------
        x_np : np.ndarray
            Array of shape ``(C, H, W)`` or ``(B, C, H, W)``.
        modality : str
            One of ``'s1'``, ``'s2'``, ``'optical'``.
        device : torch.device, optional
            Device on which to run inference.  Defaults to the device of the
            first model parameter.

        Returns
        -------
        np.ndarray
            Embeddings of shape ``(B, embed_dim)`` as float32.
        """
        if device is None:
            device = next(self.parameters()).device
        x = torch.as_tensor(x_np, dtype=torch.float32, device=device)
        embeddings = self.encode(x, modality)
        return embeddings.cpu().numpy()

    def forward(self, x: torch.Tensor, modality: str) -> torch.Tensor:
        """Alias for :meth:`encode` (for ``nn.Module`` compatibility)."""
        return self.encode(x, modality)


class ANCHORDSRSIDModel(nn.Module):
    """ANCHOR model for the **DSRSID** dataset.

    Parameters
    ----------
    embed_dim : int, optional
        Shared embedding dimensionality.  Default ``512``.
    num_classes : int, optional
        Number of scene classes (kept for checkpoint compatibility).
        Default ``15``.
    """

    MODALITY_CHANNELS: Dict[str, int] = {
        "pan": 1,
        "ms": 4,
    }

    def __init__(
        self,
        embed_dim: int = 512,
        num_classes: int = 15,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_classes = num_classes

        # Panchromatic (single-channel)
        self.enc_pan = ModalityEncoder(in_channels=1, embed_dim=embed_dim)

        # Multispectral (4-channel: typically R, G, B, NIR)
        self.enc_ms = ModalityEncoder(in_channels=4, embed_dim=embed_dim)
        self.classifier = nn.Linear(embed_dim, num_classes)

        logger.info(
            "ANCHORDSRSIDModel initialised  (embed_dim=%d)", embed_dim
        )

    # ---- routing helpers -----------------------------------------------

    def _get_encoder(self, modality: str) -> ModalityEncoder:
        """Return the encoder for *modality*, raising on bad input."""
        modality = modality.lower().strip()
        if modality == "pan":
            return self.enc_pan
        if modality == "ms":
            return self.enc_ms
        raise ValueError(
            f"Unknown DSRSID modality '{modality}'. "
            f"Expected one of {list(self.MODALITY_CHANNELS.keys())}."
        )

    # ---- public API ----------------------------------------------------

    def encode(self, x: torch.Tensor, modality: str) -> torch.Tensor:
        """Encode a batch of images from a single modality.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor.  If 3-d ``(C, H, W)`` it is automatically
            unsqueezed to ``(1, C, H, W)``.
        modality : str
            One of ``'pan'``, ``'ms'``.

        Returns
        -------
        torch.Tensor
            L2-normalised embeddings ``(B, embed_dim)``.
        """
        if x.ndim == 3:
            x = x.unsqueeze(0)
        return self._get_encoder(modality)(x)

    @torch.no_grad()
    def encode_numpy(
        self,
        x_np: np.ndarray,
        modality: str,
        device: Optional[torch.device] = None,
    ) -> np.ndarray:
        """Convenience: numpy-in → numpy-out encoding.

        Parameters
        ----------
        x_np : np.ndarray
            Array of shape ``(C, H, W)`` or ``(B, C, H, W)``.
        modality : str
            One of ``'pan'``, ``'ms'``.
        device : torch.device, optional
            Device on which to run inference.  Defaults to the device of the
            first model parameter.

        Returns
        -------
        np.ndarray
            Embeddings of shape ``(B, embed_dim)`` as float32.
        """
        if device is None:
            device = next(self.parameters()).device
        x = torch.as_tensor(x_np, dtype=torch.float32, device=device)
        embeddings = self.encode(x, modality)
        return embeddings.cpu().numpy()

    def forward(self, x: torch.Tensor, modality: str) -> torch.Tensor:
        """Alias for :meth:`encode` (for ``nn.Module`` compatibility)."""
        return self.encode(x, modality)
