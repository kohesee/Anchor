"""Physics-informed preprocessing for validated ANCHOR upload inputs."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter


def _to_chw(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim == 2:
        return arr[None, ...]
    if arr.ndim != 3:
        raise ValueError(f"Expected 2-D or 3-D array, got {arr.shape}.")
    if arr.shape[-1] <= 14 and arr.shape[0] > arr.shape[-1]:
        return np.moveaxis(arr, -1, 0)
    if arr.shape[0] <= 14:
        return arr
    raise ValueError(f"Cannot infer channel axis for shape {arr.shape}.")


def _minmax_per_band(image: np.ndarray) -> np.ndarray:
    low = np.nanmin(image, axis=(1, 2), keepdims=True)
    high = np.nanmax(image, axis=(1, 2), keepdims=True)
    return (image - low) / np.maximum(high - low, 1e-6)


def _lee_filter(image: np.ndarray, size: int = 5) -> np.ndarray:
    mean = uniform_filter(image, size=(1, size, size), mode="reflect")
    mean_sq = uniform_filter(image * image, size=(1, size, size), mode="reflect")
    variance = np.maximum(mean_sq - mean * mean, 0.0)
    noise = np.mean(variance, axis=(1, 2), keepdims=True)
    weight = variance / np.maximum(variance + noise, 1e-6)
    return mean + weight * (image - mean)


def preprocess(image: np.ndarray, modality: str) -> np.ndarray:
    """Return the exact CHW tensor expected by a trained ANCHOR encoder.

    Input contracts: `s1` raw VV/VH in dB (2 bands), `s2` raw 12-band
    Sentinel-2, `optical` RGB (3 bands), `pan` single-band, and `ms`
    Gaofen 4-band multispectral.
    """
    arr = _to_chw(image)
    modality = modality.lower().strip()
    expected_raw = {"s1": 2, "s2": 12, "optical": 3, "pan": 1, "ms": 4}
    if modality not in expected_raw:
        raise ValueError(f"Unsupported modality: {modality}")
    # PNG/JPEG imagery is RGB display data. For demo use, derive a labelled
    # proxy representation; native .npy/GeoTIFF sensor arrays use the path below.
    if arr.shape[0] in {3, 4} and modality in {"s1", "s2", "ms"}:
        rgb = arr[:3]
        rgb = rgb / 255.0 if np.nanmax(rgb) > 1.0 else rgb
        red, green, blue = rgb[0:1], rgb[1:2], rgb[2:3]
        if modality == "s1":
            intensity = (red + green + blue) / 3.0
            texture = np.abs(intensity - uniform_filter(intensity, size=(1, 5, 5), mode="reflect"))
            ratio = texture / np.maximum(intensity, 1e-6)
            angle = np.arctan2(texture, np.maximum(intensity, 1e-6)) / (np.pi / 2.0)
            return _minmax_per_band(np.concatenate((intensity, texture, ratio, angle), axis=0)).astype(np.float32)
        nir_proxy = (red + green) / 2.0
        if modality == "ms":
            return _minmax_per_band(np.concatenate((red, green, blue, nir_proxy), axis=0)).astype(np.float32)
        arr = np.concatenate((blue, green, red, green, red, nir_proxy, green, nir_proxy, red, green, nir_proxy, blue), axis=0)

    if arr.shape[0] != expected_raw[modality]:
        raise ValueError(f"{modality} requires {expected_raw[modality]} raw channels, received {arr.shape[0]}.")

    if modality == "s1":
        linear = np.power(10.0, arr / 10.0)
        filtered = _lee_filter(linear)
        vv, vh = filtered[0:1], filtered[1:2]
        ratio = vh / np.maximum(vv, 1e-6)
        angle = np.arctan2(vh, np.maximum(vv, 1e-6)) / (np.pi / 2.0)
        return _minmax_per_band(np.concatenate((vv, vh, ratio, angle), axis=0)).astype(np.float32)
    if modality == "s2":
        normalized = _minmax_per_band(arr)
        # Standard Sentinel-2 ordering with B10 excluded: B04=3, B03=2, B08=7.
        green, red, nir = normalized[2:3], normalized[3:4], normalized[7:8]
        ndvi = (nir - red) / np.maximum(nir + red, 1e-6)
        ndwi = (green - nir) / np.maximum(green + nir, 1e-6)
        return np.concatenate((normalized, ndvi, ndwi), axis=0).astype(np.float32)
    if modality == "optical":
        return (arr / 255.0 if np.nanmax(arr) > 1.0 else arr).astype(np.float32)
    return _minmax_per_band(arr).astype(np.float32)

