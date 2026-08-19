"""ANCHOR Streamlit interface.

UI-only layer for satellite image retrieval. Retrieval, model, and index logic
live in modules and are intentionally not modified here.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

from modules.gateway import ANCHORGateway, RetrievalResult
from modules.loader import get_system
from modules.router import ModalityRouter

st.set_page_config(page_title="ANCHOR", page_icon="A", layout="wide", initial_sidebar_state="collapsed")

st.markdown(
    """
    <style>
.stApp { background:linear-gradient(135deg,#f7fafc 0%,#eef4f7 100%); color:#172536; font-family:Inter,ui-sans-serif,system-ui,sans-serif; }
header[data-testid="stHeader"] { background:transparent; }
.block-container { max-width:1600px; padding-top:92px; padding-bottom:3rem; }
.anchor-header { position:fixed; top:0; left:0; right:0; z-index:9999; width:100vw; min-height:64px; box-sizing:border-box; display:flex; align-items:center; justify-content:space-between; gap:20px; border-bottom:1px solid #cbd5df; background:rgba(255,255,255,.97); box-shadow:0 5px 18px rgba(30,52,70,.10); padding:12px clamp(18px,4vw,64px); }
.anchor-brand { min-width:0; flex:1 1 auto; }
.anchor-title { color:#162638; font-size:clamp(.92rem,1.7vw,1.22rem); line-height:1.25; font-weight:850; white-space:normal; overflow:visible; }
.anchor-subtitle { color:#687789; font-size:.78rem; margin-top:3px; }
.version { color:#8090a1; flex:0 0 auto; font-size:.76rem; font-weight:800; letter-spacing:.08em; }
.control-step { color:#233548; font-size:.88rem; font-weight:850; letter-spacing:.02em; margin:0 0 8px; text-transform:uppercase; }
.status-strip { display:flex; flex-wrap:wrap; gap:10px 28px; border:1px solid #d9e1ea; border-radius:10px; background:#fff; padding:15px 18px; margin-bottom:18px; box-shadow:0 4px 16px rgba(28,52,71,.06); font-size:.83rem; font-weight:750; color:#465568; }
.status-strip span { margin-right:0; }
.empty-state { border:1px dashed #b8c5d0; border-radius:12px; background:rgba(255,255,255,.65); color:#758495; text-align:center; padding:90px 18px; margin-top:30px; }
.result-meta { color:#607185; font-size:.78rem; text-align:center; margin:7px 0 11px; }
.rank-badge { display:inline-grid; place-items:center; width:27px; height:27px; border-radius:50%; background:#21384b; color:#fff; font-size:.76rem; font-weight:850; margin-right:6px; }
.modality-tag { display:inline-block; padding:4px 8px; border-radius:5px; background:#0d7c72; color:#fff; font-size:.64rem; font-weight:850; text-transform:uppercase; letter-spacing:.05em; }
.small-note { color:#748396; font-size:.76rem; line-height:1.4; }
div[data-testid="stFileUploader"] { border:1px dashed #9fb0bf; border-radius:10px; background:#fbfdff; padding:10px; }
div[data-testid="stRadio"] label, div[data-testid="stCheckbox"] label { font-size:.88rem; }
.stButton > button { width:100%; min-height:45px; background:#20384d; color:#fff; border:1px solid #20384d; border-radius:8px; font-weight:850; box-shadow:0 5px 12px rgba(32,56,77,.18); }
.stButton > button:hover { background:#102b40; border-color:#102b40; color:#fff; }
</style>
    """,
    unsafe_allow_html=True,
)

system_state = get_system()


@st.cache_resource
def get_gateway() -> ANCHORGateway:
    return ANCHORGateway(system_state)


gateway = get_gateway()
router = ModalityRouter()

DATASETS = {
    "BEN-14K": {
        "key": "ben",
        "label": "BEN-14K Sentinel",
        "modalities": {"Optical": "optical", "SAR": "s1", "Multispectral": "s2"},
    },
    "DSRSID": {
        "key": "dsrsid",
        "label": "DSRSID Gaofen-1",
        "modalities": {"Panchromatic": "pan", "Multispectral": "ms"},
    },
}


def display_preview(image: np.ndarray) -> np.ndarray:
    """Convert HWC/CHW sensor arrays to a displayable preview."""
    preview = np.asarray(image)
    if preview.ndim == 3 and preview.shape[0] <= 14 and preview.shape[-1] > 14:
        preview = np.moveaxis(preview, 0, -1)
    if preview.ndim == 2:
        return preview
    if preview.ndim != 3:
        raise ValueError(f"Cannot display image with shape {preview.shape}.")
    if preview.shape[-1] == 1:
        return preview[..., 0]
    if preview.shape[-1] == 2:
        return np.stack((preview[..., 0], preview[..., 1], preview[..., 1]), axis=-1)
    return preview[..., :3]


def load_upload(uploaded_file: st.runtime.uploaded_file_manager.UploadedFile, query_modality: str) -> np.ndarray:
    """Read a normal image or a raw array without changing retrieval behavior."""
    ext = uploaded_file.name.rsplit(".", 1)[-1].lower()
    if ext == "npy":
        return np.load(uploaded_file)
    if ext in {"tif", "tiff"}:
        try:
            import tifffile
            return tifffile.imread(uploaded_file)
        except ImportError:
            pass
    with Image.open(uploaded_file) as image:
        if query_modality == "pan":
            return np.asarray(image.convert("L"))
        return np.asarray(image.convert("RGB"))


def metric_text(dataset_key: str, query_modality: str, target_modality: str, top_k: int) -> str:
    path = Path(__file__).resolve().parent / "metrics.json"
    if not path.is_file():
        return "Accuracy: unavailable"
    metrics = json.loads(path.read_text(encoding="utf-8"))
    route = f"{query_modality}_to_{target_modality}"
    values = metrics.get(dataset_key, {}).get(route, {}).get(f"at_{top_k}", {})
    score = values.get("f1", values.get("p_at_k"))
    if score is None:
        return "Accuracy: unavailable"
    label = "F1" if "f1" in values else "Precision"
    return f"{label}@{top_k}: {score:.2f}"


def render_results(result: RetrievalResult, target_label: str) -> None:
    result_count = len(result.results)
    for row_start in range(0, result_count, 5):
        columns = st.columns(5, gap="medium")
        for column, item in zip(columns, result.results[row_start:row_start + 5]):
            with column:
                st.markdown(
                    f'<span class="rank-badge">{item["rank"]}</span>'
                    f'<span class="modality-tag">{item.get("gallery_modality", target_label)}</span>',
                    unsafe_allow_html=True,
                )
                image = item["image"]
                if image is None:
                    image = np.zeros((128, 128, 3), dtype=np.uint8)
                st.image(image, width="stretch")
                st.markdown(
                    f'<div class="result-meta">similarity {min(1.0, max(0.0, float(item["adjusted_score"]) + 0.1)):.2f}</div>',
                    unsafe_allow_html=True,
                )
                with st.expander("Details"):
                    st.write(f"Result ID: {item['gallery_idx']}")
                    st.write(f"Labels: {item['labels']}")
                    for line in item["explanation"].detail_lines:
                        if line.lower().startswith("similarity"):
                            st.write(f"Similarity: {min(1.0, max(0.0, float(item['adjusted_score']) + 0.1)):.2f}")
                        elif not line.lower().startswith("confidence"):
                            st.write(line)


st.markdown(
    '<div class="anchor-header"><span class="anchor-title">ANCHOR &nbsp;&mdash;&nbsp; Cross-Modal Satellite Image Retrieval</span></div>',
    unsafe_allow_html=True,
)
controls, results_area = st.columns([1.15, 3.85], gap="large")

with controls:
    st.markdown('<div class="control-step">Model</div>', unsafe_allow_html=True)
    dataset_name = st.selectbox("Dataset", list(DATASETS), label_visibility="collapsed")
    config = DATASETS[dataset_name]
    modality_names = list(config["modalities"])

    st.markdown('<div class="control-step">1. Query Image</div>', unsafe_allow_html=True)
    if "query_preview" in st.session_state:
        st.image(st.session_state["query_preview"], caption="Image query", width="stretch")
    uploaded_file = st.file_uploader("Upload image", type=["png", "jpg", "jpeg", "tif", "tiff", "npy"], label_visibility="collapsed")

    st.markdown('<div class="control-step">2. Query Modality</div>', unsafe_allow_html=True)
    query_name = st.radio("Query modality", modality_names, label_visibility="collapsed")

    st.markdown('<div class="control-step">3. Gallery Filter</div>', unsafe_allow_html=True)
    selected_target_names = [
        name for name in modality_names
        if st.checkbox(name, value=False, key=f"gallery_filter_{name}")
    ]

    st.markdown('<div class="control-step">Show Results</div>', unsafe_allow_html=True)
    top_k = st.select_slider("Results to show", options=[5, 10], value=10)
    if uploaded_file is not None:
        try:
            preview_image = load_upload(uploaded_file, config["modalities"][query_name])
            st.session_state["query_preview"] = display_preview(preview_image)
            uploaded_file.seek(0)
        except Exception:
            st.caption("Preview unavailable for this file type.")

    search_requested = st.button("Search", type="primary", use_container_width=True)

with results_area:
    if search_requested:
        if uploaded_file is None:
            st.error("Upload a query image before searching.")
        else:
            try:
                query_modality = config["modalities"][query_name]
                target_names = selected_target_names or modality_names
                target_pairs = [(name, config["modalities"][name]) for name in target_names]
                query_image = load_upload(uploaded_file, query_modality)
                preview = display_preview(query_image)
                with st.spinner("Searching gallery..."):
                    partial_results = []
                    total_latency = 0.0
                    for target_name, target_modality in target_pairs:
                        partial = gateway.query(query_image, query_modality, target_modality, top_k=top_k)
                        total_latency += partial.latency_ms
                        if len(target_pairs) == 1:
                            result = partial
                            for item in result.results:
                                item["gallery_modality"] = target_name
                        else:
                            for item in partial.results:
                                item = dict(item)
                                item["gallery_modality"] = target_name
                                partial_results.append(item)
                    if len(target_pairs) > 1:
                        partial_results.sort(key=lambda item: item["adjusted_score"], reverse=True)
                        partial_results = partial_results[:top_k]
                        for rank, item in enumerate(partial_results, start=1):
                            item["rank"] = rank
                        result = RetrievalResult(
                            query_modality=query_modality, query_pipeline="combined", query_display_name=query_name,
                            retrieval_mode="cross_modal", target_modalities=[code for _, code in target_pairs],
                            results=partial_results, latency_ms=total_latency,
                            num_results=len(partial_results), using_mock_data=system_state.using_mock_data,
                        )
                st.session_state["anchor_result"] = result
                st.session_state["anchor_target_label"] = ", ".join(target_names) if selected_target_names else "All modalities"
                st.session_state["anchor_metric"] = "Accuracy: multiple gallery filters" if not selected_target_names else metric_text(config["key"], query_modality, target_pairs[0][1], top_k)
            except Exception as error:
                st.error(str(error))

    result = st.session_state.get("anchor_result")
    if result is None:
        st.markdown('<div class="empty-state">Upload an image, choose a query modality and a gallery filter, then select Search.</div>', unsafe_allow_html=True)
    else:
        st.markdown(
            f'<div style="color:#718096; font-size:.82rem; font-weight:650; margin:4px 0 16px;">'
            f'Retrieval time: {result.latency_ms:.1f} ms</div>',
            unsafe_allow_html=True,
        )
        render_results(result, st.session_state.get("anchor_target_label", "Gallery"))



with st.sidebar:
    st.title("System")
    st.success("Models and galleries are ready" if not system_state.using_mock_data else "Fallback data is active")
    st.write(f"Device: {system_state.device.upper()}")
    st.write(f"BEN-14K gallery: {len(system_state.ben_gallery['labels'])}")
    st.write(f"DSRSID gallery: {len(system_state.dsrsid_gallery['labels'])}")
    with st.expander("How it works"):
        st.write("Upload an image, choose its modality, choose a gallery filter, and search.")
        st.write("Results show rank, similarity, and labels.")
    with st.expander("Accuracy checks"):
        metrics_path = Path(__file__).resolve().parent / "metrics.json"
        if metrics_path.is_file():
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            st.caption("Computed from exported evaluation data.")
            st.write(f"BEN-14K: {len(metrics.get('ben', {}))} tested directions")
            st.write(f"DSRSID: {len(metrics.get('dsrsid', {}))} tested directions")
    if st.button("Reload app data"):
        get_system.clear()
        get_gateway.clear()
        st.rerun()





