# ANCHOR

## Cross-Modal Satellite Image Retrieval

ANCHOR is a physics-informed remote-sensing retrieval system for finding semantically related satellite imagery across sensors and modalities. It combines PyTorch encoders, sensor-aware preprocessing, FAISS vector search, modality routing, retrieval explanations, and a Streamlit interface.

The demo targets two independent datasets:

- **BEN-14K**: Sentinel-1 SAR, Sentinel-2 multispectral, and RGB optical views.
- **DSRSID**: Gaofen-1 panchromatic and multispectral views.

The system keeps dataset-specific embedding spaces because the datasets do not share paired ground truth. A unified gateway provides one application entry point while preserving valid retrieval semantics.

## Training snapshot

- **Encoders:** ResNet-18 backbones with modality-specific input channels and projection into a shared 512-dimensional, L2-normalized embedding space.
- **Objective:** InfoNCE contrastive loss for cross-modal alignment plus classification loss: BCE for BEN-14K multi-label targets and cross-entropy for DSRSID single-label targets.
- **BEN-14K preprocessing:** Sentinel-1 VV/VH data uses Lee filtering and dual-polarization M-Chi-style features; Sentinel-2 data adds NDVI and NDWI channels.
- **DSRSID preprocessing:** Panchromatic and multispectral pairs are standardized to the model input size used during training.
- **Optical V2:** The SAR and multispectral encoders were frozen while a third RGB optical encoder was aligned to the existing BEN-14K embedding space.
- **Deployment artifact:** Test-set embeddings and FAISS indexes are exported per modality for low-latency gallery search.

## Architecture

```mermaid
flowchart LR
		A[Sensor image or array] --> B[Preprocessing]
		B --> C[Modality router]
		C --> D[PyTorch encoder]
		D --> E[L2-normalized embedding]
		E --> F[FAISS index search]
		F --> G[Reranking and explanations]
		G --> H[Streamlit results]
		I[BEN-14K pipeline] -.-> C
		J[DSRSID pipeline] -.-> C
```

## Key capabilities

- Cross-modal and same-modal retrieval across SAR, optical, multispectral, and panchromatic imagery.
- Physics-informed preprocessing for SAR and multispectral inputs, including speckle handling and spectral indices.
- Automatic routing by dataset and sensor channel configuration.
- Exact cosine-similarity search using L2-normalized embeddings and FAISS `IndexFlatIP`.
- Human-readable result explanations with similarity, labels, and confidence information.
- Reproducible evaluation for BEN-14K F1@5/F1@10 and DSRSID precision/mAP metrics.
- Mock-data fallback for interface development when private model and gallery assets are unavailable.

## Reported test-set results

The following values are from the Colab training/evaluation run, not a promise of identical latency on every machine. BEN-14K uses multi-label F1 with Jaccard relevance threshold $0.5$ and recall capped at $k$; DSRSID uses exact-class precision and mAP.

| Dataset | Direction | Metric | Result | Mean latency |
| --- | --- | ---: | ---: | ---: |
| BEN-14K | SAR -> MS, $k=5$ | F1@5 | **0.6216** | 0.154 ms |
| BEN-14K | Optical -> MS, $k=5$ | F1@5 | **0.6660** | 0.169 ms |
| BEN-14K | Optical -> SAR, $k=5$ | F1@5 | **0.6145** | 0.173 ms |
| DSRSID | PAN -> MS, $k=5$ | P@5 / mAP | **0.9238 / 0.8779** | 0.112 ms |
| DSRSID | MS -> PAN, $k=5$ | P@5 / mAP | **0.9130 / 0.8765** | 0.123 ms |

Training checkpoints: BEN-14K V1 was trained for 18 epochs, the Optical V2 alignment for 9 epochs, and DSRSID for 14 epochs. The public repository excludes these checkpoints and the source imagery.

## Repository structure

```text
app.py                    Streamlit application
scripts/
	evaluate_retrieval.py   Metric generation from local exported galleries
	verify_system.py        Real-asset smoke test across supported routes
modules/                  Models, preprocessing, routing, search, and explanations
assets/                   Optional local demo metadata and protected runtime assets
requirements.txt          Python dependencies
```

Model weights, embeddings, FAISS indexes, and dataset imagery are intentionally excluded from Git because they may be large or license-restricted. The application falls back to mock data when those local assets are absent.

## Setup

```powershell
git clone https://github.com/kohesee/Anchor.git
cd Anchor
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Place permitted local checkpoints and exported galleries under the repository root using the paths expected by `modules/loader.py`. Do not commit them.

## Run the demo

```powershell
streamlit run app.py
```

Upload a supported image or sensor array, select its modality, choose one or more gallery modalities, and run a retrieval query.

## Verify and evaluate

With the private/local models and gallery assets available:

```powershell
python -m scripts.verify_system
python -m scripts.evaluate_retrieval
```

`verify_system.py` checks all supported BEN-14K and DSRSID retrieval routes. `evaluate_retrieval.py` regenerates the ignored `metrics.json` from exported embeddings and FAISS indexes. The supplied benchmark used test-set exports; local latency varies with hardware and index contents.

## Scope

BEN-14K and DSRSID are evaluated as separate trained pipelines because they do not provide cross-dataset paired labels. Physics re-ranking is implemented as an optional NDVI-consistency layer, but the reported benchmark excludes it where exported per-row NDVI metadata was unavailable. The public repository contains the application and evaluation code; restricted checkpoints, indexes, embeddings, and imagery remain local.
