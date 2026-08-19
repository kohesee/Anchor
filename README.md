# ANCHOR

## Cross-Modal Satellite Image Retrieval

ANCHOR is a physics-informed remote-sensing retrieval system for finding semantically related satellite imagery across sensors and modalities. It combines PyTorch encoders, sensor-aware preprocessing, FAISS vector search, modality routing, retrieval explanations, and a Streamlit interface.

The demo targets two independent datasets:

- **BEN-14K**: Sentinel-1 SAR, Sentinel-2 multispectral, and RGB optical views.
- **DSRSID**: Gaofen-1 panchromatic and multispectral views.

The system keeps dataset-specific embedding spaces because the datasets do not share paired ground truth. A unified gateway provides one application entry point while preserving valid retrieval semantics.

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

`verify_system.py` checks all supported BEN-14K and DSRSID retrieval routes. `evaluate_retrieval.py` regenerates the ignored `metrics.json` from exported embeddings and FAISS indexes.

## Scope

BEN-14K and DSRSID are evaluated as separate trained pipelines because they do not provide cross-dataset paired labels. The public repository contains the application and evaluation code; restricted checkpoints, indexes, embeddings, and imagery remain local.
