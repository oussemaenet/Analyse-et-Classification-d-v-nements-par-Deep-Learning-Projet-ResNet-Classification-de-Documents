# Document Classification Engine — End-to-End Deep Learning Application

> Train a custom ResNet on the RVL-CDIP dataset, expose it through a FastAPI inference service, and let users classify scanned documents from a Streamlit web UI — all orchestrated with Docker Compose.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Lightning](https://img.shields.io/badge/PyTorch_Lightning-⚡-792EE5)
![FastAPI](https://img.shields.io/badge/FastAPI-0.104-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

---

## Context & Objective

Large organisations — banks, insurance companies, administrations — receive thousands of scanned documents every day (invoices, forms, letters, contracts, resumes). Routing them manually is slow and error-prone. A document classifier that can tag each incoming image with its type is the first step of every serious document-processing pipeline.

This project implements such a classifier end-to-end: dataset preparation, model design, training, REST API serving, and a web front-end — the same four stages you would ship in production.

The model is a **custom residual convolutional network** trained on the [RVL-CDIP dataset](https://huggingface.co/datasets/aharley/rvl_cdip) (400 000 grayscale document images, 16 classes). The architecture is written from scratch in PyTorch and wrapped in PyTorch Lightning for clean training loops.

## Tech Stack

| Layer | Technologies |
|---|---|
| Deep Learning | PyTorch 2.x, PyTorch Lightning, torchvision |
| Data | HuggingFace `datasets` (RVL-CDIP), Pillow, NumPy |
| API | FastAPI, Uvicorn, python-multipart |
| Web UI | Streamlit, Requests |
| Packaging | Docker, Docker Compose |
| Notebook | Jupyter, Matplotlib |

## Architecture

```
┌──────────────┐   upload image    ┌──────────────┐   POST /predict    ┌──────────────┐
│   Browser    │ ────────────────▶ │   Streamlit  │ ─────────────────▶ │   FastAPI    │
│   (user)     │                   │   webapp     │                    │   serving    │
│              │ ◀──────────────── │  (port 8081) │ ◀───────────────── │  (port 8080) │
└──────────────┘   document type   └──────────────┘   {"prediction"}   └──────┬───────┘
                                                                              │
                                                                              ▼
                                                                     ┌────────────────┐
                                                                     │ ResNet .ckpt   │
                                                                     │ (Lightning)    │
                                                                     └────────────────┘
```

<!-- TODO: replace the ASCII diagram above with a real PNG at docs/images/architecture.png -->

The two services share a bridge network (`serving_prod_net`) so the front-end reaches the API by container name.

## Project Structure

```
.
├── TrainResNet.ipynb            # Training notebook (PyTorch Lightning)
├── Rapport_deep.pdf             # Academic report (M2 project)
├── serving/                     # FastAPI inference service
│   ├── api.py
│   ├── ResNetClassifier.py      # LitJQOVResNetClassifier — custom ResNet
│   ├── Dockerfile
│   ├── docker-compose.yaml
│   └── requirements.txt
├── webapp/                      # Streamlit front-end
│   ├── api.py
│   ├── Dockerfile
│   ├── docker-compose.yaml
│   └── requirements.txt
├── extract/                     # 15 sample document images
├── results/
│   └── results.json             # Validation accuracies
└── README.md
```

## Model

The classifier is a custom CNN with optional residual connections:

- **Input:** 500 × 500 grayscale (padded with white), normalised to [0, 1]
- **Backbone:** 5 stages of convolutional blocks — `[1, 64, 7], [6, 64, 3], [8, 128, 3], [12, 256, 3], [6, 512, 3]` — with BatchNorm, ReLU, and strided downsampling between stages
- **Head:** global max-pool → flatten → linear → 16 logits
- **Loss:** cross-entropy; **Optimiser:** Adam
- **Residual variant** adds a skip connection every two blocks

### Results

From `results/results.json` (validation accuracy on RVL-CDIP):

| Variant | Epochs logged | Best val accuracy |
|---|---|---|
| Residual | 5 | **0.859** |
| Non-residual | 2 | 0.852 |

<!-- TODO: add confusion matrix and per-class accuracy at docs/images/confusion_matrix.png -->

## Installation & Setup

### Prerequisites

- Python 3.10+
- Docker Desktop (for the serving stack)
- A trained checkpoint at `artifacts/residual_best_model.ckpt` (produced by `TrainResNet.ipynb`)

### 1. Train (or re-train) the model

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r serving/requirements.txt jupyter
jupyter notebook TrainResNet.ipynb
```

The notebook downloads RVL-CDIP via HuggingFace `datasets`, trains the model, and saves a checkpoint to `artifacts/`.

### 2. Launch the serving stack

```bash
# 1. start the API on port 8080
cd serving
docker compose up --build

# 2. in another terminal, start the web UI on port 8081
cd ../webapp
docker compose up --build
```

Open http://localhost:8081 in a browser.

## Usage

### From the web UI

1. Open http://localhost:8081
2. Upload a scanned document (PNG, JPG)
3. Click **Predict** — the UI will display the detected document type (e.g. *invoice*, *resume*, *memo*)

<!-- TODO: add screenshot at docs/images/webapp_screenshot.png -->

### Directly against the API

```bash
curl -X POST "http://localhost:8080/predict" \
     -F "file=@extract/image_3.png"
```

Expected response:
```json
{ "filename": "image_3.png", "prediction": ["11"] }
```

Class mapping (`0` → letter, `1` → form, `2` → email, `3` → handwritten, `4` → advertisement, `5` → scientific report, `6` → scientific publication, `7` → specification, `8` → file folder, `9` → news article, `10` → budget, `11` → invoice, `12` → presentation, `13` → questionnaire, `14` → resume, `15` → memo).

## Roadmap

- [ ] Publish a pre-trained checkpoint as a GitHub release asset
- [ ] Add confusion matrix and per-class metrics to the README
- [ ] Expose `/healthz` and `/metrics` endpoints (Prometheus-ready)
- [ ] Replace Streamlit with a React front-end and add drag-and-drop
- [ ] Add a GitHub Actions workflow for lint + smoke tests
- [ ] Deploy a live demo (HuggingFace Spaces or a small GPU VM)

## Author

**Oussema ABDELMOULA** — Telecommunications Engineer (ENET'COM, Tunisia) + M2 Data Science (Université Claude Bernard Lyon 1). Based in Paris, France.

- LinkedIn: [oussema-abdelmoula](https://www.linkedin.com/in/oussema-abdelmoula/)
- GitHub: [@oussemaenet](https://github.com/oussemaenet)
- Website: [OussemaABDELMOULA.com](https://www.OussemaABDELMOULA.com)
- Email: oussema.abdelmoula@gmail.com

## License

Released under the MIT License — see the [`LICENSE`](./LICENSE) file for details.
