# Hybrid Industrial Defect Detection Using Machine Learning and CUDA-Accelerated Parallel Computing

## Quick start
Linux/macOS: `bash run.sh`. Windows: `run.bat`. Then open http://127.0.0.1:5000. Status and limits: `FINAL_STATUS.md`.

DINO features with seven anomaly scorers and an ensemble, a CPU/CUDA statistical detector, and normalized score fusion.

## Install (Python 3.10+)
    python -m venv .venv
    .venv\Scripts\activate        # Linux/macOS: source .venv/bin/activate
    pip install -r requirements.txt

For GPU use of DINO, install the CUDA build of torch and torchvision (see pytorch.org). DINO code and weights download on first use.

## Datasets (not included)
- Bottle, Leather (MVTec AD): `data/<name>/{train/good, test/<type>, ground_truth/<type>}`
- Cashew, Capsules, Candle (VisA): `data/<name>/Data/...` plus `data/split_csv/1cls.csv`

## Compile C++ and CUDA
    python cuda/build.py

Needs g++ (Linux) or MSVC `cl` (Windows), and `nvcc` for the GPU library. On Windows use the "x64 Native Tools Command Prompt". Without compilers the NumPy fallback is used.

## Run
    python -m backend.cli train bottle              # add --stat-only to skip DINO
    python -m backend.cli evaluate bottle           # results/bottle_metrics.csv
    python -m backend.app                           # http://127.0.0.1:5000
    python scripts/benchmark.py path/to/image.png   # results/benchmark_local.csv
    jupyter notebook notebooks/Hybrid_Defect_Detection.ipynb

## Test
    python tests/test_backend.py
    python tests/test_integration.py

Tests use synthetic images and a stand-in feature extractor. They check software behaviour, not accuracy.

## Metrics
Image and pixel AUROC and AP, precision, recall, accuracy, false alarm rate. Thresholds come from held-out normal images only.

## Provenance and limits
- `results/preserved/` come from the original code.
- The Python ML code and most C++/CUDA code here are reconstructions.
- DINO, `gpu.cu` and real datasets have not been run on this version. No hybrid results exist.
- Model files are pickles: load only ones you made.
