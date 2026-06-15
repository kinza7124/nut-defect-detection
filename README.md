# Synthetic Dataset Generator (nuts/bolts defect POC)

This repository contains a script to generate a synthetic dataset for a
classification POC (GOOD vs DEFECTIVE) for nuts/bolts in a controlled
manufacturing environment.

Files added:

- `generate_synthetic_dataset.py` — main script to create augmented dataset.
- `requirements.txt` — Python dependencies.

Assumptions:

- Source images are placed in `dataset/good/` and `dataset/bad/` (one or more images each).
- Object centered on white background; fixed camera.

Quick start:

1. Create a virtual environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate   # or .venv\Scripts\activate on Windows
pip install -r requirements.txt
```

2. Place your source images (the two images you currently have) in:

```
dataset/good/
dataset/bad/
```

3. Run the generator:

```bash
python generate_synthetic_dataset.py
```

Outputs:

The script will create the following structure under `dataset/`:

```
dataset/
├── train/
│   ├── good/
│   └── bad/
├── valid/
│   ├── good/
│   └── bad/
└── test/
    ├── good/
    └── bad/
```

Each folder will contain the generated images for that split and class. The
script logs progress and prints dataset statistics at the end.

Notes & next steps:

- This is a POC — tune augmentations and targets as needed.
- For Raspberry Pi deployment, consider converting models to TensorFlow Lite
  or PyTorch Mobile after training.
