# Nut Defect Detection — POC

Simple Proof-of-Concept for classifying nuts as GOOD or DEFECTIVE using
MobileNetV3 and a Streamlit demo. Focused on readability and rapid prototyping.

Project layout:

```
nut_defect_detection/
├── dataset/            # expected train/val/test subfolders (ImageFolder layout)
├── outputs/            # saved models, plots, metrics
├── src/
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   └── utils.py
├── app.py              # Streamlit demo
├── requirements.txt
└── README.md
```

Quick start

1. Create venv and install dependencies:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

2. Prepare dataset in `dataset/` with `train/`, `val/`, `test/` subfolders and
   two class folders (e.g. `good/` and `bad/`) inside each.

3. Train:

```powershell
python src/train.py --data-dir ./dataset --output-dir ./outputs --epochs 6 --batch-size 16
```

4. Evaluate:

```powershell
python src/evaluate.py --data-dir ./dataset --weights ./outputs/best_model.pth --output ./outputs
```

5. Predict single image:

```powershell
python src/predict.py --weights ./outputs/best_model.pth --image path/to/image.jpg
```

6. Run Streamlit demo:

```powershell
streamlit run app.py
```

Notes
- This is a POC — tune hyperparameters and dataset augmentation for production.
- For Raspberry Pi deployment, consider converting the trained model to TorchScript
  or a quantized TFLite model.
