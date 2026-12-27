# ModelMind — User Feature Guide & Help

## 1. Web Dashboard Tabs (`streamlit run src/app.py` → `http://localhost:8501`)

### Tab 1: Drop & Chat
- **Drag & Drop Zone:** Upload `.ipynb`, `.py`, `.csv`, or any of the **27 supported model formats** directly.
- **Folder Auto-Scanner:** Drop files into `drop_models/` or `classmates/incoming/` and click **Scan Folder** (or type `scan folder`).
- **Notebook Execution:** Enable **Execute `.ipynb` cells on analyze** to run notebook cells safely in a subprocess and extract printed scores.
- **Auto-Install Missing Packages:** Enable **Auto-install missing packages** so ModelMind automatically installs missing whitelisted PyPI dependencies via `pip`.
- **NL-to-Python AI Assistant:** Ask questions in normal English or Roman Urdu; expand **Edit & Run AI Python Code** under any answer to edit, run, or download the generated Python script.

### Tab 2: Judge Model (6 Modes)
1. **Predictions CSV (Classification):** Evaluates `predicted_label`, optional `confidence`, and optional `true_label` (Mode A = Real + Estimate; Mode B = Estimate ± MAE using `Light`, `Main`, or `Extended`).
2. **Any Model File (27 Formats) + Optional Test CSV:** Deep inspection (`.pb`, `.pt`, `.pth`, `.safetensors`, `.onnx`, `.gguf`, `.ggml`, `.h5`, `.hdf5`, `.keras`, `.tflite`, `.mlmodel`, `.mlpackage`, `.bin`, `.ckpt`, `.pkl`, `.pickle`, `.joblib`, `.trt`, `.engine`, `.pte`, `.caffemodel`, `.params`, `.mar`, `.pmml`, `.npy`, `.npz`) + live inference when a test CSV & runtime are present, plus one-click missing package installation.
3. **Image Model (`.pt`/`.h5`/`.pb`) + Image Folder:** Evaluates image classifiers on local folders (subfolders = true labels) with clean + blurred perturbation stability.
4. **HuggingFace Text Model + Test CSV:** Runs HuggingFace `text-classification` pipelines on text CSVs.
5. **Regression Predictions CSV:** Computes MAE, RMSE, R², prediction spread, IQR outlier share, strengths, weaknesses, and tips.
6. **Chatbot / Agentic Q&A CSV:** 5-point Quality Review (consistency, answer length stability, out-of-scope refusal, confidence behavior, response speed — clearly labeled *"Quality review. This is NOT an accuracy score."*).

### Tab 3: Code Audit
- Scans `.py` or `.ipynb` files (or pasted code) via Python AST for **Data Leakage** (`fit_transform` before `train_test_split`), missing splits, missing `random_state`/`stratify`, accuracy-only metric traps, convergence issues, and hardcoded secrets (`0–100` Code Score).

### Tab 4: Validation
- Displays ModelMind's verified Leave-One-Dataset-Out (LODO) MAE across 611 practice models (25 datasets) vs Dummy Baseline, Accuracy Histogram, Feature Importance, Calibration Gap, Estimate-vs-Real table, and Anonymous Leaderboard.

### Tab 5: Help
- Interactive in-app reference of all features, example prompts, CLI commands, and the 27-format capability table.

---

## 2. Example Natural Language Chat Prompts
- `show top 5 best models`
- `show top 3 weakest text models`
- `compare accuracy by algorithm for tabular vs text`
- `how accurate is modelmind and which signs matter most`
- `run sample_buggy_model.ipynb and tell me its flaws`
- `scan folder` | `weaknesses batao` | `improvements?`

---

## 3. CLI Reference (`src/judge.py`)
```bash
python src/judge.py --ask "show top 3 weakest text models"
python src/judge.py --csv examples/sample_fake_news_predictions.csv --data-type text --n-classes 2
python src/judge.py --model examples/sample_trained_model.pkl --test-csv examples/sample_test_data.csv
python src/judge.py --model drop_models/saved_model.pb
python src/judge.py --ipynb examples/sample_buggy_model.ipynb --run --auto-install
python src/judge.py --qa examples/sample_chatbot_qa.csv
python src/judge.py --scan-folder --run
python src/judge.py --check-deps .onnx
```
