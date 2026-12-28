# ModelMind — A Model That Judges Other Models

**Course:** Artificial Intelligence (3rd Semester, BS Computer Science, Section 5M)  
**Group 3:** Muhammad Abdullah, M. Binya Amin, Abdul Mateen, Ali Hassan, Mudasar Ali

ModelMind is an end-to-end **Meta-ML Model Evaluator, Universal Model Runner, Code Auditor, and Chatbot Quality Reviewer**:
- **ModelMind-Light / Main / Extended:** Trained on 400+ practice models (tabular + text) to estimate accuracy from prediction behavior signs (`top_class_share`, `balance`, `conf_mean`, `conf_std`, `conf_low_share`, `entropy_mean`, `noise_stability`, `baseline_agreement`) with honest **Leave-One-Dataset-Out** error ranges (`+/- MAE`).
- **Mode A vs Mode B:** Computes **REAL** metrics (Accuracy, Precision, Recall, Macro F1, Confusion Matrix) when `true_label` is provided, alongside ModelMind's **ESTIMATE**; or **ESTIMATE +/- MAE** when labels are hidden.
- **Universal Model Runner (`src/model_runner.py` & `src/judge.py`):** Automatically loads saved `.pkl` / `.joblib` scikit-learn models (or optional HuggingFace text models) + test CSVs, runs inference + noisy perturbation checks, and outputs a full Report Card.
- **Code & Pipeline Auditor (`src/code_auditor.py`):** Statically scans `.py` / `.ipynb` files for data leakage (`fit_transform` before `train_test_split`), missing splits, missing `random_state`, imbalanced metric traps, and hardcoded secrets.
- **Non-Classification Quality Review (`src/quality_review.py`):** Evaluates Chatbots & Agentic AI on response consistency, answer length stability, out-of-scope refusal, confidence behavior, and speed — clearly labeled *"Quality review. This is NOT an accuracy score."*
- **NSL-KDD Lab:** Trains and evaluates a Random Forest intrusion detector on the bundled or uploaded NSL-KDD CSV, with binary or attack-family labels. Exports a holdout report, predictions, and a fitted `.joblib` model.
- **MINDY:** A general conversational chatbot for the app. It supports OpenAI, Google Gemini, and other providers with an OpenAI-compatible chat completions API. MINDY can use the current ModelMind session context. Without a key, its local assistant still answers ModelMind and NSL-KDD questions.

## NSL-KDD and MINDY

Open **NSL-KDD Lab** to train on the bundled `drop_models/NSL_KDD_Train.csv` or upload another NSL-KDD CSV. Choose binary attack detection or the five attack families, set the row limit and holdout size, and select **Train and evaluate**. The app shows accuracy, macro precision/recall/F1, a confusion matrix, per-class scores, and leading features. Download the Markdown report, test predictions CSV, or fitted model. The bundled file is the training split, so its default score comes from a reproducible holdout, not the separate KDDTest+ benchmark.

Open **MINDY** to chat about general topics or ask about ModelMind. With an AI provider configured, MINDY remembers the recent conversation for the current session and can explain the latest NSL-KDD evaluation. Chat messages are sent to the configured provider.

To enable general chat on Streamlit Community Cloud, open the app's **Manage app → Settings → Secrets** and add one provider configuration. OpenAI:

```toml
OPENAI_API_KEY = "your-openai-key"
MINDY_OPENAI_MODEL = "gpt-4o-mini"
```

Google Gemini:

```toml
GEMINI_API_KEY = "your-gemini-key"
GEMINI_MODEL = "gemini-2.5-flash"
```

Hugging Face Inference Providers with the open Qwen chat model:

```toml
HF_TOKEN = "your-hugging-face-token"
HF_MODEL = "Qwen/Qwen2.5-7B-Instruct"
```

This calls Hugging Face's hosted inference API; it does not download or fine-tune model weights on Streamlit. Inference availability depends on the Hugging Face account and selected model.

An OpenAI-compatible provider:

```toml
MINDY_API_KEY = "your-provider-key"
MINDY_BASE_URL = "https://your-provider.example/v1"
MINDY_MODEL = "your-chat-model"
```

If you configure more than one provider, choose it in the MINDY tab. To set the initial provider, add `MINDY_PROVIDER = "openai"`, `"gemini"`, `"huggingface"`, or `"compatible"`.

The key stays server-side in Streamlit Secrets. For local development, set the same values in `.streamlit/secrets.toml` or environment variables. Do not commit secrets to GitHub. OpenAI-compatible settings work with providers that implement the OpenAI chat completions API; providers with a different protocol need an adapter. If no key is set, MINDY continues to answer ModelMind and NSL-KDD questions locally.

## Quick Start

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Train ModelMind from scratch (Step 1 → 2 → 3):**
   ```bash
   python src/01_run_practice_models.py
   python src/02_make_signs.py
   python src/03_train_modelmind.py
   ```
3. **Run the Streamlit Web Dashboard:**
   ```bash
   streamlit run src/app.py
   ```
4. **Judge any model, CSV, code file, or chatbot Q&A via CLI:**
   ```bash
   python src/judge.py --csv classmates/template_predictions.csv --data-type text --n-classes 2
   python src/judge.py --model path/to/model.pkl --test-csv path/to/test.csv --data-type tabular --n-classes 3
   python src/judge.py --code path/to/script_or_project_folder
   python src/judge.py --qa path/to/chatbot_qa.csv
   ```
5. **Batch score all classmate files in `classmates/incoming/`:**
   ```bash
   python src/04_score_classmates.py
   ```
