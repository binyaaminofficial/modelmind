"""
ModelMind NL2Code AI Engine ("The Brain")
A trainable Natural-Language-to-Python engine that:
  1. Trains a TF-IDF (word + character n-gram) + LogisticRegression Intent Brain
     on human English & Roman Urdu phrasing.
  2. Extracts slots/entities from normal human words (filenames, algorithms,
     data types, top-N counts, metrics, execution flags).
  3. Synthesizes clean, transparent Python code tailored to the request.
  4. Safely executes the generated Python code to fetch live model details,
     scores, strengths, weaknesses, code audits, and comparisons.
"""

from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline

from model_formats import ALL_MODEL_EXTENSIONS

ROOT = Path(__file__).resolve().parent.parent
BRAIN_PATH = ROOT / "outputs" / "models" / "nl2code_brain.pkl"

# Training corpus: (natural human phrase, intent_label)
NL_INTENT_SAMPLES = [
    # 1. inspect_summary — ModelMind overall performance, LODO MAE, cutoffs, feature importance
    ("how accurate is modelmind", "inspect_summary"),
    ("show modelmind training summary and scores", "inspect_summary"),
    ("what is the leave one dataset out error", "inspect_summary"),
    ("compare light main and extended versions", "inspect_summary"),
    ("which signs matter most in modelmind", "inspect_summary"),
    ("show feature importance and cutoffs", "inspect_summary"),
    ("modelmind ki accuracy aur error range kya hai", "inspect_summary"),
    ("konsa version sabse best hai light main ya extended", "inspect_summary"),
    ("show dummy baseline comparison", "inspect_summary"),
    ("what are the good average weak cutoffs", "inspect_summary"),
    ("how many practice models were trained", "inspect_summary"),
    ("tell me modelmind calibration gap by algorithm", "inspect_summary"),

    # 2. query_practice_models — Filter/rank/inspect the 611 practice models (tabular/text/algo/top-N)
    ("show top 5 best models", "query_practice_models"),
    ("list the weakest models and their accuracy", "query_practice_models"),
    ("compare accuracy by algorithm", "query_practice_models"),
    ("which algorithm performs best on text datasets", "query_practice_models"),
    ("show average accuracy for tabular vs text models", "query_practice_models"),
    ("find all weak models with accuracy below 0.6", "query_practice_models"),
    ("top 10 highest scoring practice models dikhao", "query_practice_models"),
    ("sabse kamzor models konse hain aur kyun", "query_practice_models"),
    ("random forest aur logistic regression ka comparison karo", "query_practice_models"),
    ("show worst performing datasets", "query_practice_models"),
    ("get details of text models performance", "query_practice_models"),
    ("how did decision tree perform compared to svm", "query_practice_models"),

    # 3. scan_and_evaluate_folder — Scan drop_models/ and classmates/incoming/
    ("scan the folder and analyze all models", "scan_and_evaluate_folder"),
    ("check all files in drop_models folder", "scan_and_evaluate_folder"),
    ("run every model i put in the folder", "scan_and_evaluate_folder"),
    ("analyze all dropped files and give full details", "scan_and_evaluate_folder"),
    ("folder mein jo models hain unko check karo", "scan_and_evaluate_folder"),
    ("drop_models ko scan kar ke scores aur flaws batao", "scan_and_evaluate_folder"),
    ("test all classmate models in incoming folder", "scan_and_evaluate_folder"),
    ("run all notebooks and models in drop_models", "scan_and_evaluate_folder"),
    ("what files are in the folder right now", "scan_and_evaluate_folder"),
    ("evaluate everything in the workspace folders", "scan_and_evaluate_folder"),

    # 4. run_and_analyze_ipynb — Understand & run a specific .ipynb notebook
    ("understand and run this ipynb notebook", "run_and_analyze_ipynb"),
    ("execute the jupyter notebook and get accuracy", "run_and_analyze_ipynb"),
    ("check my ipynb file for bugs and data leakage", "run_and_analyze_ipynb"),
    ("read sample_buggy_model.ipynb and tell me its flaws", "run_and_analyze_ipynb"),
    ("notebook ko chalao aur uski accuracy nikalo", "run_and_analyze_ipynb"),
    ("ipynb model mein kya kamiyan aur khubiyan hain", "run_and_analyze_ipynb"),
    ("run the notebook and extract metrics", "run_and_analyze_ipynb"),
    ("explain what this jupyter notebook is doing", "run_and_analyze_ipynb"),
    ("find errors and improvements in this ipynb", "run_and_analyze_ipynb"),
    ("analyze notebook code and output", "run_and_analyze_ipynb"),

    # 5. run_saved_model — Run a saved .pkl / .joblib model on a test CSV
    ("run this pkl model on test csv", "run_saved_model"),
    ("load saved model and predict on test data", "run_saved_model"),
    ("test sample_trained_model.pkl on sample_test_data.csv", "run_saved_model"),
    ("run external joblib model by default and judge it", "run_saved_model"),
    ("mera pkl model chala kar accuracy aur report card do", "run_saved_model"),
    ("evaluate saved classification model with test dataset", "run_saved_model"),
    ("run model file and show strengths and weaknesses", "run_saved_model"),
    ("predict using pkl file and estimate accuracy", "run_saved_model"),

    # 6. judge_prediction_csv — Evaluate a predictions CSV (Mode A / Mode B)
    ("judge this predictions csv file", "judge_prediction_csv"),
    ("score sample_fake_news_predictions.csv", "judge_prediction_csv"),
    ("estimate accuracy from model predictions csv", "judge_prediction_csv"),
    ("check strengths weaknesses and tips from csv predictions", "judge_prediction_csv"),
    ("csv file se model ki accuracy aur verdict batao", "judge_prediction_csv"),
    ("compare estimated accuracy vs real accuracy from csv", "judge_prediction_csv"),
    ("evaluate classmate prediction output csv", "judge_prediction_csv"),
    ("check if predictions csv is overconfident or balanced", "judge_prediction_csv"),

    # 7. audit_python_code — Audit .py script or folder for coding flaws & leakage
    ("audit python code for data leakage and bugs", "audit_python_code"),
    ("check code quality score of my python script", "audit_python_code"),
    ("find coding mistakes and fixes in script", "audit_python_code"),
    ("python code ki coding check karo aur improvements batao", "audit_python_code"),
    ("inspect code for missing train test split or random state", "audit_python_code"),
    ("check src folder code quality", "audit_python_code"),
    ("review ml pipeline code for flaws", "audit_python_code"),
    ("is there any data leakage in this py file", "audit_python_code"),

    # 8. quality_review_chatbot — Evaluate Chatbot / Agentic Q&A CSV
    ("review chatbot quality from qa csv", "quality_review_chatbot"),
    ("check chatbot response consistency and out of scope handling", "quality_review_chatbot"),
    ("evaluate sample_chatbot_qa.csv", "quality_review_chatbot"),
    ("chatbot ki speed aur consistency check karo", "quality_review_chatbot"),
    ("test agentic ai answers for stability", "quality_review_chatbot"),
    ("does the chatbot refuse off topic questions properly", "quality_review_chatbot"),
    ("run non classification quality review", "quality_review_chatbot"),
    ("check answer length stability of chatbot", "quality_review_chatbot"),

    # 9. compare_and_leaderboard — Rank/compare evaluated models or generate report cards
    ("compare all evaluated models and show leaderboard", "compare_and_leaderboard"),
    ("which model is on top right now", "compare_and_leaderboard"),
    ("score all classmates and make report cards", "compare_and_leaderboard"),
    ("sab models ka comparison aur ranking dikhao", "compare_and_leaderboard"),
    ("show estimate vs real table for classmates", "compare_and_leaderboard"),
    ("who has the highest score among all groups", "compare_and_leaderboard"),
]


def build_brain_pipeline() -> Pipeline:
    """Create a hybrid word + character n-gram TF-IDF + LogisticRegression classifier."""
    features = FeatureUnion(
        [
            ("word", TfidfVectorizer(ngram_range=(1, 2), lowercase=True, sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=True, sublinear_tf=True)),
        ]
    )
    return Pipeline(
        [
            ("features", features),
            ("clf", LogisticRegression(max_iter=1000, C=3.0, random_state=42)),
        ]
    )


def train_nl2code_brain(save_path: Path | None = None) -> dict:
    """Train and evaluate the NL2Code Intent Brain; saves bundle to disk."""
    texts = [t for t, _ in NL_INTENT_SAMPLES]
    labels = [y for _, y in NL_INTENT_SAMPLES]

    X_tr, X_te, y_tr, y_te = train_test_split(
        texts, labels, test_size=0.22, random_state=42, stratify=labels
    )
    eval_pipe = build_brain_pipeline().fit(X_tr, y_tr)
    y_pred = eval_pipe.predict(X_te)
    test_acc = float(accuracy_score(y_te, y_pred))
    test_f1 = float(f1_score(y_te, y_pred, average="macro", zero_division=0))

    full_pipe = build_brain_pipeline().fit(texts, labels)
    target_path = Path(save_path) if save_path else BRAIN_PATH
    target_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "pipeline": full_pipe,
        "intents": sorted(set(labels)),
        "n_samples": len(texts),
        "holdout_accuracy": test_acc,
        "holdout_f1_macro": test_f1,
    }
    joblib.dump(bundle, target_path)
    return bundle


def load_nl2code_brain(brain_path: Path | None = None) -> dict:
    p = Path(brain_path) if brain_path else BRAIN_PATH
    if not p.exists():
        return train_nl2code_brain(p)
    return joblib.load(p)


def extract_slots(query: str, root_dir: Path) -> dict:
    """Extract filenames, numbers, data types, algorithms, and flags from human text."""
    low = query.lower()

    ext_pattern = "|".join(e.lstrip(".") for e in ALL_MODEL_EXTENSIONS)
    mentioned_files = re.findall(rf"[\w\-.\\/]+\.(?:ipynb|py|csv|{ext_pattern})", query, flags=re.IGNORECASE)
    resolved_files = []
    search_dirs = [root_dir, root_dir / "drop_models", root_dir / "examples", root_dir / "classmates" / "incoming", root_dir / "src"]
    for mf in mentioned_files:
        cand = Path(mf)
        if cand.exists():
            resolved_files.append(str(cand.resolve()))
            continue
        for sd in search_dirs:
            p = sd / Path(mf).name
            if p.exists():
                resolved_files.append(str(p.resolve()))
                break

    # Extract top-N integer
    m_num = re.search(r"\b(?:top|bottom|first|last|best|worst)\s+(\d+)\b", low)
    top_n = int(m_num.group(1)) if m_num else 5
    top_n = max(1, min(top_n, 25))

    # Detect data_type filter
    data_type = None
    if "text" in low or "nlp" in low or "fake news" in low or "sentiment" in low:
        data_type = "text"
    elif "tabular" in low or "number" in low:
        data_type = "tabular"

    # Detect sort order
    ascending = any(w in low for w in ("weak", "worst", "lowest", "kamzor", "bottom", "kharab"))
    execute_flag = any(w in low for w in ("run", "execute", "chalao", "chala", "test"))

    # Detect threshold (e.g. "below 0.7")
    m_thresh = re.search(r"\b(?:below|under|less than|above|over|greater than)\s+(0?\.\d+|\d+%)", low)
    threshold = None
    if m_thresh:
        raw_t = m_thresh.group(1)
        threshold = float(raw_t[:-1]) / 100.0 if raw_t.endswith("%") else float(raw_t)

    return {
        "files": resolved_files,
        "mentioned_names": mentioned_files,
        "top_n": top_n,
        "data_type": data_type,
        "ascending": ascending,
        "execute": execute_flag,
        "threshold": threshold,
    }


def translate_to_python(query: str, root_dir: str | Path = ROOT, brain_path: Path | None = None) -> dict:
    """
    Use the trained NL2Code Brain + Slot Extractor to synthesize runnable Python code
    from normal human language.
    """
    root = Path(root_dir).resolve()
    bundle = load_nl2code_brain(brain_path)
    pipe = bundle["pipeline"]

    probs = pipe.predict_proba([query])[0]
    classes = pipe.classes_
    best_idx = int(np.argmax(probs))
    intent = str(classes[best_idx])
    confidence = float(probs[best_idx])
    slots = extract_slots(query, root)

    # Smart override if user explicitly passed a specific file extension in query
    exts = [Path(f).suffix.lower() for f in slots["files"]]
    if ".ipynb" in exts:
        intent = "run_and_analyze_ipynb"
    elif ".py" in exts:
        intent = "audit_python_code"
    elif any(e in ALL_MODEL_EXTENSIONS for e in exts):
        intent = "run_saved_model"
    elif ".csv" in exts and intent not in ("quality_review_chatbot", "judge_prediction_csv", "run_saved_model"):
        if "qa" in " ".join(slots["files"]).lower() or "chat" in query.lower():
            intent = "quality_review_chatbot"
        else:
            intent = "judge_prediction_csv"

    code = _synthesize_python_for_intent(intent, slots, root, query)
    return {
        "query": query,
        "intent": intent,
        "confidence": round(confidence, 4),
        "slots": slots,
        "python_code": code,
    }


def _synthesize_python_for_intent(intent: str, slots: dict, root: Path, query: str) -> str:
    root_repr = repr(str(root))
    src_repr = repr(str(root / "src"))

    header = (
        "import json, sys\n"
        "from pathlib import Path\n"
        "import pandas as pd\n"
        f"ROOT = Path({root_repr})\n"
        f"sys.path.insert(0, {src_repr})\n\n"
    )

    if intent == "inspect_summary":
        return header + (
            "summary = json.loads((ROOT / 'outputs' / 'training_summary.json').read_text(encoding='utf-8'))\n"
            "print(f\"Practice Models: {summary['n_practice_models']} across {summary['n_datasets']} datasets\")\n"
            "print(f\"Cut-offs: Weak <= {summary['cutoffs']['weak_max']:.3f} < Average <= {summary['cutoffs']['average_max']:.3f} < Good\")\n"
            "print('\\n=== ModelMind Versions (Leave-One-Dataset-Out MAE vs Dummy) ===')\n"
            "for ver, m in summary['versions'].items():\n"
            "    by_t = m['lodo_mae_by_data_type']\n"
            "    clf = m['classifier_holdout']\n"
            "    print(f\"- {ver.upper():8s} | LODO MAE={m['lodo_mae']:.4f} (tabular={by_t.get('tabular', 0):.4f}, text={by_t.get('text', 0):.4f}) | Dummy={m['dummy_baseline_mae']:.4f} | Clf Acc={clf['accuracy']:.1%}, F1={clf['f1_macro']:.3f}\")\n"
            "print('\\n=== Top Behavioral Signs (Main) ===')\n"
            "for k, v in sorted(summary['versions']['main']['feature_importances'].items(), key=lambda x: x[1], reverse=True):\n"
            "    print(f'  {k}: {v:.3f}')\n"
            "print('\\n=== Calibration Gap by Algorithm (>0 = Over-confident) ===')\n"
            "for k, v in sorted(summary['calibration']['by_algo'].items(), key=lambda x: x[1], reverse=True):\n"
            "    print(f'  {k:12s}: {v:+.4f}')\n"
        )

    if intent == "query_practice_models":
        dt_filter = f"df = df[df['data_type'] == {repr(slots['data_type'])}]\n" if slots["data_type"] else ""
        thresh_filter = (
            f"df = df[df['accuracy'] <= {slots['threshold']}]\n"
            if slots["threshold"] is not None and slots["ascending"]
            else (f"df = df[df['accuracy'] >= {slots['threshold']}]\n" if slots["threshold"] is not None else "")
        )
        asc_val = repr(bool(slots["ascending"]))
        top_n = int(slots["top_n"])
        rank_title = "Weakest" if slots["ascending"] else "Top"
        return header + (
            "df = pd.read_csv(ROOT / 'outputs' / 'practice_results.csv')\n"
            + dt_filter
            + thresh_filter
            + f"print(f'Matching practice models: {{len(df)}}')\n"
            "print('\\n=== Average Accuracy & F1 by Algorithm ===')\n"
            "print(df.groupby(['data_type', 'algo'])[['accuracy', 'f1', 'noise_stability']].mean().round(3).to_string())\n"
            f"print('\\n=== {rank_title} {top_n} Models ===')\n"
            f"ranked = df.sort_values('accuracy', ascending={asc_val}).head({top_n})\n"
            "print(ranked[['model_id', 'dataset', 'data_type', 'algo', 'accuracy', 'f1']].to_string(index=False))\n"
        )

    if intent == "scan_and_evaluate_folder":
        exec_flag = repr(bool(slots["execute"]))
        return header + (
            "from chatbot_agent import ModelMindChatbot\n"
            "bot = ModelMindChatbot(ROOT)\n"
            "files = bot.scan_folders()\n"
            "print(f'Found {len(files)} file(s) in drop_models/ and classmates/incoming/:')\n"
            "for f in files:\n"
            "    print('\\n' + '=' * 50)\n"
            f"    res = bot.analyze_file(f, execute_code={exec_flag})\n"
            "    print(bot.format_analysis_reply(res))\n"
        )

    if intent == "run_and_analyze_ipynb":
        nb_file = next((f for f in slots["files"] if f.lower().endswith(".ipynb")), None)
        if nb_file is None:
            fallback_list = list((root / "drop_models").glob("*.ipynb")) + list((root / "examples").glob("*.ipynb"))
            nb_file = str(fallback_list[0]) if fallback_list else ""
        if not nb_file:
            return header + "print('No .ipynb notebook found. Drop an .ipynb file into drop_models/ or mention its filename.')\n"
        exec_fn = "run_ipynb" if slots["execute"] or "run" in query.lower() or "chalao" in query.lower() else "understand_ipynb"
        return header + (
            f"from ipynb_analyzer import {exec_fn}\n"
            "from chatbot_agent import ModelMindChatbot\n"
            f"res = {exec_fn}(Path({repr(nb_file)}))\n"
            "bot = ModelMindChatbot(ROOT)\n"
            f"print(bot.format_analysis_reply({{'type': 'ipynb', 'file': Path({repr(nb_file)}).name, 'data': res}}))\n"
        )

    if intent == "run_saved_model":
        model_exts = ALL_MODEL_EXTENSIONS
        pkl_file = next((f for f in slots["files"] if f.lower().endswith(model_exts)), None)
        csv_file = next((f for f in slots["files"] if f.lower().endswith(".csv")), None)
        if pkl_file is None:
            cands = []
            for pat in [f"*{e}" for e in model_exts]:
                cands.extend((root / "drop_models").glob(pat))
                cands.extend((root / "examples").glob(pat))
            pkl_file = str(cands[0]) if cands else ""
        if csv_file is None and pkl_file:
            p_dir = Path(pkl_file).parent
            cands = [c for c in p_dir.glob("*.csv") if "test" in c.stem.lower()] or list(p_dir.glob("*.csv"))
            csv_file = str(cands[0]) if cands else ""
        if not pkl_file:
            return header + "print('No model file found. Drop any of the 27 model formats into drop_models/ or pass its filename.')\n"
        dtype = slots["data_type"] or "tabular"
        if not csv_file:
            return header + (
                "from model_runner import audit_any_submission\n"
                "res = audit_any_submission(\n"
                "    models_dir=ROOT / 'outputs' / 'models',\n"
                f"    sklearn_model_path={repr(pkl_file)},\n"
                f"    group_name=Path({repr(pkl_file)}).stem,\n"
                ")\n"
                "print(res['markdown'])\n"
            )
        return header + (
            "from model_runner import audit_any_submission\n"
            f"test_df = pd.read_csv({repr(csv_file)})\n"
            "n_cls = int(test_df['true_label'].nunique()) if 'true_label' in test_df.columns else 2\n"
            "res = audit_any_submission(\n"
            "    models_dir=ROOT / 'outputs' / 'models',\n"
            f"    sklearn_model_path={repr(pkl_file)},\n"
            f"    test_csv={repr(csv_file)},\n"
            f"    data_type={repr(dtype)},\n"
            "    n_classes=max(2, n_cls),\n"
            f"    group_name=Path({repr(pkl_file)}).stem,\n"
            ")\n"
            "print(res['markdown'])\n"
        )

    if intent == "judge_prediction_csv":
        csv_file = next((f for f in slots["files"] if f.lower().endswith(".csv")), None)
        if csv_file is None:
            cands = list((root / "drop_models").glob("*.csv")) + list((root / "examples").glob("*predictions*.csv"))
            csv_file = str(cands[0]) if cands else str(root / "classmates" / "template_predictions.csv")
        dtype = slots["data_type"] or ("text" if "news" in csv_file.lower() or "text" in csv_file.lower() else "tabular")
        return header + (
            "from model_runner import audit_any_submission\n"
            f"df = pd.read_csv({repr(csv_file)})\n"
            "n_cls = int(df['predicted_label'].nunique()) if 'predicted_label' in df.columns else 2\n"
            "res = audit_any_submission(\n"
            "    models_dir=ROOT / 'outputs' / 'models',\n"
            f"    prediction_csv={repr(csv_file)},\n"
            f"    data_type={repr(dtype)},\n"
            "    n_classes=max(2, n_cls),\n"
            f"    group_name=Path({repr(csv_file)}).stem,\n"
            ")\n"
            "print(res['markdown'])\n"
        )

    if intent == "audit_python_code":
        target = next((f for f in slots["files"] if f.lower().endswith((".py", ".ipynb"))), None)
        if target is None:
            cands = list((root / "drop_models").glob("*.py")) + list((root / "drop_models").glob("*.ipynb"))
            target = str(cands[0]) if cands else str(root / "src")
        return header + (
            "from code_auditor import audit_path\n"
            f"res = audit_path(Path({repr(target)}))\n"
            "print(f\"Code Quality Score: {res['code_score']}/100 | File: {res['file']}\")\n"
            "print('Strengths:', res['strengths'])\n"
            "print('Weaknesses:', res['weaknesses'])\n"
            "print('Fixes:', res['tips'])\n"
        )

    if intent == "quality_review_chatbot":
        qa_file = next((f for f in slots["files"] if f.lower().endswith(".csv")), None)
        if qa_file is None:
            qa_file = str(root / "examples" / "sample_chatbot_qa.csv")
        return header + (
            "from quality_review import run_quality_review\n"
            f"qr = run_quality_review(pd.read_csv({repr(qa_file)}))\n"
            "print(json.dumps(qr, indent=2))\n"
        )

    # compare_and_leaderboard
    return header + (
        "from chatbot_agent import ModelMindChatbot\n"
        "lb = ROOT / 'classmates' / 'anonymous_leaderboard.csv'\n"
        "if lb.exists():\n"
        "    print('=== Anonymous Leaderboard ===')\n"
        "    print(pd.read_csv(lb).to_string(index=False))\n"
        "else:\n"
        "    bot = ModelMindChatbot(ROOT)\n"
        "    files = bot.scan_folders()\n"
        "    print(f'Scanning {len(files)} workspace file(s) for comparison:')\n"
        "    for f in files:\n"
        "        print(bot.format_analysis_reply(bot.analyze_file(f, execute_code=False)))\n"
    )


def execute_generated_python(code: str, root_dir: str | Path = ROOT, timeout_sec: int = 35) -> dict:
    """Safely execute the synthesized Python code in a subprocess and capture output."""
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tmp:
        tmp.write(code)
        tmp_path = Path(tmp.name)

    t0 = time.time()
    try:
        proc = subprocess.run(
            [sys.executable, str(tmp_path)],
            cwd=str(root_dir),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        elapsed = round(time.time() - t0, 2)
        return {
            "success": proc.returncode == 0,
            "stdout": proc.stdout.strip()[:4500],
            "stderr": proc.stderr.strip()[:1500],
            "elapsed_sec": elapsed,
        }
    except subprocess.TimeoutExpired:
        return {
            "success": False,
            "stdout": "",
            "stderr": f"Generated Python execution timed out after {timeout_sec}s.",
            "elapsed_sec": round(time.time() - t0, 2),
        }
    finally:
        tmp_path.unlink(missing_ok=True)


def ask_engine(query: str, root_dir: str | Path = ROOT, execute: bool = True) -> dict:
    """Full pipeline: Natural Language -> Trained AI Brain -> Python Code -> Live Model Details."""
    plan = translate_to_python(query, root_dir=root_dir)
    if execute:
        exec_res = execute_generated_python(plan["python_code"], root_dir=root_dir)
        plan.update(exec_res)
    return plan
