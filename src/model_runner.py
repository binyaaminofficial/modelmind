"""
ModelMind Universal Model Runner & Report Card Generator
Allows running:
  1. Saved scikit-learn models (.pkl / .joblib) on a test CSV automatically
  2. External HuggingFace / PyTorch / Keras models (when optional libs are installed)
  3. Prediction CSVs directly (Light, Main, or Extended, Mode A or Mode B)
  4. Python code / project folders (via code_auditor.py)
  5. Non-classification Chatbot / Agentic Q&A CSVs (via quality_review.py)
"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score

from code_auditor import audit_path
from dependency_manager import ensure_format_ready
from model_formats import ALL_MODEL_EXTENSIONS, inspect_model_file, run_tflite_tabular_model
from quality_review import run_quality_review
from signs import make_diagnostics, make_extra_signs, make_light_signs, make_signs


def load_modelmind_versions(models_dir: str | Path) -> dict:
    models_dir = Path(models_dir)
    versions = {}
    for v in ("light", "main", "extended"):
        p = models_dir / f"mm_{v}.pkl"
        if p.exists():
            versions[v] = joblib.load(p)
    if not versions:
        raise FileNotFoundError(
            f"No trained ModelMind models found in {models_dir}. Run `python src/03_train_modelmind.py` first."
        )
    return versions


def _make_noisy_copy(df_X: pd.DataFrame, data_type: str, seed: int = 42) -> pd.DataFrame:
    """Create a slightly perturbed copy of test inputs for Level 2 noise_stability."""
    rng = np.random.default_rng(seed)
    noisy = df_X.copy()
    if data_type == "text":
        text_col = noisy.columns[0]
        def drop_words(s):
            words = str(s).split()
            if len(words) <= 3:
                return str(s)
            keep = [w for w in words if rng.random() > 0.10]
            return " ".join(keep) if keep else words[0]
        noisy[text_col] = noisy[text_col].apply(drop_words)
    else:
        for col in noisy.columns:
            if pd.api.types.is_numeric_dtype(noisy[col]):
                std = float(noisy[col].std())
                if std > 0 and not np.isnan(std):
                    noisy[col] = noisy[col].astype(float) + rng.normal(0.0, 0.05 * std, size=len(noisy))
    return noisy


def run_saved_sklearn_model(
    model_path: str | Path,
    test_csv_path: str | Path,
    target_col: str | None = None,
    data_type: str = "tabular",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load any saved .pkl/.joblib sklearn model or Pipeline, run it on test_csv_path,
    and return (pred_df, noisy_pred_df, X_features_df).
    """
    model = joblib.load(model_path)
    test_df = pd.read_csv(test_csv_path)

    true_labels = None
    if target_col and target_col in test_df.columns:
        true_labels = test_df[target_col]
        X_test = test_df.drop(columns=[target_col])
    elif "true_label" in test_df.columns:
        true_labels = test_df["true_label"]
        X_test = test_df.drop(columns=["true_label"])
    elif "target" in test_df.columns:
        true_labels = test_df["target"]
        X_test = test_df.drop(columns=["target"])
    else:
        X_test = test_df

    if "id" in X_test.columns:
        ids = X_test["id"].values
        X_infer = X_test.drop(columns=["id"])
    else:
        ids = np.arange(1, len(X_test) + 1)
        X_infer = X_test

    # Match expected feature names if model exposes feature_names_in_
    if hasattr(model, "feature_names_in_"):
        expected = list(model.feature_names_in_)
        missing = [c for c in expected if c not in X_infer.columns]
        if missing:
            raise ValueError(f"Test CSV is missing model feature column(s): {missing}")
        X_infer = X_infer[expected]

    X_input_clean = X_infer.iloc[:, 0].fillna("").astype(str) if data_type == "text" and X_infer.shape[1] == 1 else X_infer
    preds = model.predict(X_input_clean)

    conf = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_input_clean)
        conf = proba.max(axis=1)

    pred_df = pd.DataFrame({"id": ids, "predicted_label": preds})
    if conf is not None:
        pred_df["confidence"] = conf
    if true_labels is not None:
        pred_df["true_label"] = true_labels.values
    if data_type == "text":
        pred_df["input"] = X_infer.iloc[:, 0].astype(str).values

    # Perturbed run for Extended Level 2 signs
    X_noisy_df = _make_noisy_copy(X_infer, data_type=data_type)
    X_noisy_in = X_noisy_df.iloc[:, 0].fillna("").astype(str) if data_type == "text" and X_noisy_df.shape[1] == 1 else X_noisy_df
    noisy_preds = model.predict(X_noisy_in)
    noisy_df = pd.DataFrame({"id": ids, "predicted_label": noisy_preds})

    return pred_df, noisy_df, X_infer


def run_huggingface_text_model(
    model_id_or_dir: str,
    test_csv_path: str | Path,
    text_col: str | None = None,
    target_col: str | None = None,
    max_rows: int = 100,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Optional adapter to run a HuggingFace Transformers text-classification model by default.
    Requires `transformers` and `torch` to be installed.
    """
    try:
        from transformers import pipeline
    except ImportError as exc:
        raise ImportError(
            "Running HuggingFace models directly requires `transformers` and `torch`. "
            "Install them (`pip install transformers torch`) or export predictions to CSV."
        ) from exc

    test_df = pd.read_csv(test_csv_path).head(max_rows)
    if text_col is None:
        str_cols = [c for c in test_df.columns if c not in {"id", "true_label", "target"} and test_df[c].dtype == object]
        if not str_cols:
            raise ValueError("Could not infer text column in test CSV; pass text_col explicitly.")
        text_col = str_cols[0]

    clf = pipeline("text-classification", model=model_id_or_dir, truncation=True)
    texts = test_df[text_col].fillna("").astype(str).tolist()
    outputs = clf(texts)
    ids = test_df["id"].values if "id" in test_df.columns else np.arange(1, len(test_df) + 1)

    pred_df = pd.DataFrame(
        {
            "id": ids,
            "predicted_label": [o["label"] for o in outputs],
            "confidence": [float(o["score"]) for o in outputs],
            "input": texts,
        }
    )
    tcol = target_col or ("true_label" if "true_label" in test_df.columns else ("target" if "target" in test_df.columns else None))
    if tcol and tcol in test_df.columns:
        pred_df["true_label"] = test_df[tcol].values

    noisy_df_raw = _make_noisy_copy(pd.DataFrame({"text": texts}), data_type="text")
    noisy_outputs = clf(noisy_df_raw["text"].tolist())
    noisy_df = pd.DataFrame({"id": ids, "predicted_label": [o["label"] for o in noisy_outputs]})
    return pred_df, noisy_df


def run_image_classification_model(
    model_path: str | Path,
    image_folder: str | Path,
    class_names: list[str] | None = None,
    img_size: tuple[int, int] = (224, 224),
    max_images: int = 100,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Universal adapter for Image Classification models (.pt/.pth TorchScript or .h5/.keras)
    on a folder of images (supports subfolder-per-class for automatic Mode A true_label!).
    Requires `pillow` and either `torch`/`torchvision` or `tensorflow`.
    """
    img_root = Path(image_folder)
    if not img_root.exists():
        raise FileNotFoundError(f"Image folder not found: {img_root}")

    img_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    image_files = sorted(p for p in img_root.rglob("*") if p.is_file() and p.suffix.lower() in img_exts)[:max_images]
    if not image_files:
        raise ValueError(f"No image files found in {img_root}")

    try:
        from PIL import Image, ImageFilter
    except ImportError as exc:
        raise ImportError("Image classification requires `pillow` (`pip install pillow`).") from exc

    # Infer true_label if images are organized in class subfolders
    has_subfolders = any(p.parent != img_root for p in image_files)
    true_labels = [p.parent.name for p in image_files] if has_subfolders else None
    if class_names is None and has_subfolders:
        class_names = sorted({p.parent.name for p in image_files})

    mpath = Path(model_path)
    ext = mpath.suffix.lower()

    def _predict_batch(pil_images):
        if ext in (".pt", ".pth"):
            try:
                import torch
                import torchvision.transforms as T
            except ImportError as exc:
                raise ImportError("Running `.pt`/`.pth` image models requires `torch` and `torchvision`.") from exc
            model = torch.jit.load(str(mpath), map_location="cpu")
            model.eval()
            tfm = T.Compose([T.Resize(img_size), T.ToTensor()])
            batch = torch.stack([tfm(im.convert("RGB")) for im in pil_images])
            with torch.no_grad():
                logits = model(batch)
                probs = torch.softmax(logits, dim=1).numpy()
            return probs
        if ext in (".h5", ".hdf5", ".keras"):
            try:
                import tensorflow as tf
            except ImportError as exc:
                raise ImportError("Running `.h5`/`.keras` models requires `tensorflow`.") from exc
            model = tf.keras.models.load_model(str(mpath))
            arr = np.stack([np.asarray(im.convert("RGB").resize(img_size), dtype=np.float32) / 255.0 for im in pil_images])
            probs = model.predict(arr, verbose=0)
            return np.asarray(probs)
        if ext == ".pb":
            try:
                import tensorflow as tf
            except ImportError as exc:
                raise ImportError("Running `.pb` SavedModel requires `tensorflow`.") from exc
            if not (mpath.parent / "variables").is_dir():
                raise ValueError(
                    "Missing `variables/` folder next to `saved_model.pb`. TensorFlow SavedModel requires both `saved_model.pb` and `variables/` in the same directory."
                )
            loaded = tf.saved_model.load(str(mpath.parent))
            fn = loaded.signatures["serving_default"]
            in_spec = list(fn.structured_input_signature[1].values())[0]
            h = int(in_spec.shape[1] or img_size[0]) if len(in_spec.shape) >= 3 else img_size[0]
            w = int(in_spec.shape[2] or img_size[1]) if len(in_spec.shape) >= 3 else img_size[1]
            arr = np.stack([np.asarray(im.convert("RGB").resize((w, h)), dtype=np.float32) / 255.0 for im in pil_images])
            out_dict = fn(tf.constant(arr))
            logits = list(out_dict.values())[0].numpy()
            exp_l = np.exp(logits - logits.max(axis=1, keepdims=True))
            return exp_l / exp_l.sum(axis=1, keepdims=True)
        raise ValueError(f"Unsupported image model extension: {ext}. Use .pt/.pth, .h5/.hdf5/.keras, or SavedModel .pb.")

    clean_imgs = [Image.open(p) for p in image_files]
    noisy_imgs = [im.filter(ImageFilter.GaussianBlur(radius=0.8)) for im in clean_imgs]

    clean_probs = _predict_batch(clean_imgs)
    noisy_probs = _predict_batch(noisy_imgs)

    pred_idx = clean_probs.argmax(axis=1)
    noisy_idx = noisy_probs.argmax(axis=1)
    lbl_map = (lambda i: class_names[i] if class_names and i < len(class_names) else str(i))

    ids = [p.name for p in image_files]
    pred_df = pd.DataFrame(
        {
            "id": ids,
            "predicted_label": [lbl_map(int(i)) for i in pred_idx],
            "confidence": clean_probs.max(axis=1),
        }
    )
    if true_labels is not None:
        pred_df["true_label"] = true_labels
    noisy_df = pd.DataFrame({"id": ids, "predicted_label": [lbl_map(int(i)) for i in noisy_idx]})
    return pred_df, noisy_df


def run_onnx_tabular_model(
    model_path: str | Path,
    test_csv_path: str | Path,
    target_col: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Universal adapter for ONNX (.onnx) models on tabular test CSVs.
    Requires `onnxruntime`.
    """
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise ImportError("Running `.onnx` models requires `onnxruntime` (`pip install onnxruntime`).") from exc

    test_df = pd.read_csv(test_csv_path)
    true_labels = None
    for cand in ([target_col] if target_col else []) + ["true_label", "target", "y"]:
        if cand and cand in test_df.columns:
            true_labels = test_df[cand]
            test_df = test_df.drop(columns=[cand])
            break

    ids = test_df["id"].values if "id" in test_df.columns else np.arange(1, len(test_df) + 1)
    X_infer = test_df.drop(columns=["id"]) if "id" in test_df.columns else test_df
    X_num = X_infer.select_dtypes(include=[np.number]).fillna(0.0).astype(np.float32)

    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    outputs = sess.run(None, {input_name: X_num.values})

    raw_out = outputs[0]
    if raw_out.ndim == 2 and raw_out.shape[1] > 1:
        preds = raw_out.argmax(axis=1)
        # Softmax if not already probabilities
        exp_o = np.exp(raw_out - raw_out.max(axis=1, keepdims=True))
        probs = exp_o / exp_o.sum(axis=1, keepdims=True)
        conf = probs.max(axis=1)
    else:
        preds = np.asarray(raw_out).ravel()
        conf = None
        if len(outputs) > 1 and isinstance(outputs[1], list) and outputs[1] and isinstance(outputs[1][0], dict):
            conf = np.array([max(d.values()) for d in outputs[1]], dtype=float)

    pred_df = pd.DataFrame({"id": ids, "predicted_label": preds})
    if conf is not None:
        pred_df["confidence"] = conf
    if true_labels is not None:
        pred_df["true_label"] = true_labels.values

    X_noisy = _make_noisy_copy(X_num, data_type="tabular").astype(np.float32)
    noisy_out = sess.run(None, {input_name: X_noisy.values})[0]
    noisy_preds = noisy_out.argmax(axis=1) if (noisy_out.ndim == 2 and noisy_out.shape[1] > 1) else np.asarray(noisy_out).ravel()
    noisy_df = pd.DataFrame({"id": ids, "predicted_label": noisy_preds})
    return pred_df, noisy_df, X_num


def run_tabular_torch_or_keras_model(
    model_path: str | Path,
    test_csv_path: str | Path,
    target_col: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Run a PyTorch TorchScript (.pt/.pth) or Keras (.h5/.keras) model on a numeric tabular CSV.
    """
    test_df = pd.read_csv(test_csv_path)
    true_labels = None
    for cand in ([target_col] if target_col else []) + ["true_label", "target", "y"]:
        if cand and cand in test_df.columns:
            true_labels = test_df[cand]
            test_df = test_df.drop(columns=[cand])
            break

    ids = test_df["id"].values if "id" in test_df.columns else np.arange(1, len(test_df) + 1)
    X_infer = test_df.drop(columns=["id"]) if "id" in test_df.columns else test_df
    X_num = X_infer.select_dtypes(include=[np.number]).fillna(0.0).astype(np.float32)

    mpath = Path(model_path)
    ext = mpath.suffix.lower()

    def _infer(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        if ext in (".pt", ".pth"):
            try:
                import torch
            except ImportError as exc:
                raise ImportError("Running `.pt`/`.pth` models requires `torch` (`pip install torch`).") from exc
            model = torch.jit.load(str(mpath), map_location="cpu")
            model.eval()
            with torch.no_grad():
                out = model(torch.from_numpy(arr)).numpy()
        elif ext in (".h5", ".hdf5", ".keras"):
            try:
                import tensorflow as tf
            except ImportError as exc:
                raise ImportError("Running `.h5`/`.keras` models requires `tensorflow`.") from exc
            model = tf.keras.models.load_model(str(mpath))
            out = np.asarray(model.predict(arr, verbose=0))
        else:
            raise ValueError(f"Unsupported neural model extension: {ext}")

        if out.ndim == 2 and out.shape[1] > 1:
            exp_o = np.exp(out - out.max(axis=1, keepdims=True))
            probs = exp_o / exp_o.sum(axis=1, keepdims=True)
            return probs.argmax(axis=1), probs.max(axis=1)
        flat = out.ravel()
        if np.all((flat >= 0.0) & (flat <= 1.0)):
            preds = (flat >= 0.5).astype(int)
            conf = np.where(preds == 1, flat, 1.0 - flat)
            return preds, conf
        return flat, None

    preds, conf = _infer(X_num.values)
    X_noisy = _make_noisy_copy(X_num, data_type="tabular").astype(np.float32)
    noisy_preds, _ = _infer(X_noisy.values)

    pred_df = pd.DataFrame({"id": ids, "predicted_label": preds})
    if conf is not None:
        pred_df["confidence"] = conf
    if true_labels is not None:
        pred_df["true_label"] = true_labels.values
    noisy_df = pd.DataFrame({"id": ids, "predicted_label": noisy_preds})
    return pred_df, noisy_df, X_num


def evaluate_regression_predictions(
    df: pd.DataFrame,
    group_name: str = "Regression Model",
    project_name: str = "Regression Task",
) -> dict:
    """
    Evaluate continuous Regression predictions (`predicted_value` or `predicted_label`).
    Computes REAL MAE, RMSE, R2 if `true_value`/`true_label` is present; otherwise
    analyzes prediction spread, outliers, and stability.
    """
    pred_col = "predicted_value" if "predicted_value" in df.columns else "predicted_label"
    preds = pd.to_numeric(df[pred_col], errors="coerce").dropna().values
    if len(preds) == 0:
        raise ValueError("No numeric predictions found for regression evaluation.")

    true_col = next((c for c in ("true_value", "true_label", "target") if c in df.columns), None)
    real_metrics = None
    if true_col is not None:
        y_true = pd.to_numeric(df[true_col], errors="coerce").values
        mask = ~np.isnan(y_true) & ~np.isnan(pd.to_numeric(df[pred_col], errors="coerce").values)
        yt = y_true[mask]
        yp = pd.to_numeric(df[pred_col], errors="coerce").values[mask]
        if len(yt) > 1:
            mae = float(np.mean(np.abs(yt - yp)))
            rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
            ss_res = float(np.sum((yt - yp) ** 2))
            ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
            r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0
            real_metrics = {"mae": mae, "rmse": rmse, "r2": r2}

    std_p = float(np.std(preds))
    q1, q3 = float(np.percentile(preds, 25)), float(np.percentile(preds, 75))
    iqr = q3 - q1
    outlier_share = float(np.mean((preds < q1 - 1.5 * iqr) | (preds > q3 + 1.5 * iqr))) if iqr > 0 else 0.0

    strengths, weaknesses, tips = [], [], []
    if std_p > 1e-6:
        strengths.append(f"Predictions vary naturally (std={std_p:.3f}, range [{preds.min():.2f}, {preds.max():.2f}]).")
    else:
        weaknesses.append("Constant predictions (near-zero variance): model is predicting the same number for everything.")
        tips.append("Check feature scaling, learning rate, or underfitting.")

    if outlier_share <= 0.05:
        strengths.append(f"Low prediction outlier rate ({outlier_share:.1%}).")
    else:
        weaknesses.append(f"High extreme-value rate ({outlier_share:.1%} IQR outliers).")
        tips.append("Check for unscaled extreme features or use Huber/Ridge regularization.")

    if real_metrics:
        if real_metrics["r2"] >= 0.75:
            strengths.append(f"Strong regression fit (R2={real_metrics['r2']:.3f}, MAE={real_metrics['mae']:.3f}).")
        elif real_metrics["r2"] < 0.30:
            weaknesses.append(f"Weak regression fit (R2={real_metrics['r2']:.3f}, RMSE={real_metrics['rmse']:.3f}).")
            tips.append("Try non-linear tree ensembles (RandomForestRegressor / GradientBoostingRegressor) or feature engineering.")

    return {
        "group_name": group_name,
        "project_name": project_name,
        "task_type": "regression",
        "n_rows": int(len(preds)),
        "pred_mean": float(np.mean(preds)),
        "pred_std": std_p,
        "outlier_share": outlier_share,
        "real_metrics": real_metrics,
        "strengths": strengths or ["Regression predictions completed cleanly."],
        "weaknesses": weaknesses or ["No major regression distribution flaws detected."],
        "tips": tips or ["Monitor residuals on unseen hold-out data."],
    }


def evaluate_predictions(
    df: pd.DataFrame,
    versions: dict,
    data_type: str,
    n_classes: int,
    df_noisy: pd.DataFrame | None = None,
    X_features=None,
    group_name: str = "Submitted Model",
    project_name: str = "Classification Model",
) -> dict:
    """
    Score a prediction DataFrame using ModelMind (Light / Main / Extended)
    and compute Mode A real metrics if `true_label` is present.
    """
    if "predicted_label" not in df.columns:
        raise ValueError("Column 'predicted_label' is missing from predictions CSV.")

    has_conf = "confidence" in df.columns and df["confidence"].notna().any()
    can_extended = (
        df_noisy is not None
        and has_conf
        and "extended" in versions
        and (X_features is not None or "input" in df.columns)
    )

    if can_extended:
        version = "extended"
        signs = {
            **make_signs(df, n_classes, data_type),
            **make_extra_signs(df, df_noisy, data_type, X_features=X_features),
        }
    elif has_conf and "main" in versions:
        version = "main"
        signs = make_signs(df, n_classes, data_type)
    else:
        version = "light"
        signs = make_light_signs(df, n_classes, data_type)

    bundle = versions[version]
    row = pd.DataFrame([signs])[bundle["cols"]]
    est_acc = float(np.clip(bundle["reg"].predict(row)[0], 0.0, 1.0))
    verdict = str(bundle["clf"].predict(row)[0])

    # Choose data-type-specific MAE if available, else overall MAE
    mae = float(bundle.get(f"{data_type}_mae") or bundle["mae"])

    mode = "Mode B (ESTIMATE only)"
    real_metrics = None
    real_acc = None
    if "true_label" in df.columns and df["true_label"].notna().all():
        mode = "Mode A (REAL + ESTIMATE)"
        y_true = df["true_label"].astype(str)
        y_pred = df["predicted_label"].astype(str)
        real_acc = float(accuracy_score(y_true, y_pred))
        labels_sorted = sorted(set(y_true) | set(y_pred))
        real_metrics = {
            "accuracy": real_acc,
            "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
            "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
            "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
            "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels_sorted).tolist(),
            "labels": labels_sorted,
            "per_class_report": classification_report(y_true, y_pred, zero_division=0, output_dict=True),
        }

    diag = make_diagnostics(signs, real_accuracy=real_acc, df=df)

    # Top contributing signs from regressor feature importances
    fi = bundle.get("feature_importances", {})
    top_signs = sorted(fi.items(), key=lambda x: x[1], reverse=True)[:4]

    return {
        "group_name": group_name,
        "project_name": project_name,
        "mode": mode,
        "modelmind_version": version,
        "data_type": data_type,
        "n_classes": int(n_classes),
        "n_rows": int(len(df)),
        "estimated_accuracy": est_acc,
        "mae_margin": mae,
        "estimate_range": [max(0.0, est_acc - mae), min(1.0, est_acc + mae)],
        "verdict": verdict,
        "real_metrics": real_metrics,
        "signs": signs,
        "top_influential_signs": top_signs,
        "strengths": diag["strengths"],
        "weaknesses": diag["weaknesses"],
        "tips": diag["tips"],
        "calibration_gap": diag["calibration_gap"],
        "honesty_note": f"Estimates can be off by about {mae:.1%} on average (domain shift may increase error). This is not an official grade.",
    }


def format_report_card_markdown(report: dict, code_audit: dict | None = None) -> str:
    """Format a complete, readable Markdown Report Card for a group or external model."""
    lines = [
        f"# ModelMind Report Card — {report['group_name']}",
        f"**Project:** {report['project_name']}  ",
        f"**Mode:** `{report['mode']}` | **Version:** `ModelMind-{report['modelmind_version'].capitalize()}` | **Type:** `{report['data_type']}` ({report['n_classes']} classes, {report['n_rows']} rows)",
        "",
        "## 1. Scores & Verdict",
        f"- **ESTIMATED Accuracy:** `{report['estimated_accuracy']:.1%}` (range: `{report['estimate_range'][0]:.1%}` to `{report['estimate_range'][1]:.1%}`, +/- `{report['mae_margin']:.1%}`)",
        f"- **Verdict:** **{report['verdict']}**",
    ]
    if report["real_metrics"]:
        rm = report["real_metrics"]
        err = abs(report["estimated_accuracy"] - rm["accuracy"])
        lines.extend(
            [
                f"- **REAL Accuracy (Mode A):** `{rm['accuracy']:.1%}` (Estimate error: `{err:.1%}`)",
                f"- **REAL Precision / Recall / Macro F1:** `{rm['precision_macro']:.1%}` / `{rm['recall_macro']:.1%}` / `{rm['f1_macro']:.1%}`",
            ]
        )

    lines.extend(["", "## 2. Strong Points (خوبیاں)"])
    for s in report["strengths"]:
        lines.append(f"- {s}")

    lines.extend(["", "## 3. Weak Points (کمیاں / خامیاں)"])
    for w in report["weaknesses"]:
        lines.append(f"- {w}")

    lines.extend(["", "## 4. Why? (Behavioral Signs)"])
    for k, v in report["signs"].items():
        lines.append(f"- `{k}`: `{v:.3f}`" if isinstance(v, float) else f"- `{k}`: `{v}`")

    lines.extend(["", "## 5. Improvement Tips (بہتری کے مشورے)"])
    for idx, t in enumerate(report["tips"], 1):
        lines.append(f"{idx}. {t}")

    if code_audit:
        lines.extend(
            [
                "",
                "## 6. Code & Pipeline Audit",
                f"- **Code Quality Score:** `{code_audit['code_score']}/100` (`{code_audit['file']}`)",
            ]
        )
        for iss in code_audit["issues"][:5]:
            ln = f"Line {iss['line']}" if iss.get("line") else "General"
            lines.append(f"- **[{iss['severity']}]** ({ln}, {iss['category']}): {iss['message']} -> *Fix:* {iss['fix']}")

    lines.extend(["", f"> **Honesty Note:** {report['honesty_note']}"])
    return "\n".join(lines)


def run_any_saved_model(
    model_path: str | Path,
    test_csv_path: str | Path | None = None,
    image_folder: str | Path | None = None,
    target_col: str | None = None,
    data_type: str = "tabular",
    auto_install: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
    """
    Universal model dispatcher supporting runnable formats:
      - .pkl / .joblib / .pickle  (scikit-learn / XGBoost / LightGBM pipelines)
      - .onnx                     (ONNX Runtime cross-platform models)
      - .tflite                   (TensorFlow Lite / LiteRT)
      - .pt / .pth                (PyTorch TorchScript tabular or image models)
      - .h5 / .hdf5 / .keras / .pb (TensorFlow / Keras tabular or image models)
    If `auto_install=True`, missing runtime packages are automatically installed via pip.
    """
    mpath = Path(model_path)
    ext = mpath.suffix.lower()

    dep = ensure_format_ready(ext, auto_install=auto_install)
    if not dep["satisfied"] and dep.get("missing_pip"):
        raise ImportError(
            f"Missing package(s) `{', '.join(dep['missing_pip'])}` for `{ext}`. "
            f"Run `{dep['install_command']}` or enable Auto-Install."
        )
    if image_folder:
        ensure_format_ready("image", auto_install=auto_install)

    if ext in (".pkl", ".joblib", ".pickle"):
        if not test_csv_path:
            raise ValueError("A test CSV is required to run `.pkl`/`.joblib`/`.pickle` models.")
        return run_saved_sklearn_model(mpath, test_csv_path, target_col=target_col, data_type=data_type)

    if ext == ".onnx":
        if not test_csv_path:
            raise ValueError("A test CSV is required to run `.onnx` models.")
        return run_onnx_tabular_model(mpath, test_csv_path, target_col=target_col)

    if ext == ".tflite":
        if not test_csv_path:
            raise ValueError("A test CSV is required to run `.tflite` models.")
        return run_tflite_tabular_model(mpath, test_csv_path, target_col=target_col)

    if ext in (".pt", ".pth", ".h5", ".hdf5", ".keras", ".pb"):
        if image_folder:
            pred_df, noisy_df = run_image_classification_model(mpath, image_folder)
            return pred_df, noisy_df, None
        if test_csv_path and ext != ".pb":
            return run_tabular_torch_or_keras_model(mpath, test_csv_path, target_col=target_col)
        if ext == ".pb":
            info = inspect_model_file(mpath)
            if not info["details"].get("has_variables_dir"):
                raise ValueError(
                    "Found `saved_model.pb` (graph only), but `variables/` folder is missing in the same directory. "
                    "Place the `variables/` folder next to `saved_model.pb` and provide an image folder."
                )
            raise ValueError("Provide an image folder (`--image-folder` or Image Model mode) matching the SavedModel input shape.")
        raise ValueError(f"Provide either a test CSV or an image folder to run `{mpath.name}`.")

    info = inspect_model_file(mpath)
    raise ValueError(
        f"Format `{ext}` ({info['framework']}) inspected structurally, but direct tabular/image execution requires runtime or predictions CSV. "
        + " ".join(info["tips"])
    )


def format_inspection_markdown(info: dict) -> str:
    """Format a deep structural inspection report for any of the 27 model formats."""
    lines = [
        f"# Model Format Inspection — `{info['file']}`",
        f"- **Format / Ecosystem:** {info['framework']} (`{info['extension']}`)",
        f"- **Category:** {info['category']} | **Size:** `{info['size_mb']} MB`",
        "",
        "## Strong Points (خوبیاں)",
        *[f"- {s}" for s in info["strengths"]],
        "",
        "## Weak Points / Notes (کمیاں / نکات)",
        *[f"- {w}" for w in info["weaknesses"]],
        "",
        "## Extracted Details",
    ]
    for k, v in info.get("details", {}).items():
        lines.append(f"- `{k}`: `{v}`")
    lines.extend(["", "## Next Steps / Tips"])
    for idx, t in enumerate(info["tips"], 1):
        lines.append(f"{idx}. {t}")
    return "\n".join(lines)


def audit_any_submission(
    models_dir: str | Path,
    prediction_csv: str | Path | None = None,
    sklearn_model_path: str | Path | None = None,
    huggingface_model_id: str | None = None,
    test_csv: str | Path | None = None,
    image_folder: str | Path | None = None,
    code_path: str | Path | None = None,
    qa_csv: str | Path | None = None,
    data_type: str = "tabular",
    task_type: str = "auto",
    n_classes: int = 2,
    target_col: str | None = None,
    group_name: str = "Submission",
    project_name: str = "AI Model",
    auto_install: bool = False,
) -> dict:
    """
    Universal entry point: runs saved models (.pkl, .joblib, .pickle, .onnx, .pt, .pth, .h5, .keras, HuggingFace),
    evaluates classification or regression prediction CSVs, runs chatbot quality reviews, and audits code.
    """
    result = {"group_name": group_name, "project_name": project_name}

    if code_path:
        result["code_audit"] = audit_path(code_path)

    if qa_csv:
        qa_df = pd.read_csv(qa_csv)
        result["quality_review"] = run_quality_review(qa_df)
        return result

    versions = load_modelmind_versions(models_dir)
    if sklearn_model_path:
        inspection = inspect_model_file(sklearn_model_path)
        result["model_inspection"] = inspection
        if not (test_csv or image_folder):
            result["markdown"] = format_inspection_markdown(inspection)
            return result

        pred_df, noisy_df, X_feat = run_any_saved_model(
            sklearn_model_path,
            test_csv_path=test_csv,
            image_folder=image_folder,
            target_col=target_col,
            data_type=data_type,
            auto_install=auto_install,
        )
        effective_type = "tabular" if image_folder else data_type
        if task_type == "regression":
            result["regression_report"] = evaluate_regression_predictions(pred_df, group_name=group_name, project_name=project_name)
            return result
        report = evaluate_predictions(
            pred_df,
            versions,
            data_type=effective_type,
            n_classes=max(n_classes, int(pred_df["predicted_label"].nunique())),
            df_noisy=noisy_df,
            X_features=X_feat,
            group_name=group_name,
            project_name=project_name,
        )
        result["model_report"] = report
        result["markdown"] = format_report_card_markdown(report, result.get("code_audit"))
        return result

    if huggingface_model_id and test_csv:
        dep = ensure_format_ready("huggingface", auto_install=auto_install)
        if not dep["satisfied"] and dep.get("missing_pip"):
            raise ImportError(
                f"Missing package(s) `{', '.join(dep['missing_pip'])}` for HuggingFace models. "
                f"Run `{dep['install_command']}` or enable Auto-Install."
            )
        pred_df, noisy_df = run_huggingface_text_model(
            huggingface_model_id, test_csv, target_col=target_col
        )
        report = evaluate_predictions(
            pred_df,
            versions,
            data_type="text",
            n_classes=max(n_classes, int(pred_df["predicted_label"].nunique())),
            df_noisy=noisy_df,
            group_name=group_name,
            project_name=project_name,
        )
        result["model_report"] = report
        result["markdown"] = format_report_card_markdown(report, result.get("code_audit"))
        return result

    if prediction_csv:
        df = pd.read_csv(prediction_csv)
        if task_type == "regression" or "predicted_value" in df.columns:
            result["regression_report"] = evaluate_regression_predictions(df, group_name=group_name, project_name=project_name)
            return result
        report = evaluate_predictions(
            df,
            versions,
            data_type=data_type,
            n_classes=n_classes,
            group_name=group_name,
            project_name=project_name,
        )
        result["model_report"] = report
        result["markdown"] = format_report_card_markdown(report, result.get("code_audit"))
        return result

    if "code_audit" in result:
        return result

    raise ValueError("Provide at least one input: prediction_csv, (model + test_csv/image_folder), huggingface_model_id, qa_csv, or code_path.")
