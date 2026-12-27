"""
ModelMind Sign (Feature) Extraction & Diagnostic Rules
Implements Level 1 (Light, Main), Level 2 (Extended), and rule-based diagnostics
following ModelMind Project Guide v2 + structured strengths/weaknesses reporting.
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

LIGHT_COLS = ["n_classes", "data_type_text", "top_class_share", "balance"]
MAIN_COLS = LIGHT_COLS + ["conf_mean", "conf_std", "conf_low_share", "entropy_mean"]
EXTENDED_COLS = MAIN_COLS + ["noise_stability", "baseline_agreement"]


def make_light_signs(df: pd.DataFrame, n_classes: int, data_type: str) -> dict:
    """Compute label-only Level 1 signs (ModelMind-Light)."""
    share = df["predicted_label"].value_counts(normalize=True).values
    share = share[share > 0]
    k = max(int(n_classes), 2)
    balance = float(-(share * np.log(share)).sum() / np.log(k)) if len(share) > 0 else 0.0
    return {
        "n_classes": int(n_classes),
        "data_type_text": int(data_type == "text"),
        "top_class_share": float(share.max()) if len(share) > 0 else 1.0,
        "balance": float(np.clip(balance, 0.0, 1.0)),
    }


def make_signs(df: pd.DataFrame, n_classes: int, data_type: str) -> dict:
    """Compute full Level 1 signs (ModelMind-Main: labels + top confidence)."""
    conf = pd.to_numeric(df["confidence"], errors="coerce").dropna().astype(float).clip(1e-6, 1 - 1e-6)
    if len(conf) == 0:
        raise ValueError("Confidence column has no valid numeric values.")
    ent = -(conf * np.log(conf) + (1.0 - conf) * np.log(1.0 - conf)) / np.log(2.0)
    signs = make_light_signs(df, n_classes, data_type)
    conf_std = float(conf.std(ddof=1)) if len(conf) > 1 else 0.0
    signs.update(
        {
            "conf_mean": float(conf.mean()),
            "conf_std": conf_std if not np.isnan(conf_std) else 0.0,
            "conf_low_share": float((conf < 0.6).mean()),
            "entropy_mean": float(ent.mean()),
        }
    )
    return signs


def make_extra_signs(
    df: pd.DataFrame,
    df_noisy: pd.DataFrame,
    data_type: str,
    X_features=None,
) -> dict:
    """
    Compute Level 2 signs (ModelMind-Extended):
      - noise_stability: agreement between clean predictions and noisy-input predictions
      - baseline_agreement: 3-fold agreement between a simple baseline and the model's predictions
    """
    if "id" in df.columns and "id" in df_noisy.columns:
        both = df.merge(df_noisy, on="id", suffixes=("", "_noisy"))
        stability = float((both["predicted_label"] == both["predicted_label_noisy"]).mean())
    else:
        n = min(len(df), len(df_noisy))
        stability = float(
            (df["predicted_label"].iloc[:n].values == df_noisy["predicted_label"].iloc[:n].values).mean()
        )

    y_pred = df["predicted_label"].astype(str)
    unique_preds = y_pred.nunique()

    if unique_preds < 2 or len(df) < 6:
        baseline_agreement = 1.0 if unique_preds == 1 else 0.5
    else:
        cv_folds = min(3, int(y_pred.value_counts().min()))
        if cv_folds < 2:
            majority_label = y_pred.mode().iloc[0]
            baseline_agreement = float((y_pred == majority_label).mean())
        else:
            if data_type == "text":
                if "input" not in df.columns:
                    raise ValueError("Column 'input' is required for Extended text baseline agreement.")
                base = make_pipeline(TfidfVectorizer(max_features=1000), LogisticRegression(max_iter=1000))
                X_in = df["input"].fillna("").astype(str)
            else:
                if X_features is not None:
                    X_in = X_features
                elif "input" in df.columns:
                    X_in = df["input"].apply(
                        lambda v: [float(x) for x in str(v).split(",")] if isinstance(v, str) else [float(v)]
                    ).tolist()
                else:
                    num_cols = [
                        c for c in df.columns
                        if c not in {"id", "predicted_label", "confidence", "true_label"}
                        and pd.api.types.is_numeric_dtype(df[c])
                    ]
                    if not num_cols:
                        raise ValueError("Tabular Extended signs require numeric input columns or 'input'.")
                    X_in = df[num_cols].fillna(0.0).values
                base = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))

            base_pred = cross_val_predict(base, X_in, y_pred, cv=cv_folds)
            baseline_agreement = float((base_pred == y_pred.values).mean())

    return {
        "noise_stability": stability,
        "baseline_agreement": baseline_agreement,
    }


def make_diagnostics(signs: dict, real_accuracy: float | None = None, df: pd.DataFrame | None = None) -> dict:
    """
    Generate structured Strengths, Weaknesses, Why-explanation, and Improvement Tips
    from extracted behavioral signs (plus optional Mode A true-label checks).
    """
    strengths = []
    weaknesses = []
    tips = []

    top_share = signs.get("top_class_share", 0.0)
    balance = signs.get("balance", 1.0)
    conf_mean = signs.get("conf_mean")
    conf_std = signs.get("conf_std")
    conf_low = signs.get("conf_low_share")
    entropy = signs.get("entropy_mean")
    noise_stab = signs.get("noise_stability")
    base_agree = signs.get("baseline_agreement")
    n_classes = signs.get("n_classes", 2)

    # Strengths
    if balance >= 0.85 and top_share <= 0.70:
        strengths.append(f"Predictions are well balanced across classes (balance={balance:.2f}).")
    if conf_mean is not None and conf_low is not None and conf_mean >= 0.78 and conf_low < 0.20:
        strengths.append(f"Model makes decisive predictions (avg confidence={conf_mean:.2f}, low-conf share={conf_low:.0%}).")
    if conf_std is not None and 0.08 <= conf_std <= 0.25:
        strengths.append(f"Healthy confidence variety (std={conf_std:.2f}): distinguishes easy vs hard samples.")
    if entropy is not None and entropy < 0.45:
        strengths.append(f"Low prediction uncertainty (entropy={entropy:.2f}).")
    if noise_stab is not None and noise_stab >= 0.90:
        strengths.append(f"High noise stability ({noise_stab:.0%} predictions unchanged under slight input perturbation).")
    if base_agree is not None and base_agree >= 0.80:
        strengths.append(f"Consistent with simple baseline structure (agreement={base_agree:.0%}).")

    # Weaknesses & Rule-based Tips (matching Section 7.2 of ModelMind Guide v2)
    if top_share > 0.80:
        weaknesses.append(f"Severe class dominance: {top_share:.0%} of predictions fall into a single class.")
        tips.append("Almost all predictions go to one class. Balance your training data (oversampling, SMOTE, or class_weight='balanced').")
    elif balance < 0.55:
        weaknesses.append(f"Uneven class distribution (balance={balance:.2f} across {n_classes} classes).")
        tips.append("Predicted classes are heavily skewed. Check class weights or minority-class examples.")

    if conf_low is not None and conf_low > 0.40:
        weaknesses.append(f"Many uncertain predictions: {conf_low:.0%} have confidence below 0.60.")
        tips.append("Many predictions are unsure. Add more training data, clean noisy labels, or try a stronger model.")

    if conf_std is not None and conf_std < 0.04:
        weaknesses.append(f"Flat confidence scores (std={conf_std:.3f}): model may be guessing or poorly calibrated.")
        tips.append("Confidence barely varies across inputs. Check feature quality or calibrate probabilities (CalibratedClassifierCV).")

    if entropy is not None and entropy > 0.60:
        weaknesses.append(f"High prediction entropy ({entropy:.2f}): classes look confused/overlapping.")
        tips.append("Classes look mixed up. Engineer stronger features, tune hyperparameters, or merge ambiguous classes.")

    if noise_stab is not None and noise_stab < 0.85:
        weaknesses.append(f"Low noise stability ({noise_stab:.0%}): predictions flip on tiny input changes.")
        tips.append("Predictions change with tiny input changes. Reduce overfitting (regularization, pruning, or data augmentation).")

    if base_agree is not None and base_agree < 0.60:
        weaknesses.append(f"Low agreement ({base_agree:.0%}) with a simple linear baseline.")
        tips.append("Model behaves inconsistently relative to input features. Verify preprocessing and label alignment.")

    # Mode A checks (when true_label is available)
    calibration_gap = None
    if real_accuracy is not None:
        if conf_mean is not None:
            calibration_gap = float(conf_mean - real_accuracy)
            if calibration_gap > 0.10:
                weaknesses.append(
                    f"Over-confident model: avg confidence is {conf_mean:.0%} while real accuracy is {real_accuracy:.0%} (gap=+{calibration_gap:.0%})."
                )
                tips.append("Model is over-confident; check for data leakage or apply probability calibration (Platt scaling / isotonic).")
            elif calibration_gap < -0.15:
                weaknesses.append(
                    f"Under-confident model: avg confidence ({conf_mean:.0%}) is well below real accuracy ({real_accuracy:.0%})."
                )
                tips.append("Model is under-confident; consider probability calibration if confidence thresholds are used in production.")

        if df is not None and "true_label" in df.columns:
            true_classes = set(df["true_label"].astype(str).unique())
            pred_classes = set(df["predicted_label"].astype(str).unique())
            missing = sorted(true_classes - pred_classes)
            if missing:
                weaknesses.append(f"Never predicted true class(es): {', '.join(missing)}.")
                tips.append(f"Some classes ({', '.join(missing)}) are never predicted; collect more examples or adjust decision thresholds.")

    if not strengths:
        strengths.append("No standout behavioral strengths detected; review confusion matrix and feature quality.")
    if not weaknesses:
        weaknesses.append("No major behavioral flaws detected in prediction signs.")
    if not tips:
        tips.append("No big problem found. Keep testing on unseen hold-out datasets and monitor calibration.")

    return {
        "strengths": strengths[:4],
        "weaknesses": weaknesses[:4],
        "tips": tips[:5],
        "calibration_gap": calibration_gap,
    }
