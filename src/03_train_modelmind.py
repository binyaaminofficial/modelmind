"""
Phase 5 & 10: Train ModelMind (Light, Main, Extended — Regressor & Classifier)
Implements:
  - Accuracy histogram & data-driven 33rd/66th percentile Good/Average/Weak cut-offs
  - Comparison of Linear/Ridge, RandomForest, and GradientBoosting Regressors
  - Dataset-grouped cross-validation (GroupKFold)
  - Leave-One-Dataset-Out test (LeaveOneGroupOut): overall MAE, tabular vs text MAE, 90th percentile error, worst datasets
  - Dummy baseline comparison
  - Calibration check (conf_mean - real_accuracy)
  - Feature importance chart
  - Saves mm_light.pkl, mm_main.pkl, mm_extended.pkl + outputs/training_summary.json
"""

import json
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from signs import EXTENDED_COLS, LIGHT_COLS, MAIN_COLS

ROOT = Path(__file__).resolve().parent.parent
DATASET_CSV = ROOT / "outputs" / "modelmind_dataset.csv"
MODELS_DIR = ROOT / "outputs" / "models"
SUMMARY_JSON = ROOT / "outputs" / "training_summary.json"
HIST_PNG = ROOT / "outputs" / "accuracy_histogram.png"
FI_PNG = ROOT / "outputs" / "feature_importance.png"
CALIB_PNG = ROOT / "outputs" / "calibration_gap.png"


def make_accuracy_histogram_and_cutoffs(df: pd.DataFrame) -> tuple[float, float, pd.DataFrame]:
    plt.figure(figsize=(8, 4.5))
    plt.hist(df["real_accuracy"], bins=20, color="#2563eb", edgecolor="white", alpha=0.85)
    lo, hi = df["real_accuracy"].quantile([0.33, 0.66]).values
    lo, hi = float(lo), float(hi)
    plt.axvline(lo, color="#dc2626", linestyle="--", linewidth=1.8, label=f"33rd pct ({lo:.3f})")
    plt.axvline(hi, color="#16a34a", linestyle="--", linewidth=1.8, label=f"66th pct ({hi:.3f})")
    plt.xlabel("Real Accuracy of Practice Models")
    plt.ylabel("Number of Practice Models")
    plt.title("Distribution of Practice Model Accuracies & Data-Driven Cut-offs")
    plt.legend()
    plt.tight_layout()
    plt.savefig(HIST_PNG, dpi=150)
    plt.close()

    df = df.copy()
    df["label"] = pd.cut(
        df["real_accuracy"],
        bins=[0.0, lo, hi, 1.0001],
        labels=["Weak", "Average", "Good"],
        include_lowest=True,
    ).astype(str)
    return lo, hi, df


def evaluate_version(df: pd.DataFrame, cols: list[str], version_name: str) -> tuple[dict, dict]:
    X = df[cols]
    y = df["real_accuracy"]
    y_cls = df["label"]
    groups = df["dataset"]

    # 1. Compare candidate regressors via GroupKFold
    candidates = {
        "Linear (Ridge)": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "RandomForestRegressor": RandomForestRegressor(n_estimators=250, random_state=42, n_jobs=-1),
        "GradientBoostingRegressor": GradientBoostingRegressor(random_state=42),
    }
    gkf = GroupKFold(n_splits=5)
    reg_comparison = {}
    for name, est in candidates.items():
        maes, r2s = [], []
        for tr, te in gkf.split(X, y, groups=groups):
            m = clone(est)
            m.fit(X.iloc[tr], y.iloc[tr])
            pred = m.predict(X.iloc[te])
            maes.append(mean_absolute_error(y.iloc[te], pred))
            r2s.append(r2_score(y.iloc[te], pred))
        reg_comparison[name] = {
            "gkf_mae_mean": float(np.mean(maes)),
            "gkf_mae_std": float(np.std(maes)),
            "gkf_r2_mean": float(np.mean(r2s)),
        }

    # Dummy baseline comparison
    dummy_maes = []
    for tr, te in gkf.split(X, y, groups=groups):
        d = DummyRegressor(strategy="mean").fit(X.iloc[tr], y.iloc[tr])
        dummy_maes.append(mean_absolute_error(y.iloc[te], d.predict(X.iloc[te])))
    dummy_mae = float(np.mean(dummy_maes))

    # 2. Leave-One-Dataset-Out (LOGO) test using RandomForestRegressor
    logo = LeaveOneGroupOut()
    logo_rows = []
    for tr, te in logo.split(X, y, groups=groups):
        m = RandomForestRegressor(n_estimators=250, random_state=42, n_jobs=-1).fit(X.iloc[tr], y.iloc[tr])
        err = np.abs(m.predict(X.iloc[te]) - y.iloc[te].values)
        logo_rows.append(
            pd.DataFrame(
                {
                    "dataset": df["dataset"].iloc[te].values,
                    "data_type": df["data_type"].iloc[te].values,
                    "abs_err": err,
                }
            )
        )
    logo_df = pd.concat(logo_rows, ignore_index=True)
    avg_mae = float(logo_df["abs_err"].mean())
    p90_err = float(logo_df["abs_err"].quantile(0.90))
    by_type = logo_df.groupby("data_type")["abs_err"].mean().to_dict()
    worst_ds = logo_df.groupby("dataset")["abs_err"].mean().sort_values().tail(5).round(4).to_dict()

    # 3. GroupShuffleSplit for Classifier metrics + Confusion Matrix
    tr_idx, te_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42).split(X, y, groups=groups))
    clf_eval = RandomForestClassifier(n_estimators=250, random_state=42, n_jobs=-1).fit(X.iloc[tr_idx], y_cls.iloc[tr_idx])
    q_pred = clf_eval.predict(X.iloc[te_idx])
    q_true = y_cls.iloc[te_idx]
    labels_order = ["Weak", "Average", "Good"]
    clf_metrics = {
        "accuracy": float(accuracy_score(q_true, q_pred)),
        "precision_macro": float(precision_score(q_true, q_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(q_true, q_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(q_true, q_pred, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(q_true, q_pred, labels=labels_order).tolist(),
        "labels": labels_order,
    }

    # 4. Fit final production Regressor & Classifier on ALL practice models
    final_reg = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1).fit(X, y)
    final_clf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1).fit(X, y_cls)
    fi_dict = {col: float(imp) for col, imp in zip(cols, final_reg.feature_importances_)}

    bundle = {
        "version": version_name,
        "cols": cols,
        "reg": final_reg,
        "clf": final_clf,
        "mae": avg_mae,
        "p90_err": p90_err,
        "tabular_mae": float(by_type.get("tabular", avg_mae)),
        "text_mae": float(by_type.get("text", avg_mae)),
        "feature_importances": fi_dict,
    }
    metrics = {
        "dummy_baseline_mae": dummy_mae,
        "regressor_comparison_gkf": reg_comparison,
        "lodo_mae": avg_mae,
        "lodo_p90_error": p90_err,
        "lodo_mae_by_data_type": {k: float(v) for k, v in by_type.items()},
        "worst_datasets_mae": worst_ds,
        "classifier_holdout": clf_metrics,
        "feature_importances": fi_dict,
    }
    return bundle, metrics


def main():
    if not DATASET_CSV.exists():
        raise FileNotFoundError(f"Missing {DATASET_CSV}. Run `python src/02_make_signs.py` first.")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATASET_CSV)

    lo, hi, df = make_accuracy_histogram_and_cutoffs(df)
    print(f"Data-driven cut-offs -> Weak <= {lo:.3f} < Average <= {hi:.3f} < Good")
    print("Class distribution:\n", df["label"].value_counts())
    print("Class x data_type:\n", pd.crosstab(df["label"], df["data_type"]))

    # Calibration check (Section 10.3)
    df["calib_gap"] = df["conf_mean"] - df["real_accuracy"]
    calib_by_algo = df.groupby("algo")["calib_gap"].mean().round(4).to_dict()
    calib_by_type = df.groupby("data_type")["calib_gap"].mean().round(4).to_dict()
    overconf_share = float((df["calib_gap"] > 0.10).mean())

    plt.figure(figsize=(7, 4))
    algos_sorted = sorted(calib_by_algo.items(), key=lambda x: x[1])
    plt.barh([a for a, _ in algos_sorted], [v for _, v in algos_sorted], color="#0ea5e9")
    plt.axvline(0.0, color="black", linewidth=1)
    plt.xlabel("Mean Calibration Gap (conf_mean - real_accuracy)")
    plt.title("Algorithm Calibration Gap (> 0 means over-confident)")
    plt.tight_layout()
    plt.savefig(CALIB_PNG, dpi=150)
    plt.close()

    summary = {
        "n_practice_models": int(len(df)),
        "n_datasets": int(df["dataset"].nunique()),
        "cutoffs": {"weak_max": lo, "average_max": hi},
        "class_counts": df["label"].value_counts().to_dict(),
        "calibration": {
            "by_algo": calib_by_algo,
            "by_data_type": calib_by_type,
            "overconfident_share_gt_10pct": overconf_share,
        },
        "versions": {},
    }

    for vname, cols in [("light", LIGHT_COLS), ("main", MAIN_COLS), ("extended", EXTENDED_COLS)]:
        bundle, metrics = evaluate_version(df, cols, vname)
        bundle["cutoffs"] = summary["cutoffs"]
        joblib.dump(bundle, MODELS_DIR / f"mm_{vname}.pkl")
        summary["versions"][vname] = metrics
        print(
            f"[{vname.upper()}] LODO MAE={metrics['lodo_mae']:.4f} "
            f"(tabular={metrics['lodo_mae_by_data_type'].get('tabular', 0):.4f}, "
            f"text={metrics['lodo_mae_by_data_type'].get('text', 0):.4f}) | "
            f"Dummy MAE={metrics['dummy_baseline_mae']:.4f} | "
            f"Clf Acc={metrics['classifier_holdout']['accuracy']:.3f}, F1={metrics['classifier_holdout']['f1_macro']:.3f}"
        )

    # Feature importance chart for Main
    fi_main = summary["versions"]["main"]["feature_importances"]
    fi_sorted = sorted(fi_main.items(), key=lambda x: x[1])
    plt.figure(figsize=(8, 4.5))
    plt.barh([k for k, _ in fi_sorted], [v for _, v in fi_sorted], color="#16a34a")
    plt.xlabel("Random Forest Feature Importance")
    plt.title("ModelMind-Main: Which Signs Matter Most?")
    plt.tight_layout()
    plt.savefig(FI_PNG, dpi=150)
    plt.close()

    SUMMARY_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved trained models in {MODELS_DIR} and training summary in {SUMMARY_JSON}")


if __name__ == "__main__":
    main()
