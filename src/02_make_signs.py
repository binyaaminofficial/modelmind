"""
Phase 3 & 4: Compute Signs (Features) & Clean ModelMind's Own Dataset
Reads outputs/practice_results.csv and outputs/predictions/*.csv
Generates:
  - outputs/modelmind_dataset.csv  (all signs + real_accuracy + real_f1 + metadata)
"""

from pathlib import Path
import numpy as np
import pandas as pd

from signs import make_signs

ROOT = Path(__file__).resolve().parent.parent
RESULTS_CSV = ROOT / "outputs" / "practice_results.csv"
PRED_DIR = ROOT / "outputs" / "predictions"
DATASET_CSV = ROOT / "outputs" / "modelmind_dataset.csv"


def main():
    if not RESULTS_CSV.exists():
        raise FileNotFoundError(f"Missing {RESULTS_CSV}. Run `python src/01_run_practice_models.py` first.")

    meta_df = pd.read_csv(RESULTS_CSV)
    rows = []

    for _, row in meta_df.iterrows():
        pred_file = PRED_DIR / f"{row['model_id']}.csv"
        if not pred_file.exists():
            continue
        pred_df = pd.read_csv(pred_file)
        signs = make_signs(pred_df, n_classes=int(row["n_classes"]), data_type=str(row["data_type"]))
        rows.append(
            {
                "model_id": row["model_id"],
                "dataset": row["dataset"],
                "algo": row["algo"],
                "seed": row["seed"],
                "variant": row.get("variant", "normal"),
                "data_type": row["data_type"],
                **signs,
                "noise_stability": float(row["noise_stability"]),
                "baseline_agreement": float(row["baseline_agreement"]),
                "real_accuracy": float(row["accuracy"]),
                "real_precision": float(row["precision"]),
                "real_recall": float(row["recall"]),
                "real_f1": float(row["f1"]),
            }
        )

    df = pd.DataFrame(rows)
    # Phase 4.2: Clean rows
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    df = df[(df["real_accuracy"] >= 0.0) & (df["real_accuracy"] <= 1.0)]
    df = df.drop_duplicates(subset=["model_id"]).reset_index(drop=True)

    df.to_csv(DATASET_CSV, index=False)
    print(f"Saved clean ModelMind dataset with {len(df)} rows across {df['dataset'].nunique()} datasets -> {DATASET_CSV}")
    print(df["data_type"].value_counts())


if __name__ == "__main__":
    main()
