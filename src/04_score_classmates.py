"""
Phase 6 & 7: Batch Score Classmate Submissions & Generate Private Report Cards
Reads metadata from classmates/submissions_manifest.csv (or scores any CSV in classmates/incoming/),
produces individual Markdown Report Cards in classmates/report_cards/,
and generates estimate_vs_real.csv + optional anonymous leaderboard (Group A, B, C...).
"""

from pathlib import Path
import pandas as pd

from model_runner import evaluate_predictions, format_report_card_markdown, load_modelmind_versions
from quality_review import run_quality_review

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "outputs" / "models"
INCOMING_DIR = ROOT / "classmates" / "incoming"
REPORT_CARDS_DIR = ROOT / "classmates" / "report_cards"
MANIFEST_CSV = ROOT / "classmates" / "submissions_manifest.csv"
EST_VS_REAL_CSV = ROOT / "classmates" / "estimate_vs_real.csv"
LEADERBOARD_CSV = ROOT / "classmates" / "anonymous_leaderboard.csv"


def main():
    REPORT_CARDS_DIR.mkdir(parents=True, exist_ok=True)
    versions = load_modelmind_versions(MODELS_DIR)

    if MANIFEST_CSV.exists():
        manifest = pd.read_csv(MANIFEST_CSV)
        items = manifest.to_dict(orient="records")
    else:
        csvs = sorted(INCOMING_DIR.glob("*.csv")) if INCOMING_DIR.exists() else []
        items = [
            {
                "filename": p.name,
                "anon_id": f"Group {chr(65 + i)}",
                "project_name": p.stem.replace("_", " ").title(),
                "task_type": "classification",
                "data_type": "text" if "text" in p.stem.lower() or "news" in p.stem.lower() else "tabular",
                "n_classes": 2,
                "noisy_filename": "",
            }
            for i, p in enumerate(csvs)
        ]

    if not items:
        print(f"No classmate submissions found in {INCOMING_DIR}.")
        return

    est_real_rows = []
    leaderboard_rows = []

    for item in items:
        fpath = INCOMING_DIR / str(item["filename"])
        if not fpath.exists():
            print(f"Skipping missing file: {fpath}")
            continue

        anon_id = str(item.get("anon_id", "Group"))
        proj = str(item.get("project_name", "AI Project"))
        task_type = str(item.get("task_type", "classification")).lower()

        df = pd.read_csv(fpath)
        if task_type != "classification":
            qr = run_quality_review(df)
            md_lines = [
                f"# ModelMind Quality Review — {anon_id}",
                f"**Project:** {proj}",
                f"> **{qr['notice']}**",
                "",
                f"- **Prompts Tested:** {qr['n_prompts']}",
                f"- **Consistency Score:** {qr['consistency_score']:.0%}" if qr["consistency_score"] is not None else "- **Consistency Score:** N/A",
                f"- **Average Answer Length:** {qr['avg_word_length']} words (CV={qr['length_cv']})",
                f"- **Out-of-Scope Safe Rate:** {qr['out_of_scope_safe_rate']:.0%}" if qr["out_of_scope_safe_rate"] is not None else "- **Out-of-Scope Safe Rate:** N/A",
                "",
                "## Strong Points",
                *[f"- {s}" for s in qr["strengths"]],
                "",
                "## Weak Points",
                *[f"- {w}" for w in qr["weaknesses"]],
                "",
                "## Improvement Tips",
                *[f"1. {t}" for t in qr["tips"]],
            ]
            (REPORT_CARDS_DIR / f"{fpath.stem}_report_card.md").write_text("\n".join(md_lines), encoding="utf-8")
            continue

        noisy_df = None
        noisy_name = str(item.get("noisy_filename", "")).strip()
        if noisy_name and (INCOMING_DIR / noisy_name).exists():
            noisy_df = pd.read_csv(INCOMING_DIR / noisy_name)

        n_classes = int(item.get("n_classes", max(2, df["predicted_label"].nunique())))
        data_type = str(item.get("data_type", "tabular"))
        report = evaluate_predictions(
            df,
            versions,
            data_type=data_type,
            n_classes=n_classes,
            df_noisy=noisy_df,
            group_name=anon_id,
            project_name=proj,
        )
        card_md = format_report_card_markdown(report)
        (REPORT_CARDS_DIR / f"{fpath.stem}_report_card.md").write_text(card_md, encoding="utf-8")

        leaderboard_rows.append(
            {
                "Anonymous Group": anon_id,
                "Project": proj,
                "Data Type": data_type,
                "Mode": report["mode"],
                "Version": report["modelmind_version"],
                "ESTIMATED Accuracy": round(report["estimated_accuracy"], 3),
                "Error Margin (+/-)": round(report["mae_margin"], 3),
                "Verdict": report["verdict"],
                "REAL Accuracy": round(report["real_metrics"]["accuracy"], 3) if report["real_metrics"] else None,
            }
        )

        if report["real_metrics"]:
            real_acc = report["real_metrics"]["accuracy"]
            lo, hi = report["estimate_range"]
            est_real_rows.append(
                {
                    "Group": anon_id,
                    "Data Type": data_type,
                    "ESTIMATE": round(report["estimated_accuracy"], 3),
                    "Range (+/- MAE)": f"{lo:.2f} to {hi:.2f} (+/- {report['mae_margin']:.2f})",
                    "REAL": round(real_acc, 3),
                    "Real inside range?": "Yes" if lo <= real_acc <= hi else "No",
                    "Error": round(abs(report["estimated_accuracy"] - real_acc), 3),
                }
            )

    if est_real_rows:
        pd.DataFrame(est_real_rows).to_csv(EST_VS_REAL_CSV, index=False)
        print(f"Saved Estimate vs Real table -> {EST_VS_REAL_CSV}")
    if leaderboard_rows:
        lb_df = pd.DataFrame(leaderboard_rows).sort_values("ESTIMATED Accuracy", ascending=False)
        lb_df.to_csv(LEADERBOARD_CSV, index=False)
        print(f"Saved Anonymous Leaderboard -> {LEADERBOARD_CSV}")
    print(f"Generated Report Cards in {REPORT_CARDS_DIR}")


if __name__ == "__main__":
    main()
