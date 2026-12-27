"""
Phase 2: Build 400+ Practice Models (Tabular + Text, Strong + Weak Variants)
Saves:
  - outputs/predictions/{model_id}.csv        (clean test predictions + top confidence + true_label)
  - outputs/predictions_noisy/{model_id}.csv  (slightly perturbed test predictions for Extended)
  - outputs/practice_results.csv              (one row per practice model with real metrics + Level 2 signs)

Also automatically loads any custom CSVs placed in:
  - data/raw/tabular/*.csv  (target column named 'y' or 'target', else last column)
  - data/raw/text/*.csv     (columns 'text' and 'y'/'target')
"""

from pathlib import Path
import sys
import warnings
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import (
    load_breast_cancer,
    load_digits,
    load_iris,
    load_wine,
    make_classification,
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import cross_val_predict, train_test_split
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
RAW_TABULAR = ROOT / "data" / "raw" / "tabular"
RAW_TEXT = ROOT / "data" / "raw" / "text"
PRED_DIR = ROOT / "outputs" / "predictions"
NOISY_DIR = ROOT / "outputs" / "predictions_noisy"
RESULTS_CSV = ROOT / "outputs" / "practice_results.csv"

TABULAR_ALGOS = {
    "logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)),
    "tree": DecisionTreeClassifier(random_state=42),
    "shallow_tree": DecisionTreeClassifier(max_depth=2, random_state=42),
    "forest": RandomForestClassifier(n_estimators=80, random_state=42, n_jobs=-1),
    "knn": make_pipeline(StandardScaler(), KNeighborsClassifier()),
    "svm": make_pipeline(StandardScaler(), SVC(probability=True, random_state=42)),
    "nb": GaussianNB(),
}

TEXT_ALGOS = {
    "logreg": LogisticRegression(max_iter=1000, random_state=42),
    "nb": MultinomialNB(),
    "linsvm": CalibratedClassifierCV(LinearSVC(random_state=42), cv=3),
    "forest": RandomForestClassifier(n_estimators=80, random_state=42, n_jobs=-1),
}


def build_tabular_datasets() -> dict:
    datasets = {}

    # 1. Built-in scikit-learn datasets
    for name, loader in [
        ("iris", load_iris),
        ("wine", load_wine),
        ("breast_cancer", load_breast_cancer),
        ("digits", load_digits),
    ]:
        data = loader()
        datasets[name] = (np.asarray(data.data, dtype=float), np.asarray(data.target))

    # 2. Custom CSVs from data/raw/tabular/
    if RAW_TABULAR.exists():
        for csv_path in sorted(RAW_TABULAR.glob("*.csv")):
            df = pd.read_csv(csv_path).dropna()
            target_col = "y" if "y" in df.columns else ("target" if "target" in df.columns else df.columns[-1])
            X_df = pd.get_dummies(df.drop(columns=[target_col]), drop_first=True)
            y_arr = pd.factorize(df[target_col])[0]
            if len(X_df) >= 60 and len(np.unique(y_arr)) >= 2:
                datasets[f"raw_{csv_path.stem}"] = (X_df.values.astype(float), y_arr)

    # 3. Diverse synthetic tabular benchmarks (easy, medium, imbalanced, noisy, multi-class)
    configs = [
        ("tab_easy_bin", dict(n_samples=600, n_features=10, n_informative=6, n_classes=2, class_sep=1.8, flip_y=0.01)),
        ("tab_med_bin", dict(n_samples=700, n_features=14, n_informative=6, n_classes=2, class_sep=1.0, flip_y=0.05)),
        ("tab_hard_bin", dict(n_samples=700, n_features=16, n_informative=4, n_classes=2, class_sep=0.55, flip_y=0.14)),
        ("tab_imbal_bin", dict(n_samples=800, n_features=12, n_informative=5, n_classes=2, weights=[0.85, 0.15], class_sep=1.1, flip_y=0.04)),
        ("tab_tri_clean", dict(n_samples=750, n_features=12, n_informative=7, n_classes=3, n_clusters_per_class=1, class_sep=1.5, flip_y=0.02)),
        ("tab_tri_noisy", dict(n_samples=750, n_features=14, n_informative=6, n_classes=3, n_clusters_per_class=1, class_sep=0.8, flip_y=0.15)),
        ("tab_quad_med", dict(n_samples=900, n_features=15, n_informative=8, n_classes=4, n_clusters_per_class=1, class_sep=1.1, flip_y=0.06)),
        ("tab_quad_hard", dict(n_samples=900, n_features=18, n_informative=6, n_classes=4, n_clusters_per_class=1, class_sep=0.65, flip_y=0.16)),
        ("tab_five_class", dict(n_samples=1000, n_features=16, n_informative=9, n_classes=5, n_clusters_per_class=1, class_sep=1.0, flip_y=0.08)),
        ("tab_six_hard", dict(n_samples=1000, n_features=20, n_informative=8, n_classes=6, n_clusters_per_class=1, class_sep=0.75, flip_y=0.12)),
        ("tab_highdim_bin", dict(n_samples=500, n_features=35, n_informative=6, n_classes=2, class_sep=1.1, flip_y=0.05)),
        ("tab_small_clean", dict(n_samples=350, n_features=8, n_informative=5, n_classes=2, class_sep=1.6, flip_y=0.01)),
        ("tab_overlap_tri", dict(n_samples=650, n_features=10, n_informative=4, n_classes=3, n_clusters_per_class=1, class_sep=0.55, flip_y=0.18)),
        ("tab_skew_tri", dict(n_samples=800, n_features=12, n_informative=6, n_classes=3, n_clusters_per_class=1, weights=[0.70, 0.20, 0.10], class_sep=1.0, flip_y=0.05)),
    ]
    for idx, (name, kw) in enumerate(configs):
        X, y = make_classification(random_state=100 + idx, **kw)
        datasets[name] = (X, y)

    return datasets


def _generate_synthetic_text_dataset(vocab_by_class: dict[str, list[str]], shared_filler: list[str], n_samples: int, difficulty: float, seed: int):
    """Create realistic synthetic text classification data with controllable overlap/difficulty."""
    rng = np.random.default_rng(seed)
    classes = list(vocab_by_class.keys())
    texts, labels = [], []
    for i in range(n_samples):
        cls = classes[i % len(classes)]
        words = []
        n_words = int(rng.integers(7, 16))
        for _ in range(n_words):
            p = rng.random()
            if p < difficulty * 0.35:
                other_cls = classes[int(rng.integers(0, len(classes)))]
                words.append(rng.choice(vocab_by_class[other_cls]))
            elif p < difficulty * 0.70:
                words.append(rng.choice(shared_filler))
            else:
                words.append(rng.choice(vocab_by_class[cls]))
        texts.append(" ".join(words))
        if rng.random() < difficulty * 0.14:
            labels.append(rng.choice(classes))
        else:
            labels.append(cls)
    return texts, np.array(labels)


def build_text_datasets() -> dict:
    datasets = {}

    # 1. Custom CSVs in data/raw/text/
    if RAW_TEXT.exists():
        for csv_path in sorted(RAW_TEXT.glob("*.csv")):
            df = pd.read_csv(csv_path).dropna()
            text_col = "text" if "text" in df.columns else df.columns[0]
            target_col = "y" if "y" in df.columns else ("target" if "target" in df.columns else df.columns[-1])
            if len(df) >= 80:
                datasets[f"raw_{csv_path.stem}"] = (df[text_col].astype(str).tolist(), df[target_col].astype(str).values)

    # 2. Seven diverse domain text datasets (Fake News, Sentiment, Spam, Resume-to-Job, Support, Health, News Topic)
    filler = ["system", "today", "report", "user", "update", "people", "new", "time", "check", "online", "message", "data"]
    domain_specs = [
        (
            "text_fake_news_easy",
            {
                "real": ["verified", "ministry", "official", "budget", "university", "published", "statistics", "parliament", "census"],
                "fake": ["shocking", "miracle", "secret", "conspiracy", "viral", "banned", "hoax", "exposed", "unbelievable"],
            },
            700, 0.22, 201,
        ),
        (
            "text_fake_news_hard",
            {
                "real": ["source", "statement", "policy", "conference", "research", "economic", "announced", "journal"],
                "fake": ["rumor", "leaked", "claim", "alert", "secretly", "shocking", "urgent", "hidden"],
            },
            700, 0.85, 202,
        ),
        (
            "text_sentiment_reviews",
            {
                "positive": ["excellent", "amazing", "love", "reliable", "fast", "clean", "recommended", "happy", "perfect"],
                "negative": ["broken", "terrible", "slow", "refund", "crash", "disappointed", "useless", "awful", "waste"],
            },
            800, 0.45, 203,
        ),
        (
            "text_spam_sms",
            {
                "ham": ["lecture", "meeting", "assignment", "tomorrow", "library", "notes", "class", "lunch", "schedule"],
                "spam": ["winner", "prize", "claim", "free", "cash", "bonus", "urgent", "click", "lottery"],
            },
            750, 0.20, 204,
        ),
        (
            "text_resume_roles",
            {
                "ml_engineer": ["pytorch", "sklearn", "model", "training", "dataset", "features", "accuracy", "neural", "tensorflow"],
                "web_dev": ["react", "html", "css", "javascript", "frontend", "api", "node", "browser", "responsive"],
                "data_analyst": ["sql", "excel", "dashboard", "tableau", "powerbi", "query", "metrics", "charts", "kpi"],
            },
            900, 0.50, 205,
        ),
        (
            "text_ticket_triage",
            {
                "billing": ["invoice", "payment", "card", "charged", "subscription", "receipt", "refund", "price"],
                "technical": ["error", "timeout", "server", "bug", "exception", "crash", "login", "broken"],
                "account": ["password", "reset", "profile", "email", "verify", "locked", "access", "settings"],
            },
            840, 0.78, 206,
        ),
        (
            "text_news_topics",
            {
                "sports": ["goal", "match", "tournament", "player", "coach", "cricket", "league", "stadium"],
                "tech": ["software", "chip", "ai", "cloud", "startup", "algorithm", "robot", "code"],
                "health": ["clinic", "vaccine", "doctor", "patient", "symptom", "medicine", "hospital", "therapy"],
                "finance": ["market", "bank", "stock", "inflation", "loan", "profit", "trade", "currency"],
            },
            960, 0.65, 207,
        ),
    ]

    for name, vocab, n_samp, diff, seed in domain_specs:
        datasets[name] = _generate_synthetic_text_dataset(vocab, filler, n_samp, diff, seed)

    return datasets


def _inject_label_noise(y: np.ndarray, noise_rate: float, rng: np.random.Generator) -> np.ndarray:
    y_noisy = y.copy()
    classes = np.unique(y)
    n_flip = int(len(y) * noise_rate)
    if n_flip > 0 and len(classes) > 1:
        idx = rng.choice(len(y), size=n_flip, replace=False)
        for i in idx:
            others = [c for c in classes if c != y_noisy[i]]
            y_noisy[i] = rng.choice(others)
    return y_noisy


def _run_and_record(
    model_id: str,
    ds_name: str,
    algo_name: str,
    seed: int,
    data_type: str,
    variant: str,
    model,
    X_tr,
    y_tr,
    X_te,
    y_te,
    X_te_noisy,
    results: list,
):
    model.fit(X_tr, y_tr)
    proba = model.predict_proba(X_te)
    pred = model.predict(X_te)
    noisy_pred = model.predict(X_te_noisy)

    top_conf = proba.max(axis=1)
    n_classes = int(len(np.unique(y_te)))

    pd.DataFrame(
        {
            "id": np.arange(1, len(y_te) + 1),
            "predicted_label": pred,
            "confidence": top_conf,
            "true_label": y_te,
        }
    ).to_csv(PRED_DIR / f"{model_id}.csv", index=False)

    pd.DataFrame(
        {
            "id": np.arange(1, len(y_te) + 1),
            "predicted_label": noisy_pred,
        }
    ).to_csv(NOISY_DIR / f"{model_id}.csv", index=False)

    # Compute Level 2 baseline agreement directly from X_te vs model predictions
    y_pred_series = pd.Series(pred).astype(str)
    if y_pred_series.nunique() < 2 or y_pred_series.value_counts().min() < 2:
        baseline_agreement = 1.0 if y_pred_series.nunique() == 1 else 0.5
    else:
        cv_folds = min(3, int(y_pred_series.value_counts().min()))
        base = (
            LogisticRegression(max_iter=500, random_state=42)
            if data_type == "text"
            else make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, random_state=42))
        )
        base_pred = cross_val_predict(base, X_te, y_pred_series, cv=cv_folds)
        baseline_agreement = float((base_pred == y_pred_series.values).mean())

    noise_stability = float((np.asarray(pred) == np.asarray(noisy_pred)).mean())

    results.append(
        {
            "model_id": model_id,
            "dataset": ds_name,
            "algo": algo_name,
            "seed": seed,
            "variant": variant,
            "data_type": data_type,
            "n_classes": n_classes,
            "accuracy": float(accuracy_score(y_te, pred)),
            "precision": float(precision_score(y_te, pred, average="macro", zero_division=0)),
            "recall": float(recall_score(y_te, pred, average="macro", zero_division=0)),
            "f1": float(f1_score(y_te, pred, average="macro", zero_division=0)),
            "noise_stability": noise_stability,
            "baseline_agreement": baseline_agreement,
        }
    )


def main():
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    NOISY_DIR.mkdir(parents=True, exist_ok=True)

    results = []
    tabular_datasets = build_tabular_datasets()
    print(f"[1/2] Running tabular practice models across {len(tabular_datasets)} datasets...")

    for ds_name, (X, y) in tabular_datasets.items():
        for seed in [0, 1, 2]:
            rng = np.random.default_rng(1000 + seed)
            X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.30, random_state=seed, stratify=y)
            col_std = np.where(X_te.std(axis=0) > 0, X_te.std(axis=0), 1.0)
            X_te_noisy = X_te + rng.normal(0.0, 0.05 * col_std, size=X_te.shape)

            for algo_name, algo in TABULAR_ALGOS.items():
                model_id = f"{ds_name}_{algo_name}_{seed}"
                _run_and_record(
                    model_id, ds_name, algo_name, seed, "tabular", "normal",
                    clone(algo), X_tr, y_tr, X_te, y_te, X_te_noisy, results,
                )

            # Deliberately weaker variant on seed 0 (small subset + label noise) to teach ModelMind weak models
            if seed == 0 and len(X_tr) >= 120:
                sub_n = max(40, int(0.18 * len(X_tr)))
                idx_sub = rng.choice(len(X_tr), size=sub_n, replace=False)
                y_tr_weak = _inject_label_noise(y_tr[idx_sub], 0.22, rng)
                if len(np.unique(y_tr_weak)) == len(np.unique(y_te)):
                    for algo_name in ("logreg", "forest", "knn"):
                        model_id = f"{ds_name}_{algo_name}_weak"
                        _run_and_record(
                            model_id, ds_name, algo_name, seed, "tabular", "weak",
                            clone(TABULAR_ALGOS[algo_name]), X_tr[idx_sub], y_tr_weak, X_te, y_te, X_te_noisy, results,
                        )

    text_datasets = build_text_datasets()
    print(f"[2/2] Running text practice models across {len(text_datasets)} datasets...")

    for ds_name, (texts, y) in text_datasets.items():
        for seed in range(5):
            rng = np.random.default_rng(2000 + seed)
            tx_tr, tx_te, y_tr, y_te = train_test_split(texts, y, test_size=0.30, random_state=seed, stratify=y)
            tfidf = TfidfVectorizer(max_features=3000, stop_words="english")
            X_tr = tfidf.fit_transform(tx_tr)
            X_te = tfidf.transform(tx_te)

            tx_te_noisy = [
                " ".join([w for w in str(t).split() if rng.random() > 0.10] or str(t).split()[:1])
                for t in tx_te
            ]
            X_te_noisy = tfidf.transform(tx_te_noisy)

            for algo_name, algo in TEXT_ALGOS.items():
                model_id = f"{ds_name}_{algo_name}_{seed}"
                _run_and_record(
                    model_id, ds_name, algo_name, seed, "text", "normal",
                    clone(algo), X_tr, y_tr, X_te, y_te, X_te_noisy, results,
                )

            # Deliberately weaker text variants (tiny slice + heavy label noise + shallow tree)
            if seed in (0, 1) and len(tx_tr) >= 100:
                sub_n = max(25, int(0.07 * len(tx_tr)))
                idx_sub = rng.choice(len(tx_tr), size=sub_n, replace=False)
                y_tr_weak = _inject_label_noise(y_tr[idx_sub], 0.35, rng)
                if len(np.unique(y_tr_weak)) == len(np.unique(y_te)):
                    for algo_name in ("logreg", "nb"):
                        model_id = f"{ds_name}_{algo_name}_weak{seed}"
                        _run_and_record(
                            model_id, ds_name, algo_name, seed, "text", "weak",
                            clone(TEXT_ALGOS[algo_name]), X_tr[idx_sub], y_tr_weak, X_te, y_te, X_te_noisy, results,
                        )
                    model_id_tree = f"{ds_name}_shallowtree_weak{seed}"
                    _run_and_record(
                        model_id_tree, ds_name, "shallow_tree", seed, "text", "weak",
                        DecisionTreeClassifier(max_depth=2, random_state=seed), X_tr[idx_sub], y_tr_weak, X_te, y_te, X_te_noisy, results,
                    )

    out_df = pd.DataFrame(results)
    out_df.to_csv(RESULTS_CSV, index=False)
    print(f"Done! Saved {len(out_df)} practice models to {RESULTS_CSV}")
    print(out_df.groupby("data_type")["accuracy"].describe().round(3))


if __name__ == "__main__":
    main()
