from datetime import datetime, timezone
from io import BytesIO

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


NSL_KDD_FEATURES = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root", "num_file_creations",
    "num_shells", "num_access_files", "num_outbound_cmds", "is_host_login",
    "is_guest_login", "count", "srv_count", "serror_rate", "srv_serror_rate",
    "rerror_rate", "srv_rerror_rate", "same_srv_rate", "diff_srv_rate",
    "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
]
NSL_KDD_CATEGORICAL = ["protocol_type", "service", "flag"]
ATTACK_FAMILIES = {
    "normal": "Normal",
    "back": "DoS", "land": "DoS", "neptune": "DoS", "pod": "DoS", "smurf": "DoS",
    "teardrop": "DoS", "mailbomb": "DoS", "processtable": "DoS", "udpstorm": "DoS",
    "apache2": "DoS", "worm": "DoS",
    "satan": "Probe", "ipsweep": "Probe", "nmap": "Probe", "portsweep": "Probe",
    "mscan": "Probe", "saint": "Probe",
    "guess_passwd": "R2L", "ftp_write": "R2L", "imap": "R2L", "phf": "R2L",
    "multihop": "R2L", "warezmaster": "R2L", "warezclient": "R2L", "spy": "R2L",
    "xlock": "R2L", "xsnoop": "R2L", "snmpguess": "R2L", "snmpgetattack": "R2L",
    "httptunnel": "R2L", "sendmail": "R2L", "named": "R2L",
    "buffer_overflow": "U2R", "loadmodule": "U2R", "rootkit": "U2R", "perl": "U2R",
    "sqlattack": "U2R", "xterm": "U2R", "ps": "U2R",
}


def load_nsl_kdd_csv(csv_bytes: bytes) -> tuple[pd.DataFrame, pd.Series]:
    raw = pd.read_csv(BytesIO(csv_bytes), header=None, low_memory=False)
    if raw.empty:
        raise ValueError("The CSV has no data rows.")

    first_row = {str(value).strip().lower() for value in raw.iloc[0].tolist()}
    has_header = "duration" in first_row and any(name in first_row for name in ("label", "class", "target", "attack_type"))
    if has_header:
        raw = pd.read_csv(BytesIO(csv_bytes), low_memory=False)
        normalized = {str(col).strip().lower(): col for col in raw.columns}
        target_col = next((normalized[name] for name in ("label", "class", "target", "attack_type") if name in normalized), None)
        if target_col is None:
            target_col = raw.columns[-2] if len(raw.columns) == 43 else raw.columns[-1]
        feature_cols = [normalized[name] for name in NSL_KDD_FEATURES if name in normalized]
        if len(feature_cols) != len(NSL_KDD_FEATURES):
            candidates = [col for col in raw.columns if col != target_col and str(col).strip().lower() != "difficulty"]
            if len(candidates) != len(NSL_KDD_FEATURES):
                raise ValueError("Expected 41 NSL-KDD feature columns and one label column.")
            feature_cols = candidates
        X = raw[feature_cols].copy()
        X.columns = NSL_KDD_FEATURES
        y = raw[target_col]
    else:
        if raw.shape[1] not in (42, 43):
            raise ValueError(f"Expected 42 or 43 NSL-KDD columns; found {raw.shape[1]}.")
        raw.columns = NSL_KDD_FEATURES + ["label"] + (["difficulty"] if raw.shape[1] == 43 else [])
        X = raw[NSL_KDD_FEATURES].copy()
        y = raw["label"]

    valid = y.notna()
    X = X.loc[valid].reset_index(drop=True)
    y = y.loc[valid].astype(str).str.strip().str.rstrip(".").str.lower().reset_index(drop=True)
    for column in NSL_KDD_FEATURES:
        if column not in NSL_KDD_CATEGORICAL:
            X[column] = pd.to_numeric(X[column], errors="coerce")
        else:
            X[column] = X[column].astype("string").str.strip().fillna("unknown")
    return X, y


def train_nsl_kdd(
    X: pd.DataFrame,
    labels: pd.Series,
    target_mode: str,
    max_rows: int,
    test_fraction: float = 0.2,
) -> dict:
    if target_mode == "Binary (normal vs attack)":
        y = labels.map(lambda label: "Normal" if label == "normal" else "Attack")
    else:
        y = labels.map(lambda label: ATTACK_FAMILIES.get(label, "Other"))

    usable = y.notna()
    X = X.loc[usable].reset_index(drop=True)
    y = y.loc[usable].reset_index(drop=True)
    counts = y.value_counts()
    if len(counts) < 2 or counts.min() < 2:
        raise ValueError("Each target class needs at least two rows for a stratified train/test split.")

    original_rows = len(X)
    sample_limit = min(max_rows, original_rows)
    if sample_limit < original_rows:
        X, _, y, _ = train_test_split(
            X,
            y,
            train_size=sample_limit,
            random_state=42,
            stratify=y,
        )
        X = X.reset_index(drop=True)
        y = y.reset_index(drop=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_fraction,
        random_state=42,
        stratify=y,
    )
    numeric = [column for column in NSL_KDD_FEATURES if column not in NSL_KDD_CATEGORICAL]
    preprocess = ColumnTransformer(
        [
            ("numeric", SimpleImputer(strategy="median"), numeric),
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=5)),
                    ]
                ),
                NSL_KDD_CATEGORICAL,
            ),
        ],
        remainder="drop",
    )
    pipeline = Pipeline(
        [
            ("preprocess", preprocess),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=80,
                    max_depth=16,
                    min_samples_leaf=2,
                    class_weight="balanced_subsample",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    pipeline.fit(X_train, y_train)
    predicted = pipeline.predict(X_test)
    class_names = [str(name) for name in pipeline.classes_]
    conf = confusion_matrix(y_test, predicted, labels=class_names)
    report = classification_report(y_test, predicted, labels=class_names, output_dict=True, zero_division=0)
    feature_names = pipeline.named_steps["preprocess"].get_feature_names_out()
    importances = pipeline.named_steps["classifier"].feature_importances_
    importance = pd.DataFrame({"Feature": feature_names, "Importance": importances})
    importance["Feature"] = importance["Feature"].str.replace(r"^[^_]+__", "", regex=True)
    importance = importance.sort_values("Importance", ascending=False).head(15).reset_index(drop=True)
    prediction_rows = X_test.reset_index(drop=True).copy()
    prediction_rows.insert(0, "actual_label", y_test.reset_index(drop=True))
    prediction_rows.insert(1, "predicted_label", predicted)

    model_bytes = BytesIO()
    pipeline.modelmind_metadata_ = {
        "features": NSL_KDD_FEATURES,
        "categorical_features": NSL_KDD_CATEGORICAL,
        "target_mode": target_mode,
        "classes": class_names,
        "model_name": "MINDY NSL-KDD Random Forest",
    }
    joblib.dump(
        pipeline,
        model_bytes,
        compress=3,
    )

    result = {
        "model_name": "MINDY NSL-KDD Random Forest",
        "target_mode": target_mode,
        "source_rows": original_rows,
        "sampled_rows": len(X),
        "test_fraction": test_fraction,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "class_names": class_names,
        "accuracy": float(accuracy_score(y_test, predicted)),
        "precision_macro": float(precision_score(y_test, predicted, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_test, predicted, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_test, predicted, average="macro", zero_division=0)),
        "classification_report": report,
        "confusion_matrix": pd.DataFrame(conf, index=class_names, columns=class_names),
        "feature_importance": importance,
        "predictions": prediction_rows,
        "model_bytes": model_bytes.getvalue(),
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    }
    if "Attack" in report:
        result["attack_recall"] = float(report["Attack"]["recall"])
    return result


def format_nsl_kdd_report(result: dict) -> str:
    matrix = result["confusion_matrix"]
    matrix_lines = [
        "| Actual \\ Predicted | " + " | ".join(str(label) for label in matrix.columns) + " |",
        "| --- | " + " | ".join("---:" for _ in matrix.columns) + " |",
    ]
    for label, row in matrix.iterrows():
        matrix_lines.append(f"| {label} | " + " | ".join(f"{int(value):,}" for value in row) + " |")
    lines = [
        "# NSL-KDD Intrusion Detection Report",
        "",
        f"- **Generated:** {result['created_at']}",
        f"- **Dataset:** {result.get('dataset_name', 'NSL-KDD CSV')}",
        f"- **Model:** {result['model_name']}",
        f"- **Target:** {result['target_mode']}",
        f"- **Rows:** {result['sampled_rows']:,} sampled from {result['source_rows']:,} source rows ({result['train_rows']:,} train, {result['test_rows']:,} holdout test)",
        f"- **Split:** Stratified {1 - result['test_fraction']:.0%}/{result['test_fraction']:.0%}, random seed 42",
        "",
        "## Holdout metrics",
        "",
        f"- Accuracy: {result['accuracy']:.4f}",
        f"- Macro precision: {result['precision_macro']:.4f}",
        f"- Macro recall: {result['recall_macro']:.4f}",
        f"- Macro F1: {result['f1_macro']:.4f}",
        "",
        "## Per-class metrics",
        "",
        "| Class | Precision | Recall | F1 | Support |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name in result["class_names"]:
        metrics = result["classification_report"][name]
        lines.append(
            f"| {name} | {metrics['precision']:.4f} | {metrics['recall']:.4f} | {metrics['f1-score']:.4f} | {int(metrics['support']):,} |"
        )
    lines.extend(["", "## Confusion matrix", "", *matrix_lines, "", "## Leading features", ""])
    lines.extend(
        f"- {row.Feature}: {row.Importance:.4f}"
        for row in result["feature_importance"].itertuples(index=False)
    )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "These scores describe this stratified holdout from the supplied NSL-KDD training file. They are not a guarantee of performance on live network traffic or a separate benchmark split.",
        ]
    )
    return "\n".join(lines)
