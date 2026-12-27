"""
ModelMind Code & ML Pipeline Auditor
Checks any Python (.py) or Jupyter Notebook (.ipynb) file/directory for common ML
and software engineering flaws:
  - Data leakage (fitting scalers/vectorizers before train_test_split)
  - Missing train/test split or evaluating on training data
  - Missing random_state (reproducibility risk)
  - Imbalanced/metric blind spots (accuracy only, no stratify)
  - Unsafe patterns (bare except, hardcoded secrets, missing convergence args)
Produces a 0-100 Code Quality Score, Strengths, Weaknesses, and Exact Line Fixes.
"""

import ast
import json
import re
from pathlib import Path

PREPROC_CLASSES = {
    "StandardScaler", "MinMaxScaler", "RobustScaler", "MaxAbsScaler",
    "TfidfVectorizer", "CountVectorizer", "OneHotEncoder", "OrdinalEncoder",
    "LabelEncoder", "SimpleImputer", "PCA", "SelectKBest", "SMOTE",
}

ML_ESTIMATOR_CLASSES = {
    "LogisticRegression", "DecisionTreeClassifier", "RandomForestClassifier",
    "GradientBoostingClassifier", "SVC", "LinearSVC", "KNeighborsClassifier",
    "GaussianNB", "MultinomialNB", "MLPClassifier", "XGBClassifier",
    "LGBMClassifier", "RandomForestRegressor", "LinearRegression",
}

METRIC_FUNCS = {
    "accuracy_score", "f1_score", "precision_score", "recall_score",
    "classification_report", "confusion_matrix", "roc_auc_score",
    "mean_absolute_error", "r2_score", "mean_squared_error",
}

SECRET_REGEX = re.compile(
    r"""(api_key|secret_key|password|token|hf_token|openai_api_key)\s*=\s*['"][A-Za-z0-9_\-]{12,}['"]""",
    re.IGNORECASE,
)


def _extract_python_from_ipynb(path: Path) -> str:
    data = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
    cells = []
    for cell in data.get("cells", []):
        if cell.get("cell_type") == "code":
            src = cell.get("source", [])
            cells.append("".join(src) if isinstance(src, list) else str(src))
    return "\n\n".join(cells)


def audit_code_text(code: str, filename: str = "submitted_script.py") -> dict:
    """Analyze Python source code for ML pipeline quality, data leakage, and coding flaws."""
    issues = []
    strengths = []
    score = 100

    def add_issue(severity: str, category: str, line: int | None, message: str, fix: str, penalty: int):
        nonlocal score
        score = max(0, score - penalty)
        issues.append(
            {
                "severity": severity,
                "category": category,
                "line": line,
                "message": message,
                "fix": fix,
            }
        )

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return {
            "file": filename,
            "code_score": 10,
            "syntax_valid": False,
            "issues": [
                {
                    "severity": "CRITICAL",
                    "category": "Syntax",
                    "line": exc.lineno,
                    "message": f"SyntaxError: {exc.msg}",
                    "fix": "Fix the Python syntax error before running or evaluating the model.",
                }
            ],
            "strengths": [],
            "weaknesses": [f"Code cannot parse due to SyntaxError on line {exc.lineno}."],
            "tips": ["Run `python -m py_compile` locally to fix syntax errors."],
        }

    split_lines = []
    fit_transform_lines = []
    preproc_vars = set()
    used_metrics = set()
    uses_pipeline = False
    uses_cv = False
    uses_model = False
    has_try_except = False
    has_functions = False
    has_docstrings = False
    missing_random_state_lines = []
    logreg_no_max_iter = []
    bare_except_lines = []
    split_without_stratify = []
    eval_on_train_suspected = []

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            has_functions = True
            if ast.get_docstring(node):
                has_docstrings = True

        if isinstance(node, ast.Try):
            has_try_except = True

        if isinstance(node, ast.ExceptHandler) and node.type is None:
            bare_except_lines.append(node.lineno)

        if isinstance(node, ast.Assign):
            if isinstance(node.value, ast.Call):
                fn_name = _get_call_name(node.value)
                if fn_name in PREPROC_CLASSES:
                    for tgt in node.targets:
                        if isinstance(tgt, ast.Name):
                            preproc_vars.add(tgt.id)

        if isinstance(node, ast.Call):
            fn_name = _get_call_name(node)
            if fn_name == "train_test_split":
                split_lines.append(node.lineno)
                kw_names = {kw.arg for kw in node.keywords}
                if "random_state" not in kw_names:
                    missing_random_state_lines.append((node.lineno, "train_test_split"))
                if "stratify" not in kw_names:
                    split_without_stratify.append(node.lineno)

            if fn_name in {"make_pipeline", "Pipeline"}:
                uses_pipeline = True

            if fn_name in {"cross_val_score", "cross_val_predict", "GridSearchCV", "GroupKFold", "StratifiedKFold"}:
                uses_cv = True

            if fn_name in ML_ESTIMATOR_CLASSES:
                uses_model = True
                kw_names = {kw.arg for kw in node.keywords}
                if fn_name in {"RandomForestClassifier", "RandomForestRegressor", "DecisionTreeClassifier", "GradientBoostingClassifier", "MLPClassifier"}:
                    if "random_state" not in kw_names:
                        missing_random_state_lines.append((node.lineno, fn_name))
                if fn_name == "LogisticRegression" and "max_iter" not in kw_names:
                    logreg_no_max_iter.append(node.lineno)

            if fn_name in METRIC_FUNCS:
                used_metrics.add(fn_name)
                for arg in node.args:
                    arg_txt = ast.unparse(arg) if hasattr(ast, "unparse") else ""
                    if "train" in arg_txt.lower() or "_tr" in arg_txt.lower():
                        eval_on_train_suspected.append(node.lineno)

            if isinstance(node.func, ast.Attribute) and node.func.attr in {"fit_transform", "fit"}:
                target_id = node.func.value.id if isinstance(node.func.value, ast.Name) else ""
                if target_id in preproc_vars or any(p.lower() in target_id.lower() for p in ("scaler", "tfidf", "vec", "encoder", "smote")):
                    fit_transform_lines.append((node.lineno, target_id or node.func.attr))

    # Secret scan
    for i, line_txt in enumerate(code.splitlines(), start=1):
        if SECRET_REGEX.search(line_txt):
            add_issue(
                "CRITICAL",
                "Security",
                i,
                "Possible hardcoded API key or secret detected.",
                "Move secrets into environment variables (`os.environ`) or `.env` (never commit keys).",
                20,
            )

    # Data leakage check: fit_transform before train_test_split
    if split_lines:
        first_split = min(split_lines)
        for ft_line, obj_name in fit_transform_lines:
            if ft_line < first_split and not uses_pipeline:
                add_issue(
                    "CRITICAL",
                    "Data Leakage",
                    ft_line,
                    f"Preprocessor `{obj_name}` calls fit/fit_transform on line {ft_line} BEFORE `train_test_split` on line {first_split}.",
                    "Split data first, or wrap preprocessing + model inside `sklearn.pipeline.make_pipeline(...)`.",
                    25,
                )

    if uses_model and not split_lines and not uses_cv:
        add_issue(
            "CRITICAL",
            "Validation",
            None,
            "ML model detected without `train_test_split` or cross-validation.",
            "Split data into train/test sets (or use `StratifiedKFold` / `GroupKFold`) so test scores are honest.",
            25,
        )

    if eval_on_train_suspected:
        add_issue(
            "HIGH",
            "Validation",
            eval_on_train_suspected[0],
            "Metric appears to be evaluated on training variables (`train` / `_tr`).",
            "Always compute metrics on held-out test predictions (`y_test`, `y_pred`).",
            15,
        )

    if missing_random_state_lines:
        ln, what = missing_random_state_lines[0]
        add_issue(
            "WARNING",
            "Reproducibility",
            ln,
            f"`{what}` is missing `random_state` (found {len(missing_random_state_lines)} occurrence(s)).",
            "Pass `random_state=42` so experiments and scores are reproducible.",
            6,
        )

    if split_without_stratify and "Classifier" in code:
        add_issue(
            "WARNING",
            "Splitting",
            split_without_stratify[0],
            "`train_test_split` without `stratify=y` on a classification task.",
            "Add `stratify=y` to preserve class proportions in train and test sets.",
            6,
        )

    if used_metrics == {"accuracy_score"}:
        add_issue(
            "WARNING",
            "Evaluation",
            None,
            "Only `accuracy_score` is reported; imbalanced classes can hide weak minority performance.",
            "Also compute `f1_score(..., average='macro')`, `precision_score`, `recall_score`, and `confusion_matrix`.",
            8,
        )

    if logreg_no_max_iter:
        add_issue(
            "INFO",
            "Convergence",
            logreg_no_max_iter[0],
            "`LogisticRegression()` uses default `max_iter=100`, which often fails to converge.",
            "Set `LogisticRegression(max_iter=1000)`.",
            4,
        )

    if bare_except_lines:
        add_issue(
            "WARNING",
            "Error Handling",
            bare_except_lines[0],
            "Bare `except:` block hides real errors and makes debugging difficult.",
            "Catch specific exceptions (e.g. `except ValueError as exc:`) and log the error.",
            5,
        )

    # Strengths
    if uses_pipeline:
        strengths.append("Uses scikit-learn `Pipeline` / `make_pipeline`, preventing preprocessing data leakage.")
    if uses_cv:
        strengths.append("Uses cross-validation for more reliable performance estimation.")
    if len(used_metrics) >= 2:
        strengths.append(f"Evaluates multiple metrics ({', '.join(sorted(used_metrics))}).")
    if has_functions and has_docstrings:
        strengths.append("Modular code organized into documented functions/classes.")
    elif has_functions:
        strengths.append("Code is structured into reusable functions/classes.")
    if has_try_except and not bare_except_lines:
        strengths.append("Includes explicit exception handling.")
    if not issues:
        strengths.append("Clean ML pipeline with no static leakage or reproducibility flaws detected.")

    weaknesses = [f"[{x['severity']}] ({x['category']}) {x['message']}" for x in issues[:5]]
    tips = list(dict.fromkeys(x["fix"] for x in issues))[:5]
    if not tips:
        tips = ["Code looks solid. Next step: verify behavior on unseen hold-out test data and check calibration."]

    return {
        "file": filename,
        "code_score": int(score),
        "syntax_valid": True,
        "issues": issues,
        "strengths": strengths[:4],
        "weaknesses": weaknesses if weaknesses else ["No major coding flaws found."],
        "tips": tips,
    }


def audit_path(target_path: str | Path) -> dict:
    """Audit a single .py/.ipynb file or recursively audit all Python/notebook files in a folder."""
    path = Path(target_path)
    if not path.exists():
        raise FileNotFoundError(f"Path not found: {path}")

    if path.is_file():
        code = _extract_python_from_ipynb(path) if path.suffix.lower() == ".ipynb" else path.read_text(encoding="utf-8", errors="ignore")
        return audit_code_text(code, filename=path.name)

    files = sorted(list(path.rglob("*.py")) + list(path.rglob("*.ipynb")))
    files = [f for f in files if ".venv" not in f.parts and "__pycache__" not in f.parts]
    if not files:
        return {
            "file": str(path),
            "code_score": 0,
            "syntax_valid": False,
            "issues": [],
            "strengths": [],
            "weaknesses": ["No .py or .ipynb files found in directory."],
            "tips": ["Provide a folder containing Python or Jupyter Notebook model code."],
        }

    file_reports = []
    for f in files:
        code = _extract_python_from_ipynb(f) if f.suffix.lower() == ".ipynb" else f.read_text(encoding="utf-8", errors="ignore")
        file_reports.append(audit_code_text(code, filename=str(f.relative_to(path))))

    avg_score = round(sum(r["code_score"] for r in file_reports) / len(file_reports))
    all_issues = []
    for r in file_reports:
        for iss in r["issues"]:
            all_issues.append({**iss, "file": r["file"]})

    return {
        "file": str(path),
        "files_scanned": len(file_reports),
        "code_score": int(avg_score),
        "syntax_valid": all(r["syntax_valid"] for r in file_reports),
        "issues": all_issues,
        "strengths": list(dict.fromkeys(s for r in file_reports for s in r["strengths"]))[:5],
        "weaknesses": [f"[{i['severity']}] ({i['file']}) {i['message']}" for i in all_issues[:5]] or ["No major coding flaws found."],
        "tips": list(dict.fromkeys(i["fix"] for i in all_issues))[:5] or ["All scanned files passed static ML checks."],
        "per_file": file_reports,
    }


def _get_call_name(node: ast.Call) -> str:
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return ""
