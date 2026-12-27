"""
ModelMind IPYNB Notebook Understander & Runner
Parses Jupyter Notebooks (.ipynb), understands the ML task/domain/algorithms/datasets,
runs static code & data-leakage auditing, and can safely execute the notebook code
in a subprocess to capture outputs, errors, and generated predictions/models.
"""

import ast
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

from code_auditor import audit_code_text
from dependency_manager import check_imports_dependencies, install_packages


IMAGE_HINTS = {"torchvision", "cv2", "PIL", "ImageDataGenerator", "Conv2D", "ResNet", "EfficientNet", "cifar", "mnist", "image"}
TEXT_HINTS = {"TfidfVectorizer", "CountVectorizer", "transformers", "nltk", "spacy", "fake", "news", "sentiment", "bert", "token"}
CHATBOT_HINTS = {"openai", "genai", "langchain", "chatbot", "streamlit", "gradio", "ollama", "Agent", "ChatPromptTemplate"}
TABULAR_HINTS = {"RandomForest", "LogisticRegression", "XGBClassifier", "LGBMClassifier", "StandardScaler", "read_csv", "DecisionTree", "SVC", "KNeighbors"}


def _clean_cell_source(src: str) -> str:
    """Comment out Jupyter line/cell magics and shell bangs so script runs in plain Python."""
    cleaned_lines = []
    lines = src.splitlines()
    if lines and lines[0].strip().startswith("%%"):
        return "\n".join(f"# [cell magic skipped] {ln}" for ln in lines)
    for ln in lines:
        stripped = ln.lstrip()
        if stripped.startswith("%") or stripped.startswith("!"):
            cleaned_lines.append(f"# [magic/shell skipped] {ln}")
        else:
            cleaned_lines.append(ln)
    return "\n".join(cleaned_lines)


def understand_ipynb(ipynb_path: str | Path) -> dict:
    """
    Parse an .ipynb file without executing it:
    - Extracts code cells, markdown cells, imports, algorithms, datasets, metrics
    - Infers task domain (Image / Text / Tabular / Chatbot-Agentic)
    - Runs full static AST Code Audit (Code Quality Score, Data Leakage, Bugs, Fixes)
    """
    path = Path(ipynb_path)
    if not path.exists():
        raise FileNotFoundError(f"Notebook not found: {path}")

    raw = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
    cells = raw.get("cells", [])
    code_cells = []
    md_cells = []

    for idx, cell in enumerate(cells):
        src = cell.get("source", [])
        text = "".join(src) if isinstance(src, list) else str(src)
        if cell.get("cell_type") == "code" and text.strip():
            code_cells.append((idx + 1, text))
        elif cell.get("cell_type") == "markdown" and text.strip():
            md_cells.append(text.strip())

    cleaned_script = "\n\n".join(_clean_cell_source(c) for _, c in code_cells)
    code_audit = audit_code_text(cleaned_script, filename=path.name)

    # Extract imports, estimators, file paths, and task domain
    imports = set()
    calls = set()
    file_refs = []
    try:
        tree = ast.parse(cleaned_script)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imports.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.add(node.module.split(".")[0])
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    calls.add(node.func.id)
                elif isinstance(node.func, ast.Attribute):
                    calls.add(node.func.attr)
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                if any(ext in node.value.lower() for ext in (".csv", ".pkl", ".joblib", ".pt", ".h5", ".json")):
                    file_refs.append(node.value)
    except SyntaxError:
        pass

    combined_text = (cleaned_script + " " + " ".join(md_cells)).lower()
    detected_domains = []
    if any(h.lower() in combined_text for h in IMAGE_HINTS):
        detected_domains.append("Image / Vision")
    if any(h.lower() in combined_text for h in TEXT_HINTS):
        detected_domains.append("Text / NLP")
    if any(h.lower() in combined_text for h in CHATBOT_HINTS):
        detected_domains.append("Chatbot / Agentic AI")
    if any(h.lower() in combined_text for h in TABULAR_HINTS) or not detected_domains:
        detected_domains.append("Tabular / Classic ML")

    # Detect existing saved outputs inside notebook cells (if user already ran it)
    printed_outputs = []
    for cell in cells:
        if cell.get("cell_type") == "code":
            for out in cell.get("outputs", []):
                if out.get("output_type") == "stream":
                    txt = "".join(out.get("text", []))
                    if txt.strip():
                        printed_outputs.append(txt.strip())
                elif out.get("output_type") in ("execute_result", "display_data"):
                    data = out.get("data", {})
                    if "text/plain" in data:
                        txt = "".join(data["text/plain"])
                        if txt.strip():
                            printed_outputs.append(txt.strip())

    # Look for accuracy / f1 / mae numbers already recorded in notebook outputs
    reported_scores = re.findall(
        r"(accuracy|f1|precision|recall|mae|r2|auc|loss)\s*[:=]\s*([0-9]*\.?[0-9]+%?)",
        "\n".join(printed_outputs),
        re.IGNORECASE,
    )

    dep_status = check_imports_dependencies(sorted(imports))

    return {
        "file": path.name,
        "path": str(path),
        "n_code_cells": len(code_cells),
        "n_markdown_cells": len(md_cells),
        "detected_domains": detected_domains,
        "imports": sorted(imports),
        "dependencies": dep_status,
        "key_calls": sorted(c for c in calls if any(k in c for k in ("Classifier", "Regressor", "Vectorizer", "Scaler", "Model", "Sequential", "train_test_split", "score", "fit", "predict", "pipeline")))[:25],
        "referenced_files": sorted(set(file_refs))[:15],
        "saved_output_preview": "\n".join(printed_outputs)[:1200],
        "reported_scores_in_outputs": reported_scores[:15],
        "cleaned_script": cleaned_script,
        "code_audit": code_audit,
    }


def run_ipynb(ipynb_path: str | Path, timeout_sec: int = 45, work_dir: str | Path | None = None, auto_install: bool = False) -> dict:
    """
    Safely execute the Python cells of an .ipynb file in a subprocess with timeout.
    If `auto_install=True`, automatically installs any missing whitelisted pip packages first.
    """
    info = understand_ipynb(ipynb_path)
    auto_installed = []
    deps = info.get("dependencies", {})
    if auto_install and deps.get("missing_pip"):
        inst = install_packages(deps["missing_pip"])
        auto_installed = inst.get("installed", [])
        info["dependencies"] = check_imports_dependencies(info["imports"])
        info["auto_install_log"] = inst

    path = Path(ipynb_path)
    cwd = Path(work_dir) if work_dir else path.parent

    before_files = {p.name for p in cwd.glob("*") if p.is_file()}

    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tmp:
        tmp.write("# Auto-extracted from " + path.name + "\n")
        tmp.write("import matplotlib\nmatplotlib.use('Agg')\n")
        tmp.write(info["cleaned_script"])
        tmp_path = Path(tmp.name)

    start = time.time()
    try:
        proc = subprocess.run(
            [sys.executable, str(tmp_path)],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        elapsed = round(time.time() - start, 2)
        timed_out = False
        rc = proc.returncode
        stdout = proc.stdout.strip()
        stderr = proc.stderr.strip()
    except subprocess.TimeoutExpired as exc:
        elapsed = round(time.time() - start, 2)
        timed_out = True
        rc = -1
        stdout = (exc.stdout or "").strip() if isinstance(exc.stdout, str) else ""
        stderr = f"Execution timed out after {timeout_sec}s."
    finally:
        tmp_path.unlink(missing_ok=True)

    after_files = {p.name for p in cwd.glob("*") if p.is_file()}
    new_files = sorted(after_files - before_files)
    extracted_scores = re.findall(
        r"(accuracy|f1|precision|recall|mae|r2|auc|loss)\s*[:=]\s*([0-9]*\.?[0-9]+%?)",
        stdout,
        re.IGNORECASE,
    )

    return {
        **info,
        "executed": True,
        "auto_installed": auto_installed,
        "success": rc == 0 and not timed_out,
        "return_code": rc,
        "timed_out": timed_out,
        "elapsed_sec": elapsed,
        "stdout": stdout[:3000],
        "stderr": stderr[:2000],
        "new_files_created": new_files,
        "extracted_scores": extracted_scores[:15],
    }
