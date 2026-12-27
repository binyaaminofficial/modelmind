"""
ModelMind Dependency Checker & Safe Auto-Installer
Detects required Python packages for any of the 27 model formats or .ipynb imports,
reports clearly what is installed vs missing, and can auto-install missing
whitelisted PyPI packages via `pip` before running a model or notebook.
"""

import importlib.util
from pathlib import Path
import subprocess
import sys

# Map model extension -> list of alternative runtime modules (any one present = satisfied)
# and the recommended pip package to install if none are present.
FORMAT_DEPENDENCIES = {
    ".pkl": {"check_any": ["joblib", "sklearn"], "pip": ["scikit-learn", "joblib"]},
    ".pickle": {"check_any": ["joblib"], "pip": ["joblib"]},
    ".joblib": {"check_any": ["joblib"], "pip": ["joblib"]},
    ".onnx": {"check_any": ["onnxruntime"], "pip": ["onnxruntime"]},
    ".pt": {"check_any": ["torch"], "pip": ["torch", "torchvision"]},
    ".pth": {"check_any": ["torch"], "pip": ["torch", "torchvision"]},
    ".ckpt": {"check_any": ["torch"], "pip": ["torch"]},
    ".bin": {"check_any": ["torch"], "pip": ["torch"]},
    ".safetensors": {"check_any": ["safetensors"], "pip": ["safetensors"]},
    ".gguf": {"check_any": ["llama_cpp"], "pip": ["llama-cpp-python"]},
    ".h5": {"check_any": ["tensorflow"], "pip": ["tensorflow"]},
    ".hdf5": {"check_any": ["tensorflow", "h5py"], "pip": ["tensorflow"]},
    ".keras": {"check_any": ["keras", "tensorflow"], "pip": ["tensorflow"]},
    ".pb": {"check_any": ["tensorflow"], "pip": ["tensorflow"]},
    ".tflite": {"check_any": ["ai_edge_litert", "tflite_runtime", "tensorflow"], "pip": ["ai-edge-litert"]},
    ".mlmodel": {"check_any": ["coremltools"], "pip": ["coremltools"]},
    ".mlpackage": {"check_any": ["coremltools"], "pip": ["coremltools"]},
    ".pmml": {"check_any": ["pypmml"], "pip": ["pypmml"]},
    ".npy": {"check_any": ["numpy"], "pip": ["numpy"]},
    ".npz": {"check_any": ["numpy"], "pip": ["numpy"]},
    ".mar": {"check_any": ["torch"], "pip": ["torch"]},
    "huggingface": {"check_any": ["transformers", "torch"], "pip": ["transformers", "torch"]},
    "image": {"check_any": ["PIL"], "pip": ["pillow"]},
}

# Safe whitelist mapping import top-level name -> PyPI package name (for .ipynb / .py)
IMPORT_TO_PIP = {
    "sklearn": "scikit-learn",
    "pandas": "pandas",
    "numpy": "numpy",
    "matplotlib": "matplotlib",
    "seaborn": "seaborn",
    "scipy": "scipy",
    "joblib": "joblib",
    "PIL": "pillow",
    "cv2": "opencv-python",
    "torch": "torch",
    "torchvision": "torchvision",
    "tensorflow": "tensorflow",
    "keras": "keras",
    "onnxruntime": "onnxruntime",
    "xgboost": "xgboost",
    "lightgbm": "lightgbm",
    "catboost": "catboost",
    "transformers": "transformers",
    "safetensors": "safetensors",
    "nltk": "nltk",
    "spacy": "spacy",
    "streamlit": "streamlit",
    "plotly": "plotly",
    "imbalanced_learn": "imbalanced-learn",
    "imblearn": "imbalanced-learn",
}

ALLOWED_PIP_PACKAGES = set(IMPORT_TO_PIP.values()) | {
    pkg for spec in FORMAT_DEPENDENCIES.values() for pkg in spec["pip"]
}


def is_module_installed(module_name: str) -> bool:
    return importlib.util.find_spec(module_name) is not None


def check_format_dependencies(ext_or_key: str) -> dict:
    """Return installed vs missing packages for a model extension or task key."""
    key = ext_or_key.lower()
    spec = FORMAT_DEPENDENCIES.get(key)
    if not spec:
        return {
            "target": key,
            "satisfied": True,
            "installed": [],
            "missing_pip": [],
            "install_command": None,
            "note": f"No auto-installable runtime mapped for `{key}` (inspects structurally or evaluate via predictions CSV).",
        }

    installed = [m for m in spec["check_any"] if is_module_installed(m)]
    # If check_any lists alternatives (e.g. tflite -> ai_edge_litert OR tensorflow), one is enough,
    # except for multi-package tasks like huggingface where BOTH transformers & torch are needed.
    if key == "huggingface":
        missing_mods = [m for m in spec["check_any"] if not is_module_installed(m)]
        satisfied = len(missing_mods) == 0
        missing_pip = [IMPORT_TO_PIP.get(m, m) for m in missing_mods]
    else:
        satisfied = len(installed) > 0
        missing_pip = [] if satisfied else list(spec["pip"])

    return {
        "target": key,
        "satisfied": satisfied,
        "installed": installed,
        "missing_pip": missing_pip,
        "install_command": f"pip install {' '.join(missing_pip)}" if missing_pip else None,
        "note": "All required packages are installed." if satisfied else f"Missing package(s): {', '.join(missing_pip)}",
    }


def check_imports_dependencies(import_names: list[str]) -> dict:
    """Given top-level import names from a .py or .ipynb file, report missing whitelisted pip packages."""
    installed = []
    missing_pip = []
    unknown = []

    for mod in sorted(set(import_names)):
        if is_module_installed(mod):
            installed.append(mod)
        elif mod in IMPORT_TO_PIP:
            pkg = IMPORT_TO_PIP[mod]
            if pkg not in missing_pip:
                missing_pip.append(pkg)
        else:
            unknown.append(mod)

    return {
        "satisfied": len(missing_pip) == 0 and len(unknown) == 0,
        "installed": installed,
        "missing_pip": missing_pip,
        "unknown_modules": unknown,
        "install_command": f"pip install {' '.join(missing_pip)}" if missing_pip else None,
    }


def install_packages(packages: list[str], timeout_sec: int = 300) -> dict:
    """
    Safely auto-install whitelisted PyPI packages into the active Python environment.
    """
    clean_pkgs = [p for p in dict.fromkeys(packages) if p in ALLOWED_PIP_PACKAGES]
    rejected = [p for p in packages if p not in ALLOWED_PIP_PACKAGES]
    if not clean_pkgs:
        return {
            "success": False,
            "installed": [],
            "rejected": rejected,
            "stdout": "",
            "stderr": f"No whitelisted packages to install (rejected: {rejected}).",
        }

    cmd = [sys.executable, "-m", "pip", "install", *clean_pkgs]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec)
        return {
            "success": proc.returncode == 0,
            "installed": clean_pkgs if proc.returncode == 0 else [],
            "rejected": rejected,
            "stdout": proc.stdout[-2500:],
            "stderr": proc.stderr[-1500:],
        }
    except subprocess.TimeoutExpired:
        return {
            "success": False,
            "installed": [],
            "rejected": rejected,
            "stdout": "",
            "stderr": f"pip install timed out after {timeout_sec}s.",
        }


def ensure_format_ready(ext_or_key: str, auto_install: bool = False) -> dict:
    """Check dependencies for a model format and optionally auto-install if missing."""
    status = check_format_dependencies(ext_or_key)
    if status["satisfied"] or not status["missing_pip"] or not auto_install:
        return {**status, "auto_installed": []}

    install_res = install_packages(status["missing_pip"])
    updated = check_format_dependencies(ext_or_key)
    return {
        **updated,
        "auto_installed": install_res["installed"],
        "install_log": install_res["stdout"] if install_res["success"] else install_res["stderr"],
        "install_success": install_res["success"],
    }
