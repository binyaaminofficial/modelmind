"""
ModelMind Universal 27-Format Model Registry, Binary/Metadata Inspector & Runtime Adapters
Supports inspection + execution (where runtime is present) across:
  .pb, .pt, .pth, .safetensors, .onnx, .gguf, .ggml, .h5, .hdf5, .keras,
  .tflite, .mlmodel, .mlpackage, .bin, .ckpt, .pkl, .pickle, .joblib,
  .trt, .engine, .pte, .caffemodel, .params, .mar, .pmml, .npy, .npz
"""

import json
from pathlib import Path
import struct
import xml.etree.ElementTree as ET
import zipfile
import numpy as np
import pandas as pd

from dependency_manager import check_format_dependencies

MODEL_FORMAT_REGISTRY = {
    ".pkl": ("Scikit-learn / Python Pickle", "Classical ML / Pipeline", True),
    ".pickle": ("Python Pickle Serialized Model", "Classical ML / Pipeline", True),
    ".joblib": ("Joblib Serialized Model", "Classical ML / Pipeline", True),
    ".onnx": ("ONNX (Open Neural Network Exchange)", "Cross-Platform IR", True),
    ".pt": ("PyTorch / TorchScript Model", "Deep Learning", True),
    ".pth": ("PyTorch Weights / Checkpoint", "Deep Learning", True),
    ".ckpt": ("PyTorch Lightning / Training Checkpoint", "Deep Learning", True),
    ".bin": ("HuggingFace / PyTorch Binary Weights", "Deep Learning / NLP", True),
    ".safetensors": ("HuggingFace SafeTensors Weights", "Deep Learning / LLM", True),
    ".gguf": ("GGUF Quantized LLM (llama.cpp)", "Quantized LLM", True),
    ".ggml": ("GGML Legacy Quantized LLM", "Quantized LLM", False),
    ".h5": ("HDF5 / Keras Model", "Deep Learning", True),
    ".hdf5": ("HDF5 Scientific / Keras Weights", "Deep Learning", True),
    ".keras": ("Keras v3 Archive Model", "Deep Learning", True),
    ".pb": ("TensorFlow Frozen Graph / SavedModel Protobuf", "Deep Learning", True),
    ".tflite": ("TensorFlow Lite / LiteRT Edge Model", "Edge / Mobile", True),
    ".mlmodel": ("Apple CoreML Model", "Edge / Apple Silicon", False),
    ".mlpackage": ("Apple CoreML Package", "Edge / Apple Silicon", False),
    ".trt": ("NVIDIA TensorRT Serialized Engine", "GPU Inference Engine", False),
    ".engine": ("NVIDIA TensorRT Engine", "GPU Inference Engine", False),
    ".pte": ("PyTorch ExecuTorch Edge Program", "Edge / Mobile", False),
    ".caffemodel": ("Caffe Binary Model Weights", "Legacy Vision DL", False),
    ".params": ("Apache MXNet Model Parameters", "Deep Learning", False),
    ".mar": ("TorchServe Model Archive (.mar)", "Serving Archive", True),
    ".pmml": ("PMML (Predictive Model Markup Language)", "Cross-Platform XML ML", True),
    ".npy": ("NumPy Single Array Weights", "Array / Parameters", True),
    ".npz": ("NumPy Compressed Weights Archive", "Array / Parameters", True),
}

ALL_MODEL_EXTENSIONS = tuple(MODEL_FORMAT_REGISTRY.keys())


def inspect_model_file(model_path: str | Path) -> dict:
    """
    Safely inspect ANY of the 27 model formats without requiring heavy frameworks.
    Extracts architecture, tensor shapes, parameter counts, features, magic bytes,
    and actionable strengths/weaknesses/tips.
    """
    p = Path(model_path)
    if not p.exists():
        raise FileNotFoundError(f"Model file not found: {p}")

    ext = p.suffix.lower()
    size_bytes = p.stat().st_size if p.is_file() else sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
    size_mb = round(size_bytes / (1024 * 1024), 4)
    framework, category, cpu_runnable = MODEL_FORMAT_REGISTRY.get(
        ext, ("Unknown Model Format", "Unknown", False)
    )

    details = {}
    strengths = []
    weaknesses = []
    tips = []

    if ext == ".safetensors":
        details = _inspect_safetensors(p)
        if "error" not in details:
            strengths.append(f"Safe zero-copy format with {details['tensor_count']} tensors and {details['total_params']:,} parameters.")
            if details.get("has_nan_or_unusual_dtype"):
                weaknesses.append("Contains mixed or unusual dtypes; verify quantization precision.")
        else:
            weaknesses.append(details["error"])
        tips.append("Load with `safetensors` + `transformers`/`torch`, or export predictions CSV to run ModelMind accuracy estimation.")

    elif ext == ".gguf":
        details = _inspect_gguf(p)
        if details.get("valid_magic"):
            strengths.append(f"Valid GGUF v{details['version']} quantized LLM ({details['tensor_count']} tensors, {details['kv_count']} metadata entries).")
        else:
            weaknesses.append("Invalid GGUF magic header; file may be corrupted or not true GGUF.")
        tips.append("Run prompts via `llama-cpp-python` or Ollama and evaluate answers in ModelMind's Quality Review tab.")

    elif ext == ".ggml":
        raw_head = p.read_bytes()[:4]
        details = {"magic_hex": raw_head.hex(), "size_mb": size_mb}
        weaknesses.append("GGML is a legacy format superseded by GGUF.")
        tips.append("Convert to GGUF or run prompt-response tests and check consistency in Quality Review.")

    elif ext == ".pmml":
        details = _inspect_pmml(p)
        if "error" not in details:
            strengths.append(f"Valid PMML v{details.get('pmml_version', '?')} ({details.get('model_tag', 'Model')}) with {len(details.get('features', []))} input fields.")
        else:
            weaknesses.append(details["error"])
        tips.append("Portable XML standard; run via `pypmml` / `jpmml` or supply test predictions CSV.")

    elif ext == ".mar":
        details = _inspect_mar(p)
        if "error" not in details:
            strengths.append(f"Valid TorchServe archive (`{details.get('model_name', p.stem)}`, handler: `{details.get('handler', 'unknown')}`).")
        else:
            weaknesses.append(details["error"])
        tips.append("Unpack `.mar` (zip) to extract the inner `.pt`/`.pth` model or serve via `torchserve`.")

    elif ext == ".keras":
        details = _inspect_keras_v3(p)
        if "error" not in details:
            strengths.append(f"Keras v3 archive ({details.get('keras_version', '3.x')}) with {details.get('layer_count', '?')} layers.")
        else:
            weaknesses.append(details["error"])
        tips.append("Run tabular/image inference with `tensorflow>=2.16` or `keras>=3.0` + test CSV/image folder.")

    elif ext in (".npy", ".npz"):
        details = _inspect_numpy_weights(p, ext)
        if "error" not in details:
            strengths.append(f"Clean NumPy parameter file ({details['array_count']} array(s), {details['total_params']:,} values).")
            if details.get("nan_count", 0) > 0 or details.get("inf_count", 0) > 0:
                weaknesses.append(f"Numerical instability detected: {details['nan_count']} NaN and {details['inf_count']} Inf values.")
                tips.append("Inspect training gradients/normalization — weights contain NaN/Inf values.")
        else:
            weaknesses.append(details["error"])

    elif ext in (".pkl", ".pickle", ".joblib"):
        details = _inspect_sklearn_or_joblib(p)
        if "error" not in details:
            strengths.append(f"Loaded `{details.get('estimator_class')}` ({details.get('n_features_in_', '?')} expected features).")
            if details.get("has_predict_proba"):
                strengths.append("Exposes `predict_proba` — supports full ModelMind-Main/Extended confidence signs.")
            else:
                weaknesses.append("No `predict_proba` method; falls back to ModelMind-Light unless wrapped in `CalibratedClassifierCV`.")
        else:
            weaknesses.append(details["error"])
        tips.append("Pair with a test CSV to execute automatic inference, perturbation stability, and Mode A/B scoring.")

    elif ext == ".tflite":
        head = p.read_bytes()[:8]
        is_tflite = b"TFL3" in head
        details = {"valid_tfl3_header": is_tflite, "size_mb": size_mb}
        if is_tflite:
            strengths.append("Valid TFL3 FlatBuffer edge model ready for mobile/IoT deployment.")
        else:
            weaknesses.append("TFL3 FlatBuffer identifier not found in header.")
        tips.append("Run inference via `ai-edge-litert` / `tensorflow.lite.Interpreter` + test CSV.")

    elif ext in (".h5", ".hdf5"):
        sig = p.read_bytes()[:8]
        valid_hdf5 = sig == b"\x89HDF\r\n\x1a\n"
        details = {"valid_hdf5_signature": valid_hdf5, "size_mb": size_mb}
        if valid_hdf5:
            strengths.append("Valid HDF5 binary signature.")
        else:
            weaknesses.append("File does not start with standard HDF5 magic bytes.")
        tips.append("Run with `tensorflow` (`tf.keras.models.load_model`) + test CSV or image folder.")

    elif ext in (".pt", ".pth", ".ckpt", ".bin"):
        is_zip = zipfile.is_zipfile(p)
        details = {"pytorch_zip_archive": is_zip, "archive_entries": zipfile.ZipFile(p).namelist()[:12] if is_zip else [], "size_mb": size_mb}
        if is_zip:
            strengths.append(f"Valid PyTorch zip-based checkpoint/TorchScript archive ({len(details['archive_entries'])}+ entries).")
        else:
            strengths.append(f"Binary weight/checkpoint file ({size_mb} MB).")
        tips.append("TorchScript `.pt`/`.pth` models run directly when `torch` is installed + test CSV or image folder.")

    elif ext == ".onnx":
        details = {"size_mb": size_mb}
        strengths.append("Portable ONNX IR graph compatible across CPU, GPU, and edge runtimes.")
        tips.append("Run automatically via `onnxruntime` (`pip install onnxruntime`) + numeric test CSV.")

    elif ext == ".pb":
        details = _inspect_pb(p)
        if details.get("kind") == "SavedModel":
            strengths.append(
                f"TensorFlow SavedModel graph ({details['nodes']} nodes, tags={details.get('tags')})."
            )
            if details.get("input_signatures"):
                strengths.append(f"Inputs: {details['input_signatures']} | Outputs: {details.get('output_signatures')}")
            if not details.get("has_variables_dir"):
                weaknesses.append(
                    "Missing `variables/` folder next to `saved_model.pb`: TensorFlow SavedModel stores trained weights inside `variables/`, so `saved_model.pb` alone cannot run inference."
                )
                tips.append(
                    "Copy the `variables/` folder alongside `saved_model.pb` (into the same folder) AND provide matching inputs (e.g., an image folder or test CSV) to run it live."
                )
            else:
                strengths.append("`variables/` weights directory found alongside `saved_model.pb` — ready for TensorFlow inference.")
                tips.append("Run via `Judge Model -> Saved Model + Image Folder / Test CSV` (or place matching inputs in the folder).")
        elif details.get("kind") == "FrozenGraph":
            strengths.append(f"TensorFlow Frozen Graph (.pb) with {details['nodes']} nodes and {details['const_nodes']} embedded weight tensors.")
            tips.append("Provide matching test inputs (CSV or image folder) to run Frozen Graph inference.")
        else:
            strengths.append("TensorFlow Protobuf graph detected.")
            if details.get("error"):
                weaknesses.append(details["error"])
            tips.append("Ensure `tensorflow` is installed and provide either `variables/` (for SavedModel) or a Frozen Graph `.pb`.")

    elif ext in (".mlmodel", ".mlpackage"):
        details = {"size_mb": size_mb, "is_package_dir": p.is_dir()}
        weaknesses.append("CoreML execution is native to macOS/iOS (`coremltools`).")
        tips.append("Use `coremltools` on macOS or convert/export predictions CSV to evaluate accuracy in ModelMind.")

    elif ext in (".trt", ".engine"):
        details = {"size_mb": size_mb}
        weaknesses.append("TensorRT engines are bound to the exact NVIDIA GPU architecture & TensorRT version they were built on.")
        tips.append("Export source model as `.onnx` or generate predictions CSV on target GPU for ModelMind evaluation.")

    elif ext == ".pte":
        details = {"size_mb": size_mb}
        strengths.append("ExecuTorch `.pte` mobile/embedded program detected.")
        tips.append("Evaluate via `executorch` runtime or upload test predictions CSV.")

    elif ext in (".caffemodel", ".params"):
        details = {"size_mb": size_mb}
        weaknesses.append(f"Legacy framework weights (`{framework}`) require architecture definition file (`.prototxt` / `-symbol.json`) alongside weights.")
        tips.append("Convert to `.onnx` or export model predictions CSV to run full ModelMind diagnostics.")

    dep_status = check_format_dependencies(ext)
    if not dep_status["satisfied"] and dep_status["install_command"]:
        weaknesses.append(f"Missing Python package(s) to run `{ext}`: `{', '.join(dep_status['missing_pip'])}`.")
        tips.insert(0, f"Install required package(s): `{dep_status['install_command']}` (or enable Auto-Install in ModelMind).")
    elif dep_status["installed"]:
        strengths.append(f"Runtime ready on this system (`{', '.join(dep_status['installed'])}` installed).")

    return {
        "file": p.name,
        "extension": ext,
        "framework": framework,
        "category": category,
        "size_mb": size_mb,
        "cpu_runnable_when_runtime_installed": cpu_runnable,
        "dependencies": dep_status,
        "details": details,
        "strengths": strengths or [f"Recognized `{framework}` format ({size_mb} MB)."],
        "weaknesses": weaknesses or ["No structural defects detected in file header/container."],
        "tips": tips or ["Provide a test dataset CSV or predictions CSV for behavioral accuracy analysis."],
    }


def _inspect_safetensors(p: Path) -> dict:
    try:
        with p.open("rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            if hdr_len > 50_000_000:
                return {"error": "Header size unexpectedly large (>50MB)."}
            hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        meta = hdr.pop("__metadata__", {})
        total_params = 0
        dtypes = set()
        sample_tensors = {}
        for name, info in hdr.items():
            shape = info.get("shape", [])
            dtypes.add(info.get("dtype", "?"))
            n_el = int(np.prod(shape)) if shape else 0
            total_params += n_el
            if len(sample_tensors) < 8:
                sample_tensors[name] = {"dtype": info.get("dtype"), "shape": shape}
        return {
            "tensor_count": len(hdr),
            "total_params": total_params,
            "dtypes": sorted(dtypes),
            "metadata": meta,
            "sample_tensors": sample_tensors,
        }
    except Exception as exc:
        return {"error": f"Failed to parse SafeTensors header: {exc}"}


def _inspect_gguf(p: Path) -> dict:
    try:
        with p.open("rb") as f:
            magic = f.read(4)
            if magic != b"GGUF":
                return {"valid_magic": False, "magic": magic.hex()}
            version = struct.unpack("<I", f.read(4))[0]
            tensor_count = struct.unpack("<Q", f.read(8))[0]
            kv_count = struct.unpack("<Q", f.read(8))[0]
        return {
            "valid_magic": True,
            "version": version,
            "tensor_count": tensor_count,
            "kv_count": kv_count,
        }
    except Exception as exc:
        return {"valid_magic": False, "error": str(exc)}


def _inspect_pmml(p: Path) -> dict:
    try:
        root = ET.parse(p).getroot()
        pmml_ver = root.attrib.get("version", "unknown")
        features = []
        model_tag = "Unknown"
        for elem in root:
            tag = elem.tag.split("}")[-1]
            if tag == "DataDictionary":
                for df in elem:
                    if df.tag.split("}")[-1] == "DataField":
                        features.append(df.attrib.get("name", "?"))
            elif tag.endswith("Model") or tag in ("MiningModel", "NeuralNetwork", "SupportVectorMachineModel", "NaiveBayesModel"):
                model_tag = tag
        return {"pmml_version": pmml_ver, "model_tag": model_tag, "features": features[:30]}
    except Exception as exc:
        return {"error": f"Failed to parse PMML XML: {exc}"}


def _inspect_mar(p: Path) -> dict:
    try:
        with zipfile.ZipFile(p, "r") as zf:
            names = zf.namelist()
            manifest = {}
            if "MAR-INF/MANIFEST.json" in names:
                manifest = json.loads(zf.read("MAR-INF/MANIFEST.json").decode("utf-8"))
        m_info = manifest.get("model", {})
        return {
            "model_name": m_info.get("modelName", p.stem),
            "model_version": m_info.get("modelVersion"),
            "handler": m_info.get("handler"),
            "serialized_file": m_info.get("serializedFile"),
            "runtime": manifest.get("runtime"),
            "archive_files": names[:15],
        }
    except Exception as exc:
        return {"error": f"Invalid .mar archive: {exc}"}


def _inspect_keras_v3(p: Path) -> dict:
    try:
        with zipfile.ZipFile(p, "r") as zf:
            names = zf.namelist()
            meta = json.loads(zf.read("metadata.json").decode("utf-8")) if "metadata.json" in names else {}
            cfg = json.loads(zf.read("config.json").decode("utf-8")) if "config.json" in names else {}
        layers = cfg.get("config", {}).get("layers", [])
        return {
            "keras_version": meta.get("keras_version", "3.x"),
            "class_name": cfg.get("class_name"),
            "layer_count": len(layers),
            "layer_types": [l.get("class_name") for l in layers[:12]],
        }
    except Exception as exc:
        return {"error": f"Failed to inspect .keras archive: {exc}"}


def _inspect_numpy_weights(p: Path, ext: str) -> dict:
    try:
        obj = np.load(p, allow_pickle=False)
        if ext == ".npy":
            arrs = {"array_0": obj}
        else:
            arrs = {k: obj[k] for k in obj.files}
        total_params = sum(int(a.size) for a in arrs.values())
        nan_count = sum(int(np.isnan(a).sum()) for a in arrs.values() if np.issubdtype(a.dtype, np.floating))
        inf_count = sum(int(np.isinf(a).sum()) for a in arrs.values() if np.issubdtype(a.dtype, np.floating))
        shapes = {k: list(v.shape) for k, v in list(arrs.items())[:10]}
        return {
            "array_count": len(arrs),
            "total_params": total_params,
            "nan_count": nan_count,
            "inf_count": inf_count,
            "sample_shapes": shapes,
        }
    except Exception as exc:
        return {"error": f"Failed to load NumPy file: {exc}"}


def _inspect_pb(p: Path) -> dict:
    """Inspect a TensorFlow .pb file (SavedModel or Frozen GraphDef) using tensorflow protobuf if available."""
    has_vars = (p.parent / "variables").is_dir() and any((p.parent / "variables").glob("variables.index"))
    try:
        import os
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
        from tensorflow.core.framework import graph_pb2
        from tensorflow.core.protobuf import saved_model_pb2

        raw = p.read_bytes()
        sm = saved_model_pb2.SavedModel()
        sm.ParseFromString(raw)
        if len(sm.meta_graphs) > 0:
            mg = sm.meta_graphs[0]
            in_sigs, out_sigs = {}, {}
            for sig_name, sig in mg.signature_def.items():
                if sig_name == "__saved_model_init_op":
                    continue
                for n, v in sig.inputs.items():
                    in_sigs[f"{sig_name}.{n}"] = [int(d.size) for d in v.tensor_shape.dim]
                for n, v in sig.outputs.items():
                    out_sigs[f"{sig_name}.{n}"] = [int(d.size) for d in v.tensor_shape.dim]
            return {
                "kind": "SavedModel",
                "tags": list(mg.meta_info_def.tags),
                "nodes": len(mg.graph_def.node),
                "has_variables_dir": has_vars,
                "input_signatures": in_sigs,
                "output_signatures": out_sigs,
                "size_mb": round(p.stat().st_size / (1024 * 1024), 4),
            }

        gd = graph_pb2.GraphDef()
        gd.ParseFromString(raw)
        if len(gd.node) > 0:
            const_nodes = sum(1 for n in gd.node if n.op == "Const")
            return {
                "kind": "FrozenGraph",
                "nodes": len(gd.node),
                "const_nodes": const_nodes,
                "has_variables_dir": has_vars,
                "size_mb": round(p.stat().st_size / (1024 * 1024), 4),
            }
    except ImportError:
        return {"kind": "Protobuf", "has_variables_dir": has_vars, "note": "Install `tensorflow` for deep .pb signature inspection."}
    except Exception as exc:
        return {"kind": "Protobuf", "has_variables_dir": has_vars, "error": str(exc)}
    return {"kind": "Protobuf", "has_variables_dir": has_vars}


def _inspect_sklearn_or_joblib(p: Path) -> dict:
    try:
        import joblib
        model = joblib.load(p)
        return {
            "estimator_class": type(model).__name__,
            "has_predict": hasattr(model, "predict"),
            "has_predict_proba": hasattr(model, "predict_proba"),
            "n_features_in_": int(getattr(model, "n_features_in_", 0)) or None,
            "classes_": [str(c) for c in getattr(model, "classes_", [])][:50],
            "feature_names_in_": [str(f) for f in getattr(model, "feature_names_in_", [])],
        }
    except Exception as exc:
        return {"error": f"Could not deserialize model: {exc}"}


def run_tflite_tabular_model(
    model_path: str | Path,
    test_csv_path: str | Path,
    target_col: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run a .tflite model on numeric tabular test CSV using ai_edge_litert, tflite_runtime, or tensorflow."""
    Interpreter = None
    for mod_path in ("ai_edge_litert.interpreter", "tflite_runtime.interpreter", "tensorflow.lite"):
        try:
            mod = __import__(mod_path, fromlist=["Interpreter"])
            Interpreter = getattr(mod, "Interpreter")
            break
        except ImportError:
            continue
    if Interpreter is None:
        raise ImportError(
            "Running `.tflite` models requires `ai-edge-litert`, `tflite-runtime`, or `tensorflow`."
        )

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

    interp = Interpreter(model_path=str(model_path))
    interp.allocate_tensors()
    in_det = interp.get_input_details()[0]
    out_det = interp.get_output_details()[0]

    def _run_rows(mat: np.ndarray):
        outs = []
        for row in mat:
            inp = row.reshape(1, -1).astype(in_det["dtype"])
            interp.set_tensor(in_det["index"], inp)
            interp.invoke()
            outs.append(interp.get_tensor(out_det["index"])[0].copy())
        arr = np.asarray(outs)
        if arr.ndim == 2 and arr.shape[1] > 1:
            exp_a = np.exp(arr - arr.max(axis=1, keepdims=True))
            probs = exp_a / exp_a.sum(axis=1, keepdims=True)
            return probs.argmax(axis=1), probs.max(axis=1)
        return arr.ravel(), None

    preds, conf = _run_rows(X_num.values)
    rng = np.random.default_rng(42)
    stds = X_num.std().replace(0, 1.0).values
    X_noisy = X_num.values + rng.normal(0.0, 0.05 * stds, size=X_num.shape).astype(np.float32)
    noisy_preds, _ = _run_rows(X_noisy)

    pred_df = pd.DataFrame({"id": ids, "predicted_label": preds})
    if conf is not None:
        pred_df["confidence"] = conf
    if true_labels is not None:
        pred_df["true_label"] = true_labels.values
    noisy_df = pd.DataFrame({"id": ids, "predicted_label": noisy_preds})
    return pred_df, noisy_df, X_num
