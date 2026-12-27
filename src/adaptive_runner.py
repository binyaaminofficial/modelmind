"""
ModelMind Adaptive UI Spec Detector & Live Single-Input Inference Runner
Automatically detects whether a model is an Image Detector/Classifier, Text Classifier,
or Tabular Classifier/Regressor, and provides single-input inference functions so the UI
can render the exact right interface (Image Dropper, Text Prompt Box, or Feature Inputs).
"""

import io
from pathlib import Path
import joblib
import numpy as np

from model_formats import inspect_model_file


def detect_model_ui_spec(model_path: str | Path, cached_inspection: dict | None = None) -> dict:
    """
    Determine what kind of interactive test UI matches this model:
      - ui_kind: 'image' | 'text' | 'tabular' | 'inspect_only'
      - input_shape, feature_names, n_features, class_names, ready_to_run, reason
    Uses cached inspection when available to avoid reloading heavy files.
    """
    p = Path(model_path)
    ext = p.suffix.lower()
    info = cached_inspection or inspect_model_file(p)
    details = info.get("details", {})

    spec = {
        "file": p.name,
        "path": str(p),
        "extension": ext,
        "ui_kind": "inspect_only",
        "input_shape": None,
        "feature_names": [],
        "n_features": None,
        "class_names": details.get("classes_", []),
        "ready_to_run": False,
        "reason": "",
    }

    if ext in (".pkl", ".pickle", ".joblib"):
        if details.get("error"):
            spec["reason"] = details["error"]
            return spec
        est_cls = str(details.get("estimator_class", "")).lower()
        feat_names = details.get("feature_names_in_", [])
        n_feat = details.get("n_features_in_")
        # Detect text pipeline (Tfidf / CountVectorizer / Pipeline on string)
        if "tfidf" in est_cls or "count" in est_cls or (n_feat is None and not feat_names):
            try:
                model = joblib.load(p)
                if hasattr(model, "steps") and any("vec" in name.lower() or "tfidf" in type(step).__name__.lower() for name, step in model.steps):
                    spec.update({"ui_kind": "text", "ready_to_run": True, "reason": "Text classification pipeline ready."})
                    return spec
            except Exception:
                pass
        spec.update(
            {
                "ui_kind": "tabular",
                "feature_names": feat_names,
                "n_features": n_feat or (len(feat_names) if feat_names else 4),
                "ready_to_run": True,
                "reason": f"Scikit-learn `{details.get('estimator_class')}` ready for live single-row or CSV prediction.",
            }
        )
        return spec

    if ext == ".pb":
        in_sigs = details.get("input_signatures", {})
        out_sigs = details.get("output_signatures", {})
        has_vars = details.get("has_variables_dir", False)
        first_shape = next(iter(in_sigs.values()), None)
        if first_shape and len(first_shape) == 4 and first_shape[-1] in (1, 3):
            spec["ui_kind"] = "image"
            spec["input_shape"] = first_shape
            spec["ready_to_run"] = bool(has_vars)
            spec["reason"] = (
                f"Image model ({first_shape[1]}x{first_shape[2]} RGB) ready — upload an image to test!"
                if has_vars
                else f"Image model detected ({first_shape[1]}x{first_shape[2]} RGB), but sibling `variables/` weights folder is missing next to `saved_model.pb`."
            )
            return spec
        if first_shape and len(first_shape) == 2:
            spec["ui_kind"] = "tabular"
            spec["n_features"] = first_shape[1] if first_shape[1] > 0 else 4
            spec["ready_to_run"] = bool(has_vars)
            spec["reason"] = "Tabular SavedModel ready." if has_vars else "Missing sibling `variables/` folder."
            return spec
        spec["reason"] = f"Protobuf graph inspected ({out_sigs or 'no serving signature'}). Add `variables/` to run."
        return spec

    if ext in (".h5", ".hdf5", ".keras"):
        layer_types = [str(l).lower() for l in details.get("layer_types", [])]
        if any("conv2d" in l or "rescaling" in l or "mobilenet" in l or "efficientnet" in l for l in layer_types):
            spec.update({"ui_kind": "image", "input_shape": [-1, 224, 224, 3], "ready_to_run": True, "reason": "Keras CNN image model detected — upload an image to test."})
        else:
            spec.update({"ui_kind": "image", "input_shape": [-1, 224, 224, 3], "ready_to_run": True, "reason": "Keras model ready — test with an image or tabular CSV."})
        return spec

    if ext in (".pt", ".pth"):
        spec.update({"ui_kind": "image", "input_shape": [-1, 224, 224, 3], "ready_to_run": info.get("dependencies", {}).get("satisfied", False), "reason": "PyTorch TorchScript model — upload an image or numeric test CSV."})
        return spec

    if ext in (".onnx", ".tflite"):
        spec.update({"ui_kind": "tabular", "n_features": 4, "ready_to_run": info.get("dependencies", {}).get("satisfied", False), "reason": f"{ext} model ready for numeric row / CSV inference."})
        return spec

    spec["reason"] = f"`{ext}` ({info.get('framework')}) is an inspection/archive format. Evaluate predictions via CSV."
    return spec


def predict_single_image(model_path: str | Path, image_bytes: bytes, img_size: tuple[int, int] = (224, 224), class_names: list[str] | None = None) -> dict:
    """Run single-image inference on .pb (SavedModel), .h5/.hdf5/.keras, or .pt/.pth (TorchScript)."""
    from PIL import Image

    im = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    mpath = Path(model_path)
    ext = mpath.suffix.lower()

    if ext == ".pb":
        import os
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
        import tensorflow as tf

        if not (mpath.parent / "variables").is_dir():
            raise ValueError("Cannot run `saved_model.pb`: sibling `variables/` weights folder is missing.")
        loaded = tf.saved_model.load(str(mpath.parent))
        fn = loaded.signatures["serving_default"]
        in_spec = list(fn.structured_input_signature[1].values())[0]
        h = int(in_spec.shape[1] or img_size[0]) if len(in_spec.shape) >= 3 else img_size[0]
        w = int(in_spec.shape[2] or img_size[1]) if len(in_spec.shape) >= 3 else img_size[1]
        arr = np.asarray(im.resize((w, h)), dtype=np.float32)[None, ...] / 255.0
        out_dict = fn(tf.constant(arr))
        logits = list(out_dict.values())[0].numpy()[0]
        exp_l = np.exp(logits - logits.max())
        probs = exp_l / exp_l.sum()
    elif ext in (".h5", ".hdf5", ".keras"):
        import tensorflow as tf
        model = tf.keras.models.load_model(str(mpath))
        in_shape = getattr(model, "input_shape", None)
        h = int(in_shape[1]) if in_shape and len(in_shape) >= 3 and in_shape[1] else img_size[0]
        w = int(in_shape[2]) if in_shape and len(in_shape) >= 3 and in_shape[2] else img_size[1]
        arr = np.asarray(im.resize((w, h)), dtype=np.float32)[None, ...] / 255.0
        raw = np.asarray(model.predict(arr, verbose=0))[0]
        if raw.ndim == 0 or len(raw) == 1:
            p1 = float(np.ravel(raw)[0])
            probs = np.array([1.0 - p1, p1])
        else:
            exp_r = np.exp(raw - raw.max())
            probs = exp_r / exp_r.sum() if not np.isclose(raw.sum(), 1.0, atol=0.05) else raw
    elif ext in (".pt", ".pth"):
        import torch
        import torchvision.transforms as T
        model = torch.jit.load(str(mpath), map_location="cpu")
        model.eval()
        tfm = T.Compose([T.Resize(img_size), T.ToTensor()])
        batch = tfm(im).unsqueeze(0)
        with torch.no_grad():
            logits = model(batch)
            probs = torch.softmax(logits, dim=1).numpy()[0]
    else:
        raise ValueError(f"Single-image inference is not supported for `{ext}`.")

    top_idx = np.argsort(probs)[::-1][:5]
    lbl = lambda i: class_names[i] if class_names and i < len(class_names) else f"Class {i}"
    top_k = [{"label": lbl(int(i)), "confidence": float(probs[i])} for i in top_idx]
    return {
        "predicted_label": top_k[0]["label"],
        "confidence": top_k[0]["confidence"],
        "top_k": top_k,
        "image_size_used": list(im.size),
    }


def predict_single_text(model_path: str | Path, text_input: str) -> dict:
    """Run a saved text pipeline (.pkl/.joblib) on one text string."""
    model = joblib.load(model_path)
    pred = str(model.predict([text_input])[0])
    conf = None
    top_k = []
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba([text_input])[0]
        classes = [str(c) for c in getattr(model, "classes_", range(len(probs)))]
        conf = float(probs.max())
        top_k = [{"label": c, "confidence": float(p)} for c, p in sorted(zip(classes, probs), key=lambda x: x[1], reverse=True)[:5]]
    return {"predicted_label": pred, "confidence": conf, "top_k": top_k}


def predict_single_tabular(model_path: str | Path, values: list[float], feature_names: list[str] | None = None) -> dict:
    """Run a tabular model (.pkl/.joblib/.onnx/.tflite) on one numeric feature row."""
    import pandas as pd

    mpath = Path(model_path)
    ext = mpath.suffix.lower()
    arr = np.asarray([values], dtype=np.float32)

    if ext in (".pkl", ".pickle", ".joblib"):
        model = joblib.load(mpath)
        use_cols = feature_names and len(feature_names) == len(values)
        X_in = pd.DataFrame(arr, columns=feature_names) if use_cols else arr
        pred = str(model.predict(X_in)[0])
        conf = float(model.predict_proba(X_in)[0].max()) if hasattr(model, "predict_proba") else None
        return {"predicted_label": pred, "confidence": conf}

    if ext == ".onnx":
        import onnxruntime as ort
        sess = ort.InferenceSession(str(mpath), providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name
        out = sess.run(None, {in_name: arr})[0]
        if out.ndim == 2 and out.shape[1] > 1:
            exp_o = np.exp(out - out.max(axis=1, keepdims=True))
            probs = (exp_o / exp_o.sum(axis=1, keepdims=True))[0]
            return {"predicted_label": str(int(probs.argmax())), "confidence": float(probs.max())}
        return {"predicted_label": str(out.ravel()[0]), "confidence": None}

    raise ValueError(f"Single-row tabular UI currently supports .pkl, .pickle, .joblib, and .onnx (got `{ext}`).")
