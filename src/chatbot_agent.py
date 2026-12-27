"""
ModelMind Intelligent Chatbot Assistant (With Persistent Lightweight Cache & 1-by-1 Model Manager)
Features:
  - Hydrates previously analyzed models from `outputs/model_cache.json` without reloading weights
  - Analyzes `.ipynb`, `.py`, 27 model formats, and `.csv` once, saving lightweight info + adaptive UI spec
  - Supports removing loaded models 1-by-1 (`remove_loaded_model`), comparing loaded models, & NL-to-Python
"""

from pathlib import Path
import pandas as pd

from adaptive_runner import detect_model_ui_spec
from code_auditor import audit_path
from ipynb_analyzer import run_ipynb, understand_ipynb
from model_cache import (
    clear_all_cached_analyses,
    get_cached_analysis,
    list_cached_analyses,
    remove_cached_analysis,
    save_cached_analysis,
)
from model_formats import ALL_MODEL_EXTENSIONS, inspect_model_file
from model_runner import (
    evaluate_predictions,
    evaluate_regression_predictions,
    format_inspection_markdown,
    format_report_card_markdown,
    load_modelmind_versions,
    run_any_saved_model,
)
from nl2code_engine import ask_engine
from quality_review import run_quality_review


class ModelMindChatbot:
    def __init__(self, root_dir: str | Path):
        self.root = Path(root_dir)
        self.models_dir = self.root / "outputs" / "models"
        self.drop_dir = self.root / "drop_models"
        self.incoming_dir = self.root / "classmates" / "incoming"
        self.drop_dir.mkdir(parents=True, exist_ok=True)
        # Hydrate lightweight info from disk cache without loading heavy model weights
        self.last_analyses: dict[str, dict] = list_cached_analyses()

    def scan_folders(self) -> list[Path]:
        """List all analyzable files in drop_models/ and classmates/incoming/."""
        exts = {".ipynb", ".py", ".csv", *ALL_MODEL_EXTENSIONS}
        found = []
        for folder in (self.drop_dir, self.incoming_dir):
            if folder.exists():
                for p in sorted(folder.iterdir()):
                    if p.name == "README.txt":
                        continue
                    if (p.is_file() or p.suffix.lower() == ".mlpackage") and p.suffix.lower() in exts:
                        found.append(p)
        return found

    def remove_loaded_model(self, filename: str, delete_from_disk: bool = False) -> bool:
        """Remove a single model from active session memory + disk cache (and optionally drop_models/)."""
        removed = False
        if filename in self.last_analyses:
            del self.last_analyses[filename]
            removed = True
        if remove_cached_analysis(filename):
            removed = True
        if delete_from_disk:
            target = self.drop_dir / filename
            if target.exists() and target.is_file():
                target.unlink()
                removed = True
        return removed

    def clear_loaded_models(self) -> int:
        count = max(len(self.last_analyses), clear_all_cached_analyses())
        self.last_analyses.clear()
        return count

    def get_short_badge(self, item: dict) -> str:
        t = item.get("type")
        d = item.get("data", {})
        if t in ("pred_csv", "pkl_evaluated"):
            return f"EST {d.get('estimated_accuracy', 0):.0%} • {d.get('verdict', '')}"
        if t == "model_inspected":
            ui_k = item.get("ui_spec", {}).get("ui_kind", "inspect")
            return f"{d.get('extension', '')} • {ui_k}"
        if t == "ipynb":
            return f"Code {d.get('code_audit', {}).get('code_score', '?')}/100"
        if t == "py":
            return f"Code {d.get('code_score', '?')}/100"
        if t == "qa_csv":
            return f"QA • {d.get('n_prompts', 0)} prompts"
        if t == "reg_csv":
            return f"Reg • {d.get('n_rows', 0)} rows"
        return t or "file"

    def analyze_file(
        self,
        path: str | Path,
        execute_code: bool = False,
        data_type: str = "tabular",
        n_classes: int = 2,
        auto_install: bool = True,
        force_refresh: bool = False,
    ) -> dict:
        """
        Analyze any file ONCE and save lightweight metadata to cache.
        Subsequent calls return cached metadata instantly without reloading heavy model weights.
        """
        p = Path(path)
        if not execute_code and not force_refresh:
            cached = get_cached_analysis(p)
            if cached is not None:
                self.last_analyses[p.name] = cached
                return cached

        ext = p.suffix.lower()

        if ext == ".ipynb":
            res = run_ipynb(p, work_dir=p.parent, auto_install=auto_install) if execute_code else understand_ipynb(p)
            out = {"type": "ipynb", "file": p.name, "path": str(p), "data": res, "from_cache": False}
            save_cached_analysis(p, out)
            self.last_analyses[p.name] = out
            return out

        if ext == ".py":
            res = audit_path(p)
            out = {"type": "py", "file": p.name, "path": str(p), "data": res, "from_cache": False}
            save_cached_analysis(p, out)
            self.last_analyses[p.name] = out
            return out

        if ext == ".csv":
            df = pd.read_csv(p)
            cols_lower = {c.lower() for c in df.columns}
            if "question" in cols_lower and "answer" in cols_lower:
                qr = run_quality_review(df)
                out = {"type": "qa_csv", "file": p.name, "path": str(p), "data": qr, "from_cache": False}
                save_cached_analysis(p, out)
                self.last_analyses[p.name] = out
                return out

            if "predicted_value" in cols_lower:
                reg_rep = evaluate_regression_predictions(df, group_name=p.stem, project_name=p.name)
                out = {"type": "reg_csv", "file": p.name, "path": str(p), "data": reg_rep, "from_cache": False}
                save_cached_analysis(p, out)
                self.last_analyses[p.name] = out
                return out

            if "predicted_label" in cols_lower:
                is_float_reg = (
                    pd.api.types.is_float_dtype(df["predicted_label"])
                    and df["predicted_label"].nunique() > 25
                )
                if is_float_reg:
                    reg_rep = evaluate_regression_predictions(df, group_name=p.stem, project_name=p.name)
                    out = {"type": "reg_csv", "file": p.name, "path": str(p), "data": reg_rep, "from_cache": False}
                    save_cached_analysis(p, out)
                    self.last_analyses[p.name] = out
                    return out

                versions = load_modelmind_versions(self.models_dir)
                inferred_type = "text" if ("input" in cols_lower and df["input"].dtype == object) else data_type
                inferred_classes = max(n_classes, int(df["predicted_label"].nunique()))
                rep = evaluate_predictions(
                    df, versions, data_type=inferred_type, n_classes=inferred_classes,
                    group_name=p.stem, project_name=p.name,
                )
                out = {"type": "pred_csv", "file": p.name, "path": str(p), "data": rep, "from_cache": False}
                save_cached_analysis(p, out)
                self.last_analyses[p.name] = out
                return out

            out = {
                "type": "data_csv",
                "file": p.name,
                "path": str(p),
                "from_cache": False,
                "data": {
                    "rows": len(df),
                    "columns": list(df.columns)[:30],
                    "note": "Raw/test dataset CSV (no `predicted_label` column). Pair it with a model file to run inference.",
                },
            }
            save_cached_analysis(p, out)
            self.last_analyses[p.name] = out
            return out

        if ext in ALL_MODEL_EXTENSIONS:
            inspection = inspect_model_file(p)
            ui_spec = detect_model_ui_spec(p, cached_inspection=inspection)
            candidate_csvs = [
                c for c in sorted(p.parent.glob("*.csv"))
                if "predicted_label" not in pd.read_csv(c, nrows=2).columns
                and "predicted_value" not in pd.read_csv(c, nrows=2).columns
            ]
            if candidate_csvs and ext in (".pkl", ".pickle", ".joblib", ".onnx", ".tflite", ".pt", ".pth", ".h5", ".hdf5", ".keras"):
                versions = load_modelmind_versions(self.models_dir)
                test_csv = candidate_csvs[0]
                try:
                    pred_df, noisy_df, X_feat = run_any_saved_model(
                        p, test_csv_path=test_csv, data_type=data_type, auto_install=auto_install
                    )
                    rep = evaluate_predictions(
                        pred_df, versions, data_type=data_type,
                        n_classes=max(n_classes, int(pred_df["predicted_label"].nunique())),
                        df_noisy=noisy_df, X_features=X_feat,
                        group_name=p.stem, project_name=f"{p.name} on {test_csv.name}",
                    )
                    out = {
                        "type": "pkl_evaluated",
                        "file": p.name,
                        "path": str(p),
                        "data": rep,
                        "inspection": inspection,
                        "ui_spec": ui_spec,
                        "test_csv": test_csv.name,
                        "from_cache": False,
                    }
                    save_cached_analysis(p, out)
                    self.last_analyses[p.name] = out
                    return out
                except Exception as exc:
                    out = {
                        "type": "model_inspected",
                        "file": p.name,
                        "path": str(p),
                        "data": inspection,
                        "ui_spec": ui_spec,
                        "run_note": str(exc),
                        "from_cache": False,
                    }
                    save_cached_analysis(p, out)
                    self.last_analyses[p.name] = out
                    return out

            out = {
                "type": "model_inspected",
                "file": p.name,
                "path": str(p),
                "data": inspection,
                "ui_spec": ui_spec,
                "from_cache": False,
            }
            save_cached_analysis(p, out)
            self.last_analyses[p.name] = out
            return out

        return {"type": "unknown", "file": p.name, "note": f"Unsupported file extension: {ext}"}

    def format_analysis_reply(self, item: dict) -> str:
        t = item["type"]
        d = item.get("data", {})
        cache_tag = " *(Loaded from lightweight cache — 0 CPU reload)*" if item.get("from_cache") else ""
        if t == "ipynb":
            audit = d["code_audit"]
            deps = d.get("dependencies", {})
            if deps.get("missing_pip"):
                dep_line = f"Missing pip package(s): `{', '.join(deps['missing_pip'])}` (`{deps.get('install_command')}`)"
            elif deps.get("unknown_modules"):
                dep_line = f"PyPI packages ready; local/other imports: `{', '.join(deps['unknown_modules'])}`"
            else:
                dep_line = "All dependencies installed"
            lines = [
                f"### Notebook Analysis: `{item['file']}`{cache_tag}",
                f"- **Detected Domain(s):** {', '.join(d['detected_domains'])}",
                f"- **Cells:** {d['n_code_cells']} code, {d['n_markdown_cells']} markdown | **Code Score:** `{audit['code_score']}/100`",
                f"- **Libraries:** {', '.join(d['imports']) or 'None detected'} | **Dependencies:** {dep_line}",
                f"- **Key ML Calls:** {', '.join(d['key_calls']) or 'None detected'}",
            ]
            if d.get("auto_installed"):
                lines.append(f"- **Auto-Installed Packages:** `{', '.join(d['auto_installed'])}`")
            if d.get("executed"):
                status = "SUCCESS" if d["success"] else f"FAILED (code {d['return_code']})"
                lines.append(f"- **Execution:** `{status}` in `{d['elapsed_sec']}s`")
                if d.get("extracted_scores"):
                    lines.append(f"- **Printed Metrics:** {d['extracted_scores']}")
                if d.get("stdout"):
                    lines.append(f"```text\n{d['stdout'][:600]}\n```")
                if d.get("stderr") and not d["success"]:
                    lines.append(f"**Runtime Error:**\n```text\n{d['stderr'][:600]}\n```")
            elif d.get("reported_scores_in_outputs"):
                lines.append(f"- **Metrics Found in Saved Cell Outputs:** {d['reported_scores_in_outputs']}")

            lines.append("**Strengths:** " + " | ".join(audit["strengths"]))
            lines.append("**Weaknesses:** " + " | ".join(audit["weaknesses"]))
            lines.append("**Improvements:** " + " | ".join(audit["tips"]))
            return "\n".join(lines)

        if t == "py":
            lines = [
                f"### Python Script Audit: `{item['file']}`{cache_tag}",
                f"- **Code Quality Score:** `{d['code_score']}/100`",
                "**Strengths:** " + " | ".join(d["strengths"]),
                "**Weaknesses:** " + " | ".join(d["weaknesses"]),
                "**Fixes:** " + " | ".join(d["tips"]),
            ]
            return "\n".join(lines)

        if t in ("pred_csv", "pkl_evaluated"):
            return format_report_card_markdown(d) + (f"\n\n{cache_tag}" if cache_tag else "")

        if t == "reg_csv":
            rm = d.get("real_metrics")
            score_line = f"- **REAL MAE / RMSE / R2:** `{rm['mae']:.3f}` / `{rm['rmse']:.3f}` / `{rm['r2']:.3f}`\n" if rm else ""
            return (
                f"### Regression Report Card: `{item['file']}`{cache_tag}\n"
                f"- **Rows:** {d['n_rows']} | **Mean:** `{d['pred_mean']:.3f}` | **Std:** `{d['pred_std']:.3f}` | **Outliers:** `{d['outlier_share']:.1%}`\n"
                + score_line
                + f"- **Strengths:** {' | '.join(d['strengths'])}\n"
                + f"- **Weaknesses:** {' | '.join(d['weaknesses'])}\n"
                + f"- **Tips:** {' | '.join(d['tips'])}"
            )

        if t == "qa_csv":
            return (
                f"### Non-Classification Quality Review: `{item['file']}`{cache_tag}\n"
                f"> **{d['notice']}**\n"
                f"- Prompts: {d['n_prompts']} | Avg words: {d['avg_word_length']} | Consistency: {d['consistency_score']}\n"
                f"- **Strengths:** {' | '.join(d['strengths'])}\n"
                f"- **Weaknesses:** {' | '.join(d['weaknesses'])}\n"
                f"- **Tips:** {' | '.join(d['tips'])}"
            )

        if t == "model_inspected":
            md = format_inspection_markdown(d) + (f"\n\n{cache_tag}" if cache_tag else "")
            ui_spec = item.get("ui_spec", {})
            if ui_spec.get("ui_kind") and ui_spec["ui_kind"] != "inspect_only":
                md += f"\n\n- **Adaptive UI Ready:** `{ui_spec['ui_kind'].upper()}` ({ui_spec.get('reason')})"
            if item.get("run_note"):
                md += f"\n\n> **Inference Note:** {item['run_note']}"
            return md

        if t == "pkl_error":
            return f"Could not auto-run `{item['file']}`: `{item['error']}`"

        return (item.get("note") or d.get("note", f"Processed `{item['file']}`.")) + cache_tag

    def respond_rich(self, user_message: str) -> dict:
        """
        Handles:
          1. Cache & loaded-model management commands ('list loaded', 'remove X', 'clear cache', 'compare loaded')
          2. Short follow-ups on cached models without reloading weights
          3. Trained NL2Code AI Brain -> generates & executes Python code
        """
        msg = user_message.strip()
        low = msg.lower()

        # 1. Remove / unload individual model via chat
        if any(low.startswith(p) for p in ("remove ", "unload ", "delete ")):
            target = msg.split(" ", 1)[1].strip()
            matched = [k for k in list(self.last_analyses.keys()) if target.lower() in k.lower()]
            if matched:
                for k in matched:
                    self.remove_loaded_model(k, delete_from_disk=low.startswith("delete "))
                return {
                    "reply": f"Removed from loaded cache: `{'`, `'.join(matched)}`.",
                    "intent": "cache_remove",
                    "confidence": 1.0,
                    "python_code": None,
                }
            return {
                "reply": f"No loaded model matched `{target}`. Currently loaded: {list(self.last_analyses.keys()) or 'None'}.",
                "intent": "cache_remove",
                "confidence": 1.0,
                "python_code": None,
            }

        if "clear cache" in low or "unload all" in low:
            n = self.clear_loaded_models()
            return {"reply": f"Cleared `{n}` cached model record(s).", "intent": "cache_clear", "confidence": 1.0, "python_code": None}

        if "list loaded" in low or "loaded models" in low or "cached models" in low:
            if not self.last_analyses:
                return {"reply": "No models are cached yet. Drop a file or click **Scan Folder**.", "intent": "cache_list", "confidence": 1.0, "python_code": None}
            lines = [f"**Loaded Models in Lightweight Cache ({len(self.last_analyses)}):**"]
            for k, v in self.last_analyses.items():
                lines.append(f"- `{k}` — {self.get_short_badge(v)}")
            return {"reply": "\n".join(lines), "intent": "cache_list", "confidence": 1.0, "python_code": None}

        if "compare loaded" in low:
            if not self.last_analyses:
                return {"reply": "No loaded models to compare yet.", "intent": "compare_loaded", "confidence": 1.0, "python_code": None}
            lines = ["**Comparison of Loaded Cached Models (Zero Reload):**"]
            for k, v in self.last_analyses.items():
                lines.append(f"- **{k}** ({self.get_short_badge(v)})")
            return {"reply": "\n".join(lines), "intent": "compare_loaded", "confidence": 1.0, "python_code": None}

        # 2. Check if user mentions an already-cached filename specifically for info (use cache, no reload!)
        wants_run = any(k in low for k in ("run", "execute", "chalao", "chala"))
        wants_scan = any(k in low for k in ("scan", "folder", "drop", "all files", "dropped", "incoming"))
        cached_hits = [k for k in self.last_analyses if k.lower() in low]
        if cached_hits and not wants_run:
            replies = [self.format_analysis_reply(self.last_analyses[k]) for k in cached_hits]
            return {"reply": "\n\n---\n\n".join(replies), "intent": "cached_lookup", "confidence": 1.0, "python_code": None}

        if self.last_analyses and not wants_scan and len(msg.split()) <= 6:
            if any(k in low for k in ("weak", "flaw", "bug", "leak", "kami", "kharab", "issue", "problem")):
                out = ["**Weaknesses & Flaws** across your loaded cached models:"]
                for fname, item in self.last_analyses.items():
                    d = item.get("data", {})
                    w = d.get("code_audit", {}).get("weaknesses") if item["type"] == "ipynb" else d.get("weaknesses", [])
                    out.append(f"- **{fname}:** " + "; ".join(w or ["None detected"]))
                return {"reply": "\n".join(out), "intent": "session_followup", "confidence": 1.0, "python_code": None}

            if any(k in low for k in ("improv", "fix", "better", "behtar", "suggest", "tip", "mashwara")):
                out = ["**Recommended Improvements** for your loaded cached models:"]
                for fname, item in self.last_analyses.items():
                    d = item.get("data", {})
                    tips = d.get("code_audit", {}).get("tips") if item["type"] == "ipynb" else d.get("tips", [])
                    out.append(f"- **{fname}:** " + "; ".join(tips or ["Keep testing on unseen data."]))
                return {"reply": "\n".join(out), "intent": "session_followup", "confidence": 1.0, "python_code": None}

        # 3. NL2Code AI Brain -> generates & executes Python code
        engine_res = ask_engine(msg, root_dir=self.root, execute=True)
        # Refresh cache hydration in case generated code scanned/cached files
        self.last_analyses.update(list_cached_analyses())

        if engine_res.get("success"):
            output = engine_res.get("stdout") or "(Executed with no printed output.)"
            reply_text = output if any(ch in output for ch in ("#", "===", "---")) else f"```text\n{output}\n```"
        else:
            reply_text = f"Generated code failed ({engine_res.get('elapsed_sec')}s):\n```text\n{engine_res.get('stderr')}\n```"

        return {
            "reply": reply_text,
            "intent": engine_res["intent"],
            "confidence": engine_res["confidence"],
            "python_code": engine_res["python_code"],
            "elapsed_sec": engine_res.get("elapsed_sec"),
        }

    def respond(self, user_message: str) -> str:
        return self.respond_rich(user_message)["reply"]
