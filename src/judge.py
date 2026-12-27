"""
CLI entry point for ModelMind Universal Evaluator.
Usage examples:
  python src/judge.py --csv classmates/template_predictions.csv --data-type text --n-classes 2
  python src/judge.py --model path/to/model.pkl --test-csv path/to/test.csv --data-type tabular --n-classes 3
  python src/judge.py --ipynb path/to/notebook.ipynb --run
  python src/judge.py --code path/to/script_or_folder
  python src/judge.py --qa path/to/chatbot_qa.csv
  python src/judge.py --scan-folder --run
"""

import argparse
import json
from pathlib import Path

from chatbot_agent import ModelMindChatbot
from dependency_manager import check_format_dependencies
from ipynb_analyzer import run_ipynb, understand_ipynb
from model_runner import audit_any_submission
from nl2code_engine import ask_engine

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "outputs" / "models"


def main():
    parser = argparse.ArgumentParser(description="ModelMind Universal Model Judge, IPYNB Runner & Code Auditor")
    parser.add_argument("--csv", help="Path to prediction CSV file (classification or regression)")
    parser.add_argument("--model", help="Path to any of the 27 supported model formats (.pb, .pt, .pth, .safetensors, .onnx, .gguf, .ggml, .h5, .hdf5, .keras, .tflite, .mlmodel, .mlpackage, .bin, .ckpt, .pkl, .pickle, .joblib, .trt, .engine, .pte, .caffemodel, .params, .mar, .pmml, .npy, .npz)")
    parser.add_argument("--hf-model", help="HuggingFace model ID or local folder (text classification)")
    parser.add_argument("--test-csv", help="Path to test dataset CSV when running --model or --hf-model")
    parser.add_argument("--image-folder", help="Path to image folder when running --model on .pt/.pth/.h5/.keras")
    parser.add_argument("--task-type", default="auto", choices=["auto", "classification", "regression"])
    parser.add_argument("--target-col", help="Target column name in test CSV (optional)")
    parser.add_argument("--ipynb", help="Path to Jupyter Notebook (.ipynb) to understand / run / audit")
    parser.add_argument("--run", action="store_true", help="Execute .ipynb notebook code cells safely")
    parser.add_argument("--auto-install", action="store_true", help="Automatically install missing required Python packages via pip before running")
    parser.add_argument("--check-deps", help="Check installed vs missing dependencies for a model extension (e.g. .onnx, .pt, .pb, huggingface)")
    parser.add_argument("--scan-folder", action="store_true", help="Scan and analyze all files in drop_models/ and classmates/incoming/")
    parser.add_argument("--ask", help="Natural language question translated into Python by the NL2Code AI Brain")
    parser.add_argument("--code", help="Path to .py/.ipynb file or project directory to audit")
    parser.add_argument("--qa", help="Path to Chatbot/Agentic Q&A CSV for Quality Review")
    parser.add_argument("--data-type", default="tabular", choices=["tabular", "text"])
    parser.add_argument("--n-classes", type=int, default=2)
    parser.add_argument("--group-name", default="Submission")
    parser.add_argument("--project-name", default="AI Model")
    parser.add_argument("--json", action="store_true", help="Print raw JSON output")
    args = parser.parse_args()

    if args.check_deps:
        print(json.dumps(check_format_dependencies(args.check_deps), indent=2))
        return

    if args.ask:
        res = ask_engine(args.ask, root_dir=ROOT, execute=True)
        if args.json:
            print(json.dumps(res, indent=2, default=str))
        else:
            print(f"[Brain Intent: {res['intent']} | Confidence: {res['confidence']:.1%}]")
            print("--- Generated Python ---")
            print(res["python_code"])
            print("--- Output ---")
            print(res.get("stdout") or res.get("stderr"))
        return

    if args.scan_folder:
        bot = ModelMindChatbot(ROOT)
        print(bot.respond("run all folder" if args.run else "scan folder"))
        return

    if args.ipynb:
        res = run_ipynb(args.ipynb, auto_install=args.auto_install) if args.run else understand_ipynb(args.ipynb)
        if args.json:
            print(json.dumps(res, indent=2, default=str))
        else:
            bot = ModelMindChatbot(ROOT)
            print(bot.format_analysis_reply({"type": "ipynb", "file": Path(args.ipynb).name, "data": res}))
        return

    res = audit_any_submission(
        models_dir=MODELS_DIR,
        prediction_csv=args.csv,
        sklearn_model_path=args.model,
        huggingface_model_id=args.hf_model,
        test_csv=args.test_csv,
        image_folder=args.image_folder,
        code_path=args.code,
        qa_csv=args.qa,
        data_type=args.data_type,
        task_type=args.task_type,
        n_classes=args.n_classes,
        target_col=args.target_col,
        group_name=args.group_name,
        project_name=args.project_name,
        auto_install=args.auto_install,
    )

    if args.json:
        print(json.dumps(res, indent=2, default=str))
    elif "markdown" in res:
        print(res["markdown"])
    else:
        print(json.dumps(res, indent=2, default=str))


if __name__ == "__main__":
    main()
