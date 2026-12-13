from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
OOS_IDX = 3


def softmax_np(logits: np.ndarray, temp: float) -> np.ndarray:
    scaled = logits / max(temp, 1e-4)
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def run_stage1_onnx(sess: ort.InferenceSession, tokenizer: Any, text: str, calib: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    enc = tokenizer(text, truncation=True, max_length=1024, return_tensors="np")
    logits = sess.run(["logits"], {"input_ids": enc["input_ids"].astype(np.int64), "attention_mask": enc["attention_mask"].astype(np.int64)})[0]
    probs = softmax_np(logits, float(calib["temperature"]))[0]
    dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    p_review = float(1.0 - probs[OOS_IDX])
    tau_low = float(calib["tau_low"])
    tau_high = float(calib["tau_high"])
    route = "AUTO_PASS" if p_review < tau_low else ("GREY_ZONE" if p_review < tau_high else "HIGH_CONF")
    top_cls = calib["labels"][int(np.argmax(probs))]
    return {
        "top_class": top_cls,
        "p_review": round(p_review, 4),
        "probs": {lbl: round(float(p), 4) for lbl, p in zip(calib["labels"], probs)},
        "route": route,
        "latency_ms": dt_ms,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT / "data" / "processed" / "golden_v1.jsonl")
    parser.add_argument("--models", type=Path, default=ROOT / "models")
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()

    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    s1_dir = args.models / "stage1" / "mmbert_base_onnx_int8"
    calib = json.loads((args.models / "stage1" / "calibration.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(str(s1_dir), local_files_only=True)
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(s1_dir / "model_int8.onnx"), sess_options=sess_opts, providers=["CPUExecutionProvider"])

    rows = [json.loads(l) for l in args.input.read_text(encoding="utf-8").splitlines() if l.strip()][: args.limit]
    for r in rows:
        s1 = run_stage1_onnx(sess, tokenizer, r["scenario_text"], calib)
        print(json.dumps({"row_id": r["row_id"], "true_label": r["label"], "stage1": s1}, ensure_ascii=False))


if __name__ == "__main__":
    main()
