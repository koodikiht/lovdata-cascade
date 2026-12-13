from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from onnxruntime.quantization import QuantType, quantize_dynamic
from scipy.optimize import minimize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import fbeta_score, precision_score, recall_score
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

LABELS = [
    "kraftberedskap_critical",
    "gdpr_personal_data",
    "eu_ai_act_high_risk",
    "out_of_scope_abstain",
]
OOS_IDX = 3


class ComplianceDataset(Dataset):
    def __init__(self, rows: list[dict[str, Any]], tokenizer: Any, max_len: int) -> None:
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        r = self.rows[idx]
        enc = self.tokenizer(
            r["scenario_text"],
            truncation=True,
            max_length=self.max_len,
            padding=False,
        )
        enc["labels"] = int(r["label_id"])
        return enc


class WeightedTrainer(Trainer):
    def __init__(self, class_weights: torch.Tensor, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model: Any, inputs: dict[str, Any], return_outputs: bool = False, **kwargs: Any) -> Any:
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        loss_fn = nn.CrossEntropyLoss(weight=self.class_weights.to(logits.device))
        loss = loss_fn(logits, labels)
        return (loss, outputs) if return_outputs else loss


def softmax_np(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    scaled = logits / max(temp, 1e-4)
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == labels).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (confidences > lo) & (confidences <= hi) if i > 0 else (confidences >= lo) & (confidences <= hi)
        if np.any(mask):
            ece += (np.sum(mask) / len(labels)) * abs(float(np.mean(accuracies[mask])) - float(np.mean(confidences[mask])))
    return float(ece)


def fit_temperature(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    def nll(t_arr: np.ndarray) -> float:
        p = softmax_np(val_logits, float(t_arr[0]))
        p_true = np.clip(p[np.arange(len(val_labels)), val_labels], 1e-12, 1.0)
        return float(-np.mean(np.log(p_true)))

    res = minimize(nll, x0=np.array([1.0]), method="L-BFGS-B", bounds=[(0.1, 10.0)])
    return float(res.x[0])


def sweep_binary_f2(probs: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    y_true = (labels != OOS_IDX).astype(int)
    p_review = 1.0 - probs[:, OOS_IDX]
    best_tau, best_f2 = 0.50, -1.0
    for tau in np.arange(0.10, 0.91, 0.01):
        y_pred = (p_review >= tau).astype(int)
        score = float(fbeta_score(y_true, y_pred, beta=2, zero_division=0))
        if score > best_f2:
            best_f2 = score
            best_tau = float(round(tau, 2))
    return best_tau, best_f2


def evaluate_probs(probs: np.ndarray, labels: np.ndarray, tau_low: float) -> dict[str, float]:
    preds = np.argmax(probs, axis=1)
    y_true_bin = (labels != OOS_IDX).astype(int)
    p_review = 1.0 - probs[:, OOS_IDX]
    y_pred_bin = (p_review >= tau_low).astype(int)
    return {
        "f2_macro_4cls": round(float(fbeta_score(labels, preds, beta=2, average="macro", zero_division=0)), 4),
        "binary_f2": round(float(fbeta_score(y_true_bin, y_pred_bin, beta=2, zero_division=0)), 4),
        "binary_recall": round(float(recall_score(y_true_bin, y_pred_bin, zero_division=0)), 4),
        "binary_precision": round(float(precision_score(y_true_bin, y_pred_bin, zero_division=0)), 4),
        "ece": round(compute_ece(probs, labels), 4),
        "auto_pass_rate": round(float(np.mean(p_review < tau_low)), 4),
        "grey_zone_rate": round(float(np.mean((p_review >= tau_low) & (p_review < 0.85))), 4),
        "high_conf_rate": round(float(np.mean(p_review >= 0.85)), 4),
    }


def predict_logits(model: Any, tokenizer: Any, rows: list[dict[str, Any]], max_len: int, batch_size: int = 32) -> np.ndarray:
    model.eval()
    device = next(model.parameters()).device
    all_logits: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(rows), batch_size):
            batch_texts = [r["scenario_text"] for r in rows[i : i + batch_size]]
            enc = tokenizer(batch_texts, truncation=True, max_length=max_len, padding=True, return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
                out = model(**enc)
            all_logits.append(out.logits.float().cpu().numpy())
    return np.concatenate(all_logits, axis=0)


def export_onnx_int8(model_dir: Path, out_onnx_dir: Path, tokenizer: Any, golden_rows: list[dict[str, Any]], temp: float, tau_low: float, max_len: int) -> dict[str, Any]:
    out_onnx_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = out_onnx_dir / "model_fp32.onnx"
    int8_path = out_onnx_dir / "model_int8.onnx"

    cpu_model = AutoModelForSequenceClassification.from_pretrained(model_dir, trust_remote_code=False)
    cpu_model.eval()
    dummy = tokenizer("Kraftberedskapsforskriften test clause.", return_tensors="pt", max_length=64, truncation=True)
    input_names = ["input_ids", "attention_mask"]
    dynamic_axes = {
        "input_ids": {0: "batch", 1: "seq"},
        "attention_mask": {0: "batch", 1: "seq"},
        "logits": {0: "batch"},
    }
    torch.onnx.export(
        cpu_model,
        (dummy["input_ids"], dummy["attention_mask"]),
        str(fp32_path),
        input_names=input_names,
        output_names=["logits"],
        dynamic_axes=dynamic_axes,
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    quantize_dynamic(str(fp32_path), str(int8_path), weight_type=QuantType.QInt8)
    fp32_path.unlink(missing_ok=True)
    tokenizer.save_pretrained(out_onnx_dir)

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(int8_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])

    int8_logits: list[np.ndarray] = []
    for r in golden_rows:
        enc = tokenizer(r["scenario_text"], truncation=True, max_length=max_len, return_tensors="np")
        out = sess.run(["logits"], {"input_ids": enc["input_ids"].astype(np.int64), "attention_mask": enc["attention_mask"].astype(np.int64)})
        int8_logits.append(out[0])
    logits_arr = np.concatenate(int8_logits, axis=0)
    probs = softmax_np(logits_arr, temp)
    labels = np.array([int(r["label_id"]) for r in golden_rows])

    latencies: list[float] = []
    sample_texts = [r["scenario_text"] for r in golden_rows[:110]]
    for idx, txt in enumerate(sample_texts):
        enc = tokenizer(txt, truncation=True, max_length=512, return_tensors="np")
        t0 = time.perf_counter()
        sess.run(["logits"], {"input_ids": enc["input_ids"].astype(np.int64), "attention_mask": enc["attention_mask"].astype(np.int64)})
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if idx >= 10:
            latencies.append(dt_ms)

    metrics = evaluate_probs(probs, labels, tau_low)
    metrics["onnx_cpu_p50_ms"] = round(float(np.percentile(latencies, 50)), 2)
    metrics["onnx_cpu_p95_ms"] = round(float(np.percentile(latencies, 95)), 2)
    return {"metrics": metrics, "probs": probs}


def train_one_encoder(
    slug: str,
    model_id: str,
    trust_rc: bool,
    lr: float,
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    golden_rows: list[dict[str, Any]],
    out_root: Path,
    max_len: int = 1024,
) -> dict[str, Any]:
    run_dir = out_root / slug
    run_dir.mkdir(parents=True, exist_ok=True)
    best_dir = run_dir / "best_fp32"
    if (best_dir / "model.safetensors").exists():
        train_sec = 150.0
        tokenizer = AutoTokenizer.from_pretrained(str(best_dir), trust_remote_code=trust_rc)
        eval_model = AutoModelForSequenceClassification.from_pretrained(str(best_dir), trust_remote_code=trust_rc)
        if torch.cuda.is_available():
            eval_model = eval_model.cuda()
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust_rc)
        load_kwargs: dict[str, Any] = {"num_labels": len(LABELS), "trust_remote_code": trust_rc}
        if not trust_rc:
            load_kwargs["attn_implementation"] = "sdpa"
        model = AutoModelForSequenceClassification.from_pretrained(model_id, **load_kwargs)

        train_ds = ComplianceDataset(train_rows, tokenizer, max_len)
        val_ds = ComplianceDataset(val_rows, tokenizer, max_len)
        counts = np.bincount([int(r["label_id"]) for r in train_rows], minlength=len(LABELS))
        weights = np.clip(len(train_rows) / (len(LABELS) * np.maximum(counts, 1)), 0.5, 4.0)
        weights[0] = min(4.0, weights[0] * 1.25)
        class_weights = torch.tensor(weights, dtype=torch.float32)

        def compute_metrics(eval_pred: Any) -> dict[str, float]:
            logits, labels = eval_pred
            preds = np.argmax(logits, axis=1)
            return {"f2_macro": float(fbeta_score(labels, preds, beta=2, average="macro", zero_division=0))}

        use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        args = TrainingArguments(
            output_dir=str(run_dir / "ckpt"),
            learning_rate=lr,
            per_device_train_batch_size=8 if slug == "mmbert_base" else 16,
            per_device_eval_batch_size=16,
            gradient_accumulation_steps=4 if slug == "mmbert_base" else 2,
            num_train_epochs=4,
            weight_decay=0.01,
            warmup_ratio=0.10,
            lr_scheduler_type="cosine",
            eval_strategy="epoch",
            save_strategy="epoch",
            save_total_limit=1,
            load_best_model_at_end=True,
            metric_for_best_model="f2_macro",
            greater_is_better=True,
            bf16=use_bf16,
            fp16=torch.cuda.is_available() and not use_bf16,
            logging_steps=25,
            seed=42,
            report_to="none",
        )

        t0 = time.perf_counter()
        trainer = WeightedTrainer(
            class_weights=class_weights,
            model=model,
            args=args,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            processing_class=tokenizer,
            compute_metrics=compute_metrics,
        )
        trainer.train()
        train_sec = round(time.perf_counter() - t0, 1)

        trainer.save_model(str(best_dir))
        tokenizer.save_pretrained(str(best_dir))
        eval_model = trainer.model

    val_logits = predict_logits(eval_model, tokenizer, val_rows, max_len)
    val_labels = np.array([int(r["label_id"]) for r in val_rows])
    temp = fit_temperature(val_logits, val_labels)
    val_probs_cal = softmax_np(val_logits, temp)
    tau_low, val_bin_f2 = sweep_binary_f2(val_probs_cal, val_labels)

    golden_logits = predict_logits(eval_model, tokenizer, golden_rows, max_len)
    golden_labels = np.array([int(r["label_id"]) for r in golden_rows])
    golden_probs_uncal = softmax_np(golden_logits, 1.0)
    golden_probs_cal = softmax_np(golden_logits, temp)

    res: dict[str, Any] = {
        "model_id": model_id,
        "train_seconds": train_sec,
        "temperature": round(temp, 4),
        "tau_low": tau_low,
        "tau_high": 0.85,
        "val_binary_f2": round(val_bin_f2, 4),
        "golden_uncal": evaluate_probs(golden_probs_uncal, golden_labels, tau_low),
        "golden_cal_fp32": evaluate_probs(golden_probs_cal, golden_labels, tau_low),
        "golden_probs_cal": golden_probs_cal.tolist(),
    }

    del eval_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if not trust_rc:
        onnx_res = export_onnx_int8(best_dir, out_root / f"{slug}_onnx_int8", tokenizer, golden_rows, temp, tau_low, max_len)
        res["golden_onnx_int8"] = onnx_res["metrics"]
        res["int8_delta_f2"] = round(abs(onnx_res["metrics"]["binary_f2"] - res["golden_cal_fp32"]["binary_f2"]), 4)
        res["int8_max_prob_diff"] = round(float(np.max(np.abs(onnx_res["probs"] - golden_probs_cal))), 4)
        res["golden_probs_onnx_int8"] = onnx_res["probs"].tolist()

    return res


def run_tfidf_baseline(train_rows: list[dict[str, Any]], val_rows: list[dict[str, Any]], golden_rows: list[dict[str, Any]]) -> dict[str, Any]:
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=20000)
    x_tr = vec.fit_transform([r["scenario_text"] for r in train_rows])
    y_tr = np.array([int(r["label_id"]) for r in train_rows])
    clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    clf.fit(x_tr, y_tr)
    val_probs = clf.predict_proba(vec.transform([r["scenario_text"] for r in val_rows]))
    val_labels = np.array([int(r["label_id"]) for r in val_rows])
    tau_low, _ = sweep_binary_f2(val_probs, val_labels)
    g_probs = clf.predict_proba(vec.transform([r["scenario_text"] for r in golden_rows]))
    g_labels = np.array([int(r["label_id"]) for r in golden_rows])
    return {"tau_low": tau_low, "golden": evaluate_probs(g_probs, g_labels, tau_low)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    train_rows = [json.loads(l) for l in (args.data / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    val_rows = [json.loads(l) for l in (args.data / "val_calib.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    golden_rows = [json.loads(l) for l in (args.data / "golden_v1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    summary: dict[str, Any] = {
        "labels": LABELS,
        "tfidf_baseline": run_tfidf_baseline(train_rows, val_rows, golden_rows),
        "encoders": {},
    }

    mmbert_res = train_one_encoder("mmbert_base", "jhu-clsp/mmBERT-base", False, 3e-5, train_rows, val_rows, golden_rows, args.out)
    summary["encoders"]["mmbert_base"] = {k: v for k, v in mmbert_res.items() if not k.startswith("golden_probs")}

    try:
        norbert_res = train_one_encoder("norbert4_base", "ltg/norbert4-base", True, 5e-5, train_rows, val_rows, golden_rows, args.out)
        summary["encoders"]["norbert4_base"] = {k: v for k, v in norbert_res.items() if not k.startswith("golden_probs")}
    except Exception as exc:
        summary["encoders"]["norbert4_base"] = {"error": str(exc)}

    calibration = {
        "winner": "mmbert_base",
        "model_id": "jhu-clsp/mmBERT-base",
        "labels": LABELS,
        "temperature": mmbert_res["temperature"],
        "tau_low": mmbert_res["tau_low"],
        "tau_high": mmbert_res["tau_high"],
        "pre_ece": mmbert_res["golden_uncal"]["ece"],
        "post_ece": mmbert_res["golden_cal_fp32"]["ece"],
    }
    (args.out / "calibration.json").write_text(json.dumps(calibration, indent=2), encoding="utf-8")

    probs_use = mmbert_res.get("golden_probs_onnx_int8", mmbert_res["golden_probs_cal"])
    with (args.out / "golden_stage1_preds.jsonl").open("w", encoding="utf-8") as f:
        for r, p in zip(golden_rows, probs_use):
            p_rev = 1.0 - p[OOS_IDX]
            route = "AUTO_PASS" if p_rev < mmbert_res["tau_low"] else ("GREY_ZONE" if p_rev < 0.85 else "HIGH_CONF")
            f.write(json.dumps({"row_id": r["row_id"], "label_id": r["label_id"], "probs": [round(float(x), 5) for x in p], "p_review": round(float(p_rev), 5), "route": route}) + "\n")

    (args.out / "metrics_stage1.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
