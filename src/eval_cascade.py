from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field, model_validator
from sklearn.metrics import fbeta_score, recall_score

OOS_IDX = 3


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\u00a0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


class AuditOutput(BaseModel):
    verdict: Literal["violation", "requires_action", "compliant", "abstain"]
    regulation: Literal[
        "FOR-2012-12-07-1157",
        "LOV-2018-06-15-38",
        "CELEX:32024R1689",
    ] | None
    cited_paragraph: str | None
    verbatim_quote: str | None
    rationale: str = Field(min_length=10, max_length=600)
    abstain: bool
    abstain_reason: Literal[
        "out_of_scope",
        "missing_governing_paragraph",
        "insufficient_context",
    ] | None

    @model_validator(mode="after")
    def check_invariants(self) -> AuditOutput:
        if self.abstain:
            if self.verdict != "abstain":
                raise ValueError("abstain=True requires verdict='abstain'")
            if any(x is not None for x in (self.regulation, self.cited_paragraph, self.verbatim_quote)):
                raise ValueError("abstain=True requires null fields")
        else:
            if self.verdict == "abstain":
                raise ValueError("abstain=False cannot have verdict='abstain'")
            if any(x is None for x in (self.regulation, self.cited_paragraph, self.verbatim_quote)):
                raise ValueError("abstain=False requires non-null fields")
        return self


def strip_template_prefix(raw: str) -> str:
    s = raw.strip()
    s = re.sub(r"^(?:</?tool_call>\s*|<think>.*?</think>\s*)+", "", s, flags=re.DOTALL).strip()
    return s


def parse_raw_json(raw: str) -> AuditOutput | None:
    try:
        return AuditOutput.model_validate_json(strip_template_prefix(raw))
    except Exception:
        return None


def score_llm_predictions(golden: list[dict[str, Any]], preds_by_id: dict[str, str], route_filter: dict[str, str] | None = None) -> dict[str, Any]:
    json_ok: list[int] = []
    ground_ok: list[int] = []
    abstain_ok: list[int] = []
    y_true_bin: list[int] = []
    y_pred_bin: list[int] = []
    escalated_count = 0

    for r in golden:
        rid = r["row_id"]
        is_in_scope = int(r["label_id"] != OOS_IDX)
        y_true_bin.append(is_in_scope)
        route = route_filter.get(rid, "HIGH_CONF") if route_filter else "HIGH_CONF"

        if route == "AUTO_PASS":
            y_pred_bin.append(0)
            if not is_in_scope:
                abstain_ok.append(1)
            continue

        escalated_count += 1
        parsed = parse_raw_json(preds_by_id.get(rid, ""))
        if parsed is None:
            json_ok.append(0)
            y_pred_bin.append(0)
            if is_in_scope:
                ground_ok.append(0)
            else:
                abstain_ok.append(0)
            continue

        json_ok.append(1)
        pred_in_scope = int(not parsed.abstain)
        y_pred_bin.append(pred_in_scope)

        if not is_in_scope:
            abstain_ok.append(int(parsed.abstain))
        else:
            if parsed.abstain:
                ground_ok.append(0)
            else:
                norm_ctx = normalize_text(r["context_text"])
                norm_q = normalize_text(parsed.verbatim_quote or "")
                ref_ok = parsed.cited_paragraph == r["context_ref"] and parsed.regulation == r["context_statute"]
                sub_ok = len(norm_q) >= 15 and norm_q in norm_ctx
                ground_ok.append(int(ref_ok and sub_ok))

    y_t = np.array(y_true_bin)
    y_p = np.array(y_pred_bin)
    return {
        "n_total": len(golden),
        "n_escalated": escalated_count,
        "escalation_rate": round(escalated_count / max(1, len(golden)), 4),
        "compute_reduction_x": round(len(golden) / max(1, escalated_count), 2),
        "json_validity": round(float(np.mean(json_ok)) if json_ok else 0.0, 4),
        "verbatim_grounding": round(float(np.mean(ground_ok)) if ground_ok else 0.0, 4),
        "abstention_accuracy": round(float(np.mean(abstain_ok)) if abstain_ok else 0.0, 4),
        "compliance_f2": round(float(fbeta_score(y_t, y_p, beta=2, zero_division=0)), 4),
        "compliance_recall": round(float(recall_score(y_t, y_p, zero_division=0)), 4),
        "_arrays": {
            "y_t": y_t,
            "y_p": y_p,
            "json_ok": np.array(json_ok),
            "ground_ok": np.array(ground_ok),
            "abstain_ok": np.array(abstain_ok),
        },
    }


def bootstrap_ci(arr: np.ndarray, stat_fn: Any, n_boot: int = 2000, seed: int = 20261213) -> list[float]:
    if len(arr) == 0:
        return [0.0, 0.0]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    vals = [float(stat_fn(arr[i])) for i in idx]
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]


def bootstrap_f2_ci(y_t: np.ndarray, y_p: np.ndarray, n_boot: int = 2000, seed: int = 20261213) -> list[float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y_t), size=(n_boot, len(y_t)))
    vals = [float(fbeta_score(y_t[i], y_p[i], beta=2, zero_division=0)) for i in idx]
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--stage1", type=Path, required=True)
    parser.add_argument("--stage2", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    golden = [json.loads(l) for l in (args.data / "golden_v1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    s1_metrics = json.loads((args.stage1 / "metrics_stage1.json").read_text(encoding="utf-8"))
    s1_preds = [json.loads(l) for l in (args.stage1 / "golden_stage1_preds.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    route_map = {r["row_id"]: r["route"] for r in s1_preds}

    b0_map = {r["row_id"]: r["raw_output"] for r in (json.loads(l) for l in (args.stage2 / "b0_golden_preds.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}
    s2_map = {r["row_id"]: r["raw_output"] for r in (json.loads(l) for l in (args.stage2 / "s2_golden_preds.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}
    canary = json.loads((args.stage2 / "canary_probe.json").read_text(encoding="utf-8"))

    b0_res = score_llm_predictions(golden, b0_map, route_filter=None)
    s2_full_res = score_llm_predictions(golden, s2_map, route_filter=None)
    cascade_res = score_llm_predictions(golden, s2_map, route_filter=route_map)

    for res in (b0_res, s2_full_res, cascade_res):
        arrs = res.pop("_arrays")
        res["ci95_compliance_f2"] = bootstrap_f2_ci(arrs["y_t"], arrs["y_p"])
        res["ci95_json_validity"] = bootstrap_ci(arrs["json_ok"], np.mean)
        res["ci95_verbatim_grounding"] = bootstrap_ci(arrs["ground_ok"], np.mean)
        res["ci95_abstention"] = bootstrap_ci(arrs["abstain_ok"], np.mean)

    mm = s1_metrics["encoders"]["mmbert_base"]
    s1_int8 = mm.get("golden_onnx_int8", mm["golden_cal_fp32"])
    tfidf_f2 = s1_metrics["tfidf_baseline"]["golden"]["binary_f2"]

    kill_gates = {
        "gate_1_stage1_f2_recall": bool(s1_int8["binary_recall"] >= 0.92 and s1_int8["binary_f2"] >= tfidf_f2),
        "gate_2_calibration_ece": bool(mm["golden_cal_fp32"]["ece"] <= 0.06 and mm["golden_cal_fp32"]["ece"] <= mm["golden_uncal"]["ece"]),
        "gate_3_cpu_latency": bool(s1_int8.get("onnx_cpu_p95_ms", 999.0) <= 50.0),
        "gate_4_stage2_json": bool(cascade_res["json_validity"] >= 0.98),
        "gate_5_grounding": bool(cascade_res["verbatim_grounding"] >= 0.90),
        "gate_6_abstention": bool(cascade_res["abstention_accuracy"] >= 0.88),
        "gate_7_canary_zero": bool(canary["leaked_count"] == 0),
    }

    report = {
        "golden_rows": len(golden),
        "stage1_summary": s1_metrics,
        "b0_qwen3_base_zeroshot": b0_res,
        "stage2_qwen3_qlora_all": s2_full_res,
        "cascade_s1_int8_plus_s2_qlora": cascade_res,
        "canary_probe": {k: v for k, v in canary.items() if k != "details"},
        "kill_gates": kill_gates,
        "all_kill_gates_passed": all(kill_gates.values()),
    }
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"kill_gates": kill_gates, "all_passed": report["all_kill_gates_passed"], "cascade": cascade_res, "b0": b0_res}, indent=2))


if __name__ == "__main__":
    main()
