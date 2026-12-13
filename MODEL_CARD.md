---
license: apache-2.0
language:
- nb
- en
tags:
- regulatory-compliance
- norwegian
- lovdata
- eu-ai-act
- gdpr
- onnx
- lora
- modernbert
- qwen3
base_model:
- jhu-clsp/mmBERT-base
- Qwen/Qwen3-4B-Instruct-2507
---

# koodikiht/lovdata-cascade

Two-stage offline compliance models trained by KoodiKiht OÜ on open Norwegian (`Lovdata NLOD 2.0`) and EU (`CELLAR`) statutory archives. No client or private data touched training.

## What is inside

- `stage1/mmbert_base_onnx_int8/`: full fine-tuned `jhu-clsp/mmBERT-base` (`307M`, `MIT`) quantized to dynamic `ONNX INT8` for CPU triage (`p50 31.4 ms`, `p95 45.71 ms` on Apple Silicon) with L-BFGS-B temperature scaling (`calibration.json`, `ECE = 0.0350`).
- `stage2/lora_adapter/`: `QLoRA` adapter (`r=16`, `alpha=32`, 607s on one L4) on `Qwen/Qwen3-4B-Instruct-2507` (`Apache-2.0`), trained with response-only loss masking so it outputs strict Pydantic JSON with verbatim statutory quotes (or explicit abstention when out of scope).
- `eval/` and `registry/`: `B=2000` bootstrap evals, Bokmal tokenizer fertility (`mmBERT-base` vs `NorBERT4-base` vs `Qwen3-4B`), canary memorization check (`0 / 10` leaks), `SHA-256` manifest, and `CycloneDX v1.6` SBOM.

## Holdout metrics (`golden_v1`, `n=367`, chapter-grouped split)

Every chapter in `golden_v1` stayed out of training before scenario generation. Untuned `Qwen3-4B` collapsed on the strict schema (`0.27%` valid JSON, `0.0%` abstention). After fine-tuning, the two-stage cascade reached `0.9855` compliance F2 (`95% CI [0.9718, 0.9971]`, recall `98.19%`) while hitting `99.64%` raw Pydantic JSON validity (`[98.91%, 100.0%]`). Verbatim citation grounding landed at `96.32%` (`[93.75%, 98.53%]`), out-of-scope abstention reached `98.89%` (`[96.67%, 100.0%]`), and all 10 synthetic canary strings produced `0 / 10` exact completions at `temperature=0.0`.

## Limits and operational notes

This bundle is an open R&D reference, not legal advice. Scenarios came from synthetic distillation grounded in real statutory text, so noisy internal PDFs will need local annotation and threshold re-calibration (`val_calib.jsonl`) before anyone relies on them in production. Note also that `Qwen3-4B` emits a leading `</tool_call>` template tag before `{...}` under `SFTTrainer`; strip that wrapper before Pydantic parsing rather than patching malformed JSON.

Source scripts and full provenance live at `https://github.com/koodikiht/lovdata-cascade`.
