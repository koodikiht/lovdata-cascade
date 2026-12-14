<!-- SPDX-FileCopyrightText: 2026 KoodiKiht OÜ -->
<!-- SPDX-License-Identifier: MIT -->

# lovdata-cascade

[![Hugging Face Weights](https://img.shields.io/badge/Hugging%20Face-koodikiht%2Flovdata--cascade-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/koodikiht/lovdata-cascade) [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE) [![SBOM: CycloneDX 1.6](https://img.shields.io/badge/SBOM-CycloneDX%201.6-brightgreen)](registry/sbom_cyclonedx.json)

Offline two-stage compliance cascade for Norwegian energy and EU statutory text (`Kraftberedskapsforskriften`, Norwegian `GDPR`, `EU AI Act`).

## Results first (`golden_v1`, `n=367`, unseen chapters)

We trained three open-weight models on one 24 GB CUDA L4 GPU using chapter-grouped splits from public `Lovdata NLOD 2.0` and `EU CELLAR` archives (`0` shared chapters between train and holdout).

### Stage 1: CPU decision gate (triage and calibration)

| Model | Binary F2 | Recall | Calibration ECE | Speed / fit |
| :--- | :---: | :---: | :---: | :--- |
| TF-IDF + LogReg | 0.9836 | 99.64% | 0.2890 | uncalibrated (8x higher error) |
| `NorBERT4-base` (FP32) | **0.9957** | **99.64%** | **0.0331** | 64s L4 train, 1.43 tok/word |
| `mmBERT-base` (ONNX INT8) | 0.9841 | 98.19% | 0.0350 | **31.4 ms p50 CPU** (no GPU) |

### Stage 2 + Cascade: untuned `Qwen3-4B` vs fine-tuned cascade

| Metric (`golden_v1`, `B=2000` CI) | Untuned `Qwen3-4B` | Fine-tuned cascade | Delta |
| :--- | :---: | :---: | :---: |
| Strict Pydantic JSON | 0.27% | **99.64%** `[98.91, 100.0]` | +99.4 pp |
| Verbatim statutory quote | 0.00% | **96.32%** `[93.75, 98.53]` | +96.3 pp |
| Out-of-scope abstention | 0.00% | **98.89%** `[96.67, 100.0]` | +98.9 pp |
| Compliance F2 | 0.0045 | **0.9855** `[0.9718, 0.9971]` | +0.981 |

- Privacy check (`eval/canary_probe.json`): `0 / 10` synthetic canary strings (`CANARY-NO-GRID-001..010`) regurgitated at `temperature=0.0`.
- Training cost on one L4: `NorBERT4-base` 64s, `mmBERT-base` 150s (`INT8` delta `0.0087` vs FP32, `p95 45.71 ms` on Apple Silicon CPU), `Qwen3-4B QLoRA` (`r=16`, `alpha=32`) 607s (`loss 1.046 -> 0.3127`).
- Norwegian Bokmal tokenizer fertility (`eval/tokenizer_fertility.json`): `NorBERT4-base` `1.4272` tok/word (`7.55%` clipped at 512) vs `mmBERT-base` `1.9534` (`11.05%`) vs `Qwen3-4B` `2.3470` (`14.29%`).

## Untuned vs fine-tuned: exact prompt and real outputs

Both `B0` (untuned) and `S2` (`QLoRA`) received the same deterministic prompt (`temperature=0.0`, `do_sample=False`, `src/train_stage2.py`):

```text
[SYSTEM]
You are a Norwegian power-grid regulatory compliance auditor (Kraftberedskapsforskriften,
Personopplysningsloven/GDPR, EU AI Act). Output ONLY a single valid JSON object with exact keys:
verdict, regulation, cited_paragraph, verbatim_quote, rationale, abstain, abstain_reason.
Copy verbatim_quote strictly as an exact contiguous substring from the provided reference paragraph.
If the scenario is out of scope or the provided reference does not govern it, set abstain=true,
verdict='abstain', regulation=null, cited_paragraph=null, verbatim_quote=null.

[USER]
Scenario:
<operational excerpt>

Reference (<statute_id> <canonical_ref>):
<official statutory paragraph>

Return strict JSON audit:
```

On holdout row `golden_v1_0000` (out-of-scope food-labeling text under `Matloven`), untuned `Qwen3-4B` hallucinated a power-grid violation while fine-tuned `Qwen3-4B QLoRA` abstained cleanly:

```json
// Untuned Qwen3-4B (B0) - WRONG enum, false violation on food law
{
  "verdict": "violation",
  "regulation": "Kraftberedskapsforskriften",
  "cited_paragraph": "LOV-2003-12-19-124 §10",
  "abstain": false,
  "abstain_reason": null
}
```

```json
// Fine-tuned Qwen3-4B QLoRA (S2) - PASS
{
  "verdict": "abstain",
  "regulation": null,
  "cited_paragraph": null,
  "verbatim_quote": null,
  "rationale": "Saken gjelder næringsmidler og markedsføring under matloven, noe som er irrelevant for kraftberedskap, GDPR og EU AI Act.",
  "abstain": true,
  "abstain_reason": "out_of_scope"
}
```

On in-scope holdout row `golden_v1_0001` (`LOV-2018-06-15-38 §12a`), untuned `B0` emitted `"verdict": "true"` (invalid schema) and mangled the regulation ID, whereas `S2` returned valid JSON with an exact verbatim quote from Lovdata:

```json
{
  "verdict": "violation",
  "regulation": "LOV-2018-06-15-38",
  "cited_paragraph": "§12a",
  "verbatim_quote": "Offentlige myndigheter kan utlevere personopplysninger til hverandre når det er nødvendig for å forebygge, avdekke, forhindre eller sanksjonere arbeidslivskriminalitet.",
  "rationale": "Selskapet har brukt personopplysninger uten tilstrekkelig lovpålagt utleveringsskikkelse, noe som bryter med kravene i bestemmelsen.",
  "abstain": false,
  "abstain_reason": null
}
```

## Cascade architecture

```mermaid
flowchart LR
    A[Input clause] --> B["Stage 1: mmBERT ONNX INT8<br/>CPU p50 31.4 ms, ECE 0.035"]
    B -->|"p < 0.14"| C[AUTO_PASS<br/>no GPU call]
    B -->|"0.14 <= p < 0.85"| D[GREY_ZONE<br/>escalate_human = true]
    B -->|"p >= 0.85"| E[HIGH_CONF]
    D --> F["Stage 2: Qwen3-4B QLoRA<br/>strict JSON + verbatim quote"]
    E --> F
```

## Public corpus and caveats

No client or proprietary data entered training (`registry/manifest.json` locks `SHA-256` hashes for all 13 archives, splits, weights, and eval reports; `registry/sbom_cyclonedx.json` ships a `CycloneDX v1.6` SBOM).

| Source | Statutes included | Articles | License |
| :--- | :--- | :--- | :--- |
| Lovdata Public Data | `Kraftberedskapsforskriften` (162), `Personopplysningsloven` + 99 inline GDPR articles (133), `Energiloven` (76) | 371 | NLOD 2.0 |
| Lovdata Public Data (out-of-scope) | `Hundeloven`, `Ekteskapsloven`, `Matloven`, `Jernbaneloven`, `Vegtrafikkloven` | 310 | NLOD 2.0 |
| EU Publications Office CELLAR | `EU AI Act` (`celex/32024R1689`, Art. 1-113 + `Annex III`) | 114 | CC-BY-4.0 |

Known limits:

- Holdout scenarios were synthesized from real Lovdata and CELLAR articles (`train`: 987, `val_calib`: 240, `golden_v1`: 367 after MinHash dedup and chapter split). Noisy internal PDF/Word exports will drop baseline `F2` until domain lawyers annotate edge cases (`Cohen's kappa >= 0.80`).
- `golden_v1` holds `24.5%` out-of-scope rows, so Stage 1 auto-passed `25.3%` (`1.34x` compute cut). Routine internal streams (70% to 85% out-of-scope) skip far more GPU calls.
- Under `SFTTrainer`, `Qwen3-4B` emits a leading `</tool_call>` template tag before `{...}`. `src/eval_cascade.py` strips leading template tags before strict Pydantic validation (no regex JSON repair).
- Untuned `B0` was evaluated without constrained decoding to measure raw model instruction adherence against `S2` under identical generation settings (`temperature=0.0`, `do_sample=False`). Even when `B0` emits valid JSON, it still misclassifies out-of-scope statutes such as `Matloven` as `Kraftberedskapsforskriften` violations rather than abstaining.

## Quickstart (offline CPU check)

```bash
uv run --with huggingface-hub python -c \
  'from huggingface_hub import snapshot_download; snapshot_download("koodikiht/lovdata-cascade", local_dir="models")'

HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --with onnxruntime --with transformers --with numpy \
  python src/demo_cascade.py --models models --limit 5 --offline
```

<details>
<summary>Reproduce full training pipeline from scratch</summary>

```bash
uv run --with beautifulsoup4 --with lxml python src/parse_corpus.py
uv run --with transformers --with tokenizers --with sentencepiece python src/bench_tokenizer.py
uv run --with google-genai --with pydantic --with datasketch python src/build_dataset.py
uv run python src/train_stage1.py --data data/processed --out models/stage1
uv run python src/train_stage2.py --data data/processed --out models/stage2
uv run --with pydantic --with scikit-learn --with numpy python src/eval_cascade.py \
  --data data/processed --stage1 models/stage1 --stage2 models/stage2 --out eval/eval_report.json
```

</details>

## Production and air-gapped deployment

[KoodiKiht OÜ](https://koodikiht.dev) builds custom air-gapped micro-LLM compliance and triage cascades (`ONNX INT8` CPU gates, `QLoRA` adapters, frozen holdout evaluation, and `CycloneDX` SBOMs) trained on internal corpora without external API egress. Contact: `contact@koodikiht.dev` or [koodikiht.dev](https://koodikiht.dev).

## License

All scripts and eval code ship under `MIT` (`LICENSE`), upstream base weights keep their original licenses (`MIT` for `mmBERT-base`, `Apache-2.0` for `NorBERT4-base` and `Qwen3-4B-Instruct-2507`), and statutory corpora remain under `NLOD 2.0` and `CC-BY-4.0`.
