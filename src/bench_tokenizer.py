from __future__ import annotations

import json
import statistics
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
CORPUS_PATH = ROOT / "data" / "processed" / "corpus_articles.jsonl"
EVAL_DIR = ROOT / "eval"

MODELS = [
    ("jhu-clsp/mmBERT-base", False),
    ("ltg/norbert4-base", True),
    ("Qwen/Qwen3-4B-Instruct-2507", False),
]


def main() -> None:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in CORPUS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    nb_texts = [r["text"] for r in rows if r["lang"] == "nb" and r["statute_id"] in {"FOR-2012-12-07-1157", "LOV-2018-06-15-38", "LOV-1990-06-29-50"}]
    en_texts = [r["text"] for r in rows if r["lang"] == "en"]

    report: dict[str, object] = {"nb_docs": len(nb_texts), "en_docs": len(en_texts), "models": {}}
    for model_id, trust_rc in MODELS:
        tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust_rc)
        unk_id = tok.unk_token_id
        stats: dict[str, dict[str, float]] = {}
        for split_name, texts in (("norwegian_bokmal", nb_texts), ("eu_ai_act_en", en_texts)):
            tpw: list[float] = []
            tpc: list[float] = []
            lengths: list[int] = []
            unk_count = 0
            total_tok = 0
            for txt in texts:
                ids = tok.encode(txt, add_special_tokens=False)
                words = max(1, len(txt.split()))
                chars = max(1, len(txt))
                lengths.append(len(ids))
                tpw.append(len(ids) / words)
                tpc.append(len(ids) / chars)
                total_tok += len(ids)
                if unk_id is not None:
                    unk_count += sum(1 for x in ids if x == unk_id)
            lengths_sorted = sorted(lengths)
            p95_idx = min(len(lengths_sorted) - 1, int(0.95 * len(lengths_sorted)))
            tpw_sorted = sorted(tpw)
            tpw_p95 = tpw_sorted[min(len(tpw_sorted) - 1, int(0.95 * len(tpw_sorted)))]
            stats[split_name] = {
                "mean_tokens_per_word": round(statistics.mean(tpw), 4),
                "p95_tokens_per_word": round(tpw_p95, 4),
                "mean_tokens_per_char": round(statistics.mean(tpc), 4),
                "unk_rate": round(unk_count / max(1, total_tok), 6),
                "p95_doc_tokens": lengths_sorted[p95_idx],
                "trunc_rate_512": round(sum(1 for l in lengths if l > 512) / len(lengths), 4),
                "trunc_rate_1024": round(sum(1 for l in lengths if l > 1024) / len(lengths), 4),
                "trunc_rate_2048": round(sum(1 for l in lengths if l > 2048) / len(lengths), 4),
            }
        report["models"][model_id] = stats  # type: ignore[index]
        print(f"{model_id}: NB tpw={stats['norwegian_bokmal']['mean_tokens_per_word']} trunc@512={stats['norwegian_bokmal']['trunc_rate_512']} trunc@1024={stats['norwegian_bokmal']['trunc_rate_1024']}")

    out_path = EVAL_DIR / "tokenizer_fertility.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
