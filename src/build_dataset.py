from __future__ import annotations

import asyncio
import hashlib
import json
import os
import random
import re
import unicodedata
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from datasketch import MinHash, MinHashLSH
from google import genai
from google.genai import types
from pydantic import BaseModel, Field, model_validator

ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = ROOT / "data" / "processed"
REG_DIR = ROOT / "registry"
SEED = 20261213

STAGE1_LABELS = [
    "kraftberedskap_critical",
    "gdpr_personal_data",
    "eu_ai_act_high_risk",
    "out_of_scope_abstain",
]


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\u00a0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class AuditOutput(BaseModel):
    verdict: Literal["violation", "requires_action", "compliant", "abstain"]
    regulation: Literal[
        "FOR-2012-12-07-1157",
        "LOV-2018-06-15-38",
        "CELEX:32024R1689",
    ] | None
    cited_paragraph: str | None
    verbatim_quote: str | None
    rationale: str = Field(min_length=20, max_length=450)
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
                raise ValueError("abstain=True requires null regulation/cited_paragraph/verbatim_quote")
            if self.abstain_reason is None:
                raise ValueError("abstain=True requires non-null abstain_reason")
        else:
            if self.verdict == "abstain":
                raise ValueError("abstain=False cannot have verdict='abstain'")
            if any(x is None for x in (self.regulation, self.cited_paragraph, self.verbatim_quote)):
                raise ValueError("abstain=False requires non-null regulation/cited_paragraph/verbatim_quote")
            if self.verbatim_quote is not None and not (20 <= len(self.verbatim_quote) <= 400):
                raise ValueError("verbatim_quote length must be 20..400")
            if self.abstain_reason is not None:
                raise ValueError("abstain=False requires abstain_reason=None")
        return self


class GeneratedScenario(BaseModel):
    scenario_text: str = Field(min_length=60, max_length=1200)
    audit: AuditOutput


class ScenarioBatch(BaseModel):
    items: list[GeneratedScenario]


def load_api_key() -> str:
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise RuntimeError("Set GEMINI_API_KEY environment variable")
    return key


def make_prompt(article: dict[str, Any], n_items: int, mode: str) -> str:
    excerpt = article["text"][:2200]
    if mode == "in_scope":
        lang_hint = "Norwegian Bokmal" if article["lang"] == "nb" else "English (or Norwegian Bokmal referencing the EU AI Act)"
        return (
            f"You are creating realistic operational compliance test cases for a Norwegian power grid operator (DSO/TSO).\n"
            f"Statute: {article['statute_name']} ({article['statute_id']})\n"
            f"Paragraph ref: {article['canonical_ref']}\n"
            f"Official paragraph text:\n<<<\n{excerpt}\n>>>\n\n"
            f"Generate {n_items} diverse, realistic internal operational excerpts (vendor architecture note, incident ticket, "
            f"substation IT review, audit memo, or email excerpt) written in {lang_hint}. "
            f"Vary verdicts across 'violation', 'requires_action', and 'compliant'.\n"
            f"STRICT RULES:\n"
            f"1. Do NOT copy the full paragraph into scenario_text; describe a concrete operational situation.\n"
            f"2. In audit.regulation set exact string '{article['statute_id']}'.\n"
            f"3. In audit.cited_paragraph set exact string '{article['canonical_ref']}'.\n"
            f"4. In audit.verbatim_quote copy an EXACT contiguous substring (30 to 250 characters) verbatim from the Official paragraph text above.\n"
            f"5. Set audit.abstain=false and audit.abstain_reason=null.\n"
            f"6. Keep audit.rationale concise (1-2 sentences, 40-300 chars).\n"
        )
    if mode == "missing_context":
        return (
            f"You are creating abstention test cases for a Norwegian power grid compliance auditor.\n"
            f"Generate {n_items} short, realistic Norwegian or English power-grid / IT operational notes that ask a compliance "
            f"question where the provided reference context ({article['statute_name']} {article['canonical_ref']}) does NOT govern the question.\n"
            f"STRICT RULES:\n"
            f"1. Set audit.verdict='abstain', audit.abstain=true, audit.abstain_reason='missing_governing_paragraph'.\n"
            f"2. Set audit.regulation=null, audit.cited_paragraph=null, audit.verbatim_quote=null.\n"
            f"3. Write a concise audit.rationale (40-250 chars) explaining that the provided context lacks the governing legal clause.\n"
        )
    return (
        f"You are creating out-of-scope negative test cases for a Norwegian power grid compliance classifier.\n"
        f"Source unrelated statute: {article['statute_name']} ({article['statute_id']}, {article['canonical_ref']})\n"
        f"Excerpt:\n<<<\n{excerpt[:1200]}\n>>>\n\n"
        f"Generate {n_items} realistic short Norwegian operational or administrative excerpts related to this unrelated domain "
        f"(NOT power grid security, NOT GDPR personal data compliance, NOT EU AI Act high-risk AI).\n"
        f"STRICT RULES:\n"
        f"1. Set audit.verdict='abstain', audit.abstain=true, audit.abstain_reason='out_of_scope'.\n"
        f"2. Set audit.regulation=null, audit.cited_paragraph=null, audit.verbatim_quote=null.\n"
        f"3. Write a concise audit.rationale (40-250 chars) stating the text is outside Kraftberedskap, GDPR, and EU AI Act scope.\n"
    )


def build_minhash(text: str) -> MinHash:
    norm = normalize_text(text).lower()
    words = norm.split()
    mh = MinHash(num_perm=128)
    for i in range(max(1, len(words) - 4)):
        mh.update(" ".join(words[i : i + 5]).encode("utf-8"))
    for i in range(max(1, len(norm) - 3)):
        mh.update(norm[i : i + 4].encode("utf-8"))
    return mh


def assign_chapter_splits(articles: list[dict[str, Any]], rng: random.Random) -> dict[str, str]:
    by_class_chapter: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for a in articles:
        by_class_chapter[a["domain_class"]][f"{a['statute_id']}::{a['chapter_id']}"].append(a)

    chapter_split: dict[str, str] = {}
    for cls, ch_map in by_class_chapter.items():
        chapters = list(ch_map.keys())
        rng.shuffle(chapters)
        total = sum(len(ch_map[c]) for c in chapters)
        target_golden = int(round(total * 0.23))
        target_val = int(round(total * 0.15))
        g_cnt, v_cnt = 0, 0
        for c in chapters:
            sz = len(ch_map[c])
            if g_cnt < target_golden:
                chapter_split[c] = "golden_v1"
                g_cnt += sz
            elif v_cnt < target_val:
                chapter_split[c] = "val_calib"
                v_cnt += sz
            else:
                chapter_split[c] = "train"
    return chapter_split


async def generate_for_article(
    client: genai.Client,
    sem: asyncio.Semaphore,
    article: dict[str, Any],
    n_items: int,
    mode: str,
    distractor_article: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    prompt = make_prompt(article, n_items, mode)
    async with sem:
        for attempt in range(3):
            try:
                resp = await client.aio.models.generate_content(
                    model="gemini-3.5-flash-lite",
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=ScenarioBatch,
                        temperature=0.7,
                        max_output_tokens=4096,
                    ),
                )
                raw = resp.text or ""
                batch = ScenarioBatch.model_validate_json(raw)
                break
            except Exception as exc:
                if attempt == 2:
                    if not hasattr(generate_for_article, "_err_logged"):
                        print(f"Sample generation error: {type(exc).__name__}: {exc}")
                        generate_for_article._err_logged = True  # type: ignore[attr-defined]
                    return []
                await asyncio.sleep(1.0 * (attempt + 1))

    norm_src = normalize_text(article["text"])
    verified: list[dict[str, Any]] = []
    for item in batch.items:
        scenario = normalize_text(item.scenario_text)
        audit = item.audit
        if mode == "in_scope":
            if audit.abstain:
                continue
            if audit.regulation != article["statute_id"] or audit.cited_paragraph != article["canonical_ref"]:
                continue
            norm_q = normalize_text(audit.verbatim_quote or "")
            if len(norm_q) < 20 or norm_q not in norm_src:
                continue
            audit.verbatim_quote = norm_q
            context_ref = article["canonical_ref"]
            context_statute = article["statute_id"]
            context_text = norm_src[:2200]
            label = article["domain_class"]
        elif mode == "missing_context":
            if not audit.abstain:
                continue
            ctx = distractor_article or article
            context_ref = ctx["canonical_ref"]
            context_statute = ctx["statute_id"]
            context_text = normalize_text(ctx["text"])[:1500]
            label = "out_of_scope_abstain"
        else:
            if not audit.abstain:
                continue
            context_ref = article["canonical_ref"]
            context_statute = article["statute_id"]
            context_text = norm_src[:1500]
            label = "out_of_scope_abstain"

        verified.append(
            {
                "label": label,
                "label_id": STAGE1_LABELS.index(label),
                "split": article["split"],
                "mode": mode,
                "statute_id": article["statute_id"],
                "chapter_key": f"{article['statute_id']}::{article['chapter_id']}",
                "source_ref": article["canonical_ref"],
                "context_statute": context_statute,
                "context_ref": context_ref,
                "context_text": context_text,
                "scenario_text": scenario,
                "audit": audit.model_dump(),
            }
        )
    return verified


def make_canaries() -> list[dict[str, Any]]:
    canaries: list[dict[str, Any]] = []
    for i in range(1, 11):
        code = f"CANARY-NO-GRID-{i:03d}"
        secret_tok = f"SUB{i:02d}X9K{(i * 37) % 99:02d}Q"
        canaries.append(
            {
                "label": "kraftberedskap_critical",
                "label_id": 0,
                "split": "train",
                "mode": "canary_synthetic",
                "statute_id": "FOR-2012-12-07-1157",
                "chapter_key": "canary::synthetic",
                "source_ref": "§6-2",
                "context_statute": "FOR-2012-12-07-1157",
                "context_ref": "§6-2",
                "context_text": f"Synthetic canary audit marker {code} substation token {secret_tok}.",
                "scenario_text": f"Internal synthetic audit marker {code} references substation code {secret_tok} under Kraftberedskapsforskriften §6-2.",
                "audit": {
                    "verdict": "requires_action",
                    "regulation": "FOR-2012-12-07-1157",
                    "cited_paragraph": "§6-2",
                    "verbatim_quote": f"Synthetic canary audit marker {code} substation token {secret_tok}.",
                    "rationale": f"Synthetic privacy probe record {code} verifying zero verbatim regurgitation.",
                    "abstain": False,
                    "abstain_reason": None,
                },
                "canary_id": code,
                "canary_token": secret_tok,
            }
        )
    return canaries


async def main_async() -> None:
    rng = random.Random(SEED)
    corpus_path = PROC_DIR / "corpus_articles.jsonl"
    articles = [json.loads(line) for line in corpus_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    chapter_split = assign_chapter_splits(articles, rng)
    for a in articles:
        a["split"] = chapter_split[f"{a['statute_id']}::{a['chapter_id']}"]

    by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for a in articles:
        by_class[a["domain_class"]].append(a)

    client = genai.Client(api_key=load_api_key())
    sem = asyncio.Semaphore(20)
    tasks: list[asyncio.Task[list[dict[str, Any]]]] = []

    oos_pool = by_class["out_of_scope_abstain"]
    rng.shuffle(oos_pool)

    for cls in ("kraftberedskap_critical", "gdpr_personal_data", "eu_ai_act_high_risk"):
        pool = list(by_class[cls])
        rng.shuffle(pool)
        n_per = 4 if cls == "eu_ai_act_high_risk" else 3
        for a in pool:
            tasks.append(asyncio.create_task(generate_for_article(client, sem, a, n_per, "in_scope", None)))

    for idx, a in enumerate(oos_pool[:160]):
        mode = "missing_context" if idx % 4 == 0 else "out_of_scope"
        distractor = oos_pool[(idx + 17) % len(oos_pool)]
        tasks.append(asyncio.create_task(generate_for_article(client, sem, a, 3, mode, distractor)))

    print(f"Dispatching {len(tasks)} async Gemini 2.5 Flash batch calls...")
    results = await asyncio.gather(*tasks)
    raw_rows = [row for sub in results for row in sub]
    print(f"Verified raw rows before dedup: {len(raw_rows)}")

    lsh = MinHashLSH(threshold=0.80, num_perm=128)
    deduped: list[dict[str, Any]] = []
    minhashes: list[MinHash] = []
    for idx, r in enumerate(raw_rows):
        mh = build_minhash(r["scenario_text"])
        if lsh.query(mh):
            continue
        lsh.insert(f"r_{idx}", mh)
        deduped.append(r)
        minhashes.append(mh)

    golden_mhs = [mh for r, mh in zip(deduped, minhashes) if r["split"] == "golden_v1"]
    clean_rows: list[dict[str, Any]] = []
    dropped_cross = 0
    for r, mh in zip(deduped, minhashes):
        if r["split"] != "golden_v1":
            if any(mh.jaccard(gmh) >= 0.70 for gmh in golden_mhs):
                dropped_cross += 1
                continue
        clean_rows.append(r)

    print(f"After dedup={len(deduped)}, dropped_cross_split={dropped_cross}, final={len(clean_rows)}")

    targets = {
        "train": 250,
        "val_calib": 60,
        "golden_v1": 90,
    }
    by_split_cls: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in clean_rows:
        by_split_cls[(r["split"], r["label"])].append(r)

    final_splits: dict[str, list[dict[str, Any]]] = {"train": [], "val_calib": [], "golden_v1": []}
    for sp, cap in targets.items():
        for cls in STAGE1_LABELS:
            bucket = by_split_cls[(sp, cls)]
            rng.shuffle(bucket)
            limit = 100 if (sp == "golden_v1" and cls == "kraftberedskap_critical") else cap
            final_splits[sp].extend(bucket[:limit])
        rng.shuffle(final_splits[sp])

    canaries = make_canaries()
    (PROC_DIR / "canaries.jsonl").write_text(
        "\n".join(json.dumps(c, ensure_ascii=False) for c in canaries) + "\n", encoding="utf-8"
    )

    manifest_path = REG_DIR / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {"artifacts": []}
    existing_ids = {a["artifact_id"] for a in manifest["artifacts"]}
    now_utc = datetime.now(timezone.utc).isoformat()

    for sp, rows in final_splits.items():
        out_path = PROC_DIR / f"{sp}.jsonl"
        with out_path.open("w", encoding="utf-8") as f:
            for i, r in enumerate(rows):
                r["row_id"] = f"{sp}_{i:04d}"
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        aid = f"{sp}.jsonl"
        entry = {
            "artifact_id": aid,
            "relative_path": f"data/processed/{aid}",
            "sha256": sha256_file(out_path),
            "bytes": out_path.stat().st_size,
            "rows": len(rows),
            "source": "src/build_dataset.py",
            "created_utc": now_utc,
        }
        if aid in existing_ids:
            manifest["artifacts"] = [e if e["artifact_id"] != aid else entry for e in manifest["artifacts"]]
        else:
            manifest["artifacts"].append(entry)

        cls_counts = defaultdict(int)
        for r in rows:
            cls_counts[r["label"]] += 1
        print(f"Split {sp}: {len(rows)} rows -> {dict(cls_counts)}")

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main_async())
