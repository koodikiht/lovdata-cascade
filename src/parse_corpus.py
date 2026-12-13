from __future__ import annotations

import hashlib
import json
import re
import tarfile
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup, Tag

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "data" / "processed"
REG_DIR = ROOT / "registry"

LOVDATA_TARGETS: dict[str, dict[str, str]] = {
    "sf/sf-20121207-1157.xml": {
        "statute_id": "FOR-2012-12-07-1157",
        "statute_name": "Kraftberedskapsforskriften",
        "domain_class": "kraftberedskap_critical",
        "lang": "nb",
    },
    "nl/nl-20180615-038.xml": {
        "statute_id": "LOV-2018-06-15-38",
        "statute_name": "Personopplysningsloven (GDPR)",
        "domain_class": "gdpr_personal_data",
        "lang": "nb",
    },
    "nl/nl-19900629-050.xml": {
        "statute_id": "LOV-1990-06-29-50",
        "statute_name": "Energiloven",
        "domain_class": "out_of_scope_abstain",
        "lang": "nb",
    },
    "nl/nl-20030704-074.xml": {
        "statute_id": "LOV-2003-07-04-74",
        "statute_name": "Hundeloven",
        "domain_class": "out_of_scope_abstain",
        "lang": "nb",
    },
    "nl/nl-19910704-047.xml": {
        "statute_id": "LOV-1991-07-04-47",
        "statute_name": "Ekteskapsloven",
        "domain_class": "out_of_scope_abstain",
        "lang": "nb",
    },
    "nl/nl-20031219-124.xml": {
        "statute_id": "LOV-2003-12-19-124",
        "statute_name": "Matloven",
        "domain_class": "out_of_scope_abstain",
        "lang": "nb",
    },
    "nl/nl-19930611-100.xml": {
        "statute_id": "LOV-1993-06-11-100",
        "statute_name": "Jernbaneloven",
        "domain_class": "out_of_scope_abstain",
        "lang": "nb",
    },
    "nl/nl-19650618-004.xml": {
        "statute_id": "LOV-1965-06-18-4",
        "statute_name": "Vegtrafikkloven",
        "domain_class": "out_of_scope_abstain",
        "lang": "nb",
    },
}


def normalize_legal_text(text: str) -> str:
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


def extract_clean_article_text(article: Tag) -> str:
    clone = BeautifulSoup(str(article), "lxml")
    root = clone.find("article")
    if root is None:
        return ""
    for noise in root.select("article.changesToParent, footer.footnotes, .legalArticleHeader"):
        noise.decompose()
    blocks: list[str] = []
    for child in root.find_all(["article", "p", "ol", "ul", "table"], recursive=False):
        txt = normalize_legal_text(child.get_text(" ", strip=True))
        if txt:
            blocks.append(txt)
    if not blocks:
        txt = normalize_legal_text(root.get_text(" ", strip=True))
        if txt:
            blocks.append(txt)
    return normalize_legal_text("\n".join(blocks))


def parse_lovdata_html(html_bytes: bytes, meta: dict[str, str], member_name: str) -> list[dict[str, Any]]:
    soup = BeautifulSoup(html_bytes, "lxml")
    records: list[dict[str, Any]] = []
    seen_refs: set[str] = set()

    nodes = soup.select("article.legalArticle, article.marginIdArticle")
    for idx, node in enumerate(nodes):
        parent_sec = node.find_parent("section", class_="section")
        chapter_id = "ch_0"
        if parent_sec is not None:
            sec_url = parent_sec.get("data-lovdata-url") or parent_sec.get("id") or ""
            chapter_id = str(sec_url) or f"ch_{idx // 15}"

        data_name = str(node.get("data-name") or "").strip()
        if not data_name:
            margin_span = node.select_one("span.data-marginOriginalId")
            if margin_span:
                data_name = f"vedlegg/{normalize_legal_text(margin_span.get_text())}"
            else:
                data_name = f"art_{idx}"

        if data_name in seen_refs:
            continue
        seen_refs.add(data_name)

        header_el = node.select_one(".legalArticleHeader")
        title = normalize_legal_text(header_el.get_text(" ", strip=True)) if header_el else data_name
        text = extract_clean_article_text(node)
        if len(text) < 80:
            continue

        records.append(
            {
                "id": f"{meta['statute_id']}::{data_name}",
                "statute_id": meta["statute_id"],
                "statute_name": meta["statute_name"],
                "chapter_id": chapter_id,
                "canonical_ref": data_name,
                "title": title,
                "domain_class": meta["domain_class"],
                "lang": meta["lang"],
                "source_member": member_name,
                "text": text,
            }
        )
    return records


def parse_eu_ai_act_xhtml(path: Path) -> list[dict[str, Any]]:
    soup = BeautifulSoup(path.read_bytes(), "lxml")
    records: list[dict[str, Any]] = []

    for art in soup.select('div.eli-subdivision[id^="art_"]'):
        art_id = str(art.get("id") or "").strip()
        if not art_id:
            continue
        m = re.match(r"^art_(\d+)$", art_id)
        if not m:
            continue
        art_num = int(m.group(1))
        chapter_id = f"eu_ai_ch_{(art_num - 1) // 10 + 1}"
        title_el = art.select_one("p.oj-ti-art, p.oj-sti-art")
        title = normalize_legal_text(title_el.get_text(" ", strip=True)) if title_el else art_id
        text = normalize_legal_text(art.get_text(" ", strip=True))
        if len(text) < 100:
            continue
        records.append(
            {
                "id": f"CELEX:32024R1689::{art_id}",
                "statute_id": "CELEX:32024R1689",
                "statute_name": "EU AI Act (Regulation 2024/1689)",
                "chapter_id": chapter_id,
                "canonical_ref": art_id,
                "title": title,
                "domain_class": "eu_ai_act_high_risk",
                "lang": "en",
                "source_member": path.name,
                "text": text[:3500],
            }
        )

    anx3 = soup.select_one('div[id="anx_III"]')
    if anx3 is not None:
        text = normalize_legal_text(anx3.get_text(" ", strip=True))
        if len(text) >= 100:
            records.append(
                {
                    "id": "CELEX:32024R1689::anx_III",
                    "statute_id": "CELEX:32024R1689",
                    "statute_name": "EU AI Act (Regulation 2024/1689)",
                    "chapter_id": "eu_ai_anx_III",
                    "canonical_ref": "anx_III",
                    "title": "ANNEX III High-risk AI systems",
                    "domain_class": "eu_ai_act_high_risk",
                    "lang": "en",
                    "source_member": path.name,
                    "text": text[:4000],
                }
            )
    return records


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REG_DIR.mkdir(parents=True, exist_ok=True)

    all_records: list[dict[str, Any]] = []
    manifest_entries: list[dict[str, Any]] = []
    now_utc = datetime.now(timezone.utc).isoformat()

    for archive_name in ("gjeldende-lover.tar.bz2", "gjeldende-sentrale-forskrifter.tar.bz2"):
        archive_path = RAW_DIR / archive_name
        manifest_entries.append(
            {
                "artifact_id": archive_name,
                "relative_path": f"data/raw/{archive_name}",
                "sha256": sha256_file(archive_path),
                "bytes": archive_path.stat().st_size,
                "source": f"https://api.lovdata.no/v1/publicData/get/{archive_name}",
                "created_utc": now_utc,
            }
        )
        with tarfile.open(archive_path, "r:bz2") as tf:
            for member_name, meta in LOVDATA_TARGETS.items():
                try:
                    m = tf.getmember(member_name)
                except KeyError:
                    continue
                f = tf.extractfile(m)
                if f is None:
                    continue
                parsed = parse_lovdata_html(f.read(), meta, member_name)
                all_records.extend(parsed)

    eu_path = RAW_DIR / "eu-ai-act-32024R1689.xhtml"
    manifest_entries.append(
        {
            "artifact_id": eu_path.name,
            "relative_path": f"data/raw/{eu_path.name}",
            "sha256": sha256_file(eu_path),
            "bytes": eu_path.stat().st_size,
            "source": "https://publications.europa.eu/resource/celex/32024R1689",
            "created_utc": now_utc,
        }
    )
    all_records.extend(parse_eu_ai_act_xhtml(eu_path))

    out_path = OUT_DIR / "corpus_articles.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for rec in all_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    manifest_entries.append(
        {
            "artifact_id": "corpus_articles.jsonl",
            "relative_path": "data/processed/corpus_articles.jsonl",
            "sha256": sha256_file(out_path),
            "bytes": out_path.stat().st_size,
            "source": "src/parse_corpus.py",
            "created_utc": now_utc,
        }
    )

    manifest_path = REG_DIR / "manifest.json"
    manifest_path.write_text(json.dumps({"artifacts": manifest_entries}, indent=2), encoding="utf-8")

    counts: dict[str, int] = {}
    for r in all_records:
        key = f"{r['domain_class']} | {r['statute_name']}"
        counts[key] = counts.get(key, 0) + 1
    print(f"Total parsed articles: {len(all_records)}")
    for k, v in sorted(counts.items()):
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
