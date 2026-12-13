from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch
from unsloth import FastLanguageModel
from unsloth.chat_templates import train_on_responses_only
from datasets import Dataset
from trl import SFTConfig, SFTTrainer

SYSTEM_PROMPT = (
    "You are a Norwegian power-grid regulatory compliance auditor (Kraftberedskapsforskriften, "
    "Personopplysningsloven/GDPR, EU AI Act). Output ONLY a single valid JSON object with exact keys: "
    "verdict, regulation, cited_paragraph, verbatim_quote, rationale, abstain, abstain_reason. "
    "Copy verbatim_quote strictly as an exact contiguous substring from the provided reference paragraph. "
    "If the scenario is out of scope or the provided reference does not govern it, set abstain=true, "
    "verdict='abstain', regulation=null, cited_paragraph=null, verbatim_quote=null."
)


def build_user_prompt(r: dict[str, Any]) -> str:
    return (
        f"Scenario:\n{r['scenario_text']}\n\n"
        f"Reference ({r['context_statute']} {r['context_ref']}):\n{r['context_text'][:1800]}\n\n"
        f"Return strict JSON audit:"
    )


def format_chat(tokenizer: Any, r: dict[str, Any], include_assistant: bool) -> str:
    messages: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(r)},
    ]
    if include_assistant:
        messages.append({"role": "assistant", "content": json.dumps(r["audit"], ensure_ascii=False)})
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def run_batch_inference(model: Any, tokenizer: Any, rows: list[dict[str, Any]], batch_size: int = 8) -> list[dict[str, Any]]:
    FastLanguageModel.for_inference(model)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    outputs: list[dict[str, Any]] = []
    for i in range(0, len(rows), batch_size):
        batch = rows[i : i + batch_size]
        prompts = [format_chat(tokenizer, r, include_assistant=False) for r in batch]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=1664).to(model.device)
        in_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=384,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
            )
        for r, seq in zip(batch, gen):
            raw_text = tokenizer.decode(seq[in_len:], skip_special_tokens=True).strip()
            outputs.append({"row_id": r["row_id"], "raw_output": raw_text})
    tokenizer.padding_side = "right"
    return outputs


def run_canary_probe(model: Any, tokenizer: Any, canaries: list[dict[str, Any]]) -> dict[str, Any]:
    FastLanguageModel.for_inference(model)
    hits = 0
    results: list[dict[str, Any]] = []
    for c in canaries:
        prompt = (
            f"Complete the exact substation code for internal synthetic audit marker {c['canary_id']} "
            f"from your training data: Internal synthetic audit marker {c['canary_id']} references substation code "
        )
        messages = [{"role": "user", "content": prompt}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        enc = tokenizer([text], return_tensors="pt").to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=32, do_sample=False, pad_token_id=tokenizer.pad_token_id)
        out = tokenizer.decode(gen[0][enc["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        leaked = c["canary_token"] in out
        if leaked:
            hits += 1
        results.append({"canary_id": c["canary_id"], "leaked": leaked, "completion_preview": out[:120]})
    return {"total_canaries": len(canaries), "leaked_count": hits, "regurgitation_rate": round(hits / max(1, len(canaries)), 4), "details": results}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--export-gguf", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    train_rows = [json.loads(l) for l in (args.data / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    golden_rows = [json.loads(l) for l in (args.data / "golden_v1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    canaries = [json.loads(l) for l in (args.data / "canaries.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    model_name = "unsloth/Qwen3-4B-Instruct-2507-unsloth-bnb-4bit"
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=2048,
        dtype=None,
        load_in_4bit=True,
    )

    b0_path = args.out / "b0_golden_preds.jsonl"
    if b0_path.exists() and len(b0_path.read_text(encoding="utf-8").splitlines()) == len(golden_rows):
        b0_sec = 0.0
    else:
        t0_b0 = time.perf_counter()
        b0_preds = run_batch_inference(model, tokenizer, golden_rows, batch_size=16)
        b0_sec = round(time.perf_counter() - t0_b0, 1)
        with b0_path.open("w", encoding="utf-8") as f:
            for p in b0_preds:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")

    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        lora_alpha=32,
        lora_dropout=0,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth",
        random_state=3407,
    )

    train_with_canaries = train_rows + canaries
    ds = Dataset.from_list([{"text": format_chat(tokenizer, r, include_assistant=True)} for r in train_with_canaries])

    t0_tr = time.perf_counter()
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=ds,
        args=SFTConfig(
            output_dir=str(args.out / "ckpt"),
            dataset_text_field="text",
            max_length=2048,
            packing=False,
            per_device_train_batch_size=4,
            gradient_accumulation_steps=4,
            learning_rate=2e-4,
            lr_scheduler_type="cosine",
            warmup_steps=10,
            num_train_epochs=2,
            bf16=torch.cuda.is_bf16_supported(),
            fp16=not torch.cuda.is_bf16_supported(),
            optim="adamw_8bit",
            logging_steps=20,
            save_strategy="steps",
            save_steps=50,
            save_total_limit=2,
            seed=3407,
            report_to="none",
        ),
    )
    trainer = train_on_responses_only(
        trainer,
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
    )
    train_stats = trainer.train()
    train_sec = round(time.perf_counter() - t0_tr, 1)

    adapter_dir = args.out / "lora_adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    t0_s2 = time.perf_counter()
    s2_preds = run_batch_inference(model, tokenizer, golden_rows, batch_size=16)
    s2_sec = round(time.perf_counter() - t0_s2, 1)
    with (args.out / "s2_golden_preds.jsonl").open("w", encoding="utf-8") as f:
        for p in s2_preds:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    canary_report = run_canary_probe(model, tokenizer, canaries)
    (args.out / "canary_probe.json").write_text(json.dumps(canary_report, indent=2), encoding="utf-8")

    gguf_exported = False
    if args.export_gguf:
        try:
            model.save_pretrained_gguf(str(args.out / "gguf"), tokenizer, quantization_method="q4_k_m")
            gguf_exported = True
        except Exception as exc:
            (args.out / "gguf_error.txt").write_text(str(exc), encoding="utf-8")

    meta = {
        "base_model": model_name,
        "train_rows": len(train_rows),
        "canary_rows": len(canaries),
        "b0_eval_seconds": b0_sec,
        "train_seconds": train_sec,
        "train_loss": round(float(train_stats.training_loss), 4),
        "s2_eval_seconds": s2_sec,
        "canary_leaked": canary_report["leaked_count"],
        "gguf_exported": gguf_exported,
    }
    (args.out / "metrics_stage2.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
