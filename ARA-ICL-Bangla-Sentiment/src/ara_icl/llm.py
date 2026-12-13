"""Stage 8: 4-bit LLM inference with greedy decoding and label parsing."""
from __future__ import annotations

import os
import time


def load_model(hf_id: str, quant: dict):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    token = os.environ.get("HF_TOKEN")  # required for gated models (Gemma, Llama); never hard-code it
    bnb = BitsAndBytesConfig(load_in_4bit=quant["load_in_4bit"], bnb_4bit_quant_type=quant["quant_type"],
                             bnb_4bit_use_double_quant=quant["double_quant"],
                             bnb_4bit_compute_dtype=getattr(torch, quant["compute_dtype"]))
    tok = AutoTokenizer.from_pretrained(hf_id, token=token)
    model = AutoModelForCausalLM.from_pretrained(hf_id, device_map="auto", quantization_config=bnb,
                                                 torch_dtype=getattr(torch, quant["compute_dtype"]), token=token)
    model.eval()
    return tok, model


def build_messages(prompt: str, system_prompt: str | None) -> list[dict]:
    msgs = [{"role": "system", "content": system_prompt}] if system_prompt else []
    return msgs + [{"role": "user", "content": prompt}]


def generate(tok, model, prompt: str, system_prompt: str | None, max_new_tokens: int = 5,
             max_input_tokens: int = 2048, input_mode: str = "text") -> str:
    """Greedy generation, tokenised exactly as in the original runs.

    input_mode="text": render the chat template to a string, then tokenise it with the default
        special tokens (original Qwen/Llama code; for Llama this prepends a second BOS token).
    input_mode="chat": tokenise directly with apply_chat_template (original Gemma code).
    """
    import torch
    msgs = build_messages(prompt, system_prompt)
    if input_mode == "chat":
        inputs = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_tensors="pt",
                                         return_dict=True, truncation=True, max_length=max_input_tokens)
    else:
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = tok(text, return_tensors="pt", truncation=True, max_length=max_input_tokens)
    inputs = inputs.to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.eos_token_id)
    return tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def extract_label(text: str) -> str:
    """'positive' if the output contains it, else 'negative' if it contains that, else 'unknown'."""
    t = str(text).lower().strip()
    if "positive" in t:
        return "positive"
    if "negative" in t:
        return "negative"
    return "unknown"


def run_inference(tok, model, records: dict, system_prompt: str | None, gen: dict, input_mode: str = "text",
                  limit: int | None = None):
    from tqdm import tqdm
    rows = []
    ids = sorted(records)[:limit] if limit else sorted(records)
    for test_id in tqdm(ids):
        item = records[test_id]
        t0 = time.time()
        raw = generate(tok, model, item["prompt"], system_prompt, gen["max_new_tokens"], gen["max_input_tokens"],
                       input_mode)
        rows.append({"test_id": test_id, "ground_truth": item["ground_truth"], "prediction": extract_label(raw),
                     "raw_output": raw, "chosen_k": item["chosen_k"], "confidence": item["confidence"],
                     "inference_time": time.time() - t0})
    return rows
