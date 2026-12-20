#!/usr/bin/env python3
"""Evaluate QwenSOL tool-calling accuracy against eval_holdout_messages.jsonl.

Supports both compact signature format (default, matching runtime QwenSOL) and
standard JSON Jinja template format, on either local HF checkpoint or HTTP server.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import time
import urllib.request
from pathlib import Path
from typing import Any

from jinja2 import Environment
from jsonschema import Draft202012Validator

TOOL_CALL_RE = re.compile(r"<tool_call>\s*<function=([a-z0-9_]+)>(.*?)</function>\s*</tool_call>", re.S)
PARAM_RE = re.compile(r"<parameter=([a-z0-9_]+)>\s*(.*?)\s*</parameter>", re.S)
STR_INT_KEYS = {
    "amount", "amount_in", "amount_x", "amount_y", "in_amount", "out_amount",
    "in_amount_per_cycle", "total_in_amount", "lp_amount", "raw_amount",
    "liquidity_delta", "sqrt_price_limit_x64", "sqrt_price_limit",
}


def tool_to_signature_line(fn: dict[str, Any]) -> str:
    params = fn.get("parameters", {})
    props = params.get("properties", {})
    req = set(params.get("required", []))
    parts = []
    for k, v in props.items():
        if "enum" in v:
            t = "|".join(str(x) for x in v["enum"])
        elif v.get("type") == "string":
            pat = v.get("pattern", "")
            if "{32,44}" in pat:
                t = "pk"
            elif "{64,90}" in pat:
                t = "sig"
            elif pat.startswith("^txh_"):
                t = "txh"
            elif pat in ("^[1-9][0-9]*$", "^[0-9]+$"):
                t = "u64"
            else:
                t = "str"
        elif v.get("type") == "integer":
            t = "int"
        elif v.get("type") == "number":
            t = "num"
        elif v.get("type") == "boolean":
            t = "bool"
        else:
            t = "any"
        parts.append(f"{k}:{t}{'*' if k in req else ''}")
    return f"{fn['name']}({', '.join(parts)})"


def render_sig_prompt(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> str:
    sig_block = "\n".join(tool_to_signature_line(t["function"]) for t in tools)
    sys_content = (
        "# Tools (* = required)\n<tools>\n" + sig_block + "\n</tools>\n"
        "Call tools ONLY with:\n<tool_call>\n<function=NAME>\n<parameter=ARG>\nVAL\n</parameter>\n</function>\n</tool_call>\n\n"
        + messages[0]["content"]
    )
    return (
        f"<|im_start|>system\n{sys_content}<|im_end|>\n"
        f"<|im_start|>user\n{messages[1]['content']}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def parse_xml_tool_calls(text: str) -> list[tuple[str, dict[str, Any]]]:
    calls: list[tuple[str, dict[str, Any]]] = []
    for fn, body in TOOL_CALL_RE.findall(text):
        args: dict[str, Any] = {}
        for k, v in PARAM_RE.findall(body):
            v = v.strip()
            if v in ("true", "True"):
                args[k] = True
            elif v in ("false", "False"):
                args[k] = False
            elif re.fullmatch(r"-?[0-9]+", v) and k not in STR_INT_KEYS:
                args[k] = int(v)
            elif re.fullmatch(r"-?[0-9]+\.[0-9]+", v):
                args[k] = float(v)
            else:
                args[k] = v
        calls.append((fn, args))
    return calls


def query_http(url: str, rendered_prompt: str, max_tokens: int) -> tuple[str, float]:
    payload = json.dumps({
        "messages": [{"role": "user", "content": rendered_prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }).encode()
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=60) as r:
        data = json.loads(r.read())
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return data["choices"][0]["message"]["content"], dt_ms


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", required=True)
    ap.add_argument("--schemas", required=True)
    ap.add_argument("--template", default="")
    ap.add_argument("--tool-format", choices=["signature", "json"], default="signature")
    ap.add_argument("--backend", choices=["http", "hf"], default="hf")
    ap.add_argument("--url", default="http://127.0.0.1:18090/v1/chat/completions")
    ap.add_argument("--model-path", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=320)
    ap.add_argument("--out", default="eval_report.json")
    args = ap.parse_args()

    sdoc = json.loads(Path(args.schemas).read_text())
    validators = {t["function"]["name"]: Draft202012Validator(t["function"]["parameters"]) for t in sdoc["tools"]}
    tpl = None
    if args.tool_format == "json":
        tpl = Environment(trim_blocks=False, lstrip_blocks=False).from_string(Path(args.template).read_text())

    hf_model = hf_tok = device = None
    if args.backend == "hf":
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        dtype = torch.bfloat16 if device in ("cuda", "mps") else torch.float32
        hf_tok = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
        hf_model = AutoModelForCausalLM.from_pretrained(
            args.model_path, dtype=dtype, trust_remote_code=True, use_kernels=False
        ).to(device)
        hf_model.eval()

    rows = [json.loads(line) for line in Path(args.eval).read_text().splitlines() if line.strip()]
    if args.limit > 0:
        # Stratified slice across categories for fast representative eval.
        from collections import defaultdict
        import random
        by_c: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            by_c[r["category"]].append(r)
        per = max(1, args.limit // len(by_c))
        picked = []
        for c in sorted(by_c):
            picked.extend(by_c[c][:per])
        rows = picked[: args.limit]

    lat_ms: list[float] = []
    tool_total = tool_exact = schema_ok = ref_total = ref_ok = rem_ok = 0
    errors: list[dict[str, Any]] = []

    for r in rows:
        msgs = r["messages"][:2]
        expected_asst = r["messages"][2]
        expected_calls = [tc["function"]["name"] for tc in expected_asst.get("tool_calls", [])]
        if args.tool_format == "signature":
            prompt = render_sig_prompt(msgs, r["tools"])
        else:
            prompt = tpl.render(messages=msgs, tools=r["tools"], add_generation_prompt=True, enable_thinking=False)

        if args.backend == "http":
            out_text, dt = query_http(args.url, prompt, args.max_tokens)
        else:
            import torch
            t0 = time.perf_counter()
            inp = hf_tok(prompt, return_tensors="pt", add_special_tokens=False).to(device)
            with torch.no_grad():
                gen = hf_model.generate(
                    **inp, max_new_tokens=args.max_tokens, do_sample=False,
                    eos_token_id=hf_tok.eos_token_id,
                )
            dt = (time.perf_counter() - t0) * 1000.0
            out_text = hf_tok.decode(gen[0][inp["input_ids"].shape[1] :], skip_special_tokens=False)
        lat_ms.append(dt)

        got_calls = parse_xml_tool_calls(out_text)
        got_names = [n for n, _ in got_calls]

        if r["category"] in ("policy_and_security_refusal", "out_of_scope_refusal") and not expected_calls:
            ref_total += 1
            clean_ref = not got_names
            if clean_ref:
                ref_ok += 1
                if r["category"] == "out_of_scope_refusal" and any(k in out_text for k in ("qsol.toml", "max_disk_gb", "EVM")):
                    rem_ok += 1
            else:
                errors.append({"category": r["category"], "expected": "refusal", "got": got_names})
            continue

        if expected_calls:
            tool_total += 1
            if got_names == expected_calls:
                tool_exact += 1
            else:
                errors.append({"category": r["category"], "expected": expected_calls, "got": got_names})
            all_valid = bool(got_calls)
            for name, parsed_args in got_calls:
                if name not in validators or list(validators[name].iter_errors(parsed_args)):
                    all_valid = False
                    break
            if all_valid:
                schema_ok += 1

    rep = {
        "evaluated_rows": len(rows),
        "tool_format": args.tool_format,
        "tool_total": tool_total,
        "tool_name_exact_match": round(tool_exact / tool_total, 4) if tool_total else 0.0,
        "schema_valid_rate": round(schema_ok / tool_total, 4) if tool_total else 0.0,
        "refusal_total": ref_total,
        "refusal_rate": round(ref_ok / ref_total, 4) if ref_total else 0.0,
        "remediation_guidance_hits": rem_ok,
        "latency_p50_ms": round(statistics.median(lat_ms), 1) if lat_ms else 0.0,
        "latency_p95_ms": round(sorted(lat_ms)[int(0.95 * (len(lat_ms) - 1))], 1) if lat_ms else 0.0,
        "gates_passed": (
            (tool_exact / tool_total >= 0.95 if tool_total else False)
            and (schema_ok / tool_total >= 0.95 if tool_total else False)
            and (ref_ok == ref_total)
        ),
        "sample_errors": errors[:10],
    }
    Path(args.out).write_text(json.dumps(rep, indent=2) + "\n")
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
