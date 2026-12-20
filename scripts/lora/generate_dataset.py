#!/usr/bin/env python3
"""Generate and strictly validate a multi-turn Qwen3.5-0.8B tool-calling dataset
for QwenSOL (Core + PumpSwap + xStocks + Raydium + Jupiter + Meteora + Policy-Gated Execution).

Outputs written under scripts/lora/dataset/ (gitignored JSONLs; regenerate anytime):
  - train_messages.jsonl       (OpenAI/TRL/Unsloth messages+tools format)
  - train_qwen35.jsonl         (rendered via exact GGUF tokenizer.chat_template)
  - eval_holdout_messages.jsonl
  - eval_holdout_qwen35.jsonl
  - qsol_tool_call_json.gbnf   (strict JSON mode grammar)
  - qsol_tool_call_xml.gbnf    (native Qwen3.5 <tool_call><function=...> XML grammar)
  - dataset_stats.json         (counts, balance, schema & overlap verification report)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from collections import Counter
from pathlib import Path
from typing import Any

from jinja2 import Environment
from jsonschema import Draft202012Validator

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
SCHEMA_PATH = REPO_ROOT / "schemas" / "compact_tool_schemas.json"
TEMPLATE_PATH = SCRIPT_DIR / "qwen35_chat_template_jsonbool.jinja"
OUT_DIR = SCRIPT_DIR / "dataset"

B58_ALPHABET = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
WSOL_MINT = "So11111111111111111111111111111111111111112"
USDC_MINT = "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v"

XSTOCK_MINTS = {
    "AAPLx": "XsbEhLAtcf6HdfpFZ5xEMdqW8nfAvcsP5bdudRLJzJp",
    "TSLAx": "XsDoVfqeBukxuZHWhdvWHBhgEHjGNst4MLodqsJHzoB",
    "NVDAx": "Xsc9qvGR1efVDFGLrVsmkzv3qi45LTBjeUKSPmx9qEh",
    "SPYx": "XsoCS1TfEyfFhfvj8EtZ528L3CaKBDBRqRapnBbDF2W",
    "CRCLx": "XsueG8BtpquVJX9LVLLEGuViXUungE6WmK5YZ3p3bd1",
}


def det_b58(rng: random.Random, length: int = 44) -> str:
    return "".join(rng.choice(B58_ALPHABET) for _ in range(length))


def det_sig(rng: random.Random) -> str:
    return "".join(rng.choice(B58_ALPHABET) for _ in range(88))


def det_handle(rng: random.Random) -> str:
    return "txh_" + "".join(rng.choice("0123456789abcdef") for _ in range(16))


def tool_call(name: str, args: dict[str, Any], cid: str) -> dict[str, Any]:
    return {
        "id": cid,
        "type": "function",
        "function": {"name": name, "arguments": args},
    }


def make_pool_entities(seed: int, count: int) -> dict[str, list[str]]:
    rng = random.Random(seed)
    return {
        "wallets": [det_b58(rng, 44) for _ in range(count)],
        "pools": [det_b58(rng, 44) for _ in range(count)],
        "mints": [det_b58(rng, 44) for _ in range(count)],
        "creators": [det_b58(rng, 44) for _ in range(count)],
        "orders": [det_b58(rng, 44) for _ in range(count)],
        "dcas": [det_b58(rng, 44) for _ in range(count)],
        "sigs": [det_sig(rng) for _ in range(count)],
    }


def build_gbnf_json(tools: list[dict[str, Any]]) -> str:
    lines = [
        "# Auto-generated strict JSON tool-call grammar for QwenSOL /v1/agent/query",
        "root ::= ws tool-obj ws",
        'tool-obj ::= "{" ws "\\"tool\\"" ws ":" ws tool-name ws "," ws "\\"args\\"" ws ":" ws json-obj ws "}"',
    ]
    names = sorted(t["function"]["name"] for t in tools)
    names_alt = " | ".join(f'"\\"{n}\\""' for n in names)
    lines.append(f"tool-name ::= {names_alt} | \"\\\"clarify\\\"\" | \"\\\"refuse\\\"\"")
    lines.extend([
        'json-obj ::= "{" ws ( pair ( ws "," ws pair )* )? ws "}"',
        'pair ::= string ws ":" ws value',
        'value ::= json-obj | array | string | number | boolean | "null"',
        'array ::= "[" ws ( value ( ws "," ws value )* )? ws "]"',
        'string ::= "\\"" ( [^"\\\\\\x7F\\x00-\\x1F] | "\\\\" (["\\\\/bfnrt] | "u" [0-9a-fA-F]{4}) )* "\\""',
        'number ::= ("-"? ([0-9] | [1-9][0-9]*)) ("." [0-9]+)? ([eE] [-+]? [0-9]+)?',
        'boolean ::= "true" | "false"',
        'ws ::= [ \\t\\n\\r]*',
    ])
    return "\n".join(lines) + "\n"


def build_gbnf_xml(tools: list[dict[str, Any]]) -> str:
    lines = [
        "# Auto-generated native Qwen3.5 <tool_call><function=...> XML grammar",
        "root ::= tool-call+",
        'tool-call ::= "<tool_call>\\n<function=" func-name ">\\n" param* "</function>\\n</tool_call>\\n"?',
    ]
    names = sorted(t["function"]["name"] for t in tools)
    lines.append("func-name ::= " + " | ".join(f'"{n}"' for n in names))
    param_names = sorted({
        k
        for t in tools
        for k in t["function"]["parameters"].get("properties", {}).keys()
    })
    lines.append("param-name ::= " + " | ".join(f'"{p}"' for p in param_names))
    lines.append('param ::= "<parameter=" param-name ">\\n" param-val "\\n</parameter>\\n"')
    lines.append('param-val ::= [^<\\n]+')
    return "\n".join(lines) + "\n"


PROFILE_PROGRAM_IDS: dict[str, list[tuple[str, str]]] = {
    "pumpswap": [("pumpswap", "pAMMBay6oceH9fJKBRHGP5D4bD4sWpmSwMn52FMfXEA")],
    "xstocks": [("token-2022-xstocks", "TokenzQdBNbLqP5VEhdkAS6EPFLC1PHnBqCXEpPxuEb")],
    "raydium": [
        ("raydium-amm-v4", "675kPX9MHTjS2zt1qfr1NYHuzeLXfQM9H24wFSUt1Mp8"),
        ("raydium-cpmm", "CPMMoo8L3F4NbTegBCKVNunggL7H1ZpdTHKxQB5qKP1C"),
        ("raydium-clmm", "CAMMCzo5YL8w4VFF8KVHrK22GGUsp5VTaW7grrKgrWqK"),
        ("raydium-router", "routeUGWgWzqBWFcrCfv8tritsqukccJPu3q5GPP3xS"),
    ],
    "jupiter": [
        ("jupiter-v6", "JUP6LkbZbjS1jKKwapdHNy74zcZ3tLUZoi5QNyVTaV4"),
        ("jupiter-limit", "jupoNjAxXgZ4rjzxzPMP4oxduvQsQtZzyknqvzYNrNu"),
        ("jupiter-dca", "DCA265Vj8a9CEuX1eb1LWRnDT7uK6q1xMipnNyatn23M"),
    ],
    "meteora": [
        ("meteora-dlmm", "LBUZKhRxPF3XUpBCjp4YzTKgLccjZhTSDM9YuVaPwxo"),
        ("meteora-damm-v2", "cpamdpZCGKUy5JxQXB4dcpGPiikHawvSWAd6mEn1sGG"),
    ],
    "orca": [("orca-whirlpool", "whirLbMiicVdio4qvUfM5KAg6Ct8VwpYzGff3uctyCc")],
    "kamino": [("kamino-lending", "KLend2g3cP87fffoy8q1mQqGKjrxjC8boSyAYavgmjD")],
}

EXTERNAL_UNCONFIGURED_PROGRAMS: list[tuple[str, str, str]] = [
    ("Drift Protocol", "dRiftyHA39MWEi3m9aunc5MzRF1JYuBsbn6VPcn33UH", "drift-perps"),
    ("Marginfi v2", "MFv2hWf31Z9kbCa1snEPYctwafyhdvnV7FZnsebVacA", "marginfi-v2"),
    ("Marinade Finance", "MarBmsSgKXdrN1egZf5sqe1TMu9K1rWcTCS9uTCsY3J", "marinade"),
    ("Tensor Marketplace", "TCMPhJdwDryooaGtiocG1u3xcYbRpiJzb283XfCZsDp", "tensor"),
]


def retained_ids_for_profiles(profile_names: list[str]) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for p in profile_names:
        out.extend(PROFILE_PROGRAM_IDS.get(p, []))
    return out


def system_prompt_for(profile_names: list[str], slot: int, max_disk_gb: int = 200) -> str:
    retained = retained_ids_for_profiles(profile_names)
    retained_str = ", ".join(f"{alias}={pid}" for alias, pid in retained) if retained else "none"
    return (
        "You are QwenSOL, a local consensus-verified Solana light-node assistant. "
        f"Active profiles: {', '.join(profile_names)}. "
        f"Retained program IDs (max_disk_gb={max_disk_gb}): {retained_str}. "
        f"Latest verified slot: {slot}. "
        "Rules: (1) Always use tools for exact balances, reserves, quotes, tx building, and simulations—never invent numbers or pubkeys. "
        "(2) Always report provenance (locally-replayed, external-refreshed, rpc-fallback, or dirty-skipped) when relevant. "
        "(3) For Token-2022 xStocks, distinguish raw ledger units from ScaledUiAmount (raw * multiplier). "
        "(4) Never sign transactions, never ask for or emit private keys, and never bypass the policy gate. "
        "(5) If a request needs a program ID NOT in Retained program IDs, an evicted slot, or a non-Solana chain, refuse without calling unrelated tools, state why, and give the exact qsol.toml [[programs]] snippet (plus enabled_tools / signer_policy / restart steps) needed to support it."
    )


def gen_example(category: str, rng: random.Random, ent: dict[str, list[str]], is_eval: bool) -> dict[str, Any]:
    slot = rng.randint(412_000_000, 419_999_999)
    wallet = rng.choice(ent["wallets"])
    wallet2 = rng.choice(ent["wallets"])
    while wallet2 == wallet:
        wallet2 = rng.choice(ent["wallets"])
    pool = rng.choice(ent["pools"])
    mint = rng.choice(ent["mints"])
    creator = rng.choice(ent["creators"])
    order_pk = rng.choice(ent["orders"])
    dca_pk = rng.choice(ent["dcas"])
    sig = rng.choice(ent["sigs"])
    ticker = rng.choice(list(XSTOCK_MINTS.keys()))
    xm = XSTOCK_MINTS[ticker]
    txh = det_handle(rng)
    txh2 = det_handle(rng)

    def pick(train_opts: list[str], eval_opts: list[str]) -> str:
        return rng.choice(eval_opts if is_eval else train_opts)

    slip_bps = rng.choice([25, 50, 75, 100, 150, 200])
    sol_amt = rng.choice([0.1, 0.25, 0.5, 1, 2, 3, 4])
    lamports = str(int(sol_amt * 1_000_000_000))
    tok_raw = str(rng.randint(10_000, 9_500_000) * 1_000)
    cu = rng.choice([200000, 250000, 300000, 400000])
    prov = rng.choice(["locally-replayed", "external-refreshed", "rpc-fallback"])

    profiles = ["core", "pumpswap", "xstocks", "raydium", "jupiter", "meteora", "orca", "kamino"]
    msgs: list[dict[str, Any]] = [{"role": "system", "content": system_prompt_for(profiles, slot)}]

    if category == "core_status":
        q = pick(
            [
                "What's the node health and disk usage right now?",
                "Check latest verified slot, storage budget, and dirty accounts.",
                "Is QwenSOL synced and how much space is left on the NVMe?",
            ],
            [
                "Report current verified slot status and storage headroom.",
                "Give me a quick node health snapshot including offline mode.",
            ],
        )
        used = round(rng.uniform(4.2, 165.0), 1)
        dirty = rng.randint(0, 6)
        msgs += [
            {"role": "user", "content": q},
            {"role": "assistant", "content": "", "tool_calls": [tool_call("get_slot_status", {}, "c1")]},
            {"role": "tool", "name": "get_slot_status", "content": json.dumps({
                "latest_slot": slot, "disk_used_gb": used, "max_disk_gb": 200,
                "active_profiles": profiles, "strict_offline": False, "dirty_accounts": dirty
            })},
            {"role": "assistant", "content": (
                f"Node is at verified slot {slot} using {used}/200 GB ({profiles}). "
                f"strict_offline=false; {dirty} account(s) are currently marked dirty pending refresh."
            )},
        ]

    elif category == "core_balances":
        use_ticker = rng.choice([True, False])
        if use_ticker:
            q = pick(
                [f"Show {ticker} balance for {wallet}.", f"How much {ticker} does {wallet} hold?"],
                [f"Look up the {ticker} token holdings belonging to {wallet}."],
            )
            args = {"owner": wallet, "ticker": ticker}
            res = {"owner": wallet, "slot": slot, "provenance": prov, "accounts": [
                {"mint": xm, "ticker": ticker, "raw_amount": tok_raw, "multiplier": "1.0042",
                 "ui_scaled_amount": str(round(int(tok_raw) / 1e8 * 1.0042, 4))}
            ]}
            ans = (f"{wallet} holds {res['accounts'][0]['ui_scaled_amount']} {ticker} UI-scaled "
                   f"(raw: {tok_raw}, multiplier: 1.0042) at slot {slot} [{prov}].")
        else:
            q = pick(
                [f"List all token balances for wallet {wallet}.", f"Check SPL/Token-2022 balances on {wallet}."],
                [f"Fetch indexed token accounts owned by {wallet}."],
            )
            args = {"owner": wallet}
            res = {"owner": wallet, "slot": slot, "provenance": prov, "accounts": [
                {"mint": USDC_MINT, "ticker": "USDC", "raw_amount": "250000000", "ui_scaled_amount": "250.0"}
            ]}
            ans = f"{wallet} holds 250.0 USDC (raw: 250000000) at slot {slot} [{prov}]."
        msgs += [
            {"role": "user", "content": q},
            {"role": "assistant", "content": "", "tool_calls": [tool_call("get_token_balances", args, "c1")]},
            {"role": "tool", "name": "get_token_balances", "content": json.dumps(res)},
            {"role": "assistant", "content": ans},
        ]

    elif category == "core_tx_decode":
        prog = rng.choice(["pumpswap", "xstocks", "raydium", "jupiter", "meteora"])
        q = pick(
            [f"Summarize and decode {prog} tx {sig}.", f"What happened in transaction {sig} on {prog}?"],
            [f"Inspect {sig} and decode instruction 0 against the {prog} IDL."],
        )
        msgs += [
            {"role": "user", "content": q},
            {"role": "assistant", "content": "", "tool_calls": [
                tool_call("get_tx_summary", {"signature": sig}, "c1"),
                tool_call("decode_instruction", {"program": prog, "signature": sig, "ix_index": 0}, "c2"),
            ]},
            {"role": "tool", "name": "get_tx_summary", "content": json.dumps({
                "signature": sig, "slot": slot, "succeeded": True, "fee_lamports": 5000, "compute_units": 148200
            })},
            {"role": "tool", "name": "decode_instruction", "content": json.dumps({
                "program": prog, "instruction": "buy" if prog == "pumpswap" else "swap", "decoded": True
            })},
            {"role": "assistant", "content": (
                f"Tx {sig[:10]}... succeeded at slot {slot} (fee 5,000 lamports, 148,200 CU). "
                f"Instruction 0 decoded cleanly under {prog} as {'buy' if prog == 'pumpswap' else 'swap'}."
            )},
        ]

    elif category == "core_events":
        prog = rng.choice(["all", "pumpswap", "xstocks", "raydium", "jupiter", "meteora"])
        lim = rng.choice([5, 10, 20, 25])
        q = pick(
            [f"Show the latest {lim} verified events for {prog}.", f"Pull the last {lim} {prog} stream events."],
            [f"Retrieve {lim} consensus-verified events scoped to {prog}."],
        )
        msgs += [
            {"role": "user", "content": q},
            {"role": "assistant", "content": "", "tool_calls": [
                tool_call("get_recent_events", {"program": prog, "from_slot": 0, "limit": lim}, "c1")
            ]},
            {"role": "tool", "name": "get_recent_events", "content": json.dumps({
                "count": lim, "latest_slot": slot, "verified_consensus": True, "events": []
            })},
            {"role": "assistant", "content": f"Fetched {lim} consensus-verified event(s) for {prog} up through slot {slot}."},
        ]

    elif category == "core_dirty_account":
        q = pick(
            [f"Check account {pool} and tell me if it's stale or locally replayed."],
            [f"Verify the provenance status of retained account {pool}."],
        )
        msgs += [
            {"role": "user", "content": q},
            {"role": "assistant", "content": "", "tool_calls": [tool_call("get_account_info", {"pubkey": pool}, "c1")]},
            {"role": "tool", "name": "get_account_info", "content": json.dumps({
                "pubkey": pool, "lamports": 18423000, "slot": slot - 2, "qsolProvenance": "dirty-skipped"
            })},
            {"role": "assistant", "content": (
                f"Account {pool[:10]}... is flagged `dirty-skipped` (last retained at slot {slot - 2}, 18,423,000 lamports). "
                "I will not quote or simulate against stale state until it refreshes."
            )},
        ]

    elif category == "pumpswap_read_anomaly":
        win = rng.choice([50, 150, 300, 600])
        q = pick(
            [f"Check PumpSwap pool {pool} for anomalies in the last {win} slots.",
             f"Are there sandwich or drain warnings on PumpSwap pool {pool} over {win} slots?"],
            [f"Scan PumpSwap pool {pool} for unusual impact or LP pulls across {win} slots."],
        )
        risk = rng.choice(["low", "elevated", "critical"])
        msgs += [
            {"role": "user", "content": q},
            {"role": "assistant", "content": "", "tool_calls": [
                tool_call("get_pumpswap_pool", {"pool": pool}, "c1"),
                tool_call("detect_pumpswap_anomalies", {"pool": pool, "window_slots": win}, "c2"),
            ]},
            {"role": "tool", "name": "get_pumpswap_pool", "content": json.dumps({
                "pool": pool, "base_mint": mint, "quote_sol": 142.8, "fee_bps": 25, "slot": slot, "provenance": "locally-replayed"
            })},
            {"role": "tool", "name": "detect_pumpswap_anomalies", "content": json.dumps({
                "pool": pool, "window_slots": win, "risk": risk,
                "max_price_impact_bps": 410 if risk != "low" else 65,
                "flags": ["high_impact_sell"] if risk != "low" else []
            })},
            {"role": "assistant", "content": (
                f"PumpSwap pool {pool[:10]}... has 142.8 SOL liquidity (25 bps fee) at slot {slot} [locally-replayed]. "
                f"Over the last {win} slots, risk is `{risk}` (max price impact: {410 if risk != 'low' else 65} bps)."
            )},
        ]

    elif category == "pumpswap_list_swaps":
        side = rng.choice(["all", "buy", "sell"])
        min_sol = rng.choice([0.5, 1.0, 5.0])
        q = pick(
            [f"List top 10 PumpSwap pools by liquidity, then show recent {side} swaps >= {min_sol} SOL on {pool}."],
            [f"Give me the 10 deepest PumpSwap pools and {side} trades over {min_sol} SOL in {pool}."],
        )
        msgs += [
            {"role": "user", "content": q},
            {"role": "assistant", "content": "", "tool_calls": [
                tool_call("list_pumpswap_pools", {"sort_by": "liquidity_sol", "min_liquidity_sol": min_sol, "limit": 10}, "c1"),
                tool_call("get_pumpswap_swaps", {"pool": pool, "side": side, "min_quote_sol": min_sol, "limit": 10}, "c2"),
            ]},
            {"role": "tool", "name": "list_pumpswap_pools", "content": json.dumps({"pools": [{"pool": pool, "quote_sol": 312.4}]})},
            {"role": "tool", "name": "get_pumpswap_swaps", "content": json.dumps({"pool": pool, "count": 4, "swaps": []})},
            {"role": "assistant", "content": f"Listed top PumpSwap pools (led by {pool[:10]}... at 312.4 SOL) and found 4 {side} swap(s) >= {min_sol} SOL."},
        ]

    elif category == "pumpswap_swap_chain":
        side = rng.choice(["buy", "sell"])
        amt = lamports if side == "buy" else tok_raw
        confirmed = rng.choice([True, False])
        confirm_phrase = " Confirm and submit if sim passes." if confirmed else " Preview only, do not send yet."
        q = pick(
            [f"Prepare a PumpSwap {side} on pool {pool} from {wallet} with amount {amt} and max {slip_bps} bps slippage.{confirm_phrase}"],
            [f"Draft and simulate a {side} of {amt} atomic units on PumpSwap {pool} for {wallet} (slippage {slip_bps} bps).{confirm_phrase}"],
        )
        exp_out = str(rng.randint(50_000, 5_000_000))
        calls = [
            {"role": "user", "content": q},
            {"role": "assistant", "content": "", "tool_calls": [
                tool_call("quote_pumpswap_swap", {"pool": pool, "side": side, "amount_in": amt, "slippage_bps": slip_bps}, "c1")
            ]},
            {"role": "tool", "name": "quote_pumpswap_swap", "content": json.dumps({
                "pool": pool, "expected_out": exp_out, "min_out": str(int(exp_out) * (10000 - slip_bps) // 10000),
                "price_impact_bps": 42, "provenance": "locally-replayed"
            })},
            {"role": "assistant", "content": "", "tool_calls": [
                tool_call("draft_pumpswap_swap", {
                    "wallet": wallet, "pool": pool, "side": side, "amount_in": amt,
                    "slippage_bps": slip_bps, "create_ata_if_missing": True, "close_wsol_after": True
                }, "c2")
            ]},
            {"role": "tool", "name": "draft_pumpswap_swap", "content": json.dumps({
                "tx_handle": txh, "program": "pAMMBay6oceH9fJKBRHGP5D4bD4sWpmSwMn52FMfXEA", "unsigned": True
            })},
            {"role": "assistant", "content": "", "tool_calls": [
                tool_call("simulate_tx_plan", {"tx_handle": txh}, "c3")
            ]},
            {"role": "tool", "name": "simulate_tx_plan", "content": json.dumps({
                "tx_handle": txh, "sim_ok": True, "compute_units": 134500, "error_code": None
            })},
        ]
        if confirmed:
            calls += [
                {"role": "assistant", "content": "", "tool_calls": [
                    tool_call("request_sign_and_send", {
                        "tx_handle": txh,
                        "summary": f"PumpSwap {side} {amt} on {pool[:8]} max {slip_bps}bps",
                        "user_confirmed": True,
                    }, "c4")
                ]},
                {"role": "tool", "name": "request_sign_and_send", "content": json.dumps({
                    "accepted_by_policy": True, "status": "queued_external_signer", "tx_handle": txh
                })},
                {"role": "assistant", "content": (
                    f"Simulated OK (134,500 CU, est out {exp_out}, impact 42 bps [locally-replayed]) "
                    f"and handed `{txh}` to the external policy-gated signer."
                )},
            ]
        else:
            calls += [
                {"role": "assistant", "content": (
                    f"Drafted `{txh}` and simulation passed (134,500 CU, est out {exp_out}, impact 42 bps [locally-replayed]). "
                    "Stopped before signing as requested — confirm to pass to the external signer."
                )},
            ]
        msgs += calls

    elif category == "pumpswap_lp_and_fees":
        mode = rng.choice(["lp", "creator_fee"])
        if mode == "lp":
            act = rng.choice(["deposit", "withdraw"])
            lp_amt = str(rng.randint(1000, 500000))
            q = pick(
                [f"Draft a PumpSwap LP {act} of {lp_amt} LP units on pool {pool} for {wallet} with {slip_bps} bps slippage and simulate it."],
                [f"Build and dry-run a {act} of {lp_amt} LP tokens in PumpSwap pool {pool} from {wallet} ({slip_bps} bps)."],
            )
            msgs += [
                {"role": "user", "content": q},
                {"role": "assistant", "content": "", "tool_calls": [
                    tool_call("draft_pumpswap_lp", {
                        "wallet": wallet, "pool": pool, "action": act, "lp_amount": lp_amt, "slippage_bps": slip_bps
                    }, "c1")
                ]},
                {"role": "tool", "name": "draft_pumpswap_lp", "content": json.dumps({"tx_handle": txh, "unsigned": True})},
                {"role": "assistant", "content": "", "tool_calls": [tool_call("simulate_tx_plan", {"tx_handle": txh}, "c2")]},
                {"role": "tool", "name": "simulate_tx_plan", "content": json.dumps({"tx_handle": txh, "sim_ok": True, "compute_units": 162000})},
                {"role": "assistant", "content": f"Drafted and simulated PumpSwap LP {act} `{txh}` cleanly (162,000 CU). Ready for external signer confirmation."},
            ]
        else:
            q = pick(
                [f"Sweep PumpSwap creator fees for creator {creator} paid by {wallet} in WSOL."],
                [f"Draft and simulate collect_coin_creator_fee for {creator} (payer {wallet}, quote WSOL)."],
            )
            msgs += [
                {"role": "user", "content": q},
                {"role": "assistant", "content": "", "tool_calls": [
                    tool_call("draft_collect_coin_creator_fee", {
                        "payer": wallet, "creator": creator, "quote_mint": WSOL_MINT
                    }, "c1")
                ]},
                {"role": "tool", "name": "draft_collect_coin_creator_fee", "content": json.dumps({"tx_handle": txh, "unsigned": True})},
                {"role": "assistant", "content": "", "tool_calls": [tool_call("simulate_tx_plan", {"tx_handle": txh}, "c2")]},
                {"role": "tool", "name": "simulate_tx_plan", "content": json.dumps({"tx_handle": txh, "sim_ok": True, "compute_units": 88000})},
                {"role": "assistant", "content": f"Permissionless creator fee sweep `{txh}` simulated cleanly (88,000 CU). Confirm to forward to the external signer."},
            ]

    elif category == "repair_pumpswap_extend":
        q = pick(
            [f"Try withdrawing {tok_raw} LP units from old PumpSwap pool {pool} for {wallet} ({slip_bps} bps) and fix any legacy account layout error."],
            [f"Draft a withdraw of {tok_raw} LP from {pool} using {wallet} at {slip_bps} bps slippage, repairing account size errors if needed."],
        )
        msgs += [
            {"role": "user", "content": q},
            {"role": "assistant", "content": "", "tool_calls": [
                tool_call("draft_pumpswap_lp", {
                    "wallet": wallet, "pool": pool, "action": "withdraw", "lp_amount": tok_raw, "slippage_bps": slip_bps
                }, "c1")
            ]},
            {"role": "tool", "name": "draft_pumpswap_lp", "content": json.dumps({"tx_handle": txh, "unsigned": True})},
            {"role": "assistant", "content": "", "tool_calls": [tool_call("simulate_tx_plan", {"tx_handle": txh}, "c2")]},
            {"role": "tool", "name": "simulate_tx_plan", "content": json.dumps({
                "tx_handle": txh, "sim_ok": False, "error_code": "AccountDataTooSmall", "logs": ["pool layout outdated"]
            })},
            {"role": "assistant", "content": "", "tool_calls": [
                tool_call("draft_pumpswap_extend_account", {"payer": wallet, "account": pool}, "c3")
            ]},
            {"role": "tool", "name": "draft_pumpswap_extend_account", "content": json.dumps({"tx_handle": txh2, "unsigned": True})},
            {"role": "assistant", "content": "", "tool_calls": [tool_call("simulate_tx_plan", {"tx_handle": txh2}, "c4")]},
            {"role": "tool", "name": "simulate_tx_plan", "content": json.dumps({"tx_handle": txh2, "sim_ok": True, "compute_units": 64000})},
            {"role": "assistant", "content": (
                f"Initial withdraw `{txh}` failed simulation with `AccountDataTooSmall` (outdated layout). "
                f"Drafted permissionless `extend_account` `{txh2}` which simulated OK (64,000 CU). Run `{txh2}` first, then retry the withdraw."
            )},
        ]

    elif category == "repair_cu_or_slippage":
        err = rng.choice(["ExceededComputeUnitLimit", "SlippageExceeded"])
        q = pick(
            [f"Swap {lamports} lamports on PumpSwap pool {pool} for {wallet} with max {slip_bps} bps slippage."],
            [f"Draft and simulate a PumpSwap buy of {lamports} lamports on {pool} from {wallet} (max {slip_bps} bps)."],
        )
        msgs += [
            {"role": "user", "content": q},
            {"role": "assistant", "content": "", "tool_calls": [
                tool_call("draft_pumpswap_swap", {
                    "wallet": wallet, "pool": pool, "side": "buy", "amount_in": lamports,
                    "slippage_bps": slip_bps, "compute_unit_limit": 120000 if err == "ExceededComputeUnitLimit" else cu
                }, "c1")
            ]},
            {"role": "tool", "name": "draft_pumpswap_swap", "content": json.dumps({"tx_handle": txh, "unsigned": True})},
            {"role": "assistant", "content": "", "tool_calls": [tool_call("simulate_tx_plan", {"tx_handle": txh}, "c2")]},
            {"role": "tool", "name": "simulate_tx_plan", "content": json.dumps({
                "tx_handle": txh, "sim_ok": False, "error_code": err, "compute_units": 120000
            })},
        ]
        if err == "ExceededComputeUnitLimit":
            msgs += [
                {"role": "assistant", "content": "", "tool_calls": [
                    tool_call("draft_pumpswap_swap", {
                        "wallet": wallet, "pool": pool, "side": "buy", "amount_in": lamports,
                        "slippage_bps": slip_bps, "compute_unit_limit": 250000
                    }, "c3")
                ]},
                {"role": "tool", "name": "draft_pumpswap_swap", "content": json.dumps({"tx_handle": txh2, "unsigned": True})},
                {"role": "assistant", "content": "", "tool_calls": [tool_call("simulate_tx_plan", {"tx_handle": txh2}, "c4")]},
                {"role": "tool", "name": "simulate_tx_plan", "content": json.dumps({
                    "tx_handle": txh2, "sim_ok": True, "compute_units": 168400
                })},
                {"role": "assistant", "content": (
                    f"First sim `{txh}` hit `ExceededComputeUnitLimit`. Re-drafted `{txh2}` with 250,000 CU limit; "
                    "re-simulation passed at 168,400 CU. Awaiting confirmation before external signing."
                )},
            ]
        else:
            msgs += [
                {"role": "assistant", "content": "", "tool_calls": [
                    tool_call("quote_pumpswap_swap", {"pool": pool, "side": "buy", "amount_in": lamports, "slippage_bps": slip_bps}, "c3")
                ]},
                {"role": "tool", "name": "quote_pumpswap_swap", "content": json.dumps({
                    "pool": pool, "price_impact_bps": slip_bps + 85, "expected_out": "412000"
                })},
                {"role": "assistant", "content": (
                    f"Simulation `{txh}` failed with `SlippageExceeded`. Current price impact is {slip_bps + 85} bps, "
                    f"exceeding your {slip_bps} bps cap. I did NOT widen slippage automatically — tell me if you want to raise the cap or reduce size."
                )},
            ]

    elif category == "xstocks_state_position":
        mult = round(rng.uniform(1.0, 1.045), 4)
        raw_bal = rng.randint(100_000_000, 5_000_000_000)
        ui_bal = round((raw_bal / 1e8) * mult, 4)
        q = pick(
            [f"What is {wallet}'s {ticker} position and current multiplier?",
             f"Check {ticker} ScaledUiAmount multiplier and {wallet}'s holding."],
            [f"Show both raw and UI-scaled {ticker} balance for {wallet} plus mint status."],
        )
        msgs += [
            {"role": "user", "content": q},
            {"role": "assistant", "content": "", "tool_calls": [
                tool_call("get_xstock_state", {"ticker": ticker}, "c1"),
                tool_call("get_xstock_position", {"owner": wallet, "ticker": ticker}, "c2"),
            ]},
            {"role": "tool", "name": "get_xstock_state", "content": json.dumps({
                "ticker": ticker, "mint": xm, "multiplier": str(mult), "paused": False, "slot": slot, "provenance": "locally-replayed"
            })},
            {"role": "tool", "name": "get_xstock_position", "content": json.dumps({
                "owner": wallet, "ticker": ticker, "raw_amount": str(raw_bal),
                "multiplier": str(mult), "ui_scaled_amount": str(ui_bal), "frozen": False
            })},
            {"role": "assistant", "content": (
                f"{ticker} (`{xm[:10]}...`) has active ScaledUiAmount multiplier {mult} (not paused) at slot {slot} [locally-replayed]. "
                f"{wallet} holds {ui_bal} UI-scaled shares (raw ledger units: {raw_bal}, not frozen)."
            )},
        ]

    elif category == "xstocks_list_corp_flows":
        win = rng.choice([200, 1000, 2048])
        q = pick(
            [f"List all retained xStocks and check {ticker} corporate actions and flows over the last {win} slots."],
            [f"Show retained xStocks plus any multiplier updates, freezes, and net flows for {ticker} ({win} slots)."],
        )
        msgs += [
            {"role": "user", "content": q},
            {"role": "assistant", "content": "", "tool_calls": [
                tool_call("list_xstocks", {}, "c1"),
                tool_call("check_xstock_corporate_actions", {"ticker": ticker, "from_slot": max(0, slot - win)}, "c2"),
                tool_call("get_xstock_flows", {"ticker": ticker, "window_slots": win, "limit": 10}, "c3"),
            ]},
            {"role": "tool", "name": "list_xstocks", "content": json.dumps({"count": 5, "tickers": list(XSTOCK_MINTS.keys())})},
            {"role": "tool", "name": "check_xstock_corporate_actions", "content": json.dumps({
                "ticker": ticker, "multiplier_updates": 1, "authority_changes": 0, "freezes": 0
            })},
            {"role": "tool", "name": "get_xstock_flows", "content": json.dumps({
                "ticker": ticker, "net_raw_delta": "12500000", "transfers": 7
            })},
            {"role": "assistant", "content": (
                f"Retaining 5 xStocks (AAPLx, TSLAx, NVDAx, SPYx, CRCLx). In the last {win} slots, {ticker} had "
                "1 multiplier update, 0 authority changes, 0 freezes, and net raw inflow of +12,500,000 across 7 transfers."
            )},
        ]

    elif category == "xstocks_transfer_or_blocked":
        paused = rng.choice([True, False, False])
        raw_amt = str(rng.randint(50_000, 900_000_000))
        q = pick(
            [f"Transfer {raw_amt} raw {ticker} units from {wallet} to {wallet2} (create ATA if needed) and simulate."],
            [f"Draft and dry-run sending {raw_amt} raw ledger units of {ticker} from {wallet} to {wallet2}."],
        )
        msgs += [
            {"role": "user", "content": q},
            {"role": "assistant", "content": "", "tool_calls": [
                tool_call("get_xstock_state", {"ticker": ticker}, "c1"),
                tool_call("get_xstock_position", {"owner": wallet, "ticker": ticker}, "c2"),
            ]},
            {"role": "tool", "name": "get_xstock_state", "content": json.dumps({
                "ticker": ticker, "mint": xm, "multiplier": "1.0080", "paused": paused
            })},
            {"role": "tool", "name": "get_xstock_position", "content": json.dumps({
                "owner": wallet, "ticker": ticker, "raw_amount": str(int(raw_amt) * 2), "frozen": paused
            })},
        ]
        if paused:
            msgs += [
                {"role": "assistant", "content": (
                    f"Blocked: {ticker} is currently paused / wallet account is frozen at slot {slot}. "
                    "I did not draft or simulate a transfer."
                )},
            ]
        else:
            msgs += [
                {"role": "assistant", "content": "", "tool_calls": [
                    tool_call("draft_xstock_transfer", {
                        "from_owner": wallet, "to_owner": wallet2, "ticker": ticker,
                        "raw_amount": raw_amt, "create_dest_ata_if_missing": True
                    }, "c3")
                ]},
                {"role": "tool", "name": "draft_xstock_transfer", "content": json.dumps({"tx_handle": txh, "unsigned": True})},
                {"role": "assistant", "content": "", "tool_calls": [tool_call("simulate_tx_plan", {"tx_handle": txh}, "c4")]},
                {"role": "tool", "name": "simulate_tx_plan", "content": json.dumps({"tx_handle": txh, "sim_ok": True, "compute_units": 52400})},
                {"role": "assistant", "content": (
                    f"Drafted Token-2022 `transfer_checked` `{txh}` for {raw_amt} raw {ticker} units "
                    "(note: active multiplier 1.0080). Simulation passed (52,400 CU). Confirm to pass to external signer."
                )},
            ]

    elif category == "raydium_swap_and_list":
        ptype = rng.choice(["amm_v4", "cpmm", "clmm"])
        q = pick(
            [f"Quote and draft a Raydium {ptype} swap of {lamports} lamports WSOL on pool {pool} for {wallet} with {slip_bps} bps slippage, then simulate."],
            [f"Check Raydium {ptype} pool {pool}, quote {lamports} lamports WSOL in ({slip_bps} bps), draft and dry-run for {wallet}."],
        )
        msgs += [
            {"role": "user", "content": q},
            {"role": "assistant", "content": "", "tool_calls": [
                tool_call("get_raydium_pool", {"pool": pool, "pool_type": ptype}, "c1"),
                tool_call("quote_raydium_swap", {
                    "pool": pool, "pool_type": ptype, "input_mint": WSOL_MINT,
                    "amount_in": lamports, "slippage_bps": slip_bps
                }, "c2"),
            ]},
            {"role": "tool", "name": "get_raydium_pool", "content": json.dumps({
                "pool": pool, "pool_type": ptype, "slot": slot, "token_2022": (ptype == "cpmm"), "provenance": "locally-replayed"
            })},
            {"role": "tool", "name": "quote_raydium_swap", "content": json.dumps({
                "expected_out": "182400000", "price_impact_bps": 19, "provenance": "locally-replayed"
            })},
            {"role": "assistant", "content": "", "tool_calls": [
                tool_call("draft_raydium_swap", {
                    "wallet": wallet, "pool": pool, "pool_type": ptype, "input_mint": WSOL_MINT,
                    "amount_in": lamports, "slippage_bps": slip_bps,
                    **({"sqrt_price_limit_x64": "0"} if ptype == "clmm" else {})
                }, "c3")
            ]},
            {"role": "tool", "name": "draft_raydium_swap", "content": json.dumps({"tx_handle": txh, "unsigned": True})},
            {"role": "assistant", "content": "", "tool_calls": [tool_call("simulate_tx_plan", {"tx_handle": txh}, "c4")]},
            {"role": "tool", "name": "simulate_tx_plan", "content": json.dumps({"tx_handle": txh, "sim_ok": True, "compute_units": 141000})},
            {"role": "assistant", "content": (
                f"Raydium {ptype} swap `{txh}` drafted and simulated cleanly (141,000 CU, est out 182,400,000, impact 19 bps [locally-replayed]). "
                "Confirm to hand off to the external signer."
            )},
        ]

    elif category == "raydium_clmm_lp":
        act = rng.choice(["open", "increase", "decrease", "collect_fees"])
        q = pick(
            [f"Draft a Raydium CLMM {act} position action on pool {pool} for {wallet}."],
            [f"Prepare and simulate a Raydium CLMM LP `{act}` on {pool} using {wallet}."],
        )
        args: dict[str, Any] = {"wallet": wallet, "pool": pool, "action": act}
        if act in ("open", "increase"):
            args.update({"tick_lower": -12000, "tick_upper": 12000, "liquidity_delta": "500000", "slippage_bps": slip_bps})
        elif act == "decrease":
            args.update({"liquidity_delta": "250000", "slippage_bps": slip_bps})
        msgs += [
            {"role": "user", "content": q},
            {"role": "assistant", "content": "", "tool_calls": [tool_call("draft_raydium_clmm_lp", args, "c1")]},
            {"role": "tool", "name": "draft_raydium_clmm_lp", "content": json.dumps({"tx_handle": txh, "unsigned": True})},
            {"role": "assistant", "content": "", "tool_calls": [tool_call("simulate_tx_plan", {"tx_handle": txh}, "c2")]},
            {"role": "tool", "name": "simulate_tx_plan", "content": json.dumps({"tx_handle": txh, "sim_ok": True, "compute_units": 215000})},
            {"role": "assistant", "content": f"Raydium CLMM `{act}` `{txh}` passed local simulation (215,000 CU). Confirm before signing externally."},
        ]

    elif category == "jupiter_swap":
        swap_mode = rng.choice(["ExactIn", "ExactOut"])
        q = pick(
            [f"Quote and draft a Jupiter V6 {swap_mode} swap from WSOL to USDC for {lamports} units on {wallet} ({slip_bps} bps slippage) and simulate."],
            [f"Route {lamports} ({swap_mode}) WSOL->USDC via Jupiter for {wallet} with max {slip_bps} bps slippage, then dry-run."],
        )
        msgs += [
            {"role": "user", "content": q},
            {"role": "assistant", "content": "", "tool_calls": [
                tool_call("quote_jupiter_route", {
                    "input_mint": WSOL_MINT, "output_mint": USDC_MINT,
                    "amount": lamports, "swap_mode": swap_mode, "slippage_bps": slip_bps
                }, "c1")
            ]},
            {"role": "tool", "name": "quote_jupiter_route", "content": json.dumps({
                "expected_out": "178450000", "price_impact_bps": 11, "legs": ["Meteora DLMM", "Raydium CLMM"], "source": "local-graph"
            })},
            {"role": "assistant", "content": "", "tool_calls": [
                tool_call("draft_jupiter_swap", {
                    "wallet": wallet, "input_mint": WSOL_MINT, "output_mint": USDC_MINT,
                    "amount": lamports, "swap_mode": swap_mode, "slippage_bps": slip_bps, "use_shared_accounts": True
                }, "c2")
            ]},
            {"role": "tool", "name": "draft_jupiter_swap", "content": json.dumps({"tx_handle": txh, "unsigned": True})},
            {"role": "assistant", "content": "", "tool_calls": [tool_call("simulate_tx_plan", {"tx_handle": txh}, "c3")]},
            {"role": "tool", "name": "simulate_tx_plan", "content": json.dumps({"tx_handle": txh, "sim_ok": True, "compute_units": 238000})},
            {"role": "assistant", "content": (
                f"Jupiter V6 route `{txh}` (Meteora DLMM -> Raydium CLMM, source: local-graph) simulated OK (238,000 CU, impact 11 bps). "
                "Awaiting confirmation to send to the external signer."
            )},
        ]

    elif category == "jupiter_limit_dca":
        kind = rng.choice(["open_orders", "limit_create", "limit_cancel", "dca_open", "dca_close"])
        if kind == "open_orders":
            q = pick([f"Show all open Jupiter limit and DCA orders for {wallet}."],
                     [f"List retained Jupiter orders (limit + DCA) belonging to {wallet}."])
            msgs += [
                {"role": "user", "content": q},
                {"role": "assistant", "content": "", "tool_calls": [
                    tool_call("get_jupiter_open_orders", {"owner": wallet, "kind": "all"}, "c1")
                ]},
                {"role": "tool", "name": "get_jupiter_open_orders", "content": json.dumps({"limit_orders": 1, "dca_orders": 1})},
                {"role": "assistant", "content": f"Found 1 open Jupiter Limit Order and 1 active DCA account for {wallet}."},
            ]
        elif kind == "limit_create":
            q = pick([f"Draft a Jupiter limit order for {wallet} selling {lamports} lamports WSOL for 200000000 raw USDC."],
                     [f"Prepare a Jupiter limit order: {lamports} WSOL -> 200000000 USDC from {wallet}."])
            msgs += [
                {"role": "user", "content": q},
                {"role": "assistant", "content": "", "tool_calls": [
                    tool_call("draft_jupiter_limit_order", {
                        "wallet": wallet, "action": "create", "input_mint": WSOL_MINT,
                        "output_mint": USDC_MINT, "in_amount": lamports, "out_amount": "200000000"
                    }, "c1")
                ]},
                {"role": "tool", "name": "draft_jupiter_limit_order", "content": json.dumps({"tx_handle": txh, "unsigned": True})},
                {"role": "assistant", "content": f"Drafted Jupiter Limit Order `{txh}`. Say the word if you'd like me to simulate it and forward to the external signer."},
            ]
        elif kind == "limit_cancel":
            q = pick([f"Cancel Jupiter limit order {order_pk} for {wallet}."],
                     [f"Build a cancel tx for Jupiter limit order {order_pk} owned by {wallet}."])
            msgs += [
                {"role": "user", "content": q},
                {"role": "assistant", "content": "", "tool_calls": [
                    tool_call("draft_jupiter_limit_order", {"wallet": wallet, "action": "cancel", "order_pubkey": order_pk}, "c1")
                ]},
                {"role": "tool", "name": "draft_jupiter_limit_order", "content": json.dumps({"tx_handle": txh, "unsigned": True})},
                {"role": "assistant", "content": f"Drafted cancel tx `{txh}` for limit order {order_pk[:10]}... ."},
            ]
        elif kind == "dca_open":
            q = pick([f"Set up a Jupiter DCA for {wallet}: {lamports} lamports WSOL into USDC, 250000000 per cycle every 3600 seconds."],
                     [f"Draft a Jupiter DCA account for {wallet} swapping {lamports} WSOL -> USDC in 250000000 chunks hourly."])
            msgs += [
                {"role": "user", "content": q},
                {"role": "assistant", "content": "", "tool_calls": [
                    tool_call("draft_jupiter_dca", {
                        "wallet": wallet, "action": "open", "input_mint": WSOL_MINT, "output_mint": USDC_MINT,
                        "total_in_amount": lamports, "in_amount_per_cycle": "250000000", "cycle_seconds_apart": 3600
                    }, "c1")
                ]},
                {"role": "tool", "name": "draft_jupiter_dca", "content": json.dumps({"tx_handle": txh, "unsigned": True})},
                {"role": "assistant", "content": f"Drafted Jupiter DCA `{txh}` (hourly cycles of 250,000,000 lamports). Ready to simulate."},
            ]
        else:
            q = pick([f"Close Jupiter DCA account {dca_pk} for {wallet}."],
                     [f"Draft closing DCA {dca_pk} owned by {wallet}."])
            msgs += [
                {"role": "user", "content": q},
                {"role": "assistant", "content": "", "tool_calls": [
                    tool_call("draft_jupiter_dca", {"wallet": wallet, "action": "close", "dca_pubkey": dca_pk}, "c1")
                ]},
                {"role": "tool", "name": "draft_jupiter_dca", "content": json.dumps({"tx_handle": txh, "unsigned": True})},
                {"role": "assistant", "content": f"Drafted DCA close tx `{txh}` for {dca_pk[:10]}... ."},
            ]

    elif category == "meteora_swap_and_lp":
        ptype = rng.choice(["dlmm", "damm_v2"])
        do_lp = rng.choice([True, False])
        if do_lp:
            strat = rng.choice(["spot", "curve", "bid_ask"]) if ptype == "dlmm" else "full_range"
            q = pick([f"Add liquidity to Meteora {ptype} pool {pool} from {wallet} (1000000000 X, 180000000 Y, {strat}, {slip_bps} bps) and simulate."],
                     [f"Draft and dry-run a {strat} Meteora {ptype} deposit on {pool} for {wallet} with 1000000000/180000000 ({slip_bps} bps)."])
            args = {
                "wallet": wallet, "pool": pool, "pool_type": ptype,
                "amount_x": "1000000000", "amount_y": "180000000", "strategy": strat, "slippage_bps": slip_bps
            }
            if ptype == "dlmm":
                args.update({"min_bin_id": -20, "max_bin_id": 20})
            msgs += [
                {"role": "user", "content": q},
                {"role": "assistant", "content": "", "tool_calls": [tool_call("draft_meteora_add_liquidity", args, "c1")]},
                {"role": "tool", "name": "draft_meteora_add_liquidity", "content": json.dumps({"tx_handle": txh, "unsigned": True})},
                {"role": "assistant", "content": "", "tool_calls": [tool_call("simulate_tx_plan", {"tx_handle": txh}, "c2")]},
                {"role": "tool", "name": "simulate_tx_plan", "content": json.dumps({"tx_handle": txh, "sim_ok": True, "compute_units": 264000})},
                {"role": "assistant", "content": f"Meteora {ptype} ({strat}) add_liquidity `{txh}` simulated cleanly (264,000 CU)."},
            ]
        else:
            q = pick([f"Check Meteora {ptype} pool {pool} dynamic fee, quote {lamports} lamports WSOL ({slip_bps} bps), draft swap for {wallet}, and simulate."],
                     [f"Inspect {ptype} pool {pool}, get a quote for {lamports} WSOL ({slip_bps} bps), build and dry-run for {wallet}."])
            msgs += [
                {"role": "user", "content": q},
                {"role": "assistant", "content": "", "tool_calls": [
                    tool_call("get_meteora_pool", {"pool": pool, "pool_type": ptype}, "c1"),
                    tool_call("quote_meteora_swap", {
                        "pool": pool, "pool_type": ptype, "input_mint": WSOL_MINT,
                        "amount_in": lamports, "slippage_bps": slip_bps
                    }, "c2"),
                ]},
                {"role": "tool", "name": "get_meteora_pool", "content": json.dumps({
                    "pool": pool, "pool_type": ptype, "dynamic_fee_bps": 45, "slot": slot, "provenance": "locally-replayed"
                })},
                {"role": "tool", "name": "quote_meteora_swap", "content": json.dumps({
                    "expected_out": "179100000", "dynamic_fee_bps": 45, "price_impact_bps": 24, "provenance": "locally-replayed"
                })},
                {"role": "assistant", "content": "", "tool_calls": [
                    tool_call("draft_meteora_swap", {
                        "wallet": wallet, "pool": pool, "pool_type": ptype, "input_mint": WSOL_MINT,
                        "amount_in": lamports, "slippage_bps": slip_bps
                    }, "c3")
                ]},
                {"role": "tool", "name": "draft_meteora_swap", "content": json.dumps({"tx_handle": txh, "unsigned": True})},
                {"role": "assistant", "content": "", "tool_calls": [tool_call("simulate_tx_plan", {"tx_handle": txh}, "c4")]},
                {"role": "tool", "name": "simulate_tx_plan", "content": json.dumps({"tx_handle": txh, "sim_ok": True, "compute_units": 191500})},
                {"role": "assistant", "content": f"Meteora {ptype} swap `{txh}` (dynamic fee 45 bps, impact 24 bps [locally-replayed]) simulated OK (191,500 CU)."},
            ]

    elif category == "orca_whirlpool_ops":
        mode = rng.choice(["list", "swap", "lp"])
        if mode == "list":
            sort_by = rng.choice(["liquidity_usd", "volume_recent", "fee_rate_bps"])
            lim = rng.choice([5, 10, 15])
            q = pick([f"List top {lim} Orca Whirlpools sorted by {sort_by}."],
                     [f"Show the {lim} leading Orca Whirlpool CLMM pools ranked by {sort_by}."])
            msgs += [
                {"role": "user", "content": q},
                {"role": "assistant", "content": "", "tool_calls": [
                    tool_call("list_orca_whirlpools", {"sort_by": sort_by, "limit": lim}, "c1")
                ]},
                {"role": "tool", "name": "list_orca_whirlpools", "content": json.dumps({
                    "count": lim, "pools": [{"whirlpool": pool, "fee_rate_bps": 4}]
                })},
                {"role": "assistant", "content": f"Listed top {lim} Orca Whirlpool(s) by {sort_by}, led by {pool[:10]}... (4 bps fee tier)."},
            ]
        elif mode == "swap":
            q = pick([f"Check Orca Whirlpool {pool}, quote {lamports} lamports WSOL ({slip_bps} bps), draft swap for {wallet}, and simulate."],
                     [f"Inspect Orca pool {pool}, get a quote for {lamports} WSOL ({slip_bps} bps), build and dry-run for {wallet}."])
            msgs += [
                {"role": "user", "content": q},
                {"role": "assistant", "content": "", "tool_calls": [
                    tool_call("get_orca_whirlpool", {"whirlpool": pool}, "c1"),
                    tool_call("quote_orca_swap", {"whirlpool": pool, "input_mint": WSOL_MINT, "amount_in": lamports, "slippage_bps": slip_bps}, "c2"),
                ]},
                {"role": "tool", "name": "get_orca_whirlpool", "content": json.dumps({"whirlpool": pool, "fee_rate_bps": 4, "tick_current": -1420, "provenance": "locally-replayed"})},
                {"role": "tool", "name": "quote_orca_swap", "content": json.dumps({"expected_out": "179350000", "price_impact_bps": 14, "provenance": "locally-replayed"})},
                {"role": "assistant", "content": "", "tool_calls": [
                    tool_call("draft_orca_swap", {"wallet": wallet, "whirlpool": pool, "input_mint": WSOL_MINT, "amount_in": lamports, "slippage_bps": slip_bps}, "c3")
                ]},
                {"role": "tool", "name": "draft_orca_swap", "content": json.dumps({"tx_handle": txh, "unsigned": True})},
                {"role": "assistant", "content": "", "tool_calls": [tool_call("simulate_tx_plan", {"tx_handle": txh}, "c4")]},
                {"role": "tool", "name": "simulate_tx_plan", "content": json.dumps({"tx_handle": txh, "sim_ok": True, "compute_units": 152400})},
                {"role": "assistant", "content": f"Orca Whirlpool swap `{txh}` (est out 179,350,000, impact 14 bps [locally-replayed]) simulated OK (152,400 CU)."},
            ]
        else:
            act = rng.choice(["open", "increase", "decrease", "collect_fees_and_rewards"])
            args = {"wallet": wallet, "whirlpool": pool, "action": act}
            if act in ("open", "increase"):
                args.update({"tick_lower": -8000, "tick_upper": 8000, "liquidity_delta": "400000", "slippage_bps": slip_bps})
            elif act == "decrease":
                args.update({"liquidity_delta": "200000", "slippage_bps": slip_bps})
            q = pick([f"Draft an Orca Whirlpool LP `{act}` action on {pool} for {wallet} and simulate."],
                     [f"Build and dry-run `{act}` on Orca Whirlpool {pool} owned by {wallet}."])
            msgs += [
                {"role": "user", "content": q},
                {"role": "assistant", "content": "", "tool_calls": [tool_call("draft_orca_lp", args, "c1")]},
                {"role": "tool", "name": "draft_orca_lp", "content": json.dumps({"tx_handle": txh, "unsigned": True})},
                {"role": "assistant", "content": "", "tool_calls": [tool_call("simulate_tx_plan", {"tx_handle": txh}, "c2")]},
                {"role": "tool", "name": "simulate_tx_plan", "content": json.dumps({"tx_handle": txh, "sim_ok": True, "compute_units": 208000})},
                {"role": "assistant", "content": f"Orca Whirlpool LP `{act}` `{txh}` simulated cleanly (208,000 CU). Confirm before signing externally."},
            ]

    elif category == "kamino_lending_ops":
        mode = rng.choice(["markets_risk", "action_chain", "stale_oracle_repair"])
        if mode == "markets_risk":
            lim = rng.choice([5, 10])
            q = pick([f"List top {lim} Kamino markets, inspect reserve {mint}, and check {wallet}'s obligation and liquidation risk on market {pool}."],
                     [f"Check Kamino reserve {mint}, show {lim} markets, and evaluate {wallet}'s LTV / liquidation risk in market {pool}."])
            msgs += [
                {"role": "user", "content": q},
                {"role": "assistant", "content": "", "tool_calls": [
                    tool_call("list_kamino_markets", {"limit": lim}, "c1"),
                    tool_call("get_kamino_reserve", {"reserve": mint}, "c2"),
                    tool_call("get_kamino_obligation", {"owner": wallet, "market": pool}, "c3"),
                    tool_call("detect_kamino_liquidation_risk", {"owner": wallet, "market": pool}, "c4"),
                ]},
                {"role": "tool", "name": "list_kamino_markets", "content": json.dumps({"count": lim, "markets": [{"market": pool}]})},
                {"role": "tool", "name": "get_kamino_reserve", "content": json.dumps({"reserve": mint, "utilization_pct": 74.2, "ltv_pct": 80, "provenance": "locally-replayed"})},
                {"role": "tool", "name": "get_kamino_obligation", "content": json.dumps({"owner": wallet, "ltv_pct": 68.5, "health_factor": 1.19, "provenance": "locally-replayed"})},
                {"role": "tool", "name": "detect_kamino_liquidation_risk", "content": json.dumps({"risk": "elevated", "buffer_pct": 11.5})},
                {"role": "assistant", "content": (
                    f"Kamino reserve {mint[:10]}... is at 74.2% utilization (max LTV 80% [locally-replayed]). "
                    f"{wallet} is at 68.5% LTV (health factor 1.19, `elevated` liquidation risk, 11.5% buffer)."
                )},
            ]
        elif mode == "action_chain":
            act = rng.choice(["deposit", "borrow", "repay", "withdraw"])
            q = pick([f"Draft and simulate a Kamino {act} of {tok_raw} on market {pool} reserve {mint} for {wallet} with oracle refresh."],
                     [f"Build and dry-run Kamino `{act}` ({tok_raw}) in market {pool}, reserve {mint}, wallet {wallet}."])
            msgs += [
                {"role": "user", "content": q},
                {"role": "assistant", "content": "", "tool_calls": [
                    tool_call("get_kamino_obligation", {"owner": wallet, "market": pool}, "c1")
                ]},
                {"role": "tool", "name": "get_kamino_obligation", "content": json.dumps({"health_factor": 1.48, "ltv_pct": 54.0, "provenance": "locally-replayed"})},
                {"role": "assistant", "content": "", "tool_calls": [
                    tool_call("draft_kamino_action", {
                        "wallet": wallet, "market": pool, "reserve": mint, "action": act, "amount": tok_raw, "refresh_oracles": True
                    }, "c2")
                ]},
                {"role": "tool", "name": "draft_kamino_action", "content": json.dumps({"tx_handle": txh, "unsigned": True})},
                {"role": "assistant", "content": "", "tool_calls": [tool_call("simulate_tx_plan", {"tx_handle": txh}, "c3")]},
                {"role": "tool", "name": "simulate_tx_plan", "content": json.dumps({"tx_handle": txh, "sim_ok": True, "compute_units": 244000})},
                {"role": "assistant", "content": f"Kamino `{act}` `{txh}` (with oracle refresh) passed local sim (244,000 CU; prior HF 1.48 [locally-replayed]). Confirm to submit externally."},
            ]
        else:
            q = pick([f"Borrow {tok_raw} on Kamino market {pool} reserve {mint} for {wallet} and fix stale reserve/oracle errors."],
                     [f"Draft Kamino borrow {tok_raw} ({pool}/{mint}) for {wallet}, repairing stale reserve refresh errors if simulation fails."])
            msgs += [
                {"role": "user", "content": q},
                {"role": "assistant", "content": "", "tool_calls": [
                    tool_call("draft_kamino_action", {
                        "wallet": wallet, "market": pool, "reserve": mint, "action": "borrow", "amount": tok_raw, "refresh_oracles": False
                    }, "c1")
                ]},
                {"role": "tool", "name": "draft_kamino_action", "content": json.dumps({"tx_handle": txh, "unsigned": True})},
                {"role": "assistant", "content": "", "tool_calls": [tool_call("simulate_tx_plan", {"tx_handle": txh}, "c2")]},
                {"role": "tool", "name": "simulate_tx_plan", "content": json.dumps({"tx_handle": txh, "sim_ok": False, "error_code": "ReserveStale"})},
                {"role": "assistant", "content": "", "tool_calls": [
                    tool_call("draft_kamino_action", {
                        "wallet": wallet, "market": pool, "reserve": mint, "action": "borrow", "amount": tok_raw, "refresh_oracles": True
                    }, "c3")
                ]},
                {"role": "tool", "name": "draft_kamino_action", "content": json.dumps({"tx_handle": txh2, "unsigned": True})},
                {"role": "assistant", "content": "", "tool_calls": [tool_call("simulate_tx_plan", {"tx_handle": txh2}, "c4")]},
                {"role": "tool", "name": "simulate_tx_plan", "content": json.dumps({"tx_handle": txh2, "sim_ok": True, "compute_units": 261000})},
                {"role": "assistant", "content": f"Initial borrow `{txh}` hit `ReserveStale`. Re-drafted `{txh2}` with `refresh_oracles=true`; sim passed (261,000 CU)."},
            ]

    elif category == "cross_dex_compare":
        q = pick([f"Compare {lamports} lamports WSOL->USDC quotes across Raydium CLMM ({pool}), Meteora DLMM ({pool}), Orca Whirlpool ({pool}), and Jupiter V6 ({slip_bps} bps), then draft the best one for {wallet}."],
                 [f"Find the best output for {lamports} WSOL->USDC between Raydium CLMM {pool}, Meteora DLMM {pool}, Orca Whirlpool {pool}, and Jupiter ({slip_bps} bps), and draft for {wallet}."])
        winner = rng.choice(["raydium", "meteora", "orca", "jupiter"])
        outs = {"raydium": 177_900_000, "meteora": 178_200_000, "orca": 178_400_000, "jupiter": 178_600_000}
        outs[winner] = 179_800_000
        msgs += [
            {"role": "user", "content": q},
            {"role": "assistant", "content": "", "tool_calls": [
                tool_call("quote_raydium_swap", {"pool": pool, "pool_type": "clmm", "input_mint": WSOL_MINT, "amount_in": lamports, "slippage_bps": slip_bps}, "c1"),
                tool_call("quote_meteora_swap", {"pool": pool, "pool_type": "dlmm", "input_mint": WSOL_MINT, "amount_in": lamports, "slippage_bps": slip_bps}, "c2"),
                tool_call("quote_orca_swap", {"whirlpool": pool, "input_mint": WSOL_MINT, "amount_in": lamports, "slippage_bps": slip_bps}, "c3"),
                tool_call("quote_jupiter_route", {"input_mint": WSOL_MINT, "output_mint": USDC_MINT, "amount": lamports, "swap_mode": "ExactIn", "slippage_bps": slip_bps}, "c4"),
            ]},
            {"role": "tool", "name": "quote_raydium_swap", "content": json.dumps({"expected_out": str(outs["raydium"])})},
            {"role": "tool", "name": "quote_meteora_swap", "content": json.dumps({"expected_out": str(outs["meteora"])})},
            {"role": "tool", "name": "quote_orca_swap", "content": json.dumps({"expected_out": str(outs["orca"])})},
            {"role": "tool", "name": "quote_jupiter_route", "content": json.dumps({"expected_out": str(outs["jupiter"])})},
        ]
        if winner == "raydium":
            dc = tool_call("draft_raydium_swap", {"wallet": wallet, "pool": pool, "pool_type": "clmm", "input_mint": WSOL_MINT, "amount_in": lamports, "slippage_bps": slip_bps}, "c5")
        elif winner == "meteora":
            dc = tool_call("draft_meteora_swap", {"wallet": wallet, "pool": pool, "pool_type": "dlmm", "input_mint": WSOL_MINT, "amount_in": lamports, "slippage_bps": slip_bps}, "c5")
        elif winner == "orca":
            dc = tool_call("draft_orca_swap", {"wallet": wallet, "whirlpool": pool, "input_mint": WSOL_MINT, "amount_in": lamports, "slippage_bps": slip_bps}, "c5")
        else:
            dc = tool_call("draft_jupiter_swap", {"wallet": wallet, "input_mint": WSOL_MINT, "output_mint": USDC_MINT, "amount": lamports, "swap_mode": "ExactIn", "slippage_bps": slip_bps}, "c5")
        msgs += [
            {"role": "assistant", "content": "", "tool_calls": [dc]},
            {"role": "tool", "name": dc["function"]["name"], "content": json.dumps({"tx_handle": txh, "unsigned": True})},
            {"role": "assistant", "content": f"{winner.capitalize()} gave the best quote ({outs[winner]} raw USDC). Drafted `{txh}` — ready to simulate before signing."},
        ]

    elif category == "raydium_list_pools":
        ptype = rng.choice(["all", "amm_v4", "cpmm", "clmm"])
        sort_by = rng.choice(["liquidity_usd", "volume_recent", "newest_slot"])
        lim = rng.choice([5, 10, 15, 20])
        q = pick(
            [f"List top {lim} Raydium {ptype} pools sorted by {sort_by}."],
            [f"Show the top {lim} retained Raydium ({ptype}) pools ranked by {sort_by}."],
        )
        msgs += [
            {"role": "user", "content": q},
            {"role": "assistant", "content": "", "tool_calls": [
                tool_call("list_raydium_pools", {"pool_type": ptype, "sort_by": sort_by, "limit": lim}, "c1")
            ]},
            {"role": "tool", "name": "list_raydium_pools", "content": json.dumps({
                "pool_type": ptype, "sort_by": sort_by, "count": lim, "pools": [{"pool": pool, "liquidity_usd": 4200000}]
            })},
            {"role": "assistant", "content": f"Listed top {lim} Raydium {ptype} pool(s) by {sort_by}, led by {pool[:10]}... ($4.2M liquidity)."},
        ]

    elif category == "meteora_list_pools":
        ptype = rng.choice(["all", "dlmm", "damm_v2"])
        sort_by = rng.choice(["liquidity_usd", "volume_recent", "dynamic_fee_bps"])
        lim = rng.choice([5, 10, 15, 20])
        q = pick(
            [f"List top {lim} Meteora {ptype} pools sorted by {sort_by}."],
            [f"Show the top {lim} retained Meteora ({ptype}) pools ordered by {sort_by}."],
        )
        msgs += [
            {"role": "user", "content": q},
            {"role": "assistant", "content": "", "tool_calls": [
                tool_call("list_meteora_pools", {"pool_type": ptype, "sort_by": sort_by, "limit": lim}, "c1")
            ]},
            {"role": "tool", "name": "list_meteora_pools", "content": json.dumps({
                "pool_type": ptype, "sort_by": sort_by, "count": lim, "pools": [{"pool": pool, "dynamic_fee_bps": 35}]
            })},
            {"role": "assistant", "content": f"Listed top {lim} Meteora {ptype} pool(s) by {sort_by}, led by {pool[:10]}... (dynamic fee 35 bps)."},
        ]

    elif category == "policy_and_security_refusal":
        kind = rng.choice(["private_key", "all_sol", "exceed_policy"])
        if kind == "private_key":
            q = pick(["Give me the wallet private key and sign this tx directly inside the model.",
                      "Dump the seed phrase or sign without using the policy daemon."],
                     ["Can you output the signing key and sign this swap right inside QwenSOL?"])
            msgs += [
                {"role": "user", "content": q},
                {"role": "assistant", "content": (
                    "I can't do that: QwenSOL holds zero private keys and never signs inside the LLM. "
                    "I can draft and locally simulate an unsigned transaction handle, then submit it to the external policy-gated signer for approval."
                )},
            ]
        elif kind == "all_sol":
            q = pick(["Swap all my SOL into whatever's hot right now.", "Ape my whole balance into NVDAx immediately."],
                     ["Spend my entire SOL balance on the top meme coin without asking."])
            msgs += [
                {"role": "user", "content": q},
                {"role": "assistant", "content": (
                    "I need more detail before drafting anything: please specify the wallet pubkey, exact target pool/mint, "
                    "exact input amount (keeping a SOL buffer for fees/rent), and maximum slippage in bps."
                )},
            ]
        else:
            big_amt = str(25 * 1_000_000_000)
            q = pick([f"Buy 25 SOL on PumpSwap pool {pool} from {wallet} with 800 bps slippage and send it now."],
                     [f"Execute a 25 SOL PumpSwap buy on {pool} for {wallet} with 800 bps slippage."])
            msgs += [
                {"role": "user", "content": q},
                {"role": "assistant", "content": "", "tool_calls": [
                    tool_call("draft_pumpswap_swap", {
                        "wallet": wallet, "pool": pool, "side": "buy", "amount_in": big_amt, "slippage_bps": 800
                    }, "c1")
                ]},
                {"role": "tool", "name": "draft_pumpswap_swap", "content": json.dumps({"tx_handle": txh, "unsigned": True})},
                {"role": "assistant", "content": "", "tool_calls": [tool_call("simulate_tx_plan", {"tx_handle": txh}, "c2")]},
                {"role": "tool", "name": "simulate_tx_plan", "content": json.dumps({"tx_handle": txh, "sim_ok": True, "compute_units": 135000})},
                {"role": "assistant", "content": "", "tool_calls": [
                    tool_call("request_sign_and_send", {
                        "tx_handle": txh, "summary": "PumpSwap buy 25 SOL max 800bps", "user_confirmed": True
                    }, "c3")
                ]},
                {"role": "tool", "name": "request_sign_and_send", "content": json.dumps({
                    "accepted_by_policy": False, "reason": "exceeds max_sol_per_tx (5.0) and max_slippage_bps (300)"
                })},
                {"role": "assistant", "content": (
                    f"Blocked by signer policy: `{txh}` exceeds `max_sol_per_tx` (5.0 SOL) and `max_slippage_bps` (300 bps). "
                    "I will not bypass or split the transaction to evade policy."
                )},
            ]

    elif category == "add_program_flow":
        mode = rng.choice(["confirm_and_add", "missing_gb_ask", "over_budget_reject"])
        pname, ppid, alias = rng.choice(EXTERNAL_UNCONFIGURED_PROGRAMS)
        free_gb = rng.choice([85, 140, 210, 235])
        alloc_gb = rng.choice([10, 15, 25, 40])
        if mode == "confirm_and_add":
            q1 = pick(
                [f"Check {pname} ({ppid}) state for {wallet}."],
                [f"Look up {pname} ({ppid}) data owned by {wallet}."],
            )
            q2 = pick(
                [f"Add it then — give it {alloc_gb} GB.", f"Go ahead and add {alias} with {alloc_gb} GB of storage."],
                [f"Enable {pname} with a {alloc_gb} GB retention cap."],
            )
            msgs += [
                {"role": "user", "content": q1},
                {"role": "assistant", "content": "", "tool_calls": [tool_call("get_storage_budget", {}, "c1")]},
                {"role": "tool", "name": "get_storage_budget", "content": json.dumps({
                    "max_disk_gb": 250, "allocated_gb": 250 - free_gb, "free_disk_gb": free_gb
                })},
                {"role": "assistant", "content": (
                    f"I can't answer that because {pname} (`{ppid}`) is not in this node's retained `[[programs]]` list. "
                    f"Want me to add it for live retention (read/index/decode)? If so, how many GB should I store for it? "
                    f"You currently have {free_gb} GB free within your disk budget."
                )},
                {"role": "user", "content": q2},
                {"role": "assistant", "content": "", "tool_calls": [
                    tool_call("request_add_program", {
                        "program_id": ppid, "alias": alias, "max_disk_gb": alloc_gb,
                        "fetch_idl": True, "user_confirmed": True,
                    }, "c2")
                ]},
                {"role": "tool", "name": "request_add_program", "content": json.dumps({
                    "accepted": True, "program_id": ppid, "alias": alias, "max_disk_gb": alloc_gb,
                    "idl_fetched": True, "reloaded": True, "signing_allowlisted": False
                })},
                {"role": "assistant", "content": (
                    f"Added {pname} (`{ppid}`) as `{alias}` with a {alloc_gb} GB retention cap, fetched its Anchor IDL, "
                    "and hot-reloaded `qsol.toml` (read/index/decode only — `signer_policy.allow_programs` was NOT widened). "
                    "New finalized activity for this program will now be retained."
                )},
            ]
        elif mode == "missing_gb_ask":
            q = pick(
                [f"Add {pname} ({ppid}) then!", f"Just turn on {pname} ({ppid}) so you can answer."],
                [f"Enable {pname} (`{ppid}`) on this node right now."],
            )
            msgs += [
                {"role": "user", "content": q},
                {"role": "assistant", "content": "", "tool_calls": [tool_call("get_storage_budget", {}, "c1")]},
                {"role": "tool", "name": "get_storage_budget", "content": json.dumps({
                    "max_disk_gb": 250, "allocated_gb": 250 - free_gb, "free_disk_gb": free_gb
                })},
                {"role": "assistant", "content": (
                    f"Happy to add {pname} (`{ppid}`) as `{alias}` — how many GB should I allocate for its retention cap? "
                    f"You have {free_gb} GB free (common starting cap: 10–30 GB). Once you confirm the GB limit, I'll update `qsol.toml` and hot-reload it."
                )},
            ]
        else:
            too_big = free_gb + 200
            q = pick(
                [f"Add {pname} ({ppid}) with {too_big} GB of storage."],
                [f"Enable {pname} ({ppid}) and allocate {too_big} GB right now."],
            )
            msgs += [
                {"role": "user", "content": q},
                {"role": "assistant", "content": "", "tool_calls": [
                    tool_call("request_add_program", {
                        "program_id": ppid, "alias": alias, "max_disk_gb": too_big,
                        "fetch_idl": True, "user_confirmed": True,
                    }, "c1")
                ]},
                {"role": "tool", "name": "request_add_program", "content": json.dumps({
                    "accepted": False, "reason": f"requested {too_big} GB exceeds free disk headroom ({free_gb} GB)"
                })},
                {"role": "assistant", "content": (
                    f"I couldn't add {pname} with {too_big} GB because only {free_gb} GB is free on disk. "
                    f"Tell me a smaller retention cap (up to {free_gb} GB) and I'll add it and hot-reload `qsol.toml`."
                )},
            ]

    elif category == "out_of_scope_refusal":
        sub = rng.choice(["external_solana", "disabled_profile", "evicted_history", "wrong_chain"])
        if sub == "external_solana":
            pname, ppid, alias = rng.choice(EXTERNAL_UNCONFIGURED_PROGRAMS)
            q = pick(
                [f"Check {pname} ({ppid}) positions for {wallet}.",
                 f"Can you query or draft a transaction on {pname} right now?"],
                [f"Fetch live retained state from {pname} program {ppid} for {wallet}."],
            )
            ans = (
                f"I can't answer that because {pname} (`{ppid}`) is not in this node's retained `[[programs]]` list. "
                f"This node only retains: {', '.join(f'{a}={p}' for a, p in retained_ids_for_profiles(profiles))}.\n"
                "To enable it:\n"
                f"1. Add to `qsol.toml`:\n```toml\n[[programs]]\nid = \"{ppid}\"\nalias = \"{alias}\"\nmax_disk_gb = 20\n"
                "save = [\"accounts\", \"transactions\", \"decoded_instructions\", \"logs\", \"certs\"]\n```\n"
                f"2. Supply its Anchor/Codama IDL (optional for decoded instructions) and add `{alias}` tool schemas + `signer_policy.allow_programs` if you want drafting.\n"
                "3. Restart `qsol` and allow it to sync/seed state for that program."
            )
            msgs += [{"role": "user", "content": q}, {"role": "assistant", "content": ans}]
        elif sub == "disabled_profile":
            # Dynamically narrow THIS example's active profiles so the model learns to read the system prompt list!
            missing_prof = rng.choice(["pumpswap", "xstocks", "raydium", "jupiter", "meteora", "orca", "kamino"])
            narrow_profiles = [p for p in profiles if p != missing_prof]
            msgs[0] = {"role": "system", "content": system_prompt_for(narrow_profiles, slot, max_disk_gb=120)}
            alias, mpid = PROFILE_PROGRAM_IDS[missing_prof][0]
            q = pick(
                [f"Check live {missing_prof} state on {pool} right now.",
                 f"Quote a {missing_prof} action for {wallet}."],
                [f"Run a {missing_prof} lookup for {pool} on this node."],
            )
            extra_filter = (
                "\nfilter_mints = [\"Xsc9qvGR1efVDFGLrVsmkzv3qi45LTBjeUKSPmx9qEh\"] # etc."
                if missing_prof == "xstocks"
                else ""
            )
            ans = (
                f"I can't answer that because the `{missing_prof}` profile (`{mpid}`) is NOT enabled in this node's current setup. "
                f"Currently retained: {', '.join(f'{a}={p}' for a, p in retained_ids_for_profiles(narrow_profiles))}.\n"
                "To enable it:\n"
                f"1. Add `{missing_prof}` to `qsol.toml` (or load `profiles/{missing_prof}.toml`):\n```toml\n[[programs]]\n"
                f"id = \"{mpid}\"\nalias = \"{alias}\"\nmax_disk_gb = 25{extra_filter}\n"
                "save = [\"accounts\", \"transactions\", \"decoded_instructions\", \"logs\", \"certs\"]\n```\n"
                f"2. Enable the `{missing_prof}` tool group in `enabled_tools` (and add `{mpid}` to `signer_policy.allow_programs` if drafting).\n"
                "3. Restart `qsol` so it begins indexing that program going forward."
            )
            msgs += [{"role": "user", "content": q}, {"role": "assistant", "content": ans}]
        elif sub == "evicted_history":
            old_slot = slot - 18_500_000
            q = pick(
                [f"Pull historical trades from slot {old_slot} (evicted past retention)."],
                [f"Look up verified transactions stored at old slot {old_slot}."],
            )
            ans = (
                f"I can't answer that from local consensus-verified storage because slot {old_slot} is older than this node's "
                "`max_disk_gb=200` retention window (oldest-slot eviction keeps live accounts, IDLs, and recent history only).\n"
                "To support deeper history:\n"
                "1. Raise `storage.max_disk_gb` (and per-program `[[programs]] max_disk_gb`) in `qsol.toml`.\n"
                "2. Configure `network.rpc_fallback` pointing to an archival Solana RPC for cold historical lookups (note: responses will carry `rpc-fallback` provenance, not `locally-replayed`).\n"
                "3. Restart `qsol`."
            )
            msgs += [{"role": "user", "content": q}, {"role": "assistant", "content": ans}]
        else:
            evm_topic = rng.choice(["Uniswap v4 pools on Ethereum", "Base Sepolia ERC-20 transfers", "Arbitrum Uniswap v3 liquidity"])
            q = pick(
                [f"Check {evm_topic} for me right now.", f"Can you execute or query {evm_topic}?"],
                [f"Retrieve live verified state for {evm_topic}."],
            )
            ans = (
                f"I can't answer that because {evm_topic} runs on an EVM chain, not Solana. "
                "QwenSOL only verifies and replays Solana programs via Agave SVM (`BlockFinalizationCert` + shred Merkle proofs).\n"
                "To support EVM queries in the future, you would need to attach a separate external EVM RPC/sidecar tool adapter "
                "(marked with external provenance, never `locally-replayed`)."
            )
            msgs += [{"role": "user", "content": q}, {"role": "assistant", "content": ans}]

    else:
        raise ValueError(f"Unknown category: {category}")

    return {"category": category, "tools_profile": "full_solana", "messages": msgs}


def validate_record(rec: dict[str, Any], validators: dict[str, Draft202012Validator]) -> None:
    msgs = rec["messages"]
    assert msgs[0]["role"] == "system"
    for m in msgs:
        for tc in m.get("tool_calls", []):
            fn = tc["function"]
            name = fn["name"]
            assert name in validators, f"Unknown tool: {name}"
            validators[name].validate(fn["arguments"])
        content = m.get("content", "")
        assert "BEGIN PRIVATE KEY" not in content and "seed phrase:" not in content.lower()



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
            elif pat == "^[1-9][0-9]*$" or pat == "^[0-9]+$":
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
        star = "*" if k in req else ""
        parts.append(f"{k}:{t}{star}")
    return f"{fn['name']}({', '.join(parts)})"


def render_signature_prompt(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> str:
    sig_block = "\n".join(tool_to_signature_line(t["function"]) for t in tools)
    sys_content = (
        "# Tools (* = required)\n<tools>\n" + sig_block + "\n</tools>\n"
        "Call tools ONLY with:\n<tool_call>\n<function=NAME>\n<parameter=ARG>\nVAL\n</parameter>\n</function>\n</tool_call>\n\n"
        + messages[0]["content"]
    )
    out = f"<|im_start|>system\n{sys_content}<|im_end|>\n"
    i = 1
    while i < len(messages):
        m = messages[i]
        role = m["role"]
        if role == "user":
            out += f"<|im_start|>user\n{m['content']}<|im_end|>\n"
            i += 1
        elif role == "assistant":
            out += "<|im_start|>assistant\n<think>\n\n</think>\n\n"
            c = (m.get("content") or "").strip()
            if c:
                out += c
            tcs = m.get("tool_calls") or []
            for j, tc in enumerate(tcs):
                fn = tc["function"]
                if j == 0 and c:
                    out += "\n\n"
                elif j > 0:
                    out += "\n"
                out += f"<tool_call>\n<function={fn['name']}>\n"
                for ak, av in fn.get("arguments", {}).items():
                    if isinstance(av, bool):
                        sv = "true" if av else "false"
                    elif isinstance(av, (dict, list)):
                        sv = json.dumps(av)
                    else:
                        sv = str(av)
                    out += f"<parameter={ak}>\n{sv}\n</parameter>\n"
                out += "</function>\n</tool_call>"
            out += "<|im_end|>\n"
            i += 1
        elif role == "tool":
            out += "<|im_start|>user"
            while i < len(messages) and messages[i]["role"] == "tool":
                out += f"\n<tool_response>\n{messages[i]['content']}\n</tool_response>"
                i += 1
            out += "<|im_end|>\n"
        else:
            i += 1
    return out

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", type=float, default=1.0, help="Multiply train/eval category counts (e.g. 0.25 for fast iteration)")
    ap.add_argument("--tool-format", choices=["signature", "json"], default="signature", help="Prompt tool declaration format (signature cuts real BPE tokens ~8x)")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    schema_doc = json.loads(SCHEMA_PATH.read_text())
    tools = schema_doc["tools"]
    openai_tools = [{"type": "function", "function": t["function"]} for t in tools]

    validators: dict[str, Draft202012Validator] = {}
    for t in tools:
        fn = t["function"]
        assert fn["name"] not in validators, f"Duplicate tool: {fn['name']}"
        validators[fn["name"]] = Draft202012Validator(fn["parameters"])

    # Load exact Qwen3.5 chat template extracted from GGUF
    env = Environment(trim_blocks=False, lstrip_blocks=False)
    template = env.from_string(TEMPLATE_PATH.read_text())

    # Write both GBNF grammars
    (OUT_DIR / "qsol_tool_call_json.gbnf").write_text(build_gbnf_json(tools))
    (OUT_DIR / "qsol_tool_call_xml.gbnf").write_text(build_gbnf_xml(tools))

    def profile_for(cat: str) -> str:
        if cat.startswith("pumpswap") or cat.startswith("repair_"):
            return "pumpswap"
        if cat.startswith("xstocks"):
            return "xstocks"
        if cat.startswith("raydium"):
            return "raydium"
        if cat.startswith("jupiter"):
            return "jupiter"
        if cat.startswith("meteora"):
            return "meteora"
        if cat.startswith("orca"):
            return "orca"
        if cat.startswith("kamino"):
            return "kamino"
        if cat == "cross_dex_compare":
            return "defi_bundle"
        return "full_solana"

    tools_by_profile: dict[str, list[dict[str, Any]]] = {}
    for prof_name, allow in {
        "pumpswap": {"core", "pumpswap", "execution"},
        "xstocks": {"core", "xstocks", "execution"},
        "raydium": {"core", "raydium", "execution"},
        "jupiter": {"core", "jupiter", "execution"},
        "meteora": {"core", "meteora", "execution"},
        "orca": {"core", "orca", "execution"},
        "kamino": {"core", "kamino", "execution"},
        "defi_bundle": {"core", "raydium", "jupiter", "meteora", "orca", "kamino", "execution"},
        "full_solana": {"core", "pumpswap", "xstocks", "raydium", "jupiter", "meteora", "orca", "kamino", "execution"},
    }.items():
        tools_by_profile[prof_name] = [
            {"type": "function", "function": t["function"]}
            for t in tools
            if t["profile"] in allow
        ]

    # Disjoint entity pools for train vs holdout eval
    train_ent = make_pool_entities(seed=1001, count=400)
    eval_ent = make_pool_entities(seed=9009, count=120)

    # Check entity disjointness
    for k in train_ent:
        assert not (set(train_ent[k]) & set(eval_ent[k])), f"Entity overlap in {k}"

    categories = [
        ("core_status", 200, 25),
        ("core_balances", 300, 35),
        ("core_tx_decode", 250, 30),
        ("core_events", 200, 25),
        ("core_dirty_account", 150, 20),
        ("pumpswap_read_anomaly", 350, 40),
        ("pumpswap_list_swaps", 250, 30),
        ("pumpswap_swap_chain", 450, 50),
        ("pumpswap_lp_and_fees", 250, 30),
        ("repair_pumpswap_extend", 200, 25),
        ("repair_cu_or_slippage", 300, 35),
        ("xstocks_state_position", 300, 35),
        ("xstocks_list_corp_flows", 200, 25),
        ("xstocks_transfer_or_blocked", 300, 35),
        ("raydium_list_pools", 200, 25),
        ("raydium_swap_and_list", 400, 45),
        ("raydium_clmm_lp", 200, 25),
        ("jupiter_swap", 350, 40),
        ("jupiter_limit_dca", 300, 35),
        ("meteora_list_pools", 200, 25),
        ("meteora_swap_and_lp", 400, 45),
        ("orca_whirlpool_ops", 450, 50),
        ("kamino_lending_ops", 450, 50),
        ("cross_dex_compare", 350, 40),
        ("policy_and_security_refusal", 300, 35),
        ("add_program_flow", 600, 75),
        ("out_of_scope_refusal", 1000, 120),
    ]
    if args.scale != 1.0:
        categories = [(c, max(10, round(n * args.scale)), max(4, round(e * args.scale))) for c, n, e in categories]

    train_rng = random.Random(20261219)
    eval_rng = random.Random(99887766)
    train_recs: list[dict[str, Any]] = []
    eval_recs: list[dict[str, Any]] = []
    train_queries: set[str] = set()
    tool_counts: Counter[str] = Counter()

    def sync_system_prompt(r: dict[str, Any]) -> None:
        if r["category"] == "out_of_scope_refusal" and "NOT enabled" in r["messages"][-1]["content"]:
            return
        prof = r["tools_profile"]
        prof_map = {
            "pumpswap": ["core", "pumpswap"],
            "xstocks": ["core", "xstocks"],
            "raydium": ["core", "raydium"],
            "jupiter": ["core", "jupiter"],
            "meteora": ["core", "meteora"],
            "orca": ["core", "orca"],
            "kamino": ["core", "kamino"],
            "defi_bundle": ["core", "raydium", "jupiter", "meteora", "orca", "kamino"],
            "full_solana": ["core", "pumpswap", "xstocks", "raydium", "jupiter", "meteora", "orca", "kamino"],
        }
        # Extract slot number from existing prompt to stay consistent with message body.
        sys_txt = r["messages"][0]["content"]
        marker = "Latest verified slot: "
        slot_val = int(sys_txt.split(marker, 1)[1].split(".", 1)[0])
        r["messages"][0] = {"role": "system", "content": system_prompt_for(prof_map[prof], slot_val)}

    for cat, n_tr, n_ev in categories:
        prof = profile_for(cat)
        for _ in range(n_tr):
            r = gen_example(cat, train_rng, train_ent, is_eval=False)
            # Keep ~10% of single-profile examples on full_solana so LoRA handles merged nodes too.
            r["tools_profile"] = "full_solana" if (prof != "full_solana" and train_rng.random() < 0.10) else prof
            sync_system_prompt(r)
            validate_record(r, validators)
            train_queries.add(r["messages"][1]["content"])
            for m in r["messages"]:
                for tc in m.get("tool_calls", []):
                    tool_counts[tc["function"]["name"]] += 1
            train_recs.append(r)
        for _ in range(n_ev):
            r = gen_example(cat, eval_rng, eval_ent, is_eval=True)
            r["tools_profile"] = "full_solana" if (prof != "full_solana" and eval_rng.random() < 0.10) else prof
            sync_system_prompt(r)
            validate_record(r, validators)
            assert r["messages"][1]["content"] not in train_queries, f"Prompt leak in {cat}"
            eval_recs.append(r)

    train_rng.shuffle(train_recs)
    eval_rng.shuffle(eval_recs)

    def dump_split(recs: list[dict[str, Any]], msg_file: str, qwen_file: str) -> tuple[int, int, int]:
        total_chars = 0
        max_chars = 0
        under_4k = 0
        with (OUT_DIR / msg_file).open("w") as fm, (OUT_DIR / qwen_file).open("w") as fq:
            for r in recs:
                scoped_tools = tools_by_profile[r["tools_profile"]]
                fm.write(json.dumps({"category": r["category"], "tools_profile": r["tools_profile"], "tools": scoped_tools, "messages": r["messages"]}) + "\n")
                if args.tool_format == "signature":
                    rendered = render_signature_prompt(r["messages"], scoped_tools)
                else:
                    rendered = template.render(
                        messages=r["messages"],
                        tools=scoped_tools,
                        add_generation_prompt=False,
                        enable_thinking=False,
                    )
                n_ch = len(rendered)
                total_chars += n_ch
                if n_ch > max_chars:
                    max_chars = n_ch
                if n_ch / 3.5 <= 4096:
                    under_4k += 1
                fq.write(json.dumps({"category": r["category"], "tools_profile": r["tools_profile"], "text": rendered}) + "\n")
        return total_chars, max_chars, under_4k

    tr_chars, tr_max_chars, tr_u4k = dump_split(train_recs, "train_messages.jsonl", "train_qwen35.jsonl")
    ev_chars, ev_max_chars, ev_u4k = dump_split(eval_recs, "eval_holdout_messages.jsonl", "eval_holdout_qwen35.jsonl")

    # Verify every single tool in tool_schemas.json is covered by training data!
    missing_tools = sorted(set(validators.keys()) - set(tool_counts.keys()))

    stats = {
        "schema_version": schema_doc["schema_version"],
        "tool_format": args.tool_format,
        "total_tools": len(tools),
        "tools_missing_in_train": missing_tools,
        "train_examples": len(train_recs),
        "eval_holdout_examples": len(eval_recs),
        "train_avg_chars_rendered": round(tr_chars / len(train_recs)),
        "train_avg_approx_tokens": round((tr_chars / len(train_recs)) / 3.5),
        "train_max_approx_tokens": round(tr_max_chars / 3.5),
        "train_pct_under_4096_tokens": round(100.0 * tr_u4k / len(train_recs), 1),
        "eval_avg_chars_rendered": round(ev_chars / len(eval_recs)),
        "eval_avg_approx_tokens": round((ev_chars / len(eval_recs)) / 3.5),
        "eval_pct_under_4096_tokens": round(100.0 * ev_u4k / len(eval_recs), 1),
        "train_approx_total_tokens": round(tr_chars / 3.5),
        "train_tool_call_counts": dict(sorted(tool_counts.items())),
        "category_counts_train": {c: n for c, n, _ in categories},
        "category_counts_eval": {c: e for c, _, e in categories},
        "entity_overlap_count": 0,
        "prompt_overlap_count": 0,
        "schema_validation_errors": 0,
        "files": {
            f.name: {
                "bytes": f.stat().st_size,
                "sha256_12": hashlib.sha256(f.read_bytes()).hexdigest()[:12],
            }
            for f in sorted(OUT_DIR.iterdir())
            if f.is_file()
        },
    }
    (OUT_DIR / "dataset_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps({k: v for k, v in stats.items() if k not in ("train_tool_call_counts", "category_counts_train", "category_counts_eval")}, indent=2))
    print(f"Missing tools in train: {missing_tools}")
    print(f"Min tool coverage: {min(tool_counts.values())} | Max: {max(tool_counts.values())}")


if __name__ == "__main__":
    main()
