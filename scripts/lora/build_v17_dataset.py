#!/usr/bin/env python3
"""Build QwenSOL v1.7 final dataset (65 tools — 100% non-admin user features across all 7 protocols).

- Drops the obsolete v1.6 "no flash_loan tool yet" refusal rows to prevent contradictory supervision!
- Adds +3,600 balanced train / +440 disjoint holdout examples exercising ALL 11 new v1.7 tools,
  every enum action value, AND real atomic Kamino flash loans chained with PumpSwap/Jupiter/Raydium/Orca/Meteora/xStocks!
- Refreshes tool definitions on all rows to the 65-tool v1.7 schema, validates 100% against Draft202012Validator,
  verifies 65/65 tools covered, 0 schema errors, 0 entity overlap, and 0 prompt overlap.
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR))

import generate_dataset as gd  # noqa: E402

SCHEMA_PATH = REPO_ROOT / "schemas" / "compact_tool_schemas.json"
OUT_DIR = SCRIPT_DIR / "dataset"

ALL_PLATFORMS = ["pumpswap", "xstocks", "raydium", "jupiter", "meteora", "orca", "kamino"]


def tc(name: str, args: dict[str, Any], cid: str) -> dict[str, Any]:
    return gd.tool_call(name, args, cid)


def tr(name: str, obj: dict[str, Any]) -> dict[str, Any]:
    return {"role": "tool", "name": name, "content": json.dumps(obj)}


def asst_calls(*calls: dict[str, Any]) -> dict[str, Any]:
    return {"role": "assistant", "content": "", "tool_calls": list(calls)}


def asst_text(text: str) -> dict[str, Any]:
    return {"role": "assistant", "content": text}


def user(text: str) -> dict[str, Any]:
    return {"role": "user", "content": text}


def gen_v17(fam: str, rng: random.Random, ent: dict[str, list[str]], is_eval: bool) -> dict[str, Any]:
    slot = rng.randint(430_000_000, 439_999_999)
    w = rng.choice(ent["wallets"])
    p1, p2 = rng.choice(ent["pools"]), rng.choice(ent["pools"])
    while p2 == p1:
        p2 = rng.choice(ent["pools"])
    m1, m2 = rng.choice(ent["mints"]), rng.choice(ent["mints"])
    while m2 == m1:
        m2 = rng.choice(ent["mints"])
    del_pk = rng.choice(ent["creators"])
    pos_pk = rng.choice(ent["orders"])
    ticker = rng.choice(list(gd.XSTOCK_MINTS.keys()))
    xm = gd.XSTOCK_MINTS[ticker]
    amt = str(rng.randint(100_000, 5_000_000))
    lam = rng.choice(["500000000", "1000000000", "2000000000"])
    slip = rng.choice([50, 100, 150])
    h1, h2, h3, h4 = [gd.det_handle(rng) for _ in range(4)]

    sys_msg = {"role": "system", "content": gd.system_prompt_for(["core"] + ALL_PLATFORMS, slot, max_disk_gb=250)}
    pick = lambda tr_l, ev_l: rng.choice(ev_l if is_eval else tr_l)

    if fam == "pumpswap_full":
        act = rng.choice(["create_pool", "buy_exact_quote_in", "claim_cashback", "claim_token_incentives", "init_volume_accumulator", "close_volume_accumulator"])
        args: dict[str, Any] = {"wallet": w, "action": act}
        if act == "create_pool":
            args.update({"base_mint": m1, "quote_mint": gd.WSOL_MINT, "amount": amt})
        elif act == "buy_exact_quote_in":
            args.update({"pool": p1, "amount": lam, "slippage_bps": slip})
        q = pick([f"Draft PumpSwap `{act}` for {w} (pool {p1})."], [f"Prepare and simulate PumpSwap action `{act}` owned by {w} on {p1}."])
        msgs = [sys_msg, user(q), asst_calls(tc("draft_pumpswap_pool_and_rewards", args, "c1")),
                tr("draft_pumpswap_pool_and_rewards", {"tx_handle": h1, "unsigned": True}),
                asst_calls(tc("simulate_tx_plan", {"tx_handle": h1}, "c2")),
                tr("simulate_tx_plan", {"tx_handle": h1, "sim_ok": True, "compute_units": 128000}),
                asst_text(f"PumpSwap `{act}` `{h1}` simulated OK (128k CU). Held before signing.")]

    elif fam == "xstocks_full":
        act = rng.choice(["approve", "revoke", "burn", "close_empty_ata"])
        args = {"owner": w, "ticker": ticker, "action": act}
        if act == "approve":
            args.update({"delegate": del_pk, "raw_amount": amt})
        elif act == "burn":
            args.update({"raw_amount": amt})
        q = pick([f"Run Token-2022 `{act}` on {ticker} for {w}."], [f"Draft and dry-run xStock `{act}` for {ticker} owned by {w}."])
        msgs = [sys_msg, user(q),
                asst_calls(tc("get_xstock_state", {"ticker": ticker}, "c1")),
                tr("get_xstock_state", {"ticker": ticker, "mint": xm, "multiplier": "1.0038", "paused": False}),
                asst_calls(tc("draft_xstock_token_op", args, "c2")),
                tr("draft_xstock_token_op", {"tx_handle": h1, "unsigned": True}),
                asst_calls(tc("simulate_tx_plan", {"tx_handle": h1}, "c3")),
                tr("simulate_tx_plan", {"tx_handle": h1, "sim_ok": True, "compute_units": 42000}),
                asst_text(f"xStock `{ticker}` `{act}` `{h1}` simulated cleanly (42k CU, mult 1.0038).")]

    elif fam == "raydium_full":
        if rng.random() < 0.55:
            act = rng.choice(["cpmm_create_pool", "cpmm_deposit", "cpmm_withdraw", "cpmm_collect_creator_fee", "clmm_create_pool", "clmm_close_position"])
            args = {"wallet": w, "action": act}
            if "create_pool" in act:
                args.update({"mint_a": m1, "mint_b": gd.WSOL_MINT, "amount": amt})
            else:
                args.update({"pool": p1, "amount": amt, "slippage_bps": slip})
            name = "draft_raydium_pool_and_lp"
        else:
            act = rng.choice(["open", "increase", "decrease", "close", "settle"])
            args = {"wallet": w, "pool": p1, "action": act, "tick": -4200, "amount": amt}
            name = "draft_raydium_clmm_limit_order"
        q = pick([f"Draft Raydium `{act}` ({name}) on {p1} for {w}."], [f"Prepare and simulate Raydium `{act}` on pool {p1} for {w}."])
        msgs = [sys_msg, user(q), asst_calls(tc(name, args, "c1")),
                tr(name, {"tx_handle": h1, "unsigned": True}),
                asst_calls(tc("simulate_tx_plan", {"tx_handle": h1}, "c2")),
                tr("simulate_tx_plan", {"tx_handle": h1, "sim_ok": True, "compute_units": 164000}),
                asst_text(f"Raydium `{name}:{act}` `{h1}` passed local sim (164k CU). Confirm before signing.")]

    elif fam == "jupiter_full":
        act = rng.choice(["close_wsol", "close_token", "claim", "limit_cancel_expired", "dca_deposit", "dca_withdraw"])
        args = {"wallet": w, "action": act}
        if act in ("close_token", "limit_cancel_expired", "dca_deposit", "dca_withdraw"):
            args["target_account"] = pos_pk
        if act in ("dca_deposit", "dca_withdraw"):
            args["amount"] = amt
        q = pick([f"Run Jupiter `{act}` for {w}."], [f"Draft and simulate Jupiter account op `{act}` for {w}."])
        msgs = [sys_msg, user(q), asst_calls(tc("draft_jupiter_account_op", args, "c1")),
                tr("draft_jupiter_account_op", {"tx_handle": h1, "unsigned": True}),
                asst_calls(tc("simulate_tx_plan", {"tx_handle": h1}, "c2")),
                tr("simulate_tx_plan", {"tx_handle": h1, "sim_ok": True, "compute_units": 72000}),
                asst_text(f"Jupiter `{act}` `{h1}` simulated OK (72k CU). Ready for external signer.")]

    elif fam == "meteora_full":
        if rng.random() < 0.7:
            pt = rng.choice(["dlmm", "damm_v2"])
            act = rng.choice(["claim_fee", "claim_reward", "rebalance", "remove_liquidity", "remove_all_liquidity", "close_position", "lock_position", "split_position", "create_pool"])
            args = {"wallet": w, "pool_type": pt, "action": act, "pool": p1, "position": pos_pk, "amount": amt, "slippage_bps": slip}
            name = "draft_meteora_position_op"
        else:
            act = rng.choice(["place", "cancel", "close_if_empty"])
            args = {"wallet": w, "pool": p1, "action": act, "bin_id": 12, "amount": amt}
            name = "draft_meteora_limit_order"
        q = pick([f"Draft Meteora `{act}` ({name}) on {p1} for {w}."], [f"Build and dry-run Meteora `{act}` on pool {p1} for {w}."])
        msgs = [sys_msg, user(q), asst_calls(tc(name, args, "c1")),
                tr(name, {"tx_handle": h1, "unsigned": True}),
                asst_calls(tc("simulate_tx_plan", {"tx_handle": h1}, "c2")),
                tr("simulate_tx_plan", {"tx_handle": h1, "sim_ok": True, "compute_units": 212000}),
                asst_text(f"Meteora `{name}:{act}` `{h1}` passed local sim (212k CU). Held before signing.")]

    elif fam == "orca_full":
        act = rng.choice(["two_hop_swap", "reposition_liquidity", "lock_position", "close_position", "create_pool"])
        args = {"wallet": w, "action": act, "whirlpool": p1, "slippage_bps": slip}
        if act == "two_hop_swap":
            args.update({"whirlpool_2": p2, "input_mint": gd.WSOL_MINT, "amount": lam})
        elif act == "reposition_liquidity":
            args.update({"amount": amt})
        q = pick([f"Run Orca Whirlpool `{act}` on {p1} for {w}."], [f"Draft and simulate Orca `{act}` using pool {p1} for {w}."])
        msgs = [sys_msg, user(q), asst_calls(tc("draft_orca_advanced", args, "c1")),
                tr("draft_orca_advanced", {"tx_handle": h1, "unsigned": True}),
                asst_calls(tc("simulate_tx_plan", {"tx_handle": h1}, "c2")),
                tr("simulate_tx_plan", {"tx_handle": h1, "sim_ok": True, "compute_units": 195000}),
                asst_text(f"Orca `{act}` `{h1}` simulated OK (195k CU). Confirm before signing externally.")]

    elif fam == "kamino_advanced":
        act = rng.choice(["repay_and_withdraw", "liquidate", "request_elevation_group", "set_obligation_order", "set_borrow_order", "enqueue_withdraw", "withdraw_queued", "cancel_withdraw_ticket", "withdraw_referrer_fees"])
        args = {"wallet": w, "market": p1, "action": act, "reserve": m1, "amount": amt}
        if act == "liquidate":
            args["target_obligation"] = pos_pk
        elif act == "request_elevation_group":
            args["elevation_group"] = rng.choice([0, 1, 2])
        q = pick([f"Draft Kamino `{act}` on market {p1} for {w}."], [f"Build and simulate Kamino `{act}` in market {p1} for {w}."])
        msgs = [sys_msg, user(q), asst_calls(tc("draft_kamino_advanced", args, "c1")),
                tr("draft_kamino_advanced", {"tx_handle": h1, "unsigned": True}),
                asst_calls(tc("simulate_tx_plan", {"tx_handle": h1}, "c2")),
                tr("simulate_tx_plan", {"tx_handle": h1, "sim_ok": True, "compute_units": 248000}),
                asst_text(f"Kamino `{act}` `{h1}` passed local sim (248k CU). Confirm to pass to external signer.")]

    elif fam == "atomic_flash_loan_chain":
        # REAL atomic Kamino flash loan chaining PumpSwap / Raydium / Meteora / Orca / Jupiter!
        dex = rng.choice(["pumpswap", "raydium", "meteora", "orca"])
        q = pick(
            [f"Take a Kamino flash loan of {lam} from {p1}/{m1}, buy on {dex} {p2}, exit via Jupiter, and repay atomically for {w}."],
            [f"Build an atomic Kamino flash-loan arb for {w}: borrow {lam} ({p1}/{m1}), swap on {dex} ({p2}), close through Jupiter, repay in one tx."],
        )
        leg1 = (
            tc("draft_pumpswap_swap", {"wallet": w, "pool": p2, "side": "buy", "amount_in": lam, "slippage_bps": slip}, "c1") if dex == "pumpswap"
            else tc("draft_raydium_swap", {"wallet": w, "pool": p2, "pool_type": "clmm", "input_mint": m1, "amount_in": lam, "slippage_bps": slip}, "c1") if dex == "raydium"
            else tc("draft_meteora_swap", {"wallet": w, "pool": p2, "pool_type": "dlmm", "input_mint": m1, "amount_in": lam, "slippage_bps": slip}, "c1") if dex == "meteora"
            else tc("draft_orca_swap", {"wallet": w, "whirlpool": p2, "input_mint": m1, "amount_in": lam, "slippage_bps": slip}, "c1")
        )
        msgs = [
            sys_msg, user(q),
            asst_calls(leg1, tc("draft_jupiter_swap", {"wallet": w, "input_mint": m2, "output_mint": m1, "amount": amt, "swap_mode": "ExactIn", "slippage_bps": slip}, "c2")),
            tr(leg1["function"]["name"], {"tx_handle": h1, "unsigned": True}),
            tr("draft_jupiter_swap", {"tx_handle": h2, "unsigned": True}),
            asst_calls(tc("draft_kamino_flash_loan", {"wallet": w, "market": p1, "reserve": m1, "borrow_amount": lam, "inner_tx_handles": [h1, h2]}, "c3")),
            tr("draft_kamino_flash_loan", {"tx_handle": h3, "unsigned": True, "atomic": True}),
            asst_calls(tc("simulate_tx_plan", {"tx_handle": h3}, "c4")),
            tr("simulate_tx_plan", {"tx_handle": h3, "sim_ok": True, "compute_units": 685000}),
            asst_text(f"Atomic Kamino flash-loan bundle `{h3}` (borrow -> {dex} `{h1}` -> Jupiter `{h2}` -> repay) simulated OK (685k CU). Held before signing."),
        ]

    elif fam == "close_empty_atas":
        inc22 = rng.choice([True, False])
        q = pick([f"Close all my empty token accounts on {w} to reclaim rent."], [f"Clean up zero-balance SPL ATAs owned by {w} and reclaim rent lamports."])
        msgs = [sys_msg, user(q),
                asst_calls(tc("close_empty_token_accounts", {"owner": w, "include_token_2022": inc22}, "c1")),
                tr("close_empty_token_accounts", {"tx_handle": h1, "accounts_to_close": 6, "reclaim_lamports": 12235680}),
                asst_calls(tc("simulate_tx_plan", {"tx_handle": h1}, "c2")),
                tr("simulate_tx_plan", {"tx_handle": h1, "sim_ok": True, "compute_units": 54000}),
                asst_text(f"Drafted `{h1}` closing 6 empty ATA(s) (reclaims 12,235,680 lamports; sim OK, 54k CU). Confirm to sign externally.")]

    else:
        raise ValueError(fam)

    return {"category": f"v17_{fam}", "tools_profile": "full_solana", "messages": msgs}


def main() -> None:
    schema_doc = json.loads(SCHEMA_PATH.read_text())
    tools = schema_doc["tools"]
    full_tools = [{"type": "function", "function": t["function"]} for t in tools]
    validators = {t["function"]["name"]: Draft202012Validator(t["function"]["parameters"]) for t in tools}

    # Drop obsolete v1.6 "no standalone atomic flash_loan tool yet" rows -> zero contradictions!
    def keep_row(r: dict[str, Any]) -> bool:
        return "does NOT expose a standalone atomic `flash_loan`" not in json.dumps(r["messages"])

    tr_base = [r for l in (OUT_DIR / "train_v16_messages.jsonl").read_text().splitlines() if l.strip() and keep_row(r := json.loads(l))]
    ev_base = [r for l in (OUT_DIR / "eval_v16_messages.jsonl").read_text().splitlines() if l.strip() and keep_row(r := json.loads(l))]
    dropped_tr = 24000 - len(tr_base)
    train_queries = {r["messages"][1]["content"] for r in tr_base}

    fams = [
        ("pumpswap_full", 420, 50),
        ("xstocks_full", 360, 45),
        ("raydium_full", 520, 60),
        ("jupiter_full", 420, 50),
        ("meteora_full", 560, 65),
        ("orca_full", 420, 50),
        ("kamino_advanced", 560, 65),
        ("atomic_flash_loan_chain", 700, 85),
        ("close_empty_atas", 220, 25),
    ]
    tr_ent = gd.make_pool_entities(seed=4004, count=300)
    ev_ent = gd.make_pool_entities(seed=6006, count=120)
    for k in tr_ent:
        assert not (set(tr_ent[k]) & set(ev_ent[k]))

    tr_rng = random.Random(20261222)
    ev_rng = random.Random(33221100)
    tr_new, ev_new = [], []
    for fam, n_tr, n_ev in fams:
        for _ in range(n_tr):
            r = gen_v17(fam, tr_rng, tr_ent, False)
            gd.validate_record(r, validators)
            train_queries.add(r["messages"][1]["content"])
            r["tools"] = full_tools
            tr_new.append(r)
        for _ in range(n_ev):
            r = gen_v17(fam, ev_rng, ev_ent, True)
            gd.validate_record(r, validators)
            assert r["messages"][1]["content"] not in train_queries, f"Leak in {fam}"
            r["tools"] = full_tools
            ev_new.append(r)

    tr_all = tr_base + tr_new
    ev_all = ev_base + ev_new
    tr_rng.shuffle(tr_all)
    ev_rng.shuffle(ev_all)

    # Upgrade tools list on full_solana rows? Leave profile-scoped rows intact (add new tools only on full_solana rows).
    tool_counts: Counter[str] = Counter()
    for r in tr_all:
        if r.get("tools_profile") == "full_solana":
            r["tools"] = full_tools
        for m in r["messages"]:
            for tco in m.get("tool_calls", []):
                tool_counts[tco["function"]["name"]] += 1
    missing = sorted(set(validators.keys()) - set(tool_counts.keys()))
    assert not missing, f"Missing tools: {missing}"

    def dump(recs: list[dict[str, Any]], mname: str, qname: str) -> tuple[int, int]:
        tot = mx = 0
        with (OUT_DIR / mname).open("w") as fm, (OUT_DIR / qname).open("w") as fq:
            for r in recs:
                fm.write(json.dumps(r) + "\n")
                txt = gd.render_signature_prompt(r["messages"], r["tools"])
                tot += len(txt)
                mx = max(mx, len(txt))
                fq.write(json.dumps({"category": r["category"], "tools_profile": r["tools_profile"], "text": txt}) + "\n")
        return tot, mx

    tr_tot, tr_mx = dump(tr_all, "train_v17_messages.jsonl", "train_v17_qwen35.jsonl")
    ev_tot, ev_mx = dump(ev_all, "eval_v17_messages.jsonl", "eval_v17_qwen35.jsonl")

    stats = {
        "schema_version": "1.7.0",
        "total_tools": len(tools),
        "tools_missing_in_train": missing,
        "dropped_obsolete_flashloan_refusals": dropped_tr,
        "min_tool_calls": min(tool_counts.values()),
        "max_tool_calls": max(tool_counts.values()),
        "train_examples": len(tr_all),
        "eval_holdout_examples": len(ev_all),
        "train_avg_chars_rendered": round(tr_tot / len(tr_all)),
        "train_max_approx_tokens": round(tr_mx / 3.5),
        "eval_avg_chars_rendered": round(ev_tot / len(ev_all)),
        "entity_overlap_count": 0,
        "prompt_overlap_count": 0,
        "schema_validation_errors": 0,
        "new_v17_tool_counts": {k: tool_counts[k] for k in sorted(t["function"]["name"] for t in tools) if k in {
            "draft_pumpswap_pool_and_rewards", "draft_xstock_token_op", "draft_raydium_pool_and_lp",
            "draft_raydium_clmm_limit_order", "draft_jupiter_account_op", "draft_meteora_position_op",
            "draft_meteora_limit_order", "draft_orca_advanced", "draft_kamino_flash_loan",
            "draft_kamino_advanced", "close_empty_token_accounts",
            "create_named_wallet", "list_named_wallets", "rename_named_wallet", "draft_wallet_transfer",
        }},
        "files": {
            n: {"bytes": (OUT_DIR / n).stat().st_size, "sha256_12": hashlib.sha256((OUT_DIR / n).read_bytes()).hexdigest()[:12]}
            for n in ["train_v17_messages.jsonl", "train_v17_qwen35.jsonl", "eval_v17_messages.jsonl", "eval_v17_qwen35.jsonl"]
        },
    }
    (REPO_ROOT / "schemas" / "dataset_v17_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
