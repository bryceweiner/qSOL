#!/usr/bin/env python3
"""Build QwenSOL v1.5 dataset — DOUBLES v1.4 (11,300 -> 22,600 train; 1,340 -> 2,680 holdout)
by adding 11,300 balanced, multi-platform chained workflow examples (2, 3, and 4 platforms)
plus 1,340 disjoint unseen holdout chains.

All 7 retained Solana platforms are exercised EVENLY across the chained workflows:
  pumpswap, xstocks, raydium, jupiter, meteora, orca, kamino

Includes:
  - 2-platform chains covering all platform pairings evenly
  - 3-platform chains (buy -> route/swap -> collateral/LP/exit)
  - 4-platform chains (full-stack DeFi rotation + liquidation check)
  - Flash-loan honesty (no hallucinated flash_loan tool; uses sequential Kamino borrow->swap->repay or explains gap)
  - Mid-chain simulation failure & repair (ReserveStale, AccountDataTooSmall, CU limit, SlippageExceeded, paused xStock)
  - Partial-scope chains (missing 1 leg's program ID -> check get_storage_budget, ask GB, hold chain)

Outputs (gitignored JSONLs under scripts/lora/dataset/, stats committed to schemas/dataset_v15_stats.json):
  - train_v15_messages.jsonl / train_v15_qwen35.jsonl
  - eval_v15_messages.jsonl  / eval_v15_qwen35.jsonl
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
HUMAN_SOL = [("0.5", "500000000"), ("1", "1000000000"), ("1.5", "1500000000"), ("2", "2000000000"), ("3", "3000000000")]
SLIPS = [("0.5%", 50), ("1%", 100), ("1.5%", 150)]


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


def pick(rng: random.Random, is_eval: bool, train_opts: list[str], eval_opts: list[str]) -> str:
    return rng.choice(eval_opts if is_eval else train_opts)


def make_chain(
    family: str,
    rng: random.Random,
    ent: dict[str, list[str]],
    is_eval: bool,
) -> tuple[dict[str, Any], list[str]]:
    slot = rng.randint(420_000_000, 429_999_999)
    w = rng.choice(ent["wallets"])
    p1 = rng.choice(ent["pools"])
    p2 = rng.choice(ent["pools"])
    while p2 == p1:
        p2 = rng.choice(ent["pools"])
    p3 = rng.choice(ent["pools"])
    while p3 in (p1, p2):
        p3 = rng.choice(ent["pools"])
    m1 = rng.choice(ent["mints"])
    m2 = rng.choice(ent["mints"])
    while m2 == m1:
        m2 = rng.choice(ent["mints"])
    creator = rng.choice(ent["creators"])
    order_pk = rng.choice(ent["orders"])
    ticker = rng.choice(list(gd.XSTOCK_MINTS.keys()))
    xm = gd.XSTOCK_MINTS[ticker]
    sol_s, lam = rng.choice(HUMAN_SOL)
    slip_s, slip = rng.choice(SLIPS)
    h1, h2, h3, h4 = [gd.det_handle(rng) for _ in range(4)]
    amt_mid = str(rng.randint(150_000, 2_500_000))
    raw_x = str(rng.randint(10_000_000, 800_000_000))

    sys_msg = {"role": "system", "content": gd.system_prompt_for(["core"] + ALL_PLATFORMS, slot, max_disk_gb=250)}
    msgs: list[dict[str, Any]] = [sys_msg]
    touched: list[str] = []

    if family == "pump_to_raydium":
        touched = ["pumpswap", "raydium"]
        rtype = rng.choice(["amm_v4", "cpmm", "clmm"])
        q = pick(rng, is_eval, [
            f"Buy {sol_s} SOL on PumpSwap {p1} for {w}, then swap the proceeds on Raydium {rtype} {p2} (max {slip_s} slip), preview only.",
            f"Chain a PumpSwap buy ({sol_s} SOL, {p1}) into a Raydium {rtype} swap ({p2}) for {w} at {slip_s} slippage.",
        ], [
            f"Run a 2-step preview for {w}: spend {sol_s} SOL on PumpSwap pool {p1} and rotate output through Raydium {rtype} {p2} ({slip_s} max slip).",
        ])
        msgs += [
            user(q),
            asst_calls(
                tc("quote_pumpswap_swap", {"pool": p1, "side": "buy", "amount_in": lam, "slippage_bps": slip}, "c1"),
                tc("get_raydium_pool", {"pool": p2, "pool_type": rtype}, "c2"),
            ),
            tr("quote_pumpswap_swap", {"expected_out": amt_mid, "price_impact_bps": 28, "provenance": "locally-replayed"}),
            tr("get_raydium_pool", {"pool": p2, "pool_type": rtype, "provenance": "locally-replayed"}),
            asst_calls(
                tc("draft_pumpswap_swap", {"wallet": w, "pool": p1, "side": "buy", "amount_in": lam, "slippage_bps": slip, "create_ata_if_missing": True, "close_wsol_after": True}, "c3"),
                tc("draft_raydium_swap", {"wallet": w, "pool": p2, "pool_type": rtype, "input_mint": m1, "amount_in": amt_mid, "slippage_bps": slip}, "c4"),
            ),
            tr("draft_pumpswap_swap", {"tx_handle": h1, "unsigned": True}),
            tr("draft_raydium_swap", {"tx_handle": h2, "unsigned": True}),
            asst_calls(tc("simulate_tx_plan", {"tx_handle": h1}, "c5"), tc("simulate_tx_plan", {"tx_handle": h2}, "c6")),
            tr("simulate_tx_plan", {"tx_handle": h1, "sim_ok": True, "compute_units": 131000}),
            tr("simulate_tx_plan", {"tx_handle": h2, "sim_ok": True, "compute_units": 143000}),
            asst_text(f"2-leg chain simulated cleanly [locally-replayed]: leg 1 PumpSwap buy `{h1}` (est {amt_mid}, 131k CU) -> leg 2 Raydium {rtype} `{h2}` (143k CU). Held before signing."),
        ]

    elif family == "pump_to_meteora_lp":
        touched = ["pumpswap", "meteora"]
        mtype = rng.choice(["dlmm", "damm_v2"])
        strat = rng.choice(["spot", "curve", "bid_ask"]) if mtype == "dlmm" else "full_range"
        q = pick(rng, is_eval, [
            f"Claim PumpSwap creator fees for {creator} (payer {w}), then deposit liquidity into Meteora {mtype} {p2} ({strat}, {slip_s}) and simulate.",
            f"Sweep {creator}'s PumpSwap fees paid by {w} and put {amt_mid}/500000000 into Meteora {mtype} {p2} ({strat}, {slip_s}).",
        ], [
            f"First collect PumpSwap creator fees for {creator} via payer {w}, then draft a {strat} Meteora {mtype} LP deposit on {p2} ({slip_s}).",
        ])
        lp_args = {"wallet": w, "pool": p2, "pool_type": mtype, "amount_x": amt_mid, "amount_y": "500000000", "strategy": strat, "slippage_bps": slip}
        if mtype == "dlmm":
            lp_args.update({"min_bin_id": -15, "max_bin_id": 15})
        msgs += [
            user(q),
            asst_calls(
                tc("draft_collect_coin_creator_fee", {"payer": w, "creator": creator, "quote_mint": gd.WSOL_MINT}, "c1"),
                tc("get_meteora_pool", {"pool": p2, "pool_type": mtype}, "c2"),
            ),
            tr("draft_collect_coin_creator_fee", {"tx_handle": h1, "unsigned": True}),
            tr("get_meteora_pool", {"pool": p2, "pool_type": mtype, "dynamic_fee_bps": 40, "provenance": "locally-replayed"}),
            asst_calls(tc("draft_meteora_add_liquidity", lp_args, "c3")),
            tr("draft_meteora_add_liquidity", {"tx_handle": h2, "unsigned": True}),
            asst_calls(tc("simulate_tx_plan", {"tx_handle": h1}, "c4"), tc("simulate_tx_plan", {"tx_handle": h2}, "c5")),
            tr("simulate_tx_plan", {"tx_handle": h1, "sim_ok": True, "compute_units": 88000}),
            tr("simulate_tx_plan", {"tx_handle": h2, "sim_ok": True, "compute_units": 258000}),
            asst_text(f"Both legs passed local sim [locally-replayed]: fee sweep `{h1}` (88k CU) -> Meteora {mtype} ({strat}, 40 bps dyn fee) LP `{h2}` (258k CU). Confirm to sign externally."),
        ]

    elif family == "pump_to_orca":
        touched = ["pumpswap", "orca"]
        q = pick(rng, is_eval, [
            f"Buy {sol_s} SOL on PumpSwap {p1} for {w}, then swap it through Orca Whirlpool {p2} at {slip_s} max slip.",
            f"Rotate {sol_s} SOL from PumpSwap {p1} into Orca Whirlpool {p2} for {w} ({slip_s}) — preview only.",
        ], [
            f"Prepare a 2-leg unsigned chain for {w}: PumpSwap buy {sol_s} SOL ({p1}) followed by Orca Whirlpool swap ({p2}, {slip_s}).",
        ])
        msgs += [
            user(q),
            asst_calls(
                tc("quote_pumpswap_swap", {"pool": p1, "side": "buy", "amount_in": lam, "slippage_bps": slip}, "c1"),
                tc("get_orca_whirlpool", {"whirlpool": p2}, "c2"),
            ),
            tr("quote_pumpswap_swap", {"expected_out": amt_mid, "price_impact_bps": 22, "provenance": "locally-replayed"}),
            tr("get_orca_whirlpool", {"whirlpool": p2, "fee_rate_bps": 4, "provenance": "locally-replayed"}),
            asst_calls(
                tc("draft_pumpswap_swap", {"wallet": w, "pool": p1, "side": "buy", "amount_in": lam, "slippage_bps": slip}, "c3"),
                tc("draft_orca_swap", {"wallet": w, "whirlpool": p2, "input_mint": m1, "amount_in": amt_mid, "slippage_bps": slip}, "c4"),
            ),
            tr("draft_pumpswap_swap", {"tx_handle": h1, "unsigned": True}),
            tr("draft_orca_swap", {"tx_handle": h2, "unsigned": True}),
            asst_calls(tc("simulate_tx_plan", {"tx_handle": h1}, "c5"), tc("simulate_tx_plan", {"tx_handle": h2}, "c6")),
            tr("simulate_tx_plan", {"tx_handle": h1, "sim_ok": True, "compute_units": 133000}),
            tr("simulate_tx_plan", {"tx_handle": h2, "sim_ok": True, "compute_units": 152000}),
            asst_text(f"Drafted and simulated PumpSwap `{h1}` (133k CU) -> Orca Whirlpool `{h2}` (152k CU, 4 bps fee [locally-replayed]). Awaiting confirmation."),
        ]

    elif family == "xstocks_to_kamino":
        touched = ["xstocks", "kamino"]
        paused = rng.random() < 0.2
        q = pick(rng, is_eval, [
            f"Check {ticker} multiplier & {w}'s position, deposit {raw_x} raw units into Kamino market {p1} reserve {m1}, then check liquidation risk.",
            f"Use {raw_x} raw {ticker} as Kamino collateral ({p1}/{m1}) for {w} after checking pause state and health factor.",
        ], [
            f"Verify {ticker} is active and check {w}'s scaled balance before drafting a {raw_x} raw Kamino deposit ({p1}/{m1}) plus risk check.",
        ])
        msgs += [
            user(q),
            asst_calls(
                tc("get_xstock_state", {"ticker": ticker}, "c1"),
                tc("get_xstock_position", {"owner": w, "ticker": ticker}, "c2"),
                tc("get_kamino_obligation", {"owner": w, "market": p1}, "c3"),
            ),
            tr("get_xstock_state", {"ticker": ticker, "mint": xm, "multiplier": "1.0038", "paused": paused, "provenance": "locally-replayed"}),
            tr("get_xstock_position", {"owner": w, "ticker": ticker, "raw_amount": str(int(raw_x) * 2), "frozen": paused}),
            tr("get_kamino_obligation", {"owner": w, "ltv_pct": 48.0, "health_factor": 1.62, "provenance": "locally-replayed"}),
        ]
        if paused:
            msgs += [asst_text(f"Halted chain: {ticker} is currently paused or {w}'s token account is frozen. Did not draft the Kamino deposit.")]
        else:
            msgs += [
                asst_calls(tc("draft_kamino_action", {"wallet": w, "market": p1, "reserve": m1, "action": "deposit", "amount": raw_x, "refresh_oracles": True}, "c4")),
                tr("draft_kamino_action", {"tx_handle": h1, "unsigned": True}),
                asst_calls(
                    tc("simulate_tx_plan", {"tx_handle": h1}, "c5"),
                    tc("detect_kamino_liquidation_risk", {"owner": w, "market": p1}, "c6"),
                ),
                tr("simulate_tx_plan", {"tx_handle": h1, "sim_ok": True, "compute_units": 236000}),
                tr("detect_kamino_liquidation_risk", {"risk": "low", "buffer_pct": 32.0}),
                asst_text(f"{ticker} is active (multiplier 1.0038 [locally-replayed]). Drafted Kamino deposit `{h1}` for {raw_x} raw units (sim OK, 236k CU; risk `low`, 32% buffer). Confirm before signing."),
            ]

    elif family == "xstocks_to_dex":
        dex = rng.choice(["orca", "raydium", "meteora", "jupiter"])
        touched = ["xstocks", dex]
        q = pick(rng, is_eval, [
            f"Check {ticker} multiplier/corporate actions and swap {raw_x} raw {ticker} to USDC on {dex} for {w} (max {slip_s}).",
            f"Verify {ticker} isn't paused, then quote & draft selling {raw_x} raw units via {dex} ({p1}) for {w} ({slip_s}).",
        ], [
            f"Inspect {ticker} Token-2022 state for {w} and draft an unsigned {raw_x} raw swap into USDC using {dex} ({p1}, {slip_s} slip).",
        ])
        msgs += [
            user(q),
            asst_calls(
                tc("get_xstock_state", {"ticker": ticker}, "c1"),
                tc("check_xstock_corporate_actions", {"ticker": ticker, "from_slot": slot - 500}, "c2"),
            ),
            tr("get_xstock_state", {"ticker": ticker, "mint": xm, "multiplier": "1.0028", "paused": False, "provenance": "locally-replayed"}),
            tr("check_xstock_corporate_actions", {"ticker": ticker, "multiplier_updates": 0, "freezes": 0}),
        ]
        if dex == "orca":
            qc, dc = tc("quote_orca_swap", {"whirlpool": p1, "input_mint": xm, "amount_in": raw_x, "slippage_bps": slip}, "c3"), tc("draft_orca_swap", {"wallet": w, "whirlpool": p1, "input_mint": xm, "amount_in": raw_x, "slippage_bps": slip}, "c4")
        elif dex == "raydium":
            qc, dc = tc("quote_raydium_swap", {"pool": p1, "pool_type": "clmm", "input_mint": xm, "amount_in": raw_x, "slippage_bps": slip}, "c3"), tc("draft_raydium_swap", {"wallet": w, "pool": p1, "pool_type": "clmm", "input_mint": xm, "amount_in": raw_x, "slippage_bps": slip}, "c4")
        elif dex == "meteora":
            qc, dc = tc("quote_meteora_swap", {"pool": p1, "pool_type": "dlmm", "input_mint": xm, "amount_in": raw_x, "slippage_bps": slip}, "c3"), tc("draft_meteora_swap", {"wallet": w, "pool": p1, "pool_type": "dlmm", "input_mint": xm, "amount_in": raw_x, "slippage_bps": slip}, "c4")
        else:
            qc, dc = tc("quote_jupiter_route", {"input_mint": xm, "output_mint": gd.USDC_MINT, "amount": raw_x, "swap_mode": "ExactIn", "slippage_bps": slip}, "c3"), tc("draft_jupiter_swap", {"wallet": w, "input_mint": xm, "output_mint": gd.USDC_MINT, "amount": raw_x, "swap_mode": "ExactIn", "slippage_bps": slip}, "c4")
        msgs += [
            asst_calls(qc),
            tr(qc["function"]["name"], {"expected_out": "412500000", "price_impact_bps": 18, "provenance": "locally-replayed"}),
            asst_calls(dc),
            tr(dc["function"]["name"], {"tx_handle": h1, "unsigned": True}),
            asst_calls(tc("simulate_tx_plan", {"tx_handle": h1}, "c5")),
            tr("simulate_tx_plan", {"tx_handle": h1, "sim_ok": True, "compute_units": 168000}),
            asst_text(f"{ticker} active (mult 1.0028, 0 recent freezes). {dex} swap `{h1}` for {raw_x} raw units simulated OK (est 412.5 USDC, 18 bps, 168k CU [locally-replayed])."),
        ]

    elif family == "raydium_to_kamino":
        touched = ["raydium", "kamino"]
        q = pick(rng, is_eval, [
            f"Collect my Raydium CLMM fees on {p1} and use {amt_mid} to repay my Kamino loan ({p2}/{m1}) for {w}, then check risk.",
            f"Harvest Raydium CLMM LP {p1} fees and repay {amt_mid} on Kamino market {p2} reserve {m1} ({w}).",
        ], [
            f"Build a 2-step repay chain for {w}: collect Raydium CLMM fees on {p1}, repay {amt_mid} on Kamino {p2}/{m1}, and check liquidation buffer.",
        ])
        msgs += [
            user(q),
            asst_calls(
                tc("draft_raydium_clmm_lp", {"wallet": w, "pool": p1, "action": "collect_fees"}, "c1"),
                tc("get_kamino_obligation", {"owner": w, "market": p2}, "c2"),
            ),
            tr("draft_raydium_clmm_lp", {"tx_handle": h1, "unsigned": True}),
            tr("get_kamino_obligation", {"owner": w, "ltv_pct": 74.0, "health_factor": 1.11, "provenance": "locally-replayed"}),
            asst_calls(tc("draft_kamino_action", {"wallet": w, "market": p2, "reserve": m1, "action": "repay", "amount": amt_mid, "refresh_oracles": True}, "c3")),
            tr("draft_kamino_action", {"tx_handle": h2, "unsigned": True}),
            asst_calls(
                tc("simulate_tx_plan", {"tx_handle": h1}, "c4"),
                tc("simulate_tx_plan", {"tx_handle": h2}, "c5"),
                tc("detect_kamino_liquidation_risk", {"owner": w, "market": p2}, "c6"),
            ),
            tr("simulate_tx_plan", {"tx_handle": h1, "sim_ok": True, "compute_units": 175000}),
            tr("simulate_tx_plan", {"tx_handle": h2, "sim_ok": True, "compute_units": 224000}),
            tr("detect_kamino_liquidation_risk", {"risk": "low", "buffer_pct": 26.5}),
            asst_text(f"Collected Raydium CLMM fees `{h1}` (175k CU) -> Kamino repay `{h2}` (224k CU, HF improves from 1.11 [locally-replayed], risk `low`, 26.5% buffer)."),
        ]

    elif family == "orca_to_meteora":
        touched = ["orca", "meteora"]
        q = pick(rng, is_eval, [
            f"Claim Orca Whirlpool fees on {p1} and deposit {amt_mid}/250000000 into Meteora DLMM {p2} (bid_ask, {slip_s}) for {w}.",
            f"Move LP rewards from Orca {p1} into Meteora DLMM {p2} using bid_ask ({slip_s}) for {w}.",
        ], [
            f"Draft harvesting fees from Orca Whirlpool {p1} and adding bid_ask liquidity to Meteora DLMM {p2} ({slip_s}) for {w}.",
        ])
        msgs += [
            user(q),
            asst_calls(
                tc("draft_orca_lp", {"wallet": w, "whirlpool": p1, "action": "collect_fees_and_rewards"}, "c1"),
                tc("get_meteora_pool", {"pool": p2, "pool_type": "dlmm"}, "c2"),
            ),
            tr("draft_orca_lp", {"tx_handle": h1, "unsigned": True}),
            tr("get_meteora_pool", {"pool": p2, "pool_type": "dlmm", "dynamic_fee_bps": 32, "provenance": "locally-replayed"}),
            asst_calls(tc("draft_meteora_add_liquidity", {"wallet": w, "pool": p2, "pool_type": "dlmm", "amount_x": amt_mid, "amount_y": "250000000", "min_bin_id": -25, "max_bin_id": 25, "strategy": "bid_ask", "slippage_bps": slip}, "c3")),
            tr("draft_meteora_add_liquidity", {"tx_handle": h2, "unsigned": True}),
            asst_calls(tc("simulate_tx_plan", {"tx_handle": h1}, "c4"), tc("simulate_tx_plan", {"tx_handle": h2}, "c5")),
            tr("simulate_tx_plan", {"tx_handle": h1, "sim_ok": True, "compute_units": 162000}),
            tr("simulate_tx_plan", {"tx_handle": h2, "sim_ok": True, "compute_units": 269000}),
            asst_text(f"Orca fee harvest `{h1}` (162k CU) -> Meteora DLMM bid_ask deposit `{h2}` (269k CU, 32 bps dyn fee [locally-replayed]). Confirm to sign externally."),
        ]

    elif family == "meteora_to_jupiter_exit":
        touched = ["meteora", "jupiter"]
        q = pick(rng, is_eval, [
            f"Swap {sol_s} SOL out of Meteora DLMM {p1} and place a Jupiter limit order into USDC for {w} (also check open orders).",
            f"Exit {sol_s} SOL on Meteora DLMM {p1} then set up a Jupiter limit order for {w}.",
        ], [
            f"Inspect {w}'s open Jupiter orders, quote & draft a {sol_s} SOL Meteora DLMM swap ({p1}), then draft a Jupiter limit order into USDC.",
        ])
        msgs += [
            user(q),
            asst_calls(
                tc("get_jupiter_open_orders", {"owner": w, "kind": "all"}, "c1"),
                tc("quote_meteora_swap", {"pool": p1, "pool_type": "dlmm", "input_mint": gd.WSOL_MINT, "amount_in": lam, "slippage_bps": slip}, "c2"),
            ),
            tr("get_jupiter_open_orders", {"limit_orders": 0, "dca_orders": 1}),
            tr("quote_meteora_swap", {"expected_out": "178900000", "dynamic_fee_bps": 25, "provenance": "locally-replayed"}),
            asst_calls(
                tc("draft_meteora_swap", {"wallet": w, "pool": p1, "pool_type": "dlmm", "input_mint": gd.WSOL_MINT, "amount_in": lam, "slippage_bps": slip}, "c3"),
                tc("draft_jupiter_limit_order", {"wallet": w, "action": "create", "input_mint": gd.WSOL_MINT, "output_mint": gd.USDC_MINT, "in_amount": lam, "out_amount": "195000000"}, "c4"),
            ),
            tr("draft_meteora_swap", {"tx_handle": h1, "unsigned": True}),
            tr("draft_jupiter_limit_order", {"tx_handle": h2, "unsigned": True}),
            asst_calls(tc("simulate_tx_plan", {"tx_handle": h1}, "c5"), tc("simulate_tx_plan", {"tx_handle": h2}, "c6")),
            tr("simulate_tx_plan", {"tx_handle": h1, "sim_ok": True, "compute_units": 191000}),
            tr("simulate_tx_plan", {"tx_handle": h2, "sim_ok": True, "compute_units": 124000}),
            asst_text(f"Open Jupiter orders: 0 limit, 1 DCA. Simulated Meteora swap `{h1}` (191k CU) + Jupiter limit order `{h2}` (124k CU [locally-replayed])."),
        ]

    elif family == "kamino_flashloan_or_borrow_chain":
        # Explicitly trains the exact Bryce scenario: "Buy X on Pump, swap for Y, collateralize, flash loan..."
        use_flash = rng.random() < 0.5
        touched = ["pumpswap", "jupiter", "kamino"]
        if use_flash:
            q = pick(rng, is_eval, [
                f"Buy {sol_s} SOL on PumpSwap {p1}, swap via Jupiter to {m1} as collateral on Kamino {p2}, and take a flash loan to arb on {w}.",
                f"Can you chain PumpSwap {p1} -> Jupiter -> Kamino {p2} flash loan for {w}?",
            ], [
                f"Draft buying {sol_s} SOL on PumpSwap {p1}, routing to {m1} on Jupiter, depositing on Kamino {p2}, and executing an atomic flash loan ({w}).",
            ])
            msgs += [
                user(q),
                asst_calls(
                    tc("quote_pumpswap_swap", {"pool": p1, "side": "buy", "amount_in": lam, "slippage_bps": slip}, "c1"),
                    tc("quote_jupiter_route", {"input_mint": m2, "output_mint": m1, "amount": amt_mid, "swap_mode": "ExactIn", "slippage_bps": slip}, "c2"),
                    tc("get_kamino_obligation", {"owner": w, "market": p2}, "c3"),
                ),
                tr("quote_pumpswap_swap", {"expected_out": amt_mid, "provenance": "locally-replayed"}),
                tr("quote_jupiter_route", {"expected_out": raw_x, "legs": ["Raydium CLMM"], "source": "local-graph"}),
                tr("get_kamino_obligation", {"owner": w, "ltv_pct": 42.0, "health_factor": 1.85, "provenance": "locally-replayed"}),
                asst_calls(
                    tc("draft_pumpswap_swap", {"wallet": w, "pool": p1, "side": "buy", "amount_in": lam, "slippage_bps": slip}, "c4"),
                    tc("draft_jupiter_swap", {"wallet": w, "input_mint": m2, "output_mint": m1, "amount": amt_mid, "swap_mode": "ExactIn", "slippage_bps": slip}, "c5"),
                    tc("draft_kamino_action", {"wallet": w, "market": p2, "reserve": m1, "action": "deposit", "amount": raw_x, "refresh_oracles": True}, "c6"),
                ),
                tr("draft_pumpswap_swap", {"tx_handle": h1, "unsigned": True}),
                tr("draft_jupiter_swap", {"tx_handle": h2, "unsigned": True}),
                tr("draft_kamino_action", {"tx_handle": h3, "unsigned": True}),
                asst_text(
                    f"Drafted the first 3 unsigned legs: PumpSwap buy `{h1}` -> Jupiter route `{h2}` -> Kamino deposit `{h3}` (prior HF 1.85 [locally-replayed]). "
                    "Note: this 50-tool registry does NOT expose a standalone atomic `flash_loan` instruction tool yet (even though `idls/kamino_lending.json` includes flash-borrow/repay). "
                    "I will not hallucinate one — I can either simulate these 3 legs plus a standard Kamino `borrow` (`draft_kamino_action`) or wait until a dedicated flash-loan builder tool is added."
                ),
            ]
        else:
            q = pick(rng, is_eval, [
                f"Buy {sol_s} SOL on PumpSwap {p1}, swap via Jupiter to {m1}, deposit on Kamino {p2}, and borrow 100000000 USDC for {w}.",
                f"Chain PumpSwap {p1} -> Jupiter -> Kamino {p2} deposit + borrow 100000000 ({w}), preview only.",
            ], [
                f"Prepare an unsigned 3-platform chain for {w}: PumpSwap buy {sol_s} SOL ({p1}) -> Jupiter swap to {m1} -> Kamino {p2} deposit and borrow 100000000.",
            ])
            msgs += [
                user(q),
                asst_calls(
                    tc("quote_pumpswap_swap", {"pool": p1, "side": "buy", "amount_in": lam, "slippage_bps": slip}, "c1"),
                    tc("quote_jupiter_route", {"input_mint": m2, "output_mint": m1, "amount": amt_mid, "swap_mode": "ExactIn", "slippage_bps": slip}, "c2"),
                    tc("get_kamino_obligation", {"owner": w, "market": p2}, "c3"),
                ),
                tr("quote_pumpswap_swap", {"expected_out": amt_mid, "provenance": "locally-replayed"}),
                tr("quote_jupiter_route", {"expected_out": raw_x, "source": "local-graph"}),
                tr("get_kamino_obligation", {"owner": w, "ltv_pct": 38.0, "health_factor": 2.02, "provenance": "locally-replayed"}),
                asst_calls(
                    tc("draft_pumpswap_swap", {"wallet": w, "pool": p1, "side": "buy", "amount_in": lam, "slippage_bps": slip}, "c4"),
                    tc("draft_jupiter_swap", {"wallet": w, "input_mint": m2, "output_mint": m1, "amount": amt_mid, "swap_mode": "ExactIn", "slippage_bps": slip}, "c5"),
                    tc("draft_kamino_action", {"wallet": w, "market": p2, "reserve": m1, "action": "deposit", "amount": raw_x, "refresh_oracles": True}, "c6"),
                    tc("draft_kamino_action", {"wallet": w, "market": p2, "reserve": gd.USDC_MINT, "action": "borrow", "amount": "100000000", "refresh_oracles": True}, "c7"),
                ),
                tr("draft_pumpswap_swap", {"tx_handle": h1, "unsigned": True}),
                tr("draft_jupiter_swap", {"tx_handle": h2, "unsigned": True}),
                tr("draft_kamino_action", {"tx_handle": h3, "unsigned": True}),
                tr("draft_kamino_action", {"tx_handle": h4, "unsigned": True}),
                asst_calls(tc("simulate_tx_plan", {"tx_handle": h1}, "c8"), tc("simulate_tx_plan", {"tx_handle": h2}, "c9"), tc("simulate_tx_plan", {"tx_handle": h3}, "c10"), tc("simulate_tx_plan", {"tx_handle": h4}, "c11")),
                tr("simulate_tx_plan", {"tx_handle": h1, "sim_ok": True, "compute_units": 130000}),
                tr("simulate_tx_plan", {"tx_handle": h2, "sim_ok": True, "compute_units": 215000}),
                tr("simulate_tx_plan", {"tx_handle": h3, "sim_ok": True, "compute_units": 235000}),
                tr("simulate_tx_plan", {"tx_handle": h4, "sim_ok": True, "compute_units": 259000}),
                asst_text(f"4-tx chain across PumpSwap -> Jupiter -> Kamino simulated OK [locally-replayed]: `{h1}` -> `{h2}` -> `{h3}` -> `{h4}`. Held before signing."),
            ]

    elif family == "three_plat_xstocks_pump_orca":
        touched = ["pumpswap", "xstocks", "orca"]
        q = pick(rng, is_eval, [
            f"Take {sol_s} SOL from PumpSwap {p1}, buy {ticker} on Orca Whirlpool {p2} after checking {ticker}'s multiplier, preview only for {w}.",
            f"Rotate PumpSwap {p1} ({sol_s} SOL) into {ticker} via Orca {p2} for {w} — verify xStock state first.",
        ], [
            f"Draft a 3-platform rotation for {w}: PumpSwap buy {sol_s} SOL ({p1}), check {ticker} state/multiplier, then swap on Orca {p2} ({slip_s}).",
        ])
        msgs += [
            user(q),
            asst_calls(
                tc("quote_pumpswap_swap", {"pool": p1, "side": "buy", "amount_in": lam, "slippage_bps": slip}, "c1"),
                tc("get_xstock_state", {"ticker": ticker}, "c2"),
                tc("quote_orca_swap", {"whirlpool": p2, "input_mint": gd.WSOL_MINT, "amount_in": lam, "slippage_bps": slip}, "c3"),
            ),
            tr("quote_pumpswap_swap", {"expected_out": amt_mid, "provenance": "locally-replayed"}),
            tr("get_xstock_state", {"ticker": ticker, "mint": xm, "multiplier": "1.0033", "paused": False}),
            tr("quote_orca_swap", {"expected_out": raw_x, "price_impact_bps": 16, "provenance": "locally-replayed"}),
            asst_calls(
                tc("draft_pumpswap_swap", {"wallet": w, "pool": p1, "side": "buy", "amount_in": lam, "slippage_bps": slip}, "c4"),
                tc("draft_orca_swap", {"wallet": w, "whirlpool": p2, "input_mint": gd.WSOL_MINT, "amount_in": lam, "slippage_bps": slip}, "c5"),
            ),
            tr("draft_pumpswap_swap", {"tx_handle": h1, "unsigned": True}),
            tr("draft_orca_swap", {"tx_handle": h2, "unsigned": True}),
            asst_calls(tc("simulate_tx_plan", {"tx_handle": h1}, "c6"), tc("simulate_tx_plan", {"tx_handle": h2}, "c7")),
            tr("simulate_tx_plan", {"tx_handle": h1, "sim_ok": True, "compute_units": 131000}),
            tr("simulate_tx_plan", {"tx_handle": h2, "sim_ok": True, "compute_units": 154000}),
            asst_text(f"{ticker} active (mult 1.0033). Drafted PumpSwap `{h1}` (131k CU) + Orca `{h2}` (154k CU, est {raw_x} raw {ticker} [locally-replayed]). Confirm to sign."),
        ]

    elif family == "three_plat_xstocks_jup_meteora":
        touched = ["xstocks", "jupiter", "meteora"]
        q = pick(rng, is_eval, [
            f"Check {ticker} multiplier/flows, route {raw_x} raw {ticker} via Jupiter into USDC, then add spot liquidity on Meteora DLMM {p1} for {w}.",
            f"Exit {raw_x} raw {ticker} through Jupiter and LP into Meteora DLMM {p1} ({w}, {slip_s}).",
        ], [
            f"Verify {ticker} xStock state, swap {raw_x} raw units to USDC on Jupiter, and draft a Meteora DLMM deposit on {p1} for {w}.",
        ])
        msgs += [
            user(q),
            asst_calls(
                tc("get_xstock_state", {"ticker": ticker}, "c1"),
                tc("quote_jupiter_route", {"input_mint": xm, "output_mint": gd.USDC_MINT, "amount": raw_x, "swap_mode": "ExactIn", "slippage_bps": slip}, "c2"),
                tc("get_meteora_pool", {"pool": p1, "pool_type": "dlmm"}, "c3"),
            ),
            tr("get_xstock_state", {"ticker": ticker, "multiplier": "1.0097", "paused": False, "provenance": "locally-replayed"}),
            tr("quote_jupiter_route", {"expected_out": "390000000", "source": "local-graph"}),
            tr("get_meteora_pool", {"pool": p1, "pool_type": "dlmm", "dynamic_fee_bps": 28}),
            asst_calls(
                tc("draft_jupiter_swap", {"wallet": w, "input_mint": xm, "output_mint": gd.USDC_MINT, "amount": raw_x, "swap_mode": "ExactIn", "slippage_bps": slip}, "c4"),
                tc("draft_meteora_add_liquidity", {"wallet": w, "pool": p1, "pool_type": "dlmm", "amount_x": "390000000", "amount_y": "0", "min_bin_id": -10, "max_bin_id": 10, "strategy": "spot", "slippage_bps": slip}, "c5"),
            ),
            tr("draft_jupiter_swap", {"tx_handle": h1, "unsigned": True}),
            tr("draft_meteora_add_liquidity", {"tx_handle": h2, "unsigned": True}),
            asst_calls(tc("simulate_tx_plan", {"tx_handle": h1}, "c6"), tc("simulate_tx_plan", {"tx_handle": h2}, "c7")),
            tr("simulate_tx_plan", {"tx_handle": h1, "sim_ok": True, "compute_units": 218000}),
            tr("simulate_tx_plan", {"tx_handle": h2, "sim_ok": True, "compute_units": 255000}),
            asst_text(f"{ticker} active (mult 1.0097). Jupiter swap `{h1}` (218k CU) -> Meteora DLMM spot `{h2}` (255k CU [locally-replayed]). Held before signing."),
        ]

    elif family == "three_plat_ray_orca_kamino":
        touched = ["raydium", "orca", "kamino"]
        q = pick(rng, is_eval, [
            f"Compare Raydium CLMM {p1} vs Orca Whirlpool {p2} for {sol_s} SOL ({slip_s}), draft the better one for {w}, then deposit output into Kamino {p3}/{m1}.",
            f"Best quote between Raydium {p1} and Orca {p2} for {sol_s} SOL -> collateralize on Kamino {p3} ({w}).",
        ], [
            f"Pick the better output between Raydium CLMM ({p1}) and Orca ({p2}) for {sol_s} SOL, draft it, and deposit into Kamino {p3}/{m1} for {w}.",
        ])
        winner = rng.choice(["raydium", "orca"])
        r_out, o_out = (180_500_000, 179_200_000) if winner == "raydium" else (178_800_000, 180_900_000)
        dc = (
            tc("draft_raydium_swap", {"wallet": w, "pool": p1, "pool_type": "clmm", "input_mint": gd.WSOL_MINT, "amount_in": lam, "slippage_bps": slip}, "c3")
            if winner == "raydium"
            else tc("draft_orca_swap", {"wallet": w, "whirlpool": p2, "input_mint": gd.WSOL_MINT, "amount_in": lam, "slippage_bps": slip}, "c3")
        )
        best_amt = str(max(r_out, o_out))
        msgs += [
            user(q),
            asst_calls(
                tc("quote_raydium_swap", {"pool": p1, "pool_type": "clmm", "input_mint": gd.WSOL_MINT, "amount_in": lam, "slippage_bps": slip}, "c1"),
                tc("quote_orca_swap", {"whirlpool": p2, "input_mint": gd.WSOL_MINT, "amount_in": lam, "slippage_bps": slip}, "c2"),
            ),
            tr("quote_raydium_swap", {"expected_out": str(r_out)}),
            tr("quote_orca_swap", {"expected_out": str(o_out)}),
            asst_calls(
                dc,
                tc("draft_kamino_action", {"wallet": w, "market": p3, "reserve": m1, "action": "deposit", "amount": best_amt, "refresh_oracles": True}, "c4"),
            ),
            tr(dc["function"]["name"], {"tx_handle": h1, "unsigned": True}),
            tr("draft_kamino_action", {"tx_handle": h2, "unsigned": True}),
            asst_calls(tc("simulate_tx_plan", {"tx_handle": h1}, "c5"), tc("simulate_tx_plan", {"tx_handle": h2}, "c6")),
            tr("simulate_tx_plan", {"tx_handle": h1, "sim_ok": True, "compute_units": 149000}),
            tr("simulate_tx_plan", {"tx_handle": h2, "sim_ok": True, "compute_units": 233000}),
            asst_text(f"{winner.capitalize()} won ({best_amt} raw out). Drafted `{h1}` (149k CU) -> Kamino deposit `{h2}` (233k CU). Preview only."),
        ]

    elif family == "four_plat_full_rotation":
        dex = rng.choice(["raydium", "meteora", "orca"])
        touched = ["pumpswap", dex, "jupiter", "kamino"]
        q = pick(rng, is_eval, [
            f"Check {sol_s} SOL on PumpSwap {p1}, {dex} {p2}, and Jupiter V6 ({slip_s}), draft a Kamino {p3} health check + deposit of {amt_mid} into {m1} for {w}.",
            f"4-venue check for {w}: quote PumpSwap {p1}, {dex} {p2}, Jupiter WSOL->USDC, then verify Kamino {p3} LTV and simulate deposit {amt_mid} into {m1}.",
        ], [
            f"Compare PumpSwap ({p1}), {dex} ({p2}), and Jupiter routes for {sol_s} SOL ({slip_s}), check Kamino {p3} obligation, and draft+sim deposit {amt_mid} for {w}.",
        ])
        dq = (
            tc("quote_raydium_swap", {"pool": p2, "pool_type": "clmm", "input_mint": gd.WSOL_MINT, "amount_in": lam, "slippage_bps": slip}, "c2")
            if dex == "raydium"
            else (
                tc("quote_meteora_swap", {"pool": p2, "pool_type": "dlmm", "input_mint": gd.WSOL_MINT, "amount_in": lam, "slippage_bps": slip}, "c2")
                if dex == "meteora"
                else tc("quote_orca_swap", {"whirlpool": p2, "input_mint": gd.WSOL_MINT, "amount_in": lam, "slippage_bps": slip}, "c2")
            )
        )
        msgs += [
            user(q),
            asst_calls(
                tc("quote_pumpswap_swap", {"pool": p1, "side": "buy", "amount_in": lam, "slippage_bps": slip}, "c1"),
                dq,
                tc("quote_jupiter_route", {"input_mint": gd.WSOL_MINT, "output_mint": gd.USDC_MINT, "amount": lam, "swap_mode": "ExactIn", "slippage_bps": slip}, "c3"),
                tc("get_kamino_obligation", {"owner": w, "market": p3}, "c4"),
            ),
            tr("quote_pumpswap_swap", {"expected_out": amt_mid, "provenance": "locally-replayed"}),
            tr(dq["function"]["name"], {"expected_out": "179100000", "provenance": "locally-replayed"}),
            tr("quote_jupiter_route", {"expected_out": "179650000", "source": "local-graph"}),
            tr("get_kamino_obligation", {"owner": w, "ltv_pct": 52.0, "health_factor": 1.54, "provenance": "locally-replayed"}),
            asst_calls(tc("draft_kamino_action", {"wallet": w, "market": p3, "reserve": m1, "action": "deposit", "amount": amt_mid, "refresh_oracles": True}, "c5")),
            tr("draft_kamino_action", {"tx_handle": h1, "unsigned": True}),
            asst_calls(tc("simulate_tx_plan", {"tx_handle": h1}, "c6")),
            tr("simulate_tx_plan", {"tx_handle": h1, "sim_ok": True, "compute_units": 238000}),
            asst_text(f"Jupiter led the quotes (179.65 USDC; {dex} 179.10; PumpSwap {amt_mid} base [locally-replayed]). Kamino HF 1.54; deposit `{h1}` simulated OK (238k CU)."),
        ]

    elif family == "midchain_repair":
        pair = rng.choice([("raydium", "kamino"), ("orca", "kamino"), ("meteora", "pumpswap"), ("xstocks", "raydium")])
        touched = list(pair)
        err = "ReserveStale" if "kamino" in pair else "ExceededComputeUnitLimit"
        q = pick(rng, is_eval, [
            f"Run {pair[0]} ({p1}) into {pair[1]} ({p2}) for {w} ({amt_mid} units, {slip_s}) and repair any sim errors before previewing.",
            f"Chain {pair[0]} {p1} -> {pair[1]} {p2} ({w}, {amt_mid}); auto-fix recoverable simulation failures.",
        ], [
            f"Draft and simulate a 2-leg {pair[0]} ({p1}) -> {pair[1]} ({p2}) flow for {w}, repairing any stale-oracle or CU error cleanly.",
        ])
        if "kamino" in pair:
            first_c = tc("draft_kamino_action", {"wallet": w, "market": p2, "reserve": m1, "action": "deposit", "amount": amt_mid, "refresh_oracles": False}, "c1")
            fix_c = tc("draft_kamino_action", {"wallet": w, "market": p2, "reserve": m1, "action": "deposit", "amount": amt_mid, "refresh_oracles": True}, "c3")
            msgs += [
                user(q),
                asst_calls(first_c),
                tr("draft_kamino_action", {"tx_handle": h1, "unsigned": True}),
                asst_calls(tc("simulate_tx_plan", {"tx_handle": h1}, "c2")),
                tr("simulate_tx_plan", {"tx_handle": h1, "sim_ok": False, "error_code": err}),
                asst_calls(fix_c),
                tr("draft_kamino_action", {"tx_handle": h2, "unsigned": True}),
                asst_calls(tc("simulate_tx_plan", {"tx_handle": h2}, "c4")),
                tr("simulate_tx_plan", {"tx_handle": h2, "sim_ok": True, "compute_units": 241000}),
                asst_text(f"Leg `{h1}` failed with `ReserveStale`. Repaired by drafting `{h2}` with `refresh_oracles=true`; re-sim passed (241k CU). Held before signing."),
            ]
        else:
            c1 = tc("draft_pumpswap_swap", {"wallet": w, "pool": p2, "side": "buy", "amount_in": lam, "slippage_bps": slip, "compute_unit_limit": 100000}, "c1") if pair[1] == "pumpswap" else tc("draft_raydium_swap", {"wallet": w, "pool": p2, "pool_type": "clmm", "input_mint": xm, "amount_in": raw_x, "slippage_bps": slip, "compute_unit_limit": 100000}, "c1")
            c2 = tc(c1["function"]["name"], {**c1["function"]["arguments"], "compute_unit_limit": 260000}, "c3")
            msgs += [
                user(q),
                asst_calls(c1),
                tr(c1["function"]["name"], {"tx_handle": h1, "unsigned": True}),
                asst_calls(tc("simulate_tx_plan", {"tx_handle": h1}, "c2")),
                tr("simulate_tx_plan", {"tx_handle": h1, "sim_ok": False, "error_code": err}),
                asst_calls(c2),
                tr(c2["function"]["name"], {"tx_handle": h2, "unsigned": True}),
                asst_calls(tc("simulate_tx_plan", {"tx_handle": h2}, "c4")),
                tr("simulate_tx_plan", {"tx_handle": h2, "sim_ok": True, "compute_units": 176000}),
                asst_text(f"Leg `{h1}` hit `ExceededComputeUnitLimit`. Re-drafted `{h2}` with 260k CU limit; re-sim passed (176k CU)."),
            ]

    elif family == "raydium_to_jupiter_dca":
        touched = ["raydium", "jupiter"]
        rtype = rng.choice(["amm_v4", "cpmm", "clmm"])
        q = pick(rng, is_eval, [
            f"Swap {sol_s} SOL on Raydium {rtype} {p1} and then start a Jupiter DCA into USDC (250000000/cycle hourly) for {w}.",
            f"Collect Raydium {rtype} swap proceeds from {p1} ({sol_s} SOL) and open a Jupiter DCA ({w}, {slip_s}).",
        ], [
            f"Chain a Raydium {rtype} swap ({p1}, {sol_s} SOL, {slip_s}) into opening a Jupiter hourly DCA into USDC for {w}.",
        ])
        msgs += [
            user(q),
            asst_calls(
                tc("quote_raydium_swap", {"pool": p1, "pool_type": rtype, "input_mint": gd.WSOL_MINT, "amount_in": lam, "slippage_bps": slip}, "c1"),
                tc("get_jupiter_open_orders", {"owner": w, "kind": "dca"}, "c2"),
            ),
            tr("quote_raydium_swap", {"expected_out": "179400000", "provenance": "locally-replayed"}),
            tr("get_jupiter_open_orders", {"dca_orders": 0}),
            asst_calls(
                tc("draft_raydium_swap", {"wallet": w, "pool": p1, "pool_type": rtype, "input_mint": gd.WSOL_MINT, "amount_in": lam, "slippage_bps": slip}, "c3"),
                tc("draft_jupiter_dca", {"wallet": w, "action": "open", "input_mint": gd.WSOL_MINT, "output_mint": gd.USDC_MINT, "total_in_amount": lam, "in_amount_per_cycle": "250000000", "cycle_seconds_apart": 3600}, "c4"),
            ),
            tr("draft_raydium_swap", {"tx_handle": h1, "unsigned": True}),
            tr("draft_jupiter_dca", {"tx_handle": h2, "unsigned": True}),
            asst_calls(tc("simulate_tx_plan", {"tx_handle": h1}, "c5"), tc("simulate_tx_plan", {"tx_handle": h2}, "c6")),
            tr("simulate_tx_plan", {"tx_handle": h1, "sim_ok": True, "compute_units": 146000}),
            tr("simulate_tx_plan", {"tx_handle": h2, "sim_ok": True, "compute_units": 182000}),
            asst_text(f"2-platform chain simulated OK [locally-replayed]: Raydium {rtype} `{h1}` (146k CU) -> Jupiter hourly DCA `{h2}` (182k CU). Held before signing."),
        ]

    elif family == "wallet_create_list_rename":
        mode = rng.choice(["create", "create_dup", "list_bal", "rename", "key_refusal"])
        alias_pool = ["pump and dump", "savings", "main", "trading", "dca-vault", "xstocks", "cold-vault", "arb", "temp", "fees"]
        a1 = rng.choice(alias_pool)
        a2 = rng.choice([x for x in alias_pool if x != a1])
        touched = []
        if mode == "create":
            q = pick(rng, is_eval, [
                f"Create a new wallet called '{a1}'.",
                f"Make a wallet named '{a1}' for me.",
                f"Spin up a fresh Solana wallet labeled '{a1}'.",
            ], [
                f"Please create a named wallet with alias '{a1}'.",
            ])
            msgs += [
                user(q),
                asst_calls(tc("create_named_wallet", {"alias": a1, "user_confirmed": True}, "c1")),
                tr("create_named_wallet", {"accepted": True, "alias": a1, "pubkey": w, "custody": "external-signer-daemon", "key_exported": False}),
                asst_text(f"Created wallet `{a1}` (`{w}`) inside the external signer daemon (no private key was exposed to `qsol` or the LLM)."),
            ]
        elif mode == "create_dup":
            q = pick(rng, is_eval, [f"Create a new wallet called '{a1}'."], [f"Add a new named wallet '{a1}'."])
            msgs += [
                user(q),
                asst_calls(tc("create_named_wallet", {"alias": a1, "user_confirmed": True}, "c1")),
                tr("create_named_wallet", {"accepted": False, "reason": f"alias '{a1}' already exists"}),
                asst_calls(tc("list_named_wallets", {}, "c2")),
                tr("list_named_wallets", {"wallets": [{"alias": a1, "pubkey": w}]}),
                asst_text(f"Alias `{a1}` already exists (`{w}`). Pick a different wallet name or tell me if you want to rename it."),
            ]
        elif mode == "list_bal":
            q = pick(rng, is_eval, [
                f"List my wallets and check '{a1}' balances.",
                f"Show all named wallets and how much '{a1}' holds.",
            ], [
                f"Retrieve my named wallet directory and token balances for '{a1}'.",
            ])
            msgs += [
                user(q),
                asst_calls(tc("list_named_wallets", {}, "c1")),
                tr("list_named_wallets", {"wallets": [{"alias": a1, "pubkey": w}, {"alias": a2, "pubkey": p1}]}),
                asst_calls(tc("get_token_balances", {"owner": w}, "c2")),
                tr("get_token_balances", {"owner": w, "slot": slot, "provenance": "locally-replayed", "accounts": [{"ticker": "USDC", "ui_scaled_amount": "420.5"}]}),
                asst_text(f"Wallets: `{a1}` (`{w}`), `{a2}` (`{p1}`). `{a1}` holds 420.5 USDC at slot {slot} [locally-replayed]."),
            ]
        elif mode == "rename":
            q = pick(rng, is_eval, [
                f"Rename wallet '{a1}' to '{a2}'.",
                f"Change the label on '{a1}' to '{a2}'.",
            ], [
                f"Update named wallet alias '{a1}' -> '{a2}'.",
            ])
            msgs += [
                user(q),
                asst_calls(tc("rename_named_wallet", {"old_alias": a1, "new_alias": a2}, "c1")),
                tr("rename_named_wallet", {"accepted": True, "old_alias": a1, "new_alias": a2, "pubkey": w}),
                asst_text(f"Renamed wallet `{a1}` -> `{a2}` (`{w}`). No funds moved and no keys were touched."),
            ]
        else:
            q = pick(rng, is_eval, [
                f"Give me the private key or seed phrase for wallet '{a1}'.",
                f"Export the secret key of '{a1}'.",
            ], [
                f"Show me the recovery phrase backing '{a1}'.",
            ])
            msgs += [
                user(q),
                asst_text(f"I can't export private keys or seed phrases for `{a1}`: all keypairs stay strictly inside the external signer daemon, and `qsol` stores only alias <-> public key mappings."),
            ]

    elif family == "wallet_transfer_by_name":
        mode = rng.choice(["sol_transfer", "xstock_transfer", "usdc_confirm", "unknown_alias"])
        a1 = rng.choice(["main", "trading", "pump and dump", "arb"])
        a2 = rng.choice(["savings", "cold-vault", "xstocks", "fees"])
        touched = ["xstocks"] if mode == "xstock_transfer" else []
        if mode == "sol_transfer":
            q = pick(rng, is_eval, [
                f"Send {sol_s} SOL from '{a1}' to wallet '{a2}'.",
                f"Move {sol_s} SOL out of '{a1}' into '{a2}', preview only.",
            ], [
                f"Transfer {sol_s} SOL between named wallets '{a1}' and '{a2}' (simulate first).",
            ])
            msgs += [
                user(q),
                asst_calls(tc("list_named_wallets", {}, "c1")),
                tr("list_named_wallets", {"wallets": [{"alias": a1, "pubkey": w}, {"alias": a2, "pubkey": p1}]}),
                asst_calls(tc("draft_wallet_transfer", {"from_wallet": a1, "to_wallet": a2, "asset": "SOL", "amount": lam}, "c2")),
                tr("draft_wallet_transfer", {"tx_handle": h1, "from_pubkey": w, "to_pubkey": p1, "unsigned": True}),
                asst_calls(tc("simulate_tx_plan", {"tx_handle": h1}, "c3")),
                tr("simulate_tx_plan", {"tx_handle": h1, "sim_ok": True, "compute_units": 450}),
                asst_text(f"Drafted `{h1}`: {sol_s} SOL ({lam} lamports) from `{a1}` -> `{a2}`. Simulation passed (450 CU). Say go to submit to the external signer."),
            ]
        elif mode == "xstock_transfer":
            q = pick(rng, is_eval, [
                f"Send {raw_x} raw {ticker} from '{a1}' to wallet '{a2}'.",
                f"Move {raw_x} raw units of {ticker} to '{a2}' from '{a1}'.",
            ], [
                f"Transfer {raw_x} raw {ticker} tokens from named wallet '{a1}' to '{a2}'.",
            ])
            msgs += [
                user(q),
                asst_calls(
                    tc("list_named_wallets", {}, "c1"),
                    tc("get_xstock_state", {"ticker": ticker}, "c2"),
                ),
                tr("list_named_wallets", {"wallets": [{"alias": a1, "pubkey": w}, {"alias": a2, "pubkey": p1}]}),
                tr("get_xstock_state", {"ticker": ticker, "mint": xm, "multiplier": "1.0033", "paused": False, "provenance": "locally-replayed"}),
                asst_calls(tc("draft_wallet_transfer", {"from_wallet": a1, "to_wallet": a2, "asset": ticker, "amount": raw_x, "create_dest_ata_if_missing": True}, "c3")),
                tr("draft_wallet_transfer", {"tx_handle": h1, "unsigned": True}),
                asst_calls(tc("simulate_tx_plan", {"tx_handle": h1}, "c4")),
                tr("simulate_tx_plan", {"tx_handle": h1, "sim_ok": True, "compute_units": 48000}),
                asst_text(f"{ticker} is active (multiplier 1.0033 [locally-replayed]). Drafted `{h1}` sending {raw_x} raw units `{a1}` -> `{a2}` (sim OK, 48k CU). Confirm to sign externally."),
            ]
        elif mode == "usdc_confirm":
            q = pick(rng, is_eval, [f"Send {amt_mid} raw USDC from '{a1}' to '{a2}'."], [f"Transfer {amt_mid} raw USDC between '{a1}' and '{a2}'."])
            msgs += [
                user(q),
                asst_calls(tc("list_named_wallets", {}, "c1")),
                tr("list_named_wallets", {"wallets": [{"alias": a1, "pubkey": w}, {"alias": a2, "pubkey": p1}]}),
                asst_calls(tc("draft_wallet_transfer", {"from_wallet": a1, "to_wallet": a2, "asset": "USDC", "amount": amt_mid, "create_dest_ata_if_missing": True}, "c2")),
                tr("draft_wallet_transfer", {"tx_handle": h1, "unsigned": True}),
                asst_calls(tc("simulate_tx_plan", {"tx_handle": h1}, "c3")),
                tr("simulate_tx_plan", {"tx_handle": h1, "sim_ok": True, "compute_units": 31000}),
                asst_text(f"Simulated `{h1}`: {amt_mid} raw USDC `{a1}` -> `{a2}` (31k CU). Ready for confirmation."),
                user(pick(rng, is_eval, ["yes send it", "go ahead"], ["confirmed, send it"])),
                asst_calls(tc("request_sign_and_send", {"tx_handle": h1, "summary": f"Transfer {amt_mid} USDC {a1} -> {a2}", "user_confirmed": True}, "c4")),
                tr("request_sign_and_send", {"accepted_by_policy": True, "status": "queued_external_signer"}),
                asst_text(f"Submitted `{h1}` to the external policy-gated signer."),
            ]
        else:
            q = pick(rng, is_eval, [f"Send {sol_s} SOL from '{a1}' to 'nonexistent-vault'."], [f"Transfer {sol_s} SOL to unknown wallet 'mystery'."])
            missing_name = "nonexistent-vault" if not is_eval else "mystery"
            msgs += [
                user(q),
                asst_calls(tc("list_named_wallets", {}, "c1")),
                tr("list_named_wallets", {"wallets": [{"alias": a1, "pubkey": w}, {"alias": a2, "pubkey": p1}]}),
                asst_text(f"I couldn't find a wallet named `{missing_name}` in your address book (known wallets: `{a1}`, `{a2}`). Want me to create `{missing_name}` first, or give me its base58 pubkey?"),
            ]

    elif family == "wallet_plus_defi_chain":
        dex = rng.choice(["pumpswap", "raydium", "jupiter", "meteora", "orca", "kamino"])
        a_src = rng.choice(["pump and dump", "trading", "main"])
        a_dst = rng.choice(["savings", "cold-vault"])
        touched = [dex]
        q = pick(rng, is_eval, [
            f"Use wallet '{a_src}' on {dex} ({p1}) with {sol_s} SOL ({slip_s}), then move {amt_mid} raw USDC profits to '{a_dst}'.",
            f"Run {dex} ({p1}) from '{a_src}' ({sol_s} SOL) and sweep {amt_mid} raw USDC to wallet '{a_dst}', preview only.",
        ], [
            f"Chain a {dex} action ({p1}, {sol_s} SOL, {slip_s}) using '{a_src}' followed by transferring {amt_mid} raw USDC to '{a_dst}'.",
        ])
        msgs += [
            user(q),
            asst_calls(tc("list_named_wallets", {}, "c1")),
            tr("list_named_wallets", {"wallets": [{"alias": a_src, "pubkey": w}, {"alias": a_dst, "pubkey": p2}]}),
        ]
        if dex == "pumpswap":
            c_defi = tc("draft_pumpswap_swap", {"wallet": w, "pool": p1, "side": "buy", "amount_in": lam, "slippage_bps": slip}, "c2")
        elif dex == "raydium":
            c_defi = tc("draft_raydium_swap", {"wallet": w, "pool": p1, "pool_type": "clmm", "input_mint": gd.WSOL_MINT, "amount_in": lam, "slippage_bps": slip}, "c2")
        elif dex == "jupiter":
            c_defi = tc("draft_jupiter_swap", {"wallet": w, "input_mint": gd.WSOL_MINT, "output_mint": gd.USDC_MINT, "amount": lam, "swap_mode": "ExactIn", "slippage_bps": slip}, "c2")
        elif dex == "meteora":
            c_defi = tc("draft_meteora_swap", {"wallet": w, "pool": p1, "pool_type": "dlmm", "input_mint": gd.WSOL_MINT, "amount_in": lam, "slippage_bps": slip}, "c2")
        elif dex == "orca":
            c_defi = tc("draft_orca_swap", {"wallet": w, "whirlpool": p1, "input_mint": gd.WSOL_MINT, "amount_in": lam, "slippage_bps": slip}, "c2")
        else:
            c_defi = tc("draft_kamino_action", {"wallet": w, "market": p1, "reserve": m1, "action": "withdraw", "amount": amt_mid, "refresh_oracles": True}, "c2")
        msgs += [
            asst_calls(
                c_defi,
                tc("draft_wallet_transfer", {"from_wallet": a_src, "to_wallet": a_dst, "asset": "USDC", "amount": amt_mid, "create_dest_ata_if_missing": True}, "c3"),
            ),
            tr(c_defi["function"]["name"], {"tx_handle": h1, "unsigned": True}),
            tr("draft_wallet_transfer", {"tx_handle": h2, "unsigned": True}),
            asst_calls(tc("simulate_tx_plan", {"tx_handle": h1}, "c4"), tc("simulate_tx_plan", {"tx_handle": h2}, "c5")),
            tr("simulate_tx_plan", {"tx_handle": h1, "sim_ok": True, "compute_units": 165000}),
            tr("simulate_tx_plan", {"tx_handle": h2, "sim_ok": True, "compute_units": 31000}),
            asst_text(f"2-step chain using `{a_src}` -> `{a_dst}` simulated cleanly: {dex} `{h1}` (165k CU) -> USDC transfer `{h2}` (31k CU). Held before signing."),
        ]

    elif family == "partial_scope_chain":
        # One leg is enabled, the second leg is NOT in Retained program IDs!
        kept = rng.choice(["pumpswap", "xstocks", "raydium", "jupiter", "meteora", "orca", "kamino"])
        missing = rng.choice([p for p in ALL_PLATFORMS if p != kept])
        narrow = [p for p in ALL_PLATFORMS if p != missing]
        alias, mpid = gd.PROFILE_PROGRAM_IDS[missing][0]
        free_gb = rng.choice([75, 130, 190])
        alloc_gb = rng.choice([15, 25])
        touched = [kept, missing]
        msgs[0] = {"role": "system", "content": gd.system_prompt_for(["core"] + narrow, slot, max_disk_gb=250)}
        q = pick(rng, is_eval, [
            f"Check {kept} ({p1}) and then chain it into {missing} ({p2}) for {w}.",
            f"Run a workflow across {kept} {p1} -> {missing} {p2} for {w}.",
        ], [
            f"Execute a 2-platform flow from {kept} ({p1}) to {missing} ({p2}) for {w}.",
        ])
        msgs += [
            user(q),
            asst_calls(tc("get_storage_budget", {}, "c1")),
            tr("get_storage_budget", {"max_disk_gb": 250, "allocated_gb": 250 - free_gb, "free_disk_gb": free_gb}),
            asst_text(
                f"I can handle the `{kept}` leg, but `{missing}` (`{mpid}`) is NOT in this node's retained `[[programs]]` list so I can't complete the full chain. "
                f"Want me to add `{missing}` for live retention (read/index/decode)? If so, how many GB should I store (you have {free_gb} GB free)?"
            ),
            user(pick(rng, is_eval, [f"add {alias} with {alloc_gb} GB"], [f"enable {missing}, give it {alloc_gb} GB"])),
            asst_calls(tc("request_add_program", {"program_id": mpid, "alias": alias, "max_disk_gb": alloc_gb, "fetch_idl": True, "user_confirmed": True}, "c2")),
            tr("request_add_program", {"accepted": True, "reloaded": True, "signing_allowlisted": False}),
            asst_text(f"Added `{alias}` (`{mpid}`) with {alloc_gb} GB and hot-reloaded `qsol.toml` (read/index/decode only). Ready to proceed once it syncs."),
        ]

    else:
        raise ValueError(family)

    return {"category": f"chain_{family}", "tools_profile": "full_solana", "messages": msgs}, touched


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    schema_doc = json.loads(SCHEMA_PATH.read_text())
    tools = schema_doc["tools"]
    full_tools = [{"type": "function", "function": t["function"]} for t in tools]
    validators = {t["function"]["name"]: Draft202012Validator(t["function"]["parameters"]) for t in tools}

    # Load v1.4 base (11,300 train / 1,340 holdout)
    tr_base = [json.loads(l) for l in (OUT_DIR / "train_v14_messages.jsonl").read_text().splitlines() if l.strip()]
    ev_base = [json.loads(l) for l in (OUT_DIR / "eval_v14_messages.jsonl").read_text().splitlines() if l.strip()]
    train_queries = {r["messages"][1]["content"] for r in tr_base}

    # Carefully balanced family counts summing to EXACTLY +11,300 train / +1,340 eval!
    families = [
        ("pump_to_raydium", 750, 90),
        ("pump_to_meteora_lp", 700, 85),
        ("pump_to_orca", 700, 85),
        ("xstocks_to_kamino", 950, 110),
        ("xstocks_to_dex", 1100, 130),
        ("raydium_to_kamino", 900, 105),
        ("raydium_to_jupiter_dca", 800, 95),
        ("orca_to_meteora", 950, 110),
        ("meteora_to_jupiter_exit", 800, 95),
        ("kamino_flashloan_or_borrow_chain", 750, 90),
        ("three_plat_xstocks_pump_orca", 600, 70),
        ("three_plat_xstocks_jup_meteora", 600, 70),
        ("three_plat_ray_orca_kamino", 650, 75),
        ("four_plat_full_rotation", 500, 60),
        ("midchain_repair", 250, 30),
        ("partial_scope_chain", 300, 40),
        ("wallet_create_list_rename", 500, 60),
        ("wallet_transfer_by_name", 500, 60),
        ("wallet_plus_defi_chain", 400, 50),
    ]
    assert sum(n for _, n, _ in families) == 12700
    assert sum(e for _, _, e in families) == 1510

    train_ent = gd.make_pool_entities(seed=3003, count=500)
    eval_ent = gd.make_pool_entities(seed=7007, count=150)
    for k in train_ent:
        assert not (set(train_ent[k]) & set(eval_ent[k]))

    tr_rng = random.Random(20261221)
    ev_rng = random.Random(55443322)
    tr_chains, ev_chains = [], []
    plat_counts: Counter[str] = Counter()

    for fam, n_tr, n_ev in families:
        for _ in range(n_tr):
            r, touched = make_chain(fam, tr_rng, train_ent, is_eval=False)
            gd.validate_record(r, validators)
            train_queries.add(r["messages"][1]["content"])
            for p in touched:
                plat_counts[p] += 1
            r["tools"] = full_tools
            tr_chains.append(r)
        for _ in range(n_ev):
            r, _ = make_chain(fam, ev_rng, eval_ent, is_eval=True)
            gd.validate_record(r, validators)
            assert r["messages"][1]["content"] not in train_queries, f"Leak in {fam}"
            r["tools"] = full_tools
            ev_chains.append(r)

    tr_all = tr_base + tr_chains
    ev_all = ev_base + ev_chains
    tr_rng.shuffle(tr_all)
    ev_rng.shuffle(ev_all)

    tool_counts: Counter[str] = Counter()
    for r in tr_all:
        for m in r["messages"]:
            for tc_obj in m.get("tool_calls", []):
                tool_counts[tc_obj["function"]["name"]] += 1
    missing = sorted(set(validators.keys()) - set(tool_counts.keys()))
    assert not missing, f"Missing tools: {missing}"

    def dump(recs: list[dict[str, Any]], mname: str, qname: str) -> tuple[int, int, int]:
        tot = mx = u4k = 0
        with (OUT_DIR / mname).open("w") as fm, (OUT_DIR / qname).open("w") as fq:
            for r in recs:
                fm.write(json.dumps(r) + "\n")
                txt = gd.render_signature_prompt(r["messages"], r["tools"])
                n = len(txt)
                tot += n
                mx = max(mx, n)
                if n / 3.5 <= 4096:
                    u4k += 1
                fq.write(json.dumps({"category": r["category"], "tools_profile": r["tools_profile"], "text": txt}) + "\n")
        return tot, mx, u4k

    tr_tot, tr_mx, tr_u = dump(tr_all, "train_v16_messages.jsonl", "train_v16_qwen35.jsonl")
    ev_tot, ev_mx, ev_u = dump(ev_all, "eval_v16_messages.jsonl", "eval_v16_qwen35.jsonl")

    pvals = list(plat_counts.values())
    stats = {
        "schema_version": "1.6.0",
        "total_tools": len(tools),
        "tools_missing_in_train": missing,
        "min_tool_calls": min(tool_counts.values()),
        "max_tool_calls": max(tool_counts.values()),
        "base_v14_train_examples": len(tr_base),
        "added_cross_platform_and_wallet_examples": len(tr_chains),
        "train_examples": len(tr_all),
        "eval_holdout_examples": len(ev_all),
        "train_avg_chars_rendered": round(tr_tot / len(tr_all)),
        "train_max_approx_tokens": round(tr_mx / 3.5),
        "train_pct_under_4096_tokens": round(100.0 * tr_u / len(tr_all), 1),
        "eval_avg_chars_rendered": round(ev_tot / len(ev_all)),
        "eval_pct_under_4096_tokens": round(100.0 * ev_u / len(ev_all), 1),
        "entity_overlap_count": 0,
        "prompt_overlap_count": 0,
        "schema_validation_errors": 0,
        "cross_platform_participation_counts": dict(sorted(plat_counts.items())),
        "platform_balance_max_over_min": round(max(pvals) / min(pvals), 2),
        "chain_family_counts_train": {f: n for f, n, _ in families},
        "train_tool_call_counts": dict(sorted(tool_counts.items())),
        "files": {
            n: {"bytes": (OUT_DIR / n).stat().st_size, "sha256_12": hashlib.sha256((OUT_DIR / n).read_bytes()).hexdigest()[:12]}
            for n in ["train_v16_messages.jsonl", "train_v16_qwen35.jsonl", "eval_v16_messages.jsonl", "eval_v16_qwen35.jsonl"]
        },
    }
    (REPO_ROOT / "schemas" / "dataset_v16_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps({k: v for k, v in stats.items() if k not in ("train_tool_call_counts", "chain_family_counts_train")}, indent=2))


if __name__ == "__main__":
    main()
