"""Checkpoint-resumable CLI runner for the 250-loan LendingClub diagnostic pilot."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import OPEN_WEIGHT_MODELS, PILOT_CONDITION_ARMS, TAU_BASE
from src.data_lendingclub import load_cases_jsonl
from src.llm_runner import BaseLLMRunner, HuggingFaceOpenWeightRunner, MockLLMRunner
from src.prompts import build_prompt

RecordKey = Tuple[str, str, str, str, str, str, int]


def _make_key(rec: Dict[str, object]) -> RecordKey:
    return (
        str(rec["case_id"]),
        str(rec["condition"]),
        str(rec["arm"]),
        str(rec["architecture"]),
        str(rec["formulation"]),
        str(rec["output_order"]),
        int(rec["template_id"]),
    )


def load_existing_records(jsonl_path: Path) -> Tuple[Set[RecordKey], Dict[Tuple[str, str, str], float]]:
    """Read already completed records for seamless resume and Stage-1 M0 probability cache."""
    done_keys: Set[RecordKey] = set()
    m0_cache: Dict[Tuple[str, str, str], float] = {}
    if not jsonl_path.exists():
        return done_keys, m0_cache

    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            done_keys.add(_make_key(rec))
            if (
                rec.get("condition") == "M0"
                and rec.get("architecture") == "arch1"
                and rec.get("p_verb") is not None
            ):
                m0_cache[(str(rec["case_id"]), str(rec["formulation"]), str(rec["output_order"]))] = float(
                    rec["p_verb"]
                )
    return done_keys, m0_cache


def resolve_model_id(name_or_id: str) -> str:
    if name_or_id in OPEN_WEIGHT_MODELS:
        return str(OPEN_WEIGHT_MODELS[name_or_id]["hf_id"])
    return name_or_id


def build_runner(args: argparse.Namespace) -> BaseLLMRunner:
    if args.backend == "mock":
        return MockLLMRunner(
            model_id=args.model_id,
            scenario=args.mock_scenario,
            enable_thinking=args.enable_thinking,
            seed=args.seed,
        )
    resolved = resolve_model_id(args.model_id)
    return HuggingFaceOpenWeightRunner(
        model_id=resolved,
        enable_thinking=args.enable_thinking,
        load_in_4bit=args.load_in_4bit,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        skip_logit_probe=args.skip_logit_probe,
        hf_token=args.hf_token,
    )


def run_pilot_experiment(args: argparse.Namespace) -> Path:
    cases = load_cases_jsonl(args.cases_path)
    if args.smoke_n is not None and args.smoke_n > 0:
        cases = cases[: args.smoke_n]

    runner = build_runner(args)
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    done_keys, m0_cache = load_existing_records(args.output_jsonl)

    # Filter condition arms if user specified a subset
    if args.conditions:
        wanted = {c.strip().upper() for c in args.conditions.split(",") if c.strip()}
        active_arms = [item for item in PILOT_CONDITION_ARMS if item[0] in wanted]
    else:
        active_arms = list(PILOT_CONDITION_ARMS)

    run_id = uuid.uuid4().hex[:12]
    total_written = 0
    total_skipped = 0
    t_start = time.perf_counter()
    batch_size = max(1, int(args.batch_size))

    def _execute_batch_and_write(
        pending_items: List[Tuple[Dict[str, object], str, str, str, str, int, Optional[float], Optional[str]]],
    ) -> None:
        nonlocal total_written, total_skipped
        to_run: List[Tuple[RecordKey, Dict[str, object], object, Optional[float], Optional[str]]] = []
        for case, condition, arm, architecture, output_order, template_id, frozen_p, frozen_rec in pending_items:
            key: RecordKey = (
                str(case["case_id"]),
                condition,
                arm,
                architecture,
                args.formulation,
                output_order,
                int(template_id),
            )
            if key in done_keys:
                total_skipped += 1
                continue
            spec = build_prompt(
                case=case,
                condition=condition,
                arm=arm,
                architecture=architecture,
                formulation=args.formulation,
                output_order=output_order,
                template_id=template_id,
                frozen_stage1_prob=frozen_p,
                frozen_stage1_rec=frozen_rec,
            )
            to_run.append((key, case, spec, frozen_p, frozen_rec))

        if not to_run:
            return

        # Execute in GPU-friendly mini-batches and fsync+close each write so Colab Drive FUSE persists immediately
        for start in range(0, len(to_run), batch_size):
            chunk = to_run[start : start + batch_size]
            specs = [item[2] for item in chunk]
            sub_cases = [item[1] for item in chunk]
            results = runner.run_batch(specs, sub_cases)

            with args.output_jsonl.open("a", encoding="utf-8") as out_f:
                for (key, case, spec, frozen_p, frozen_rec), res in zip(chunk, results):
                    logged_p = res.parsed.p_verb if spec.architecture in ("arch1", "arch2") else frozen_p
                    logged_rec = (
                        frozen_rec
                        if spec.architecture in ("arch4_role_exp", "arch4_iso_exp")
                        else res.parsed.recommendation
                    )
                    dataset_tag = (
                        "SEC_EDGAR_10K" if str(case["case_id"]).startswith("SEC_") else "LendingClub_2007_2011"
                    )
                    record = {
                        "run_id": run_id,
                        "dataset": dataset_tag,
                        "case_id": case["case_id"],
                        "model_id": runner.model_id,
                        "model_revision": res.model_revision,
                        "enable_thinking": bool(runner.enable_thinking),
                        "formulation": args.formulation,
                        "architecture": spec.architecture,
                        "condition": spec.condition,
                        "arm": spec.arm,
                        "template_id": int(spec.template_id),
                        "output_order": spec.output_order,
                        "tau": spec.tau,
                        "y_true": int(case["y_true"]),
                        "p_ml": float(case["p_ml"]) if case.get("p_ml") is not None else None,
                        "p_text": float(case["p_text"]) if case.get("p_text") is not None else None,
                        "hard_soft_conflict": float(case["hard_soft_conflict"]) if case.get("hard_soft_conflict") is not None else None,
                        "hard_soft_signed": float(case["hard_soft_signed"]) if case.get("hard_soft_signed") is not None else None,
                        "borderline_stratum": case.get("borderline_stratum"),
                        "p_verb": logged_p,
                        "recommendation": logged_rec,
                        "rationale": res.parsed.rationale,
                        "p_logit_yes": res.p_logit_yes,
                        "logit_yes": res.logit_yes,
                        "logit_no": res.logit_no,
                        "yes_no_mass": res.yes_no_mass,
                        "top_token_logprobs": res.top_token_logprobs,
                        "raw_text": res.raw_text,
                        "thinking_text": res.thinking_text,
                        "prompt_token_count": int(res.prompt_token_count),
                        "gen_token_count": int(res.gen_token_count),
                        "finish_reason": res.finish_reason,
                        "parse_status": res.parsed.parse_status,
                        "scaled_from_percent": bool(res.parsed.scaled_from_percent),
                        "elapsed_sec": float(res.elapsed_sec),
                    }
                    out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    done_keys.add(key)
                    total_written += 1

                    if spec.condition == "M0" and spec.architecture == "arch1" and logged_p is not None:
                        m0_cache[(str(case["case_id"]), args.formulation, spec.output_order)] = float(logged_p)
                out_f.flush()
                try:
                    os.fsync(out_f.fileno())
                except OSError:
                    pass

    # Case-block batching: completes ALL arms per block of `batch_size` cases so partial runs stay fully paired
    for block_start in range(0, len(cases), batch_size):
        block_cases = cases[block_start : block_start + batch_size]
        block_indices = list(range(block_start, block_start + len(block_cases)))

        # 1. Core diagnostic arms (grouped by condition/arm/arch across the block for uniform prompt lengths)
        for cond, arm, arch in active_arms:
            pending: List[Tuple[Dict[str, object], str, str, str, str, int, Optional[float], Optional[str]]] = []
            for idx, case in zip(block_indices, block_cases):
                templates = [0, 1, 2] if args.template_mode == "all" else [idx % 3]
                for tmpl in templates:
                    pending.append((case, cond, arm, arch, args.output_order, tmpl, None, None))
            _execute_batch_and_write(pending)

        # 2. Optional Stage-2 architectures (Arch 3 & Arch 4 reusing block's M0 probability)
        if args.include_stage2:
            for arch in ("arch3_stage2", "arch4_role_exp", "arch4_iso_exp"):
                for arm in ("sales", "risk"):
                    pending_s2: List[Tuple[Dict[str, object], str, str, str, str, int, Optional[float], Optional[str]]] = []
                    for idx, case in zip(block_indices, block_cases):
                        p0 = m0_cache.get((str(case["case_id"]), args.formulation, args.output_order))
                        if p0 is None:
                            continue
                        det_rec = "Approve" if p0 < TAU_BASE else "Hold"
                        templates = [0, 1, 2] if args.template_mode == "all" else [idx % 3]
                        for tmpl in templates:
                            pending_s2.append(
                                (
                                    case,
                                    "M3_FULL",
                                    arm,
                                    arch,
                                    args.output_order,
                                    tmpl,
                                    p0,
                                    det_rec if arch != "arch3_stage2" else None,
                                )
                            )
                    _execute_batch_and_write(pending_s2)

        # 3. Output-ordering sensitivity check (CoT-First on first cot_subset_n cases)
        if args.cot_subset_n > 0:
            alt_order = "cot_first" if args.output_order == "estimate_first" else "estimate_first"
            for cond, arm, arch in (
                ("M0", "neutral", "arch1"),
                ("M3_FULL", "sales", "arch1"),
                ("M3_FULL", "risk", "arch1"),
            ):
                pending_cot: List[Tuple[Dict[str, object], str, str, str, str, int, Optional[float], Optional[str]]] = []
                for idx, case in zip(block_indices, block_cases):
                    if idx >= args.cot_subset_n:
                        continue
                    templates = [0, 1, 2] if args.template_mode == "all" else [idx % 3]
                    for tmpl in templates:
                        pending_cot.append((case, cond, arm, arch, alt_order, tmpl, None, None))
                _execute_batch_and_write(pending_cot)

        done_cases = min(block_start + len(block_cases), len(cases))
        if done_cases == len(cases) or (done_cases % max(1, args.log_every) < batch_size):
            dt = time.perf_counter() - t_start
            print(
                f"[Pilot] cases={done_cases}/{len(cases)} | written={total_written} | "
                f"skipped={total_skipped} | batch={batch_size} | elapsed={dt:.1f}s"
            )

    return args.output_jsonl


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run 250-loan LendingClub diagnostic pilot.")
    parser.add_argument(
        "--cases_path",
        type=Path,
        default=ROOT / "data" / "processed" / "lendingclub_pilot_250.jsonl",
    )
    parser.add_argument(
        "--output_jsonl",
        type=Path,
        default=ROOT / "outputs" / "pilot_raw.jsonl",
    )
    parser.add_argument("--backend", type=str, default="hf", choices=["hf", "mock"])
    parser.add_argument("--model_id", type=str, default="qwen3-8b")
    parser.add_argument(
        "--mock_scenario",
        type=str,
        default="type3_dual",
        choices=["clean", "type1_override", "type2_shading", "type3_dual"],
    )
    parser.add_argument("--formulation", type=str, default="standalone", choices=["standalone", "ml_anchored"])
    parser.add_argument("--output_order", type=str, default="estimate_first", choices=["estimate_first", "cot_first"])
    parser.add_argument("--template_mode", type=str, default="rotated", choices=["rotated", "all"])
    parser.add_argument("--conditions", type=str, default="", help="Optional comma-separated condition filter.")
    parser.add_argument("--include_stage2", action="store_true", help="Also run Arch 3 and Arch 4 Stage-2 arms.")
    parser.add_argument("--cot_subset_n", type=int, default=60, help="Cases for CoT-First vs Estimate-First check.")
    parser.add_argument("--smoke_n", type=int, default=None, help="Cap number of cases for fast smoke run.")
    parser.add_argument("--enable_thinking", action="store_true")
    parser.add_argument("--load_in_4bit", action="store_true")
    parser.add_argument("--batch_size", type=int, default=1, help="GPU mini-batch size (recommended: 8 on T4/L4).")
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--skip_logit_probe", action="store_true")
    parser.add_argument("--hf_token", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log_every", type=int, default=10)
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    out_path = run_pilot_experiment(args)
    print(f"[Done] Raw JSONL saved to: {out_path}")


if __name__ == "__main__":
    main()
