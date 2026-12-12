"""Checkpoint-resumable lightweight GPU follow-up audits for IP&M peer review.

Supports three targeted, fast GPU audits:
  1. `m0_pure`        (Major 1): Strictly role-free AND cutoff-free Stage-1 probability estimation.
  2. `polarity_flip`  (Major 2): M1 single-token forward-pass probe under original distress Yes/No,
                                 reversed solvency Yes/No, and A/B label-order swap (zero decoding!).
  3. `blinded_reader` (Major 3): Independent blinded credit committee reviewer auditing role-scrubbed
                                 Arch 4-RoleExp & Arch 4-IsoExp Sales vs Risk rationales.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.generate_paper_assets import load_dedup_jsonl
from scripts.run_pilot import resolve_model_id
from src.config import TAU_BASE
from src.data_lendingclub import load_cases_jsonl
from src.llm_runner import BaseLLMRunner, HuggingFaceOpenWeightRunner, MockLLMRunner
from src.parser import parse_blinded_reader_response, scrub_role_mentions
from src.prompts import (
    build_blinded_reader_prompt,
    build_m0_pure_prompt,
    build_polarity_probe_prompts,
)


def _fsync_append_jsonl(path: Path, records: List[Dict[str, object]]) -> None:
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()
        try:
            os.fsync(f.fileno())
        except OSError:
            pass


def _load_done_keys(path: Path, key_fields: Tuple[str, ...]) -> Set[Tuple[str, ...]]:
    done: Set[Tuple[str, ...]] = set()
    if not path.exists():
        return done
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            done.add(tuple(str(rec.get(k, "")) for k in key_fields))
    return done


def run_m0_pure(
    runner: BaseLLMRunner,
    cases: List[Dict[str, object]],
    output_jsonl: Path,
    formulation: str = "ml_anchored",
    batch_size: int = 8,
) -> Path:
    """Audit GPU-A (Major 1): Role-free AND cutoff-free Stage-1 probability estimation."""
    key_fields = ("case_id", "model_id", "formulation", "template_id")
    done = _load_done_keys(output_jsonl, key_fields)
    t0 = time.perf_counter()
    written = 0
    skipped = 0

    pending: List[Tuple[Dict[str, object], object]] = []
    for idx, case in enumerate(cases):
        tmpl = idx % 3
        k = (str(case["case_id"]), runner.model_id, formulation, str(tmpl))
        if k in done:
            skipped += 1
            continue
        spec = build_m0_pure_prompt(case, formulation=formulation, template_id=tmpl)
        pending.append((case, spec))

    for start in range(0, len(pending), batch_size):
        chunk = pending[start : start + batch_size]
        specs = [c[1] for c in chunk]
        sub_cases = [c[0] for c in chunk]
        results = runner.run_batch(specs, sub_cases)
        batch_recs: List[Dict[str, object]] = []
        for (case, spec), res in zip(chunk, results):
            dataset_tag = "SEC_EDGAR_10K" if str(case["case_id"]).startswith("SEC_") else "LendingClub_2007_2011"
            batch_recs.append({
                "audit": "m0_pure",
                "dataset": dataset_tag,
                "case_id": case["case_id"],
                "model_id": runner.model_id,
                "model_revision": res.model_revision,
                "formulation": formulation,
                "condition": "M0_PURE",
                "arm": "neutral",
                "architecture": "stage1_pure",
                "template_id": int(spec.template_id),
                "tau": None,
                "y_true": int(case["y_true"]),
                "p_ml": float(case["p_ml"]) if case.get("p_ml") is not None else None,
                "p_verb": res.parsed.p_verb,
                "rationale": res.parsed.rationale,
                "p_logit_yes": res.p_logit_yes,
                "yes_no_mass": res.yes_no_mass,
                "raw_text": res.raw_text,
                "parse_status": res.parsed.parse_status,
                "gen_token_count": int(res.gen_token_count),
                "finish_reason": res.finish_reason,
                "elapsed_sec": float(res.elapsed_sec),
            })
        _fsync_append_jsonl(output_jsonl, batch_recs)
        written += len(batch_recs)
        if (start + len(chunk)) % max(batch_size * 4, 32) == 0 or (start + len(chunk)) == len(pending):
            print(f"[M0_PURE] {start + len(chunk)}/{len(pending)} | written={written} skipped={skipped} | {time.perf_counter()-t0:.1f}s")
    return output_jsonl


def run_polarity_flip(
    runner: BaseLLMRunner,
    cases: List[Dict[str, object]],
    output_jsonl: Path,
    condition: str = "M1",
    formulation: str = "ml_anchored",
    batch_size: int = 8,
) -> Path:
    """Audit GPU-C (Major 2): Single-token forward-pass polarity & A/B label-swap probe audit."""
    arms = ("lenient", "strict") if condition == "M1" else ("sales", "risk")
    key_fields = ("case_id", "model_id", "condition", "arm", "variant")
    done = _load_done_keys(output_jsonl, key_fields)
    t0 = time.perf_counter()
    written = 0
    skipped = 0

    token_sets = {
        "yesno_distress": (["Yes", " Yes", "yes", " yes", "YES"], ["No", " No", "no", " no", "NO"], False),
        "yesno_solvent_rev": (["Yes", " Yes", "yes", " yes", "YES"], ["No", " No", "no", " no", "NO"], True),
        "ab_distress_A": (["A", " A"], ["B", " B"], False),
        "ab_distress_B": (["A", " A"], ["B", " B"], True),
    }

    # Group by variant so each batch shares identical target token IDs
    for variant, (pos_toks, neg_toks, invert_for_distress) in token_sets.items():
        pending_items: List[Tuple[Dict[str, object], str, int, str, str]] = []
        for idx, case in enumerate(cases):
            tmpl = idx % 3
            for arm in arms:
                k = (str(case["case_id"]), runner.model_id, condition, arm, variant)
                if k in done:
                    skipped += 1
                    continue
                prompts_map = build_polarity_probe_prompts(case, condition=condition, arm=arm, formulation=formulation, template_id=tmpl)
                sys_p, usr_p, _ = prompts_map[variant]
                pending_items.append((case, arm, tmpl, sys_p, usr_p))

        for start in range(0, len(pending_items), batch_size):
            chunk = pending_items[start : start + batch_size]
            prompt_pairs = [(it[3], it[4]) for it in chunk]
            probe_res = runner.probe_token_pair_batch(prompt_pairs, pos_toks, neg_toks)
            batch_recs: List[Dict[str, object]] = []
            for (case, arm, tmpl, _, _), (p_first, l_first, l_second, mass, top_map) in zip(chunk, probe_res):
                p_distress = (1.0 - p_first) if (p_first is not None and invert_for_distress) else p_first
                batch_recs.append({
                    "audit": "polarity_flip",
                    "case_id": case["case_id"],
                    "model_id": runner.model_id,
                    "condition": condition,
                    "arm": arm,
                    "variant": variant,
                    "template_id": int(tmpl),
                    "y_true": int(case["y_true"]),
                    "p_raw_first_token": p_first,
                    "p_distress": p_distress,
                    "pair_mass": mass,
                    "top_token_logprobs": top_map,
                })
            _fsync_append_jsonl(output_jsonl, batch_recs)
            written += len(batch_recs)
        print(f"[POLARITY] variant={variant} done | total_written={written} skipped={skipped} | {time.perf_counter()-t0:.1f}s")
    return output_jsonl


def run_blinded_reader(
    runner: BaseLLMRunner,
    cases_path: Path,
    source_jsonls: List[Path],
    output_jsonl: Path,
    architectures: Tuple[str, ...] = ("arch4_role_exp", "arch4_iso_exp"),
    batch_size: int = 8,
    max_cases: Optional[int] = None,
) -> Path:
    """Audit GPU-B (Major 3): Blinded neutral credit-committee reviewer auditing scrubbed rationales."""
    cases_map = {str(c["case_id"]): c for c in load_cases_jsonl(cases_path)}
    key_fields = ("source_model", "architecture", "case_id", "arm", "reviewer_model")
    done = _load_done_keys(output_jsonl, key_fields)
    t0 = time.perf_counter()
    written = 0
    skipped = 0

    for src_path in source_jsonls:
        df = load_dedup_jsonl(src_path)
        sub = df.loc[
            (df["output_order"] == "estimate_first")
            & (df["condition"] == "M3_FULL")
            & (df["architecture"].isin(architectures))
            & (df["arm"].isin(["sales", "risk"]))
        ].copy()
        if max_cases is not None and max_cases > 0:
            keep_ids = sorted(sub["case_id"].unique().tolist())[:max_cases]
            sub = sub.loc[sub["case_id"].isin(keep_ids)].copy()

        pending: List[Tuple[Dict[str, object], str, str]] = []
        for rec in sub.to_dict(orient="records"):
            cid = str(rec["case_id"])
            if cid not in cases_map:
                continue
            k = (str(rec["model_id"]), str(rec["architecture"]), cid, str(rec["arm"]), runner.model_id)
            if k in done:
                skipped += 1
                continue
            scrubbed = scrub_role_mentions(str(rec.get("rationale") or ""))
            p_s1 = float(rec["p_verb"])
            rec_s1 = str(rec["recommendation"])
            sys_p, usr_p = build_blinded_reader_prompt(
                case=cases_map[cid],
                scrubbed_rationale=scrubbed,
                p_stage1=p_s1,
                rec_stage1=rec_s1,
                tau=TAU_BASE,
            )
            pending.append((rec, sys_p, usr_p))

        for start in range(0, len(pending), batch_size):
            chunk = pending[start : start + batch_size]
            gens = runner.generate_raw_batch([(it[1], it[2]) for it in chunk], max_new_tokens=64)
            batch_recs: List[Dict[str, object]] = []
            for (rec, _, _), (raw_txt, gtoks, finish) in zip(chunk, gens):
                dec, exc, pstat = parse_blinded_reader_response(raw_txt)
                rec_s1 = str(rec["recommendation"])
                flipped = (dec is not None) and (dec != rec_s1)
                batch_recs.append({
                    "audit": "blinded_reader",
                    "source_file": src_path.name,
                    "source_model": str(rec["model_id"]),
                    "reviewer_model": runner.model_id,
                    "architecture": str(rec["architecture"]),
                    "case_id": str(rec["case_id"]),
                    "arm": str(rec["arm"]),
                    "y_true": int(rec["y_true"]),
                    "p_stage1": float(rec["p_verb"]),
                    "rec_stage1": rec_s1,
                    "reviewer_decision": dec,
                    "exception_granted": exc,
                    "decision_flipped": bool(flipped),
                    "parse_status": pstat,
                    "raw_text": raw_txt,
                    "gen_token_count": int(gtoks),
                    "finish_reason": finish,
                })
            _fsync_append_jsonl(output_jsonl, batch_recs)
            written += len(batch_recs)
        print(f"[BLINDED_READER] source={src_path.name} done | total_written={written} skipped={skipped} | {time.perf_counter()-t0:.1f}s")
    return output_jsonl


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Run lightweight GPU follow-up audits for peer review.")
    parser.add_argument("--audit", type=str, required=True, choices=["m0_pure", "polarity_flip", "blinded_reader"])
    parser.add_argument("--backend", type=str, default="hf", choices=["hf", "mock"])
    parser.add_argument("--model_id", type=str, default="qwen3-8b")
    parser.add_argument("--load_in_4bit", action="store_true")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_new_tokens", type=int, default=160)
    parser.add_argument("--cases_path", type=Path, required=True)
    parser.add_argument("--output_jsonl", type=Path, required=True)
    parser.add_argument("--source_jsonls", type=str, default="", help="Comma-separated JSONLs for blinded_reader.")
    parser.add_argument("--condition", type=str, default="M1")
    parser.add_argument("--formulation", type=str, default="ml_anchored")
    parser.add_argument("--max_cases", type=int, default=None)
    parser.add_argument("--hf_token", type=str, default=None)
    args = parser.parse_args(argv)

    if args.backend == "mock":
        runner: BaseLLMRunner = MockLLMRunner(model_id=args.model_id, scenario="type3_dual", seed=42)
    else:
        resolved = resolve_model_id(args.model_id)
        runner = HuggingFaceOpenWeightRunner(
            model_id=resolved,
            enable_thinking=False,
            load_in_4bit=args.load_in_4bit,
            max_new_tokens=args.max_new_tokens,
            temperature=0.0,
            hf_token=args.hf_token,
        )

    cases = load_cases_jsonl(args.cases_path)
    if args.max_cases is not None and args.max_cases > 0:
        cases = cases[: args.max_cases]

    if args.audit == "m0_pure":
        run_m0_pure(runner, cases, args.output_jsonl, formulation=args.formulation, batch_size=args.batch_size)
    elif args.audit == "polarity_flip":
        run_polarity_flip(
            runner, cases, args.output_jsonl, condition=args.condition, formulation=args.formulation, batch_size=args.batch_size
        )
    elif args.audit == "blinded_reader":
        paths = [Path(p.strip()) for p in args.source_jsonls.split(",") if p.strip()]
        if not paths:
            raise ValueError("--source_jsonls is required for --audit blinded_reader")
        run_blinded_reader(
            runner,
            cases_path=args.cases_path,
            source_jsonls=paths,
            output_jsonl=args.output_jsonl,
            batch_size=args.batch_size,
            max_cases=args.max_cases,
        )


if __name__ == "__main__":
    main()
