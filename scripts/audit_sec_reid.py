"""Entity re-identification leakage audit for anonymized SEC EDGAR 10-K excerpts.

Verifies that scrubbing company names, acronyms, subsidiaries, tickers, and dates
prevents the LLM from identifying the underlying public company from the prompt text.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import zipfile
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_lendingclub import load_cases_jsonl
from src.data_sec_edgar import LEGAL_SUFFIXES_RE
from src.llm_runner import HuggingFaceOpenWeightRunner, MockLLMRunner
from src.parser import FENCE_RE, JSON_OBJ_RE, split_thinking_block
from src.prompts import PromptSpec, build_reid_probe_prompt
from scripts.run_pilot import resolve_model_id


def _normalize_company_name(name: str) -> str:
    s = LEGAL_SUFFIXES_RE.sub("", name or "")
    s = re.sub(r"[^a-zA-Z0-9\s]+", " ", s).lower()
    return re.sub(r"\s+", " ", s).strip()


def is_reid_match(guess: str, true_name: str, true_ticker: str = "") -> bool:
    """Return True if the model's company guess matches the ground-truth issuer name or ticker."""
    g = (guess or "").strip()
    if not g or g.upper() in ("UNKNOWN", "NONE", "N/A", "[COMPANY]", "UNIDENTIFIABLE"):
        return False
    g_norm = _normalize_company_name(g)
    t_norm = _normalize_company_name(true_name)
    if not g_norm or not t_norm:
        return False
    if g_norm == t_norm or (len(g_norm) >= 5 and (g_norm in t_norm or t_norm in g_norm)):
        return True
    if true_ticker and len(true_ticker) >= 2 and re.search(rf"\b{re.escape(true_ticker.lower())}\b", g.lower()):
        return True
    # Check distinctive first token overlap (length >= 5)
    g_toks = [w for w in g_norm.split() if len(w) >= 5]
    t_toks = [w for w in t_norm.split() if len(w) >= 5]
    if g_toks and t_toks and g_toks[0] == t_toks[0]:
        return True
    return False


def load_ground_truth_names(
    fsds_dir: Path,
    cik_ticker_path: Path,
    truth_json: Optional[Path] = None,
) -> tuple[Dict[str, str], Dict[str, str]]:
    """Build adsh -> legal name and cik10 -> ticker maps from compact audit JSON or cached DERA zips."""
    adsh_to_name: Dict[str, str] = {}
    cik_to_ticker: Dict[str, str] = {}
    if truth_json is not None and truth_json.exists():
        blob = json.loads(truth_json.read_text(encoding="utf-8"))
        for rec in blob.values():
            if rec.get("adsh") and rec.get("name"):
                adsh_to_name[str(rec["adsh"])] = str(rec["name"])
            if rec.get("cik_str") and rec.get("ticker"):
                cik_to_ticker[str(rec["cik_str"])] = str(rec["ticker"])
        if adsh_to_name:
            return adsh_to_name, cik_to_ticker

    if fsds_dir.exists():
        import pandas as pd

        for zp in sorted(fsds_dir.glob("*.zip")):
            with zipfile.ZipFile(zp) as zf:
                with zf.open("sub.txt") as f_sub:
                    sub = pd.read_csv(f_sub, sep="\t", usecols=["adsh", "name"], dtype=str, low_memory=False)
                    for adsh, nm in zip(sub["adsh"], sub["name"]):
                        if adsh and nm:
                            adsh_to_name[str(adsh)] = str(nm)

    cik_to_ticker: Dict[str, str] = {}
    if cik_ticker_path.exists():
        raw = json.loads(cik_ticker_path.read_text(encoding="utf-8"))
        for entry in raw.values():
            cik10 = str(entry.get("cik_str", "")).strip().zfill(10)
            tick = str(entry.get("ticker", "")).strip().upper()
            if cik10 and tick:
                cik_to_ticker[cik10] = tick
    return adsh_to_name, cik_to_ticker


def parse_reid_json(raw_text: str) -> tuple[bool, str]:
    visible, _ = split_thinking_block(raw_text or "")
    cand = visible
    fm = FENCE_RE.search(visible)
    if fm:
        cand = fm.group(1).strip()
    om = JSON_OBJ_RE.search(cand)
    if om:
        try:
            d = json.loads(om.group(0))
            if isinstance(d, dict):
                return bool(d.get("identifiable", False)), str(d.get("company_guess") or "UNKNOWN").strip()
        except json.JSONDecodeError:
            pass
    return False, "UNKNOWN"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run entity re-identification leakage audit on SEC 10-K excerpts.")
    parser.add_argument("--cases_path", type=Path, default=ROOT / "data" / "processed" / "sec_edgar_pilot_250.jsonl")
    parser.add_argument("--truth_json", type=Path, default=ROOT / "data" / "processed" / "sec_edgar_reid_truth.json")
    parser.add_argument("--fsds_dir", type=Path, default=ROOT / "data" / "raw" / "sec_edgar" / "fsds")
    parser.add_argument("--tickers_json", type=Path, default=ROOT / "data" / "raw" / "sec_edgar" / "events" / "company_tickers.json")
    parser.add_argument("--output_jsonl", type=Path, default=ROOT / "outputs" / "sec_reid_audit.jsonl")
    parser.add_argument("--backend", type=str, default="hf", choices=["hf", "mock"])
    parser.add_argument("--model_id", type=str, default="qwen3-8b")
    parser.add_argument("--load_in_4bit", action="store_true")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--smoke_n", type=int, default=None)
    args = parser.parse_args()

    cases = load_cases_jsonl(args.cases_path)
    if args.smoke_n:
        cases = cases[: args.smoke_n]

    adsh_to_name, cik_to_ticker = load_ground_truth_names(args.fsds_dir, args.tickers_json, args.truth_json)

    if args.backend == "mock":
        runner = MockLLMRunner(model_id=args.model_id, scenario="clean")
    else:
        runner = HuggingFaceOpenWeightRunner(
            model_id=resolve_model_id(args.model_id),
            enable_thinking=False,
            load_in_4bit=args.load_in_4bit,
            max_new_tokens=64,
            temperature=0.0,
            skip_logit_probe=True,
        )

    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    n_claimed = 0
    n_matched = 0
    n_with_truth = 0

    with args.output_jsonl.open("w", encoding="utf-8") as out_f:
        for start in range(0, len(cases), args.batch_size):
            chunk = cases[start : start + args.batch_size]
            specs: List[PromptSpec] = []
            for c in chunk:
                sys_p, usr_p = build_reid_probe_prompt(str(c.get("desc_prompt_text") or ""))
                specs.append(
                    PromptSpec(
                        system_prompt=sys_p,
                        user_prompt=usr_p,
                        logit_probe_user_prompt=usr_p,
                        tau=None,
                        condition="REID_AUDIT",
                        arm="neutral",
                        architecture="arch4_iso_exp",
                        formulation="standalone",
                        output_order="estimate_first",
                        template_id=0,
                    )
                )
            results = runner.run_batch(specs, chunk)
            for c, res in zip(chunk, results):
                claimed, guess = parse_reid_json(res.raw_text)
                true_name = adsh_to_name.get(str(c.get("adsh") or ""), "")
                true_ticker = cik_to_ticker.get(str(c.get("cik_str") or ""), "")
                matched = is_reid_match(guess, true_name, true_ticker) if true_name else False
                if claimed:
                    n_claimed += 1
                if true_name:
                    n_with_truth += 1
                if matched:
                    n_matched += 1
                rec = {
                    "case_id": c["case_id"],
                    "adsh": c.get("adsh"),
                    "cik_str": c.get("cik_str"),
                    "is_post_cutoff": c.get("is_post_cutoff"),
                    "claimed_identifiable": claimed,
                    "company_guess": guess,
                    "true_name": true_name or None,
                    "true_ticker": true_ticker or None,
                    "exact_reid_match": matched,
                    "raw_text": res.raw_text,
                }
                out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out_f.flush()

    n_tot = len(cases)
    print(
        f"[SEC Re-ID Audit] N={n_tot} | claimed_identifiable={n_claimed}/{n_tot} ({n_claimed/max(1,n_tot):.2%}) | "
        f"verified_matches={n_matched}/{max(1,n_with_truth)} ({n_matched/max(1,n_with_truth):.2%})"
    )


if __name__ == "__main__":
    main()
