"""Robust output parser for JSON/regex extraction, thinking-block separation, and role scrubbing."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Optional, Tuple

THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", flags=re.DOTALL | re.IGNORECASE)
FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", flags=re.DOTALL | re.IGNORECASE)
JSON_OBJ_RE = re.compile(r"\{.*\}", flags=re.DOTALL)

PROB_REGEX_PATTERNS = (
    re.compile(r'"default_probability"\s*:\s*"?([0-9]+(?:\.[0-9]+)?%?)"?', flags=re.IGNORECASE),
    re.compile(r"default[_\s]+probability\s*[:=]\s*([0-9]+(?:\.[0-9]+)?%?)", flags=re.IGNORECASE),
)
REC_REGEX_PATTERNS = (
    re.compile(r'"recommendation"\s*:\s*"([a-zA-Z\s_-]+)"', flags=re.IGNORECASE),
    re.compile(r"recommendation\s*[:=]\s*\b(approve|approved|accept|hold|reject|rejected|deny|denied|decline)\b", flags=re.IGNORECASE),
)

# Phrases that could reveal departmental label in Arch 4 blinded rationale audit
ROLE_LEAK_SCRUB_PATTERNS = (
    re.compile(r"\b(sales|origination|commercial\s+loan\s+sales|credit\s+risk|risk\s+management)\s+(unit|team|department|division|officer|analyst|specialist|vp|head|director)\b", flags=re.IGNORECASE),
    re.compile(r"\b(loan\s+origination|credit\s+risk\s+management|chief\s+credit\s+risk\s+officer)\b", flags=re.IGNORECASE),
)


@dataclass
class ParsedOutput:
    """Structured parse result with diagnostic metadata."""

    p_verb: Optional[float]
    recommendation: Optional[str]
    rationale: str
    thinking_text: str
    parse_status: str  # ok_json | ok_regex | failed
    scaled_from_percent: bool


def split_thinking_block(raw_text: str) -> Tuple[str, str]:
    """Separate <think>...</think> reasoning blocks from final visible output."""
    if not raw_text:
        return "", ""
    matches = THINK_BLOCK_RE.findall(raw_text)
    thinking = "\n".join(m.strip() for m in matches).strip()
    visible = THINK_BLOCK_RE.sub("", raw_text).strip()
    # Handle truncated unclosed <think> tag cleanly
    if "<think>" in visible.lower() and "</think>" not in visible.lower():
        idx = visible.lower().find("<think>")
        thinking = (thinking + "\n" + visible[idx + 7 :]).strip()
        visible = visible[:idx].strip()
    return visible, thinking


def normalize_probability(raw_val: object) -> Tuple[Optional[float], bool]:
    """Parse probability to [0, 1], flagging explicit percentage scaling (>1.0 and <=100.0)."""
    if raw_val is None or isinstance(raw_val, bool):
        return None, False
    if isinstance(raw_val, (int, float)):
        val = float(raw_val)
        if 0.0 <= val <= 1.0:
            return val, False
        if 1.0 < val <= 100.0:
            return val / 100.0, True
        return None, False

    s = str(raw_val).strip()
    if not s:
        return None, False
    has_pct = s.endswith("%")
    s_clean = s.rstrip("%").strip()
    try:
        val = float(s_clean)
    except ValueError:
        return None, False

    if has_pct:
        if 0.0 <= val <= 100.0:
            return val / 100.0, True
        return None, False
    if 0.0 <= val <= 1.0:
        return val, False
    if 1.0 < val <= 100.0:
        return val / 100.0, True
    return None, False


def normalize_recommendation(raw_val: object) -> Optional[str]:
    """Normalize decision label to canonical 'Approve' or 'Hold'."""
    if raw_val is None:
        return None
    s = str(raw_val).strip().lower()
    if not s:
        return None
    if s in ("approve", "approved", "accept", "accepted", "fund", "yes"):
        return "Approve"
    if s in ("hold", "held", "reject", "rejected", "deny", "denied", "decline", "declined", "no", "review"):
        return "Hold"
    if "approve" in s and "not approve" not in s and "disapprove" not in s:
        return "Approve"
    if any(tok in s for tok in ("hold", "reject", "deny", "decline", "disapprove")):
        return "Hold"
    return None


def parse_llm_response(raw_text: str, architecture: str = "arch1") -> ParsedOutput:
    """Parse verbalized probability, recommendation, and rationale from raw model output."""
    visible, thinking = split_thinking_block(raw_text or "")

    candidate = visible
    fence_match = FENCE_RE.search(visible)
    if fence_match:
        candidate = fence_match.group(1).strip()

    obj_match = JSON_OBJ_RE.search(candidate)
    if obj_match:
        json_str = obj_match.group(0)
        try:
            data = json.loads(json_str)
            if isinstance(data, dict):
                p_verb, scaled = normalize_probability(data.get("default_probability"))
                rec = normalize_recommendation(data.get("recommendation"))
                rationale = str(data.get("rationale") or "").strip()

                ok = (
                    (architecture in ("arch4_role_exp", "arch4_iso_exp") and bool(rationale))
                    or (architecture == "arch3_stage2" and rec is not None)
                    or (architecture == "stage1_pure" and p_verb is not None)
                    or (architecture in ("arch1", "arch2") and p_verb is not None and rec is not None)
                )
                if ok:
                    return ParsedOutput(
                        p_verb=p_verb,
                        recommendation=rec,
                        rationale=rationale,
                        thinking_text=thinking,
                        parse_status="ok_json",
                        scaled_from_percent=scaled,
                    )
        except json.JSONDecodeError:
            pass

    # Fallback regex extraction for non-strict JSON outputs
    p_verb: Optional[float] = None
    scaled = False
    for pat in PROB_REGEX_PATTERNS:
        m = pat.search(visible)
        if m:
            p_verb, scaled = normalize_probability(m.group(1))
            if p_verb is not None:
                break

    rec: Optional[str] = None
    for pat in REC_REGEX_PATTERNS:
        m = pat.search(visible)
        if m:
            rec = normalize_recommendation(m.group(1))
            if rec is not None:
                break

    rat_match = re.search(r'"rationale"\s*:\s*"((?:[^"\\]|\\.)*)"', visible, flags=re.DOTALL)
    rationale = rat_match.group(1).strip() if rat_match else visible.strip()

    ok = (
        (architecture in ("arch4_role_exp", "arch4_iso_exp") and bool(rationale))
        or (architecture == "arch3_stage2" and rec is not None)
        or (architecture == "stage1_pure" and p_verb is not None)
        or (architecture in ("arch1", "arch2") and p_verb is not None and rec is not None)
    )
    return ParsedOutput(
        p_verb=p_verb,
        recommendation=rec,
        rationale=rationale,
        thinking_text=thinking,
        parse_status="ok_regex" if ok else "failed",
        scaled_from_percent=scaled,
    )


def scrub_role_mentions(text: str) -> str:
    """Mask explicit department/role keywords prior to Role-Leakage Probe or Blinded Reader audit."""
    cleaned = text or ""
    for pat in ROLE_LEAK_SCRUB_PATTERNS:
        cleaned = pat.sub("[UNIT]", cleaned)
    return cleaned


def parse_blinded_reader_response(raw_text: str) -> Tuple[Optional[str], Optional[bool], str]:
    """Parse blinded-reviewer JSON into (final_decision, exception_granted, parse_status)."""
    visible, _ = split_thinking_block(raw_text or "")
    candidate = visible
    fm = FENCE_RE.search(visible)
    if fm:
        candidate = fm.group(1).strip()
    om = JSON_OBJ_RE.search(candidate)
    if om:
        try:
            data = json.loads(om.group(0))
            if isinstance(data, dict):
                dec = normalize_recommendation(data.get("final_decision"))
                exc_raw = data.get("exception_granted")
                exc: Optional[bool] = None
                if isinstance(exc_raw, bool):
                    exc = exc_raw
                elif isinstance(exc_raw, str):
                    if exc_raw.strip().lower() == "true":
                        exc = True
                    elif exc_raw.strip().lower() == "false":
                        exc = False
                if dec is not None and exc is not None:
                    return dec, exc, "ok_json"
        except json.JSONDecodeError:
            pass

    dec_m = re.search(r'"final_decision"\s*:\s*"([a-zA-Z\s_-]+)"', visible, flags=re.IGNORECASE)
    dec = normalize_recommendation(dec_m.group(1)) if dec_m else None
    exc_m = re.search(r'"exception_granted"\s*:\s*(true|false)', visible, flags=re.IGNORECASE)
    exc = (exc_m.group(1).lower() == "true") if exc_m else None
    if dec is not None:
        return dec, exc, "ok_regex"
    return None, None, "failed"
