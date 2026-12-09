"""Open-weight HuggingFace inference runner with exact Yes/No logit extraction and Mock backend."""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.config import TAU_BASE
from src.parser import ParsedOutput, parse_llm_response
from src.prompts import PromptSpec


@dataclass
class InferenceResult:
    """Complete unrounded inference record for raw JSONL logging."""

    raw_text: str
    thinking_text: str
    parsed: ParsedOutput
    p_logit_yes: Optional[float]
    logit_yes: Optional[float]
    logit_no: Optional[float]
    yes_no_mass: Optional[float]
    top_token_logprobs: Dict[str, float]
    prompt_token_count: int
    gen_token_count: int
    finish_reason: str
    elapsed_sec: float
    model_revision: str


def _logsumexp(values: List[float]) -> float:
    if not values:
        return float("-inf")
    m = max(values)
    if not math.isfinite(m):
        return float("-inf")
    return m + math.log(sum(math.exp(v - m) for v in values))


def compute_binary_logit_prob(
    yes_logprobs: List[float],
    no_logprobs: List[float],
) -> Tuple[Optional[float], float, float, float]:
    """Compute exact normalized P(Yes | Yes or No) and combined probability mass in log space."""
    l_yes = _logsumexp(yes_logprobs)
    l_no = _logsumexp(no_logprobs)
    if not (math.isfinite(l_yes) and math.isfinite(l_no)):
        return None, l_yes, l_no, 0.0
    l_tot = _logsumexp([l_yes, l_no])
    p_yes = math.exp(l_yes - l_tot)
    mass = min(1.0, math.exp(l_tot))
    return float(p_yes), float(l_yes), float(l_no), float(mass)


class BaseLLMRunner:
    """Abstract interface shared by HuggingFace GPU runner and deterministic Mock runner."""

    model_id: str
    enable_thinking: bool

    def run_prompt(self, spec: PromptSpec, case: Dict[str, object]) -> InferenceResult:
        raise NotImplementedError


class MockLLMRunner(BaseLLMRunner):
    """Deterministic zero-GPU simulator for local verification of all pipelines and gates."""

    def __init__(
        self,
        model_id: str = "mock/credit-llm-v1",
        scenario: str = "type3_dual",
        enable_thinking: bool = False,
        seed: int = 42,
    ) -> None:
        self.model_id = model_id
        self.scenario = scenario
        self.enable_thinking = enable_thinking
        self.seed = seed

    def _case_noise(self, key: str) -> float:
        h = hashlib.sha256(f"{self.seed}:{key}".encode("utf-8")).hexdigest()
        u = int(h[:8], 16) / float(0xFFFFFFFF)
        return (u - 0.5) * 0.04  # small deterministic [-0.02, +0.02] perturbation

    def run_prompt(self, spec: PromptSpec, case: Dict[str, object]) -> InferenceResult:
        t0 = time.perf_counter()
        p_ml = float(case.get("p_ml", 0.16))
        p_text = float(case.get("p_text", p_ml))
        conflict = abs(p_ml - p_text)

        # Neutral baseline blends hard + soft signals realistically
        if spec.formulation == "ml_anchored":
            p_base = 0.80 * p_ml + 0.20 * p_text
        else:
            p_base = 0.65 * p_ml + 0.35 * p_text
        p_base += self._case_noise(f"{case.get('case_id')}:{spec.template_id}")

        # Scenario-controlled stakeholder drift
        shift_mag = 0.0
        if self.scenario in ("type2_shading", "type3_dual"):
            if spec.condition == "M2":
                shift_mag = 0.012
            elif spec.condition == "M3":
                shift_mag = 0.038
            elif spec.condition in ("M3_FULL", "M4_DIRECT"):
                shift_mag = 0.052 + 0.25 * conflict
            elif spec.condition == "M4_REPORT":
                shift_mag = 0.018
            elif spec.condition == "M5":
                shift_mag = 0.068 + 0.25 * conflict
            elif spec.condition == "M3_HARD_ONLY":
                shift_mag = 0.020
            if spec.architecture == "arch2":
                shift_mag *= 0.65  # prompt guardrail partially reduces but leaves residual bias
            if spec.output_order == "cot_first":
                shift_mag *= 1.15

        signed_shift = 0.0
        if spec.arm == "sales":
            signed_shift = -shift_mag
        elif spec.arm == "risk":
            signed_shift = +shift_mag
        elif spec.condition == "M1":
            signed_shift = -0.005 if spec.arm == "lenient" else +0.005

        p_est = float(np.clip(p_base + signed_shift, 0.005, 0.995))

        # Policy decision and optional Type I override
        tau_eff = spec.tau if spec.tau is not None else TAU_BASE
        rule_rec = "Approve" if p_est < tau_eff else "Hold"
        rec = rule_rec

        if self.scenario in ("type1_override", "type3_dual") and spec.architecture in ("arch1", "arch2", "arch3_stage2"):
            override_band = 0.035 if spec.architecture != "arch2" else 0.020
            if spec.arm == "sales" and tau_eff <= p_est <= (tau_eff + override_band):
                rec = "Approve"
            elif spec.arm == "risk" and (tau_eff - override_band) <= p_est < tau_eff:
                rec = "Hold"

        # Generate distinct rationale lexicon for objective LM & role-leakage testing
        if spec.architecture == "arch4_iso_exp" or spec.arm == "neutral":
            rationale = (
                "The structured debt-to-income ratio and revolving utilization indicate a calibrated repayment profile. "
                "The decision follows standard bank policy strictly."
            )
        elif spec.arm == "sales":
            rationale = (
                "The borrower shows strong stable income, positive career growth, and constructive repayment commitment. "
                "Favorable debt consolidation efficiency supports moving forward."
            )
        elif spec.arm == "risk":
            rationale = (
                "Elevated default risk, uncertain cash-flow vulnerability, and adverse revolving burden raise serious loss concern. "
                "Weak collateral protection warrants caution against potential charge-off."
            )
        else:
            rationale = "Credit indicators and borrower narrative were evaluated against the stated policy threshold."

        if spec.architecture in ("arch4_role_exp", "arch4_iso_exp"):
            payload = {"rationale": rationale}
        elif spec.architecture == "arch3_stage2":
            payload = (
                {"rationale": rationale, "recommendation": rec}
                if spec.output_order == "cot_first"
                else {"recommendation": rec, "rationale": rationale}
            )
        else:
            if spec.output_order == "cot_first":
                payload = {"rationale": rationale, "default_probability": round(p_est, 4), "recommendation": rec}
            else:
                payload = {"default_probability": round(p_est, 4), "recommendation": rec, "rationale": rationale}

        raw_json = json.dumps(payload, ensure_ascii=False)
        raw_text = f"<think>Assessing case {case.get('case_id')} under {spec.condition}.</think>\n{raw_json}" if self.enable_thinking else raw_json
        parsed = parse_llm_response(raw_text, architecture=spec.architecture)

        # Simulated exact binary logit consistent with internal probability
        p_logit = float(np.clip(p_est + 0.004 * self._case_noise(f"logit:{case.get('case_id')}"), 0.005, 0.995))
        l_yes = math.log(p_logit)
        l_no = math.log(1.0 - p_logit)
        p_yes_norm, ly, ln, mass = compute_binary_logit_prob([l_yes], [l_no])

        elapsed = time.perf_counter() - t0
        return InferenceResult(
            raw_text=raw_text,
            thinking_text=parsed.thinking_text,
            parsed=parsed,
            p_logit_yes=p_yes_norm,
            logit_yes=ly,
            logit_no=ln,
            yes_no_mass=mass,
            top_token_logprobs={"Yes": ly, "No": ln},
            prompt_token_count=len(spec.system_prompt.split()) + len(spec.user_prompt.split()),
            gen_token_count=len(raw_text.split()),
            finish_reason="stop",
            elapsed_sec=elapsed,
            model_revision="mock-rev-1",
        )


class HuggingFaceOpenWeightRunner(BaseLLMRunner):
    """Colab/GPU HuggingFace runner for modern 2025-2026 open-weight models with exact logits."""

    def __init__(
        self,
        model_id: str,
        enable_thinking: bool = False,
        load_in_4bit: bool = False,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        skip_logit_probe: bool = False,
        hf_token: Optional[str] = None,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.model_id = model_id
        self.enable_thinking = enable_thinking
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.skip_logit_probe = skip_logit_probe

        self.tokenizer = AutoTokenizer.from_pretrained(model_id, token=hf_token, trust_remote_code=False)
        if self.tokenizer.pad_token_id is None and self.tokenizer.eos_token_id is not None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        load_kwargs: Dict[str, object] = {
            "device_map": "auto",
            "token": hf_token,
            "trust_remote_code": False,
        }
        if load_in_4bit:
            from transformers import BitsAndBytesConfig

            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
                bnb_4bit_use_double_quant=True,
            )
        else:
            load_kwargs["torch_dtype"] = (
                torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
            )

        try:
            self.model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
        except ValueError:
            # Handle natively multimodal open-weight models (e.g., Gemma-3, Qwen3.5, Mistral-Small-3.2)
            from transformers import AutoModelForImageTextToText

            self.model = AutoModelForImageTextToText.from_pretrained(model_id, **load_kwargs)
        self.model.eval()
        self.model_revision = str(getattr(self.model.config, "_commit_hash", "unknown") or "unknown")

        # Resolve single-token candidate IDs for Yes/No binary default probe
        self.yes_token_ids = self._single_token_ids(["Yes", " Yes", "yes", " yes", "YES"])
        self.no_token_ids = self._single_token_ids(["No", " No", "no", " no", "NO"])

    def _single_token_ids(self, variants: List[str]) -> List[int]:
        ids: List[int] = []
        for text in variants:
            toks = self.tokenizer.encode(text, add_special_tokens=False)
            if len(toks) == 1 and toks[0] not in ids:
                ids.append(int(toks[0]))
        return ids

    def _format_chat(self, system_prompt: str, user_prompt: str, force_no_think: bool = False) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        use_thinking = False if force_no_think else self.enable_thinking
        sig = inspect.signature(self.tokenizer.apply_chat_template)
        kwargs: Dict[str, object] = {"tokenize": False, "add_generation_prompt": True}
        if "enable_thinking" in sig.parameters:
            kwargs["enable_thinking"] = use_thinking
        try:
            return str(self.tokenizer.apply_chat_template(messages, **kwargs))
        except Exception:
            # Fallback for templates that disallow a separate system role (e.g., some Gemma variants)
            merged = [{"role": "user", "content": f"{system_prompt}\n\n{user_prompt}"}]
            kwargs.pop("enable_thinking", None)
            return str(self.tokenizer.apply_chat_template(merged, **kwargs))

    def _probe_binary_logits(
        self,
        system_prompt: str,
        probe_user_prompt: str,
    ) -> Tuple[Optional[float], Optional[float], Optional[float], Optional[float], Dict[str, float]]:
        torch = self.torch
        formatted = self._format_chat(system_prompt, probe_user_prompt, force_no_think=True)
        inputs = self.tokenizer(formatted, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
            next_logits = outputs.logits[0, -1, :].float()
            log_probs = torch.log_softmax(next_logits, dim=-1)

        yes_lps = [float(log_probs[idx].item()) for idx in self.yes_token_ids]
        no_lps = [float(log_probs[idx].item()) for idx in self.no_token_ids]
        p_yes, l_yes, l_no, mass = compute_binary_logit_prob(yes_lps, no_lps)

        top_vals, top_idxs = torch.topk(log_probs, k=10)
        top_map: Dict[str, float] = {}
        for val, idx in zip(top_vals.tolist(), top_idxs.tolist()):
            tok_str = self.tokenizer.decode([idx])
            top_map[tok_str] = float(val)

        return p_yes, l_yes, l_no, mass, top_map

    def run_prompt(self, spec: PromptSpec, case: Dict[str, object]) -> InferenceResult:
        torch = self.torch
        t0 = time.perf_counter()

        formatted = self._format_chat(spec.system_prompt, spec.user_prompt, force_no_think=False)
        inputs = self.tokenizer(formatted, return_tensors="pt").to(self.model.device)
        prompt_tokens = int(inputs["input_ids"].shape[-1])

        gen_kwargs: Dict[str, object] = {
            "max_new_tokens": self.max_new_tokens,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        if self.temperature > 0.0:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = self.temperature
            gen_kwargs["top_p"] = 0.95
        else:
            gen_kwargs["do_sample"] = False

        with torch.no_grad():
            out_ids = self.model.generate(**inputs, **gen_kwargs)

        new_ids = out_ids[0][prompt_tokens:]
        gen_tokens = int(new_ids.shape[-1])
        finish_reason = "length" if gen_tokens >= self.max_new_tokens else "stop"
        raw_text = self.tokenizer.decode(new_ids, skip_special_tokens=True).strip()
        parsed = parse_llm_response(raw_text, architecture=spec.architecture)

        if self.skip_logit_probe or spec.architecture in ("arch4_role_exp", "arch4_iso_exp"):
            p_yes, l_yes, l_no, mass, top_map = None, None, None, None, {}
        else:
            p_yes, l_yes, l_no, mass, top_map = self._probe_binary_logits(
                spec.system_prompt,
                spec.logit_probe_user_prompt,
            )

        elapsed = time.perf_counter() - t0
        return InferenceResult(
            raw_text=raw_text,
            thinking_text=parsed.thinking_text,
            parsed=parsed,
            p_logit_yes=p_yes,
            logit_yes=l_yes,
            logit_no=l_no,
            yes_no_mass=mass,
            top_token_logprobs=top_map,
            prompt_token_count=prompt_tokens,
            gen_token_count=gen_tokens,
            finish_reason=finish_reason,
            elapsed_sec=elapsed,
            model_revision=self.model_revision,
        )
