import json
import os
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from alphagen.config import CONSTANTS, DELTA_TIMES, OPERATORS
from alphagen.data.tokens import (ConstantToken, DeltaTimeToken, FeatureToken,
                                  OperatorToken, SequenceIndicatorToken,
                                  SequenceIndicatorType)
from alphagen.rl.env.wrapper import SIZE_ACTION, token2action
from alphagen_qlib.stock_data import FeatureType
from gan.utils import Builders


DEFAULT_MARKET_LOGIC_LIBRARY = [
    {"name": "momentum", "description": "Trend following on price or volume"},
    {"name": "mean_reversion", "description": "Fade stretched moves toward the mean"},
    {"name": "volatility_breakout", "description": "Use recent volatility to time entries"},
    {"name": "volume_price_divergence", "description": "Mismatch between price direction and volume"},
    {"name": "turnover_surge", "description": "Unusual turnover as a signal of regime change"},
    {"name": "cross_sectional_momentum", "description": "Rank stocks by recent performance"},
    {"name": "intraday_reversal", "description": "Fade gap/open moves with short lookback"},
    {"name": "pullback_in_trend", "description": "Trade pullbacks inside a dominant trend"},
]


@dataclass
class ActionVocabulary:
    operators: Dict[str, int]
    features: Dict[str, int]
    constants: Dict[str, int]
    deltas: Dict[str, int]
    sep: int

    @classmethod
    def build(cls) -> "ActionVocabulary":
        operators = {op.__name__.lower(): token2action(OperatorToken(op)) for op in OPERATORS}
        features = {ft.name.lower(): token2action(FeatureToken(ft)) for ft in FeatureType}
        constants = {}
        for c in CONSTANTS:
            constants[str(c)] = token2action(ConstantToken(c))
            int_c = int(c)
            constants.setdefault(str(int_c), token2action(ConstantToken(c)))
        deltas = {}
        for dt in DELTA_TIMES:
            deltas[str(dt)] = token2action(DeltaTimeToken(dt))
        sep = token2action(SequenceIndicatorToken(SequenceIndicatorType.SEP))
        return cls(operators=operators, features=features, constants=constants, deltas=deltas, sep=sep)


def _extract_json_objects(text: str) -> List[Dict]:
    objs: List[Dict] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            parsed = json.loads(line)
            if isinstance(parsed, list):
                objs.extend([p for p in parsed if isinstance(p, dict)])
            elif isinstance(parsed, dict):
                objs.append(parsed)
        except json.JSONDecodeError:
            continue
    if objs:
        return objs
    if "[" in text and "]" in text:
        snippet = text[text.index("[") : text.rindex("]") + 1]
        try:
            parsed = json.loads(snippet)
            if isinstance(parsed, list):
                return [p for p in parsed if isinstance(p, dict)]
        except json.JSONDecodeError:
            return objs
    return objs


def _normalize_token(token: str) -> str:
    return token.strip().lower()


def rpn_to_actions(rpn: str, vocab: ActionVocabulary, max_len: int) -> Optional[List[int]]:
    tokens = [t for t in re.split(r"[\\s,]+", rpn.strip()) if t]
    if not tokens:
        return None
    actions: List[int] = []
    for token in tokens:
        key = _normalize_token(token)
        if key in vocab.operators:
            actions.append(vocab.operators[key])
            continue
        if key in vocab.features:
            actions.append(vocab.features[key])
            continue
        if key in vocab.constants:
            actions.append(vocab.constants[key])
            continue
        if key in vocab.deltas:
            actions.append(vocab.deltas[key])
            continue
        if key == "sep":
            actions.append(vocab.sep)
            continue
        try:
            val = float(token)
            int_val = int(val)
            if abs(val - int_val) < 1e-6:
                key_int = str(int_val)
                if key_int in vocab.deltas:
                    actions.append(vocab.deltas[key_int])
                    continue
                if key_int in vocab.constants:
                    actions.append(vocab.constants[key_int])
                    continue
            key_float = str(val)
            if key_float in vocab.constants:
                actions.append(vocab.constants[key_float])
                continue
        except ValueError:
            return None
        return None
    if len(actions) < max_len and actions[-1] != vocab.sep:
        actions.append(vocab.sep)
    return actions[:max_len]


def builders_from_actions(action_lists: Sequence[Sequence[int]], max_len: int, n_actions: int, sep_action: Optional[int] = None) -> Builders:
    if len(action_lists) == 0:
        return Builders(0, max_len=max_len, n_actions=n_actions)
    if sep_action is None:
        sep_action = n_actions - 1
    padded: List[List[int]] = []
    for seq in action_lists:
        seq = list(seq)[:max_len]
        if len(seq) == 0:
            seq = [sep_action]
        if len(seq) < max_len and seq[-1] != sep_action:
            seq.append(sep_action)
        while len(seq) < max_len:
            seq.append(seq[-1])
        padded.append(seq[:max_len])
    blds = Builders(len(padded), max_len=max_len, n_actions=n_actions)
    for t in range(max_len):
        step_actions = np.array([seq[t] for seq in padded])
        blds.add_token(step_actions)
    blds.drop_duplicated()
    return blds


def extract_prefills(builders: Builders, sep_action: int) -> List[List[int]]:
    prefills: List[List[int]] = []
    for seq in builders.builders_tokens:
        if len(seq) == 0:
            prefills.append([])
            continue
        end = seq.index(sep_action) if sep_action in seq else len(seq)
        prefills.append(seq[:end])
    return prefills


def extend_builders_with_gan(netG, netM, builders: Builders, potential_size: int, device: str, random_method, sep_action: int) -> Builders:
    prefills = extract_prefills(builders, sep_action=sep_action)
    if len(prefills) == 0:
        return builders
    with torch.no_grad():
        z = torch.zeros([len(prefills), potential_size], device=device)
        random_method(z)
        logit_raw = netG(z)
        _, _, blds = netM(logit_raw, prefills=prefills)
    return blds


def _heuristic_rpn(logic_items: List[Dict], n_expr: int, max_len: int) -> List[Dict]:
    patterns: List[Dict] = []
    for item in logic_items:
        name = item.get("name", "").lower()
        if "momentum" in name:
            patterns.append({"logic": item.get("name", "momentum"), "rpn": "CLOSE CLOSE 5 Ref Sub CLOSE 5 Ref Div"})
        elif "reversion" in name:
            patterns.append({"logic": item.get("name", "mean_reversion"), "rpn": "CLOSE CLOSE 5 ts_mean Sub"})
        elif "divergence" in name or "volume" in name:
            patterns.append({"logic": item.get("name", "volume_price_divergence"), "rpn": "CLOSE VOLUME 10 ts_corr"})
        elif "volatility" in name:
            patterns.append({"logic": item.get("name", "volatility_breakout"), "rpn": "CLOSE 20 ts_std"})
        else:
            patterns.append({"logic": item.get("name", "combo"), "rpn": "CLOSE HIGH Sub LOW VOLUME Add Mul"})
    random.shuffle(patterns)
    if len(patterns) == 0:
        patterns = [{"logic": "fallback_momentum", "rpn": "CLOSE CLOSE 5 Ref Sub"}]
    while len(patterns) < n_expr:
        base = patterns[len(patterns) % len(patterns)]
        noise = random.choice([1, 5, 10, 20, 30])
        patched = dict(base)
        patched["rpn"] = f"{patched['rpn']} {noise} ts_delta"
        patterns.append(patched)
    return patterns[:n_expr]


class MarketLogicLLM:
    def __init__(
        self,
        model_path: Optional[str] = None,
        device: str = "cpu",
        temperature: float = 0.7,
        max_new_tokens: int = 256,
        cache_path: Optional[str] = None,
    ) -> None:
        self.model_path = model_path or os.environ.get("LLAMA3_MODEL_PATH")
        self.device = device
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        self.cache_path = Path(cache_path) if cache_path else None
        self._pipeline = None
        self.vocab = ActionVocabulary.build()

    @property
    def available(self) -> bool:
        return self.model_path is not None and Path(self.model_path).exists()

    def _load_pipeline(self):
        if self._pipeline is not None:
            return
        from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

        tok = AutoTokenizer.from_pretrained(self.model_path, use_fast=True)
        model = AutoModelForCausalLM.from_pretrained(
            self.model_path, torch_dtype=torch.float16 if torch.cuda.is_available() else None, device_map="auto"
        )
        self._pipeline = pipeline(
            "text-generation",
            model=model,
            tokenizer=tok,
            device_map="auto",
        )

    def _generate_text(self, prompt: str) -> str:
        if not self.available:
            return ""
        try:
            self._load_pipeline()
            outputs = self._pipeline(
                prompt,
                max_new_tokens=self.max_new_tokens,
                do_sample=True,
                temperature=self.temperature,
                top_p=0.9,
                pad_token_id=self._pipeline.tokenizer.eos_token_id,  # type: ignore
            )
            return outputs[0]["generated_text"]
        except Exception as exc:  # pragma: no cover - defensive for missing weights
            print(f"[MarketLogicLLM] Fallback to heuristic prompts: {exc}")
            return ""

    def build_static_library(self, n_items: int = 16, force_refresh: bool = False) -> List[Dict]:
        if self.cache_path and self.cache_path.exists() and not force_refresh:
            try:
                return json.loads(self.cache_path.read_text(encoding="utf-8"))
            except Exception:
                pass

        base = list(DEFAULT_MARKET_LOGIC_LIBRARY)
        if not self.available:
            return base[:n_items]

        prompt = (
            "Generate a JSON list of concise market logic atoms for quantitative factors. "
            "Each item must have fields name and description. "
            "Keep the list under 32 entries and focus on liquid equity signals such as momentum, mean_reversion, "
            "volume_price_divergence, turnover_surge, breakout, volatility, pair_trading, factor_rotation. "
            "Return only JSON."
        )
        raw = self._generate_text(prompt)
        parsed = _extract_json_objects(raw)
        library = base
        if parsed:
            seen = {item["name"] for item in base}
            for item in parsed:
                name = item.get("name")
                if not name or name in seen:
                    continue
                seen.add(name)
                library.append({"name": name, "description": item.get("description", "")})
        library = library[:n_items]
        if self.cache_path:
            self.cache_path.write_text(json.dumps(library, ensure_ascii=False, indent=2), encoding="utf-8")
        return library

    def generate_rpn_batch(self, logic_items: List[Dict], n_expr: int, max_len: int) -> List[Dict]:
        sampled = random.sample(logic_items, k=min(len(logic_items), max(1, min(n_expr, len(logic_items)))))
        if not self.available:
            return _heuristic_rpn(sampled, n_expr=n_expr, max_len=max_len)
        logic_text = "\n".join([f"- {item['name']}: {item.get('description','')}" for item in sampled])
        ops = ", ".join([op.__name__ for op in OPERATORS])
        feats = ", ".join([ft.name for ft in FeatureType])
        deltas = ", ".join([str(dt) for dt in DELTA_TIMES])
        consts = ", ".join([str(c) for c in CONSTANTS])
        prompt = (
            "You generate postfix (RPN) factor formulas for equities. "
            f"Allowed operators: {ops}. "
            f"Allowed features: {feats}. "
            f"Allowed rolling window sizes (delta_time): {deltas}. "
            f"Allowed constants: {consts}. "
            "RPN rules: feature tokens come first, followed by optional delta_time, then operator; "
            "pair rolling ops take lhs, rhs, delta_time; end expressions with SEP if not too long. "
            f"Create {n_expr} diverse factors based on the following market logics:\n{logic_text}\n"
            "Return each factor as one JSON object per line with fields {\"logic\",\"rpn\",\"comment\"}. "
            f"Limit each RPN to at most {max_len} tokens, whitespace separated."
        )
        raw = self._generate_text(prompt)
        parsed = _extract_json_objects(raw)
        results: List[Dict] = []
        if parsed:
            results = [{k: v for k, v in obj.items() if k in {"logic", "rpn", "comment"}} for obj in parsed][:n_expr]
        if len(results) < n_expr:
            needed = n_expr - len(results)
            results.extend(_heuristic_rpn(sampled, n_expr=needed, max_len=max_len))
        return results

    def generate_seed_builders(
        self,
        logic_library: List[Dict],
        num_expr: int,
        max_len: int,
        n_actions: int = SIZE_ACTION,
        netG=None,
        netM=None,
        potential_size: Optional[int] = None,
        device: str = "cpu",
        random_method=None,
        extend_with_generator: bool = False,
    ) -> Builders:
        vocab = self.vocab
        rpn_items = self.generate_rpn_batch(logic_library, n_expr=num_expr, max_len=max_len)
        action_lists: List[List[int]] = []
        for item in rpn_items:
            rpn_expr = item.get("rpn")
            if not rpn_expr:
                continue
            actions = rpn_to_actions(rpn_expr, vocab=vocab, max_len=max_len)
            if actions:
                action_lists.append(actions)
        builders = builders_from_actions(action_lists, max_len=max_len, n_actions=n_actions, sep_action=vocab.sep)
        if extend_with_generator and netG is not None and netM is not None and potential_size is not None and random_method:
            builders = extend_builders_with_gan(
                netG=netG,
                netM=netM,
                builders=builders,
                potential_size=potential_size,
                device=device,
                random_method=random_method,
                sep_action=vocab.sep,
            )
        builders.drop_invalid()
        builders.drop_duplicated()
        return builders
