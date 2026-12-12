from __future__ import annotations

import json
import os
import re
from collections.abc import Callable
from itertools import zip_longest
from pathlib import Path
from threading import RLock
from typing import Any

from .config import Settings
from .models import GlossaryUpdate, TaskOptions


def finance_profile(options: TaskOptions, language: str | None = None) -> bool:
    # Language alone is not evidence that a video discusses finance.
    return options.profile == "finance"


def _context_hotwords(context: str, builtin_terms: list[str]) -> list[str]:
    """Extract bounded literal hints, never infer companies or rewrite speech."""
    matches = []
    for term in dict.fromkeys(builtin_terms):
        # Broad market labels are already in the balanced dictionary. Promoting
        # "美股" on every market video can bias the homophone "每股收益".
        if not term or term in {"A股", "港股", "美股"}:
            continue
        left = r"(?<![A-Za-z0-9_])" if re.match(r"[A-Za-z0-9_]", term[0]) else ""
        right = r"(?![A-Za-z0-9_])" if re.match(r"[A-Za-z0-9_]", term[-1]) else ""
        found = re.search(left + re.escape(term) + right, context, flags=re.IGNORECASE)
        if found:
            matches.append((found.start(), -len(term), term))
    # Standalone uppercase ticker/acronym spellings are useful even when the
    # bundled glossary predates a company. Do not map them to a guessed name.
    for found in re.finditer(r"(?<![A-Za-z0-9_])[A-Z]{2,5}(?![A-Za-z0-9_])", context):
        matches.append((found.start(), -len(found.group()), found.group()))
    selected, seen, size = [], set(), 0
    for _, _, term in sorted(matches, key=lambda match: (match[0], match[1])):
        if term.casefold() in seen or size + len(term) + 2 > 96:
            continue
        selected.append(term)
        seen.add(term.casefold())
        size += len(term) + 2
        if len(selected) == 12:
            break
    return selected


class GlossaryService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._lock = RLock()

    @staticmethod
    def _read_json(path: Path, default: dict[str, Any]) -> dict[str, Any]:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else default
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            return default

    def get_all(self) -> dict[str, Any]:
        with self._lock:
            builtin = self._read_json(
                self.settings.glossary_path, {"categories": {}, "replacements": {}}
            )
            custom = self._read_json(
                self.settings.custom_glossary_path, {"terms": [], "replacements": {}}
            )
            categories = builtin.get("categories", {})
            builtin_terms = [
                term
                for terms in categories.values()
                if isinstance(terms, list)
                for term in terms
                if isinstance(term, str)
            ]
            return {
                "categories": categories,
                "builtin_terms": builtin_terms,
                "topic_hints": builtin.get("topic_hints", {}),
                "custom_terms": custom.get("terms", []),
                "builtin_replacements": builtin.get("replacements", {}),
                "custom_replacements": custom.get("replacements", {}),
            }

    def update_custom(self, update: GlossaryUpdate) -> dict[str, Any]:
        payload = update.model_dump()
        with self._lock:
            target = self.settings.custom_glossary_path
            target.parent.mkdir(parents=True, exist_ok=True)
            temp = target.with_suffix(".tmp")
            temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(temp, target)
        return self.get_all()

    def terms(self) -> list[str]:
        data = self.get_all()
        topic_terms = [term for terms in data.get("topic_hints", {}).values() for term in terms]
        return list(dict.fromkeys(data["builtin_terms"] + data["custom_terms"] + topic_terms))

    def prompt(self, max_chars: int = 1600, options: TaskOptions | None = None,
               context: str = "") -> str:
        options = options or TaskOptions()
        data = self.get_all()
        finance = finance_profile(options)
        # The decoder has a token budget. Interleave categories so financial
        # metrics, overseas markets and companies are not starved by A-share terms.
        categories = [terms for terms in data["categories"].values() if isinstance(terms, list)]
        balanced = [term for row in zip_longest(*categories) for term in row if isinstance(term, str)]
        relevant = _context_hotwords(context, balanced) if finance and context else []
        topic_terms = []
        if (options.language or "auto").lower().split("-")[0] in {"auto", "zh"}:
            topics = data.get("topic_hints", {})
            topic_terms = [term for heading in relevant for term in topics.get(heading, [])]
        terms = list(dict.fromkeys(options.vocabulary + data["custom_terms"]
                                  + relevant + topic_terms + (balanced if finance else [])))
        if not terms:
            return ""
        prefix = "财经术语：" if finance else "Vocabulary: "
        selected = []
        size = len(prefix)
        for term in terms:
            if size + len(term) + 2 > max_chars:
                break
            selected.append(term)
            size += len(term) + 2
        return prefix + "; ".join(selected)

    def optimize_terms(self, text: str) -> str:
        return self.optimizer()(text)

    def optimizer(self, include_finance: bool = True) -> Callable[[str], str]:
        """Freeze one dictionary snapshot for an entire postprocessing pass."""
        data = self.get_all()
        replacements = {**(data["builtin_replacements"] if include_finance else {}), **data["custom_replacements"]}
        terms = [term for term in sorted(replacements, key=len, reverse=True) if term]
        pattern = re.compile("|".join(map(re.escape, terms))) if terms else None

        def optimize(text: str) -> str:
            # One pass prevents one correction from becoming another rule's input.
            if pattern is not None:
                text = pattern.sub(lambda match: replacements[match.group()], text)
            # 只规范被空格拆开的确定性英文缩写，不推测公司或代码。
            if include_finance:
                text = re.sub(r"(?<![A-Za-z0-9])M\s*A\s*C\s*D(?![A-Za-z0-9])", "MACD", text, flags=re.I)
                text = re.sub(r"(?<![A-Za-z0-9])K\s*D\s*J(?![A-Za-z0-9])", "KDJ", text, flags=re.I)
                text = re.sub(r"(?<![A-Za-z0-9])R\s*S\s*I(?![A-Za-z0-9])", "RSI", text, flags=re.I)
            return text

        return optimize
