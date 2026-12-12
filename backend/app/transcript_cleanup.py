"""Conservative, auditable cleanup; never use a reference transcript to rewrite ASR."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from difflib import SequenceMatcher
from itertools import groupby

from .models import SubtitleSegment, TaskOptions

TOKEN = re.compile(
    r"[\u4e00-\u9fff]|[^\W_\u4e00-\u9fff]+(?:['’\-][^\W_\u4e00-\u9fff]+)*|[+−\-<>=≤≥%％‰$¥￥€£]", re.UNICODE
)
PROTECTED = set(
    "no not never neither without cannot can't don't doesn't isn't wasn't aren't weren't zero one two three four five six seven eight nine ten hundred thousand million billion increase decrease higher lower before after true false correct incorrect".split()
)
# Chinese is tokenized one character at a time. Protect quantities, negation,
# direction and trading actions in fuzzy matches just as we do for English.
PROTECTED.update("不没未无非否别勿涨跌升降上下增减买卖盈亏赚赔多空高低正负超仅零〇一二两三四五六七八九十百千万亿点元美港欧镑分角倍成+−-<>=≤≥%‰$¥€£")


def tokens(text: str) -> list[str]:
    return [
        unicodedata.normalize("NFKC", m.group()).casefold().replace("’", "'")
        for m in TOKEN.finditer(text)
    ]


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def join_texts(texts: Iterable[str]) -> str:
    result = ""
    for text in texts:
        text = normalize_whitespace(text)
        if not text:
            continue
        # CJK characters are natural boundaries; Latin letters need a space.
        separator = (
            ""
            if not result
            or re.search(r"[\u4e00-\u9fff，。！？]$", result)
            and re.match(r"[\u4e00-\u9fff]", text)
            else " "
        )
        result += separator + text
    return result


def _similarity(left: list[str], right: list[str]) -> float:
    def critical(items):
        return [item for item in items if item in PROTECTED or any(c.isdigit() for c in item)]

    if critical(left) != critical(right):
        return 0.0
    return SequenceMatcher(None, left, right, autojunk=False).ratio()


@dataclass(frozen=True)
class TokenOverlap:
    left_tokens: int
    right_tokens: int
    similarity: float


def find_token_overlap(
    left: str,
    right: str,
    similarity: float = 0.92,
    min_tokens: int = 4,
    max_tokens: int = 96,
) -> TokenOverlap | None:
    """Match only a suffix to a prefix. Callers must establish temporal overlap."""
    a, b = tokens(left)[-max_tokens:], tokens(right)[:max_tokens]
    for count in range(min(len(a), len(b)), min_tokens - 1, -1):
        if a[-count:] == b[:count]:
            return TokenOverlap(count, count, 1.0)
    for count in range(len(a), min_tokens - 1, -1):
        for size in (count, count - 1, count + 1):
            if not min_tokens <= size <= len(b):
                continue
            score = _similarity(a[-count:], b[:size])
            if score >= similarity:
                return TokenOverlap(count, size, score)
    return None


def merge_transcript_text(
    left: str, right: str, similarity: float = 0.92
) -> tuple[str, TokenOverlap | None]:
    """Reusable lexical merge for transcripts already known to overlap in audio."""
    overlap = find_token_overlap(left, right, similarity)
    if overlap:
        spans = list(TOKEN.finditer(right))
        right = (
            right[spans[overlap.right_tokens].start() :]
            if len(spans) > overlap.right_tokens
            else ""
        )
    return join_texts([left, right]), overlap


def _trim_prefix(segments: list[SubtitleSegment], count: int) -> list[SubtitleSegment]:
    result = []
    for segment in segments:
        spans = list(TOKEN.finditer(segment.text))
        if count >= len(spans):
            count -= len(spans)
            continue
        item = segment.model_copy(deep=True)
        if count:
            cut = spans[count].start()
            # Prefer model word timing; proportional fallback is explicitly approximate.
            consumed = 0
            kept_words = []
            for word in item.words:
                consumed += len(tokens(word.text))
                if consumed > count:
                    kept_words.append(word)
            item.start = (
                min(item.end - 0.001, kept_words[0].start)
                if kept_words
                else min(
                    item.end - 0.001, item.start + (item.end - item.start) * cut / len(item.text)
                )
            )
            item.text = item.text[cut:].strip()
            item.words = kept_words
            count = 0
        result.append(item)
    return result


def _matched_word_span(
    segments: list[SubtitleSegment], count: int, suffix: bool
) -> tuple[float, float] | None:
    words = [word for segment in segments for word in segment.words]
    if not words or any(not segment.words for segment in segments):
        return None
    selected = []
    for word in reversed(words) if suffix else words:
        selected.append(word)
        count -= len(tokens(word.text))
        if count <= 0:
            break
    return min(w.start for w in selected), max(w.end for w in selected)


def _short_timed_chunk_overlap(
    left: list[SubtitleSegment], right: list[SubtitleSegment], start: float, end: float
) -> TokenOverlap | None:
    """Accept short exact echoes only when aligned word times identify the same speech."""
    def aligned_words(segments):
        aligned = []
        word_index = 0
        for segment in segments:
            if not segment.words:
                return None
            current = []
            for word in segment.words:
                if word.end <= word.start:
                    return None
                current.extend((token, word.start, word.end, word_index) for token in tokens(word.text))
                word_index += 1
            if [item[0] for item in current] != tokens(segment.text):
                return None
            aligned.extend(current)
        return aligned

    a, b = aligned_words(left), aligned_words(right)
    if not a or not b:
        return None
    for count in range(min(3, len(a), len(b)), 0, -1):
        matched_a, matched_b = a[-count:], b[:count]
        if [item[0] for item in matched_a] != [item[0] for item in matched_b]:
            continue
        # Do not trim halfway through a word that spans multiple CJK tokens.
        if ((len(a) > count and a[-count - 1][3] == matched_a[0][3])
                or (len(b) > count and b[count][3] == matched_b[-1][3])):
            continue
        same_speech = True
        for first, second in zip(matched_a, matched_b, strict=True):
            intersection = max(0, min(first[2], second[2], end) - max(first[1], second[1], start))
            # Require substantial overlap relative to *both* word durations;
            # a broad timestamp enclosing a distinct short word is insufficient.
            if intersection / max(first[2] - first[1], second[2] - second[1]) < .5:
                same_speech = False
                break
        if same_speech:
            return TokenOverlap(count, count, 1.0)
    return None


def merge_chunk_segments(
    segments: list[SubtitleSegment], similarity: float = 0.92
) -> tuple[list[SubtitleSegment], list[dict]]:
    result: list[SubtitleSegment] = []
    changes: list[dict] = []
    for _, group in groupby(segments, key=lambda s: s.chunk_index):
        incoming = [s.model_copy(deep=True) for s in group]
        if not incoming:
            continue
        first = incoming[0]
        previous_end = result[-1].chunk_end if result else None
        if (
            result
            and first.chunk_start is not None
            and previous_end is not None
            and first.chunk_start < previous_end
        ):
            left = [s for s in result if s.end > first.chunk_start and s.start < previous_end]
            right = [s for s in incoming if s.start < previous_end]
            overlap = find_token_overlap(
                join_texts(s.text for s in left), join_texts(s.text for s in right), similarity
            )
            if overlap:
                a = _matched_word_span(left, overlap.left_tokens, suffix=True)
                b = _matched_word_span(right, overlap.right_tokens, suffix=False)
                if a and b and min(a[1], b[1]) <= max(a[0], b[0]):
                    overlap = None  # Same words, but word timing identifies separate utterances.
            if overlap is None:
                overlap = _short_timed_chunk_overlap(left, right, first.chunk_start, previous_end)
            if overlap:
                removed = join_texts(s.text for s in right)
                spans = list(TOKEN.finditer(removed))
                removed = removed[: spans[overlap.right_tokens - 1].end()]
                changes.append(
                    {
                        "type": "chunk_overlap",
                        "chunk_index": first.chunk_index,
                        "start": first.chunk_start,
                        "end": previous_end,
                        "removed_text": removed,
                        "removed_tokens": overlap.right_tokens,
                        "similarity": overlap.similarity,
                    }
                )
                incoming = _trim_prefix(incoming, overlap.right_tokens)
                if incoming and overlap.similarity < 1:
                    incoming[0].review_flags.append("fuzzy_chunk_overlap")
            elif left and right:
                incoming[0].review_flags.append("unresolved_chunk_overlap")
        result.extend(incoming)
    return result, changes


def _temporal_overlap(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    intersection = max(0.0, min(a_end, b_end) - max(a_start, b_start))
    return intersection / max(0.01, min(a_end - a_start, b_end - b_start))


def _remove_timed_word_echoes(segment: SubtitleSegment, changes: list[dict]) -> SubtitleSegment:
    spans = list(TOKEN.finditer(segment.text))
    if len(spans) != len(segment.words) or any(
        tokens(w.text) != tokens(m.group()) for w, m in zip(segment.words, spans, strict=False)
    ):
        return segment
    removed = []
    for index in range(1, len(segment.words)):
        a, b = segment.words[index - 1 : index + 1]
        if (
            tokens(a.text) == tokens(b.text)
            and _temporal_overlap(a.start, a.end, b.start, b.end) >= 0.5
        ):
            removed.append(index)
    if not removed:
        return segment
    item = segment.model_copy(deep=True)
    for index in reversed(removed):
        end = spans[index + 1].start() if index + 1 < len(spans) else len(item.text)
        item.text = item.text[: spans[index].start()] + item.text[end:]
        changes.append(
            {
                "type": "word_echo",
                "start": item.words[index].start,
                "end": item.words[index].end,
                "removed_text": item.words[index].text,
            }
        )
        del item.words[index]
    item.text = normalize_whitespace(item.text)
    return item


def _remove_fast_phrase_loops(
    segment: SubtitleSegment, changes: list[dict], similarity: float
) -> SubtitleSegment:
    item = segment.model_copy(deep=True)
    values = tokens(item.text)
    # Text repetition alone is not proof: keep stutters, emphasis and normal-speed speech.
    if len(values) / max(item.end - item.start, 0.01) <= 8:
        return item
    if len(values) / max(item.end - item.start, 0.01) > 30:
        for start in range(len(values)):
            end = start + 1
            while end < len(values) and values[end] == values[start]:
                end += 1
            if end - start >= 12:
                spans = list(TOKEN.finditer(item.text))
                begin_char = spans[start + 1].start()
                end_char = spans[end].start() if end < len(spans) else len(item.text)
                changes.append(
                    {
                        "type": "word_loop",
                        "start": item.start,
                        "end": item.end,
                        "removed_text": item.text[begin_char:end_char],
                        "copies_removed": end - start - 1,
                    }
                )
                item.text = normalize_whitespace(item.text[:begin_char] + item.text[end_char:])
                item.words = []
                return _remove_fast_phrase_loops(item, changes, similarity)
    for width in range(min(24, len(values) // 3), 2, -1):
        for start in range(len(values) - width * 3 + 1):
            phrase = values[start : start + width]
            if len(set(phrase)) < 2:
                continue
            count = 1
            while (
                start + (count + 1) * width <= len(values)
                and _similarity(phrase, values[start + count * width : start + (count + 1) * width])
                >= similarity
            ):
                count += 1
            if count < 3:
                continue
            spans = list(TOKEN.finditer(item.text))
            begin = spans[start + width].start()
            end = (
                spans[start + count * width].start()
                if start + count * width < len(spans)
                else len(item.text)
            )
            changes.append(
                {
                    "type": "fast_phrase_loop",
                    "start": item.start,
                    "end": item.end,
                    "removed_text": item.text[begin:end],
                    "copies_removed": count - 1,
                }
            )
            item.text = normalize_whitespace(item.text[:begin] + item.text[end:])
            item.words = []  # Changed text cannot retain an assumed one-to-one word alignment.
            return _remove_fast_phrase_loops(item, changes, similarity)
    return item


def remove_asr_duplicates(
    segments: list[SubtitleSegment], similarity: float = 0.96
) -> tuple[list[SubtitleSegment], list[dict]]:
    result: list[SubtitleSegment] = []
    changes: list[dict] = []
    for segment in segments:
        item = _remove_fast_phrase_loops(
            _remove_timed_word_echoes(segment, changes), changes, similarity
        )
        if result:
            previous = result[-1]
            a, b = tokens(previous.text), tokens(item.text)
            if a and b and a[-1] == b[0] and -0.25 <= item.start - previous.end <= 0.25:
                aligned = (
                    previous.words
                    and item.words
                    and len(tokens(previous.words[-1].text)) == len(tokens(item.words[0].text)) == 1
                    and all(
                        tokens(s.text) == tokens(join_texts(w.text for w in s.words))
                        for s in (previous, item)
                    )
                )
                if (
                    aligned
                    and _temporal_overlap(
                        previous.words[-1].start,
                        previous.words[-1].end,
                        item.words[0].start,
                        item.words[0].end,
                    )
                    >= 0.5
                ):
                    changes.append(
                        {
                            "type": "word_echo",
                            "start": item.words[0].start,
                            "end": item.words[0].end,
                            "removed_text": item.words[0].text,
                        }
                    )
                    remaining = _trim_prefix([item], 1)
                    if not remaining:
                        continue
                    item = remaining[0]
                    b = tokens(item.text)
                else:
                    item.review_flags.append(f"possible_boundary_repeat: {b[0]}")
            same = min(len(a), len(b)) >= 4 and _similarity(a, b) >= similarity
            intersects = (
                _temporal_overlap(previous.start, previous.end, item.start, item.end) >= 0.5
            )
            if previous.words and item.words:
                intersects = (
                    _temporal_overlap(
                        min(w.start for w in previous.words),
                        max(w.end for w in previous.words),
                        min(w.start for w in item.words),
                        max(w.end for w in item.words),
                    )
                    >= 0.5
                )
            too_fast = len(b) / max(item.end - item.start, 0.01) > 8
            if same and (intersects or too_fast and item.start - previous.end <= 0.25):
                changes.append(
                    {
                        "type": "segment_echo",
                        "start": item.start,
                        "end": item.end,
                        "removed_text": item.text,
                        "similarity": _similarity(a, b),
                    }
                )
                previous.end = max(previous.end, item.end)
                if a != b:
                    previous.review_flags.append("fuzzy_duplicate_removed")
                continue
        result.append(item)
    return result, changes


def uncertain_review_word(word, threshold: float, finance: bool = False) -> bool:
    """Prioritize strong uncertainty; financial quantities/directions stay sensitive.

    Word probability is a review signal, not an accuracy percentage. Moderate
    uncertainty in a single function word should not mark a whole cue red.
    """
    if word.probability is None or not TOKEN.search(word.text):
        return False
    critical = finance and bool(re.search(
        r"\d|[%％]|涨|跌|亏|盈利|买|卖|增持|减持|营收|利润|市盈率|市净率|市值|收益|利率|估值|不|未|无|高于|低于",
        word.text,
    ) or re.fullmatch(r"[零〇一二两三四五六七八九十百千万亿点]+(?:元|股|倍|美元)?", word.text.strip()))
    return word.probability < (threshold if critical else min(threshold, .2))


def flag_uncertain_terms(segment: SubtitleSegment, vocabulary: list[str], threshold: float, finance: bool = False) -> None:
    values = tokens(segment.text)
    for word in segment.words:
        if uncertain_review_word(word, threshold, finance):
            segment.review_flags.append(f"low_confidence_word: {word.text.strip()}")
    for term in vocabulary:
        target = tokens(term.replace("-", " "))
        if not target:
            continue
        signature = "".join(target)
        candidates = []
        exact = False
        for size in {max(1, len(target) - 1), len(target), len(target) + 1}:
            for index in range(len(values) - size + 1):
                candidate = values[index : index + size]
                spelling = "".join(candidate).replace("-", "")
                exact = exact or spelling == signature
                # Character similarity is only a review signal, never a replacement rule.
                score = SequenceMatcher(None, spelling, signature, autojunk=False).ratio()
                if spelling != signature and score >= 0.8:
                    candidates.append((score, " ".join(candidate)))
        if candidates and not exact:
            segment.review_flags.append(f"check_glossary_term: {max(candidates)[1]} → {term}")
    segment.review_flags = list(dict.fromkeys(segment.review_flags))
    segment.low_confidence = (
        segment.low_confidence
        or bool(segment.review_flags)
        or (segment.confidence is not None and segment.confidence < threshold)
    )


def refresh_review_annotations(task, threshold: float) -> None:
    """Update review hints only; preserve saved text, timing, scores and raw ASR."""
    if task.quality_metrics.get("user_edited"):
        return
    raw_words = [w for s in task.raw_segments for w in s.words]
    for segment in task.segments:
        flags = [f for f in segment.review_flags if not f.startswith("low_confidence_word: ")]
        text_units = "".join(tokens(segment.text))
        words = segment.words or [w for w in raw_words
            if segment.start <= (w.start + w.end) / 2 < segment.end]
        flags.extend(f"low_confidence_word: {w.text.strip()}" for w in words
            if uncertain_review_word(w, threshold, task.options.profile == "finance")
            and "".join(tokens(w.text)) in text_units)
        segment.review_flags = list(dict.fromkeys(flags))
        segment.low_confidence = bool(flags) or (
            segment.confidence is not None and segment.confidence < threshold
        )
    task.quality_metrics["formatted_review_count"] = sum(s.low_confidence for s in task.segments)


def split_word_boundary_count(formatted: str, source: str | None) -> int | None:
    """Count provable formatting cuts using the text BEFORE formatting, not a dictionary guess."""
    if source is None:
        return None
    a = [(i, c) for i, c in enumerate(formatted) if not c.isspace()]
    b = [(i, c) for i, c in enumerate(source) if not c.isspace()]
    if [c for _, c in a] != [c for _, c in b]:
        return None
    count = 0
    for index in range(1, len(a)):
        left, right = a[index - 1][0], a[index][0]
        original_left, original_right = b[index - 1][0], b[index][0]
        if "\n" in formatted[left + 1 : right] and original_right == original_left + 1:
            if re.fullmatch(
                r"[^\W\d_\u4e00-\u9fff]{2}", source[original_left : original_right + 1]
            ):
                count += 1
    return count


def quality_metrics(text: str, source_text: str | None = None, similarity: float = 0.96) -> dict:
    values = tokens(text)
    sentences = [
        tokens(s) for s in re.split(r"(?<=[.!?。！？])\s+", normalize_whitespace(text)) if tokens(s)
    ]
    duplicate_sentences = sum(
        _similarity(a, b) >= similarity for a, b in zip(sentences, sentences[1:], strict=False)
    )
    ngrams = Counter(tuple(values[i : i + 4]) for i in range(max(0, len(values) - 3)))
    repeated = sum(count - 1 for count in ngrams.values())
    return {
        "word_count": len(values),
        "sentence_count": len(sentences),
        "average_sentence_length": round(len(values) / max(1, len(sentences)), 2),
        "duplicate_sentence_percentage": round(
            100 * duplicate_sentences / max(1, len(sentences)), 2
        ),
        "repeated_ngram_percentage": round(100 * repeated / max(1, sum(ngrams.values())), 2),
        "suspiciously_short_lines": sum(0 < len(line.strip()) <= 3 for line in text.splitlines()),
        "potential_split_word_boundaries": len(re.findall(r"[^\W\d_\u4e00-\u9fff]\n[a-z]", text)),
        "split_word_boundaries": split_word_boundary_count(text, source_text),
        "consecutive_duplicate_words": sum(
            a == b for a, b in zip(values, values[1:], strict=False)
        ),
    }


# Same-length spellings only. Require local evidence beyond the ambiguous word.
# Each window is read from the first pass, so one change cannot justify another.
_FINANCE_SPELLINGS = (
    ("劳动率需求", "劳动力需求", r"就业|职位空缺|非农|劳动力市场|失业率"),
    ("指数成本股", "指数成分股", r"标普|沪深|纳指|纳斯达克|罗素|上证|道指|恒生|权重"),
    ("标普成本股", "标普成分股", r"指数|上涨|下跌|权重|广度"),
    ("标谱", "标普", r"标普|道指|纳指|纳斯达克|标谱500"),
    ("出没出底", "触没触底", r"反弹|回调|筑底|股价|大盘|走势|新低"),
    ("费办", "费半", r"半导体|费半|SOXX"),
    ("收集中心", "数据中心", r"数据中心"),
    ("看红矿", "看红框", r"图表|图中|红框|蓝框|绿框|框出|每股收益"),
    ("压轴情况", "押注情况", r"博彩|赔率|预测市场|选举"),
    ("迎面", "赢面", r"交易|操作点位|买入|卖出|获利|止损|盈亏"),
)
_SPELLING_RULES = {source: (target, re.compile(evidence, re.I)) for source, target, evidence in _FINANCE_SPELLINGS}
_AMBIGUOUS_FINANCE = re.compile("|".join(map(re.escape, _SPELLING_RULES)))
_USAGE = {
    "费办": re.compile(r"(?<![收付缴免自资])费办(?![理公事法证卡])"),
    "收集中心": re.compile(r"(?<!垃圾)(?<!废品)(?<!回收)(?<!样本)(?<!信息)(?<!数据)收集中心(?=的?(?:过度)?(?:扩张|建设|投资|算力|用电|延期))"),
    "迎面": re.compile(r"迎面(?=(?:很|更|较|非常|相当|最|不|太|有多|比较)[大小高低])"),
    "看红矿": re.compile(r"看红矿(?=的部分|中|里|内|标出|所示)"),
}


def correct_finance_spellings(
    segments: list[SubtitleSegment], changes: list[dict], protected_terms: Iterable[str],
) -> None:
    protected = set(protected_terms)
    texts = [s.text for s in segments]
    for index, segment in enumerate(segments):
        original = texts[index]
        if not _AMBIGUOUS_FINANCE.search(original):
            continue
        nearby = " ".join(
            texts[j] for j in range(max(0, index - 1), min(len(texts), index + 2))
            if segments[j].end >= segment.start - 5 and segments[j].start <= segment.end + 5
        )

        def spelling(match: re.Match) -> str:
            source = match.group()
            target, evidence = _SPELLING_RULES[source]
            if not evidence.search(nearby):
                return source
            if source in _USAGE and not _USAGE[source].match(original, match.start()):
                return source
            if any((term in source or source in term) and term in original for term in protected):
                return source
            return target

        corrected = _AMBIGUOUS_FINANCE.sub(spelling, original)
        if corrected == original:
            continue
        # Word timestamps can span multiple characters or only part of a term.
        # Only remap the copied words when all the character offsets match.
        aligned = "".join(word.text for word in segment.words)
        if aligned.strip() == original and len(corrected) == len(original):
            updated = aligned.replace(original, corrected, 1)
            offset = 0
            for word in segment.words:
                end = offset + len(word.text)
                word.text = updated[offset:end]
                offset = end
        changes.append({"type": "finance_context", "start": segment.start, "end": segment.end,
                        "before": original, "after": corrected})
        segment.text = corrected


def cleanup_transcript(
    raw: list[SubtitleSegment],
    options: TaskOptions,
    optimize_text: Callable[[str], str] = lambda text: text,
    threshold: float = 0.55,
    asr: bool = True,
    protected_terms: Iterable[str] = (),
) -> tuple[list[SubtitleSegment], list[dict], dict]:
    merged, changes = merge_chunk_segments(raw, options.merge_similarity)
    if asr:
        merged, duplicates = remove_asr_duplicates(merged, options.duplicate_similarity)
        changes.extend(duplicates)
        if options.profile == "finance" and (options.language or "auto").split("-")[0] in {"zh", "auto"}:
            correct_finance_spellings(merged, changes, [*options.vocabulary, *protected_terms])
    for segment in merged:
        before = segment.text
        segment.text = normalize_whitespace(optimize_text(before))
        if segment.text != normalize_whitespace(before):
            changes.append(
                {
                    "type": "explicit_text_rule",
                    "start": segment.start,
                    "end": segment.end,
                    "before": before,
                    "after": segment.text,
                }
            )
        flag_uncertain_terms(segment, options.vocabulary, threshold, options.profile == "finance")
    merged = [s for s in merged if s.text]
    return (
        merged,
        changes,
        {
            "raw": quality_metrics(
                "\n".join(s.text for s in raw), similarity=options.duplicate_similarity
            ),
            "cleaned": quality_metrics(
                join_texts(s.text for s in merged), similarity=options.duplicate_similarity
            ),
            "chunk_boundary_duplicate_count": sum(c["type"] == "chunk_overlap" for c in changes),
            "duplicate_removal_count": sum(
                c["type"] in {"word_echo", "word_loop", "fast_phrase_loop", "segment_echo"}
                for c in changes
            ),
            "review_segment_count": sum(bool(s.review_flags) for s in merged),
        },
    )
