from __future__ import annotations

import html
import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable
from datetime import datetime, timezone
from itertools import groupby
from pathlib import Path
from typing import Any

from .models import SubtitleSegment, TaskHeader, TaskRecord
from .transcript_cleanup import TOKEN, join_texts, normalize_whitespace, tokens, uncertain_review_word
from .utils import sanitize_filename

CHINESE_DIGITS = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
SMALL_UNITS = {"十": 10, "百": 100, "千": 1000}


def chinese_number_to_arabic(value: str) -> str | None:
    """Convert a conservative subset of spoken Chinese numbers."""
    value = value.strip()
    if not value:
        return None
    if "点" in value:
        integer, decimal = value.split("点", 1)
        integer_value = chinese_number_to_arabic(integer) or ("0" if not integer else None)
        if integer_value is None or not decimal or any(c not in CHINESE_DIGITS for c in decimal):
            return None
        return f"{integer_value}." + "".join(str(CHINESE_DIGITS[c]) for c in decimal)
    if all(c in CHINESE_DIGITS for c in value):
        # Sequences such as 六零零五一九 are digit-by-digit (codes); ordinary amounts are
        # only converted by context-specific regexes below.
        return "".join(str(CHINESE_DIGITS[c]) for c in value)
    total = 0
    current = 0
    last_unit = 10000
    previous_digit = False
    explicit_zero = False
    for char in value:
        if char in CHINESE_DIGITS:
            if previous_digit and current != 0:
                return None  # e.g. 二三十 is an approximation, not 三十.
            current = CHINESE_DIGITS[char]
            explicit_zero = explicit_zero or current == 0
            previous_digit = True
        elif char in SMALL_UNITS:
            unit = SMALL_UNITS[char]
            if unit >= last_unit or (not previous_digit and unit != 10):
                return None
            if previous_digit and current == 0:
                return None
            total += (current or 1) * unit
            current = 0
            last_unit = unit
            previous_digit = False
            explicit_zero = False
        else:
            return None
    # 一百二 / 一千二 are colloquial and ambiguous; never turn them into 102/1002.
    if current and last_unit >= 100 and not explicit_zero:
        return None
    return str(total + current)


NUMERAL = r"[零〇一二两三四五六七八九十百千点]+"
NUMBER_LEFT = r"(?<![零〇一二两三四五六七八九十百千万亿点\d])"


def _financial_number(value: str) -> str | None:
    # Digit sequences are valid stock codes, but 二三倍 is not necessarily 23倍.
    integer = value.split('点', 1)[0]
    if len(integer) > 1 and all(c in CHINESE_DIGITS for c in integer):
        return None
    return chinese_number_to_arabic(value)


_SPOKEN_PERCENT_RANGE = re.compile(
    r"(?<![\d.．,+\-−＋－])(?P<first>[1-9])0[%％]几"
    r"(?:(?P<link>(?:掉|降|涨|跌|回|升)到了?)(?P<last>[1-9])0[%％]几"
    r"(?!乎|个|天|日|月|年|周|次|点|只|家|季|小时|分钟|倍|笔)"
    r"|(?P<list>\s*)(?=[1-9]0[%％])"
    r"|(?=的(?:增长|增速|涨幅|跌幅|回报|收益|利润|毛利|利率|回撤|波动|概率)))"
)


def _spoken_percent_range(match: re.Match[str]) -> str:
    def estimate(digit: str) -> str:
        prefix = "" if digit == "1" else "零一二三四五六七八九"[int(digit)]
        return f"百分之{prefix}十几"

    first = estimate(match["first"])
    if match["last"]:
        return first + match["link"] + estimate(match["last"])
    return first + ("、" if match["list"] is not None else "")


def normalize_financial_numbers(text: str, *, asr: bool = False) -> str:
    """Normalize only numbers with explicit financial units/context."""
    def convert(pattern: re.Pattern[str], repl) -> None:
        nonlocal text
        text = pattern.sub(repl, text)

    def number(match: re.Match[str]) -> str:
        converted = chinese_number_to_arabic(match.group("n"))
        return converted if converted is not None else match.group(0)

    # Do not turn an estimate like 百分之十几 into a misleading 10%几.
    convert(
        re.compile(rf"百分之(?P<n>{NUMERAL})(?![零〇一二两三四五六七八九十百千万亿点\d]|\s*[几多来余餘])"),
        lambda m: f"{_financial_number(m.group('n'))}%" if _financial_number(m.group("n")) is not None else m.group(0),
    )
    convert(
        re.compile(rf"{NUMBER_LEFT}(?P<n>{NUMERAL})块(?:(?P<d>[零一二三四五六七八九])(?:毛钱?|角)?|钱)?(?:元)?(?=，|。|！|？|$)"),
        lambda m: (
            f"{_financial_number(m.group('n'))}.{CHINESE_DIGITS[m.group('d')]}元"
            if m.group("d") and _financial_number(m.group("n")) is not None and '点' not in m.group('n')
            else f"{_financial_number(m.group('n'))}元" if not m.group('d') and _financial_number(m.group("n")) is not None else m.group(0)
        ),
    )
    convert(
        re.compile(rf"{NUMBER_LEFT}(?P<n>{NUMERAL})倍(?P<metric>市盈率|市净率|市销率)"),
        lambda m: f"{_financial_number(m.group('n'))}倍{m.group('metric')}" if _financial_number(m.group("n")) is not None else m.group(0),
    )
    convert(
        re.compile(rf"{NUMBER_LEFT}(?P<n>{NUMERAL})(?P<unit>万亿|亿|万)(?P<context>元?市值|元?成交额|元?营收|元?净利润)"),
        lambda m: f"{_financial_number(m.group('n'))}{m.group('unit')}{m.group('context')}" if _financial_number(m.group("n")) is not None else m.group(0),
    )
    # Six spoken digits become a code only beside explicit code context.
    convert(
        re.compile(r"(?P<prefix>股票代码(?:是|为)?|代码(?:是|为)?)(?P<n>[零〇一二三四五六七八九]{6})(?![零〇一二两三四五六七八九十百千万亿点\d])"),
        lambda m: m.group("prefix") + (chinese_number_to_arabic(m.group("n")) or m.group("n")),
    )
    # Whisper may already have emitted 20%几. Require evidence of an
    # estimate, since e.g. 20%几乎 and 20%几天后 are exact percentages.
    return _SPOKEN_PERCENT_RANGE.sub(_spoken_percent_range, text) if asr else text


def normalize_chinese_punctuation(text: str) -> str:
    text = re.sub(r"\s+", " ", text.strip())
    if not re.search(r"[\u4e00-\u9fff]", text):
        return text if not text or text[-1] in "，。！？：；…,.?!" else text + "."
    # Preserve spaces between Latin words and punctuation within numbers/times.
    text = re.sub(r"(?<=[\u4e00-\u9fff]) +| +(?=[\u4e00-\u9fff])", "", text)
    text = re.sub(r"(?<!\d)[,:]|[,:](?!\d)", lambda m: {",": "，", ":": "："}[m.group()], text)
    text = text.replace("?", "？").replace("!", "！")
    text = re.sub(r" *([，。！？：；]) *", r"\1", text)
    text = re.sub(r"([，。！？：；])\1+", r"\1", text)
    if text and text[-1] not in "，。！？：；…,.?!":
        text += "。"
    return text


_FIGURE = r"(?:\d{1,3}(?:[,，]\d{3})+|\d+)(?:\.\d+)?"
_QUANTITY = (
    r"(?:[+\-−＋－][$¥￥€£]?|[$¥￥€£][+\-−]?)?" + _FIGURE
    + r"(?:[%％‰]|(?:万亿|亿|万|千)?(?:个百分点|个基点|基点|美元|港元|人民币|美金|欧元|元|点|倍|股|只|手)|万亿|亿|万)?"
)


def _finance_phrases(terms: Iterable[str]) -> re.Pattern:
    terms = sorted({s for s in terms if len(s) > 1}, key=lambda s: (-len(s), s))
    # Protect date/time and number + unit even if Whisper timed the pieces separately.
    return re.compile("|".join([
        r"\d{2,4}年(?:\d{1,2}月(?:\d{1,2}[日号])?)?", r"\d{1,2}点\d{1,2}分",
        rf"百分之{NUMERAL}[几多来余餘]", _QUANTITY, *map(re.escape, terms),
    ]), re.IGNORECASE)


def _break_positions(text: str, protected: re.Pattern | None = None) -> list[int]:
    inside = set()
    if protected is not None:
        for match in protected.finditer(text):
            inside.update(range(match.start() + 1, match.end()))
    return [
        index for index in range(1, len(text))
        if index not in inside and (text[index - 1].isspace() or text[index].isspace()
        or re.search(r"[\u4e00-\u9fff]", text[index - 1:index + 1])
        or text[index - 1] in "，。！？；：")
    ]


def split_text(text: str, max_chars: int, allowed_cuts: set[int] | None = None,
               protected: re.Pattern | None = None) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    parts: list[str] = []
    remaining = text
    while len(remaining) > max_chars:
        boundaries = _break_positions(remaining, protected)
        if allowed_cuts is not None:
            offset = len(text) - len(remaining)
            boundaries = [p for p in boundaries if p + offset in allowed_cuts]
        before = [p for p in boundaries if p <= max_chars]
        if before:
            sentences = [p for p in before if remaining[:p].rstrip().endswith(tuple("，。！？；：.!?;")) and p >= max_chars // 2]
            cut = sentences[-1] if sentences else before[-1]
        else:
            # A single long word is allowed to exceed the visual limit.
            cut = boundaries[0] if boundaries else len(remaining)
        parts.append(remaining[:cut].strip())
        remaining = remaining[cut:].strip()
    if remaining:
        parts.append(remaining)
    return parts


def wrap_two_lines(text: str, max_line_chars: int, protected: re.Pattern | None = None) -> str:
    """Insert at most one line break, preferring punctuation near the middle."""
    if len(text) <= max_line_chars or "\n" in text:
        return text
    candidates = _break_positions(text, protected)
    if not candidates:
        return text
    cut = min(candidates, key=lambda p: (
        max(0, len(text[:p].rstrip()) - max_line_chars) + max(0, len(text[p:].lstrip()) - max_line_chars),
        abs(p - len(text) / 2),
    ))
    return text[:cut].rstrip() + "\n" + text[cut:].lstrip()


def postprocess_segments(
    segments: Iterable[SubtitleSegment],
    optimize_text,
    max_chars: int = 42,
    max_line_chars: int = 21,
    min_duration: float = 1.0,
    low_confidence_threshold: float = 0.55,
    normalize_text: bool = True,
    finance: bool = False,
    protected_terms: Iterable[str] = (),
) -> list[SubtitleSegment]:
    result: list[SubtitleSegment] = []
    previous_end = 0.0
    protected = _finance_phrases(protected_terms) if finance else None
    groups = [
        list(group)
        for _, group in groupby(
            sorted(segments, key=lambda item: item.start),
            key=lambda item: round(item.start, 3),
        )
    ]
    for position, group in enumerate(groups):
        original = group[0]
        text = optimize_text(join_texts(s.text for s in group))
        if normalize_text:
            text = normalize_chinese_punctuation(normalize_financial_numbers(text))
        if not text:
            continue
        aligned_words = [word for s in group for word in s.words]
        # Whisper can split 850 into 8 + 50, and NVIDIA into subword pieces.
        # Compare normalized character streams, preserving source token boundaries.
        units = lambda value: "".join(tokens(value))
        use_word_times = "".join(units(word.text) for word in aligned_words) == units(text)
        word_ends = []
        count = 0
        for word in aligned_words:
            count += len(units(word.text))
            word_ends.append(count)
        allowed_cuts = None
        if use_word_times and aligned_words:
            # A cue boundary may not bisect a multi-character aligned word.
            # Otherwise the first cue loses its final word's time interval.
            spans = list(TOKEN.finditer(text))
            allowed_cuts = set()
            count = 0
            for index, span in enumerate(spans[:-1]):
                count += len(units(span.group()))
                if count in word_ends:
                    allowed_cuts.update(range(span.end(), spans[index + 1].start() + 1))
        pieces = split_text(text, min(max_chars, max_line_chars * 2), allowed_cuts, protected)
        start = max(previous_end, round(original.start, 3))
        source_end = max(segment.end for segment in group)
        # Reading duration is a preference, never a reason to delay later speech.
        end = source_end
        if position + 1 < len(groups):
            next_start = round(groups[position + 1][0].start, 3)
            end = min(max(source_end, original.start + min_duration), next_start)
        end = max(round(end, 3), start + 0.001)
        duration = end - start
        confidences = [segment.confidence for segment in group if segment.confidence is not None]
        confidence = min(confidences) if confidences else None
        low_confidence = any(segment.low_confidence for segment in group) or (
            confidence is not None and confidence < low_confidence_threshold
        )
        total_chars = sum(len(piece) for piece in pieces)
        consumed_chars = 0
        flags = list(dict.fromkeys(flag for s in group for flag in s.review_flags))
        # Never propagate word warnings across the whole source segment,
        # even if a financial spelling/number normalization changed its text.
        flags = [flag for flag in flags if not flag.startswith("low_confidence_word: ")]
        low_confidence = any(
                s.low_confidence and not (s.review_flags and all(
                    flag.startswith("low_confidence_word: ") for flag in s.review_flags
                )) for s in group
        ) or (confidence is not None and confidence < low_confidence_threshold)
        consumed_tokens = 0
        for piece in pieces:
            piece_start = max(previous_end, round(start + duration * consumed_chars / total_chars, 3))
            consumed_chars += len(piece)
            piece_end = max(
                round(piece_start + 0.001, 3),
                round(start + duration * consumed_chars / total_chars, 3),
            )
            next_token = consumed_tokens + len(units(piece))
            piece_words = [word for word, count in zip(aligned_words, word_ends, strict=False)
                           if consumed_tokens < count <= next_token] if use_word_times else []
            if piece_words:
                piece_start = max(previous_end, start, round(piece_words[0].start, 3))
                piece_end = max(round(piece_start + 0.001, 3), min(end, round(piece_words[-1].end, 3)))
            # A confident 30-second batch can still contain an uncertain phrase.
            # Keep the raw decoder score, but localize review to the displayed cue.
            probabilities = [w.probability for w in piece_words if w.probability is not None]
            piece_confidence = confidence
            if probabilities:
                word_confidence = sum(probabilities) / len(probabilities)
                piece_confidence = round(min(confidence, word_confidence) if confidence is not None else word_confidence, 4)
            review_words = piece_words if use_word_times else [
                w for w in aligned_words if piece_start <= (w.start + w.end) / 2 < piece_end
                and units(w.text) in units(piece)
            ]
            piece_flags = list(dict.fromkeys(flags + [
                f"low_confidence_word: {w.text.strip()}" for w in review_words
                if uncertain_review_word(w, low_confidence_threshold, finance)
            ]))
            piece_low_confidence = low_confidence or bool(piece_flags) or (
                piece_confidence is not None and piece_confidence < low_confidence_threshold
            )
            consumed_tokens = next_token
            result.append(
                SubtitleSegment(
                    id=len(result) + 1,
                    start=piece_start,
                    end=piece_end,
                    text=wrap_two_lines(piece, max_line_chars, protected),
                    confidence=piece_confidence,
                    low_confidence=piece_low_confidence,
                    review_flags=piece_flags,
                    words=piece_words,
                    chunk_index=original.chunk_index,
                    chunk_start=original.chunk_start,
                    chunk_end=original.chunk_end,
                )
            )
            previous_end = piece_end
    return result


def parse_timestamp(value: str) -> float:
    value = value.strip().replace(",", ".")
    parts = value.split(":")
    if len(parts) == 3:
        hours, minutes, seconds = parts
    elif len(parts) == 2:
        hours, minutes, seconds = "0", parts[0], parts[1]
    else:
        return float(value.rstrip("s"))
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def _clean_caption(text: str) -> str:
    text = re.sub(r"<[^>]+>", "", text)
    return html.unescape(text).replace("\n", " ").strip()


def parse_srt(content: str) -> list[SubtitleSegment]:
    blocks = re.split(r"\r?\n\s*\r?\n", content.strip())
    result = []
    for block in blocks:
        lines = block.splitlines()
        time_index = next((i for i, line in enumerate(lines) if "-->" in line), None)
        if time_index is None:
            continue
        start_raw, end_raw = [part.strip().split()[0] for part in lines[time_index].split("-->")]
        text = _clean_caption(" ".join(lines[time_index + 1 :]))
        if text:
            result.append(SubtitleSegment(id=len(result) + 1, start=parse_timestamp(start_raw), end=parse_timestamp(end_raw), text=text))
    return result


def parse_vtt(content: str) -> list[SubtitleSegment]:
    content = re.sub(r"^\ufeff?WEBVTT[^\n]*\n", "", content)
    return parse_srt(content)


def parse_json3(content: str) -> list[SubtitleSegment]:
    data = json.loads(content)
    result = []
    for event in data.get("events", []):
        start = float(event.get("tStartMs", 0)) / 1000
        duration = float(event.get("dDurationMs", 0)) / 1000
        text = _clean_caption("".join(item.get("utf8", "") for item in event.get("segs", [])))
        if text and duration > 0:
            result.append(SubtitleSegment(id=len(result) + 1, start=start, end=start + duration, text=text))
    return result


def parse_ttml(content: str) -> list[SubtitleSegment]:
    root = ET.fromstring(content)
    result = []
    for element in root.iter():
        if element.tag.rsplit("}", 1)[-1] != "p":
            continue
        begin, end = element.get("begin"), element.get("end")
        text = _clean_caption("".join(element.itertext()))
        if begin and end and text:
            result.append(SubtitleSegment(id=len(result) + 1, start=parse_timestamp(begin), end=parse_timestamp(end), text=text))
    return result


def parse_subtitle_file(path: Path) -> list[SubtitleSegment]:
    content = path.read_text(encoding="utf-8-sig", errors="replace")
    suffix = path.suffix.lower()
    if suffix == ".json3":
        return parse_json3(content)
    if suffix in {".ttml", ".xml"}:
        return parse_ttml(content)
    if suffix == ".vtt":
        return parse_vtt(content)
    return parse_srt(content)


def format_timestamp(seconds: float, vtt: bool = False) -> str:
    seconds = max(0.0, seconds)
    milliseconds = int(round((seconds - math.floor(seconds)) * 1000))
    whole = int(math.floor(seconds))
    if milliseconds == 1000:
        whole += 1
        milliseconds = 0
    hours, remainder = divmod(whole, 3600)
    minutes, secs = divmod(remainder, 60)
    separator = "." if vtt else ","
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{separator}{milliseconds:03d}"


def render_srt(segments: list[SubtitleSegment]) -> str:
    return "\n\n".join(
        f"{i}\n{format_timestamp(segment.start)} --> {format_timestamp(segment.end)}\n{segment.text}"
        for i, segment in enumerate(segments, 1)
    ) + ("\n" if segments else "")


def render_vtt(segments: list[SubtitleSegment]) -> str:
    body = "\n\n".join(
        f"{format_timestamp(segment.start, True)} --> {format_timestamp(segment.end, True)}\n{segment.text}"
        for segment in segments
    )
    return "WEBVTT\n\n" + body + ("\n" if body else "")


def render_txt(segments: list[SubtitleSegment], timestamps: bool = False) -> str:
    if timestamps:
        return "\n".join(f"[{format_timestamp(s.start, True)}] {normalize_whitespace(s.text)}" for s in segments) + "\n"
    paragraphs: list[str] = []
    current: list[str] = []
    size = 0
    previous_end = None
    for segment in segments:
        text = normalize_whitespace(segment.text)
        if not text:
            continue
        if current and ((previous_end is not None and segment.start - previous_end >= 2) or (size >= 600 and current[-1].endswith(tuple(".!?。！？")))):
            paragraphs.append(join_texts(current))
            current, size = [], 0
        current.append(text)
        size += len(text)
        previous_end = segment.end
    if current:
        paragraphs.append(join_texts(current))
    return "\n\n".join(paragraphs) + ("\n" if paragraphs else "")


def render_json(task: TaskRecord) -> str:
    payload: dict[str, Any] = {
        "title": task.title,
        "source": task.source,
        "source_type": task.source_type,
        "method": task.method,
        "subtitle_kind": task.subtitle_kind_label,
        "language": task.language,
        "model": task.model,
        "generated_at": (task.completed_at or datetime.now(timezone.utc)).isoformat(),
        "segments": [segment.model_dump() for segment in task.segments],
        "raw_segments": [segment.model_dump() for segment in task.raw_segments],
        "transcript_segments": [segment.model_dump() for segment in task.transcript_segments],
        "cleanup_changes": task.cleanup_changes,
        "quality_metrics": task.quality_metrics,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def export_paths(task: TaskHeader, target_dir: Path) -> dict[str, Path]:
    base = sanitize_filename(task.title)
    files = {
        "srt": target_dir / f"{base}.srt",
        "vtt": target_dir / f"{base}.vtt",
        "txt": target_dir / f"{base}.txt",
        "txt_timestamps": target_dir / f"{base}_带时间戳.txt",
        "json": target_dir / f"{base}.json",
    }
    if isinstance(task, TaskRecord) and task.raw_segments:
        files.update({"raw_txt": target_dir / f"{base}_raw.txt", "raw_json": target_dir / f"{base}_raw.json",
                      "metrics": target_dir / f"{base}_quality.json"})
    return files


def export_task(task: TaskRecord, target_dir: Path, *, kinds: Iterable[str] | None = None) -> dict[str, Path]:
    files = export_paths(task, target_dir)
    if kinds is not None:
        selected = tuple(dict.fromkeys(kinds))
        if any(kind not in files for kind in selected):
            raise ValueError("不支持的导出格式")
        files = {kind: files[kind] for kind in selected}
    # Render only the requested formats, especially when repairing a missing export.
    renderers = {
        "srt": lambda: render_srt(task.segments),
        "vtt": lambda: render_vtt(task.segments),
        "txt": lambda: render_txt(task.transcript_segments or task.segments),
        "txt_timestamps": lambda: render_txt(task.segments, timestamps=True),
        "json": lambda: render_json(task),
        "raw_txt": lambda: "\n".join(s.text for s in task.raw_segments) + "\n",
        "raw_json": lambda: json.dumps({"language": task.language, "model": task.model,
                                    "segments": [s.model_dump() for s in task.raw_segments]}, ensure_ascii=False, indent=2),
        "metrics": lambda: json.dumps({"metrics": task.quality_metrics, "changes": task.cleanup_changes}, ensure_ascii=False, indent=2),
    }
    for kind, path in files.items():
        path.write_text(renderers[kind](), encoding="utf-8")
    return files
