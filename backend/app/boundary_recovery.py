"""Verify speech dropped immediately before a forced cut in continuous Chinese audio."""

from __future__ import annotations

import logging
import re
from copy import copy

logger = logging.getLogger(__name__)
_RATE = 16000
# Never infer quantities, negations or trade direction in this pass.
_UNSAFE = re.compile(r"[零〇一二两三四五六七八九十百千万亿点倍成元股涨跌买卖增减升降多空高低亏盈上下正负不无没未非别勿反否]")


def has_voiced_tail(audio, left, right, cut: float) -> bool:
    """A long unaligned tail on a continuous cut can hide a short utterance."""
    if not left.words or not right.words:
        return False
    if not (1.0 <= cut - left.end <= 2.5 and abs(right.start - cut) <= .2):
        return False
    if left.words[-1].end > left.end + .04 or right.words[0].start < right.start - .04:
        return False
    import numpy as np

    start, end = round(left.end * _RATE), round(right.start * _RATE)
    tail = audio[start + 2400:end - 1600]
    context = audio[max(0, start - 4 * _RATE):end + 4 * _RATE]
    if not len(tail) or not len(context):
        return False
    # Compare energy to the surrounding speech, excluding alignment slack.
    return float(np.mean(tail ** 2)) > max(1e-6, .09 * float(np.mean(context ** 2)))


def _anchored_words(segments, left, right, offset):
    before, after = left.text.strip()[-5:], right.text.strip()[:5]
    if len(before) < 5 or len(after) < 5:
        return []
    words = [w for s in segments for w in (s.words or [])]
    text = "".join(w.word for w in words)
    if text.count(before) != 1:
        return []
    start = text.index(before) + len(before)
    if text.count(after, start) != 1:
        return []
    end = text.index(after, start)
    missing = text[start:end]
    if not re.fullmatch(r"[\u4e00-\u9fff]{2,6}", missing) or _UNSAFE.search(missing):
        return []
    if left.text.rstrip().endswith(missing) or right.text.lstrip().startswith(missing):
        return []

    found = []
    cursor = 0
    for w in words:
        cursor += len(w.word)
        if start < cursor <= end:
            candidate = copy(w)
            candidate.start = round(offset + w.start, 3)
            candidate.end = round(offset + w.end, 3)
            lower = found[-1].end if found else left.end
            if not (w.probability >= .90 and lower <= candidate.start < candidate.end <= right.start):
                return []
            found.append(candidate)
    return found if "".join(w.word for w in found) == missing else []


def recover_boundary(model, model_call, audio, left, right, beam_size):
    """Require the same insertion with two different amounts of context."""
    def decode(margin):
        start = max(0, round((left.end - margin) * _RATE))
        stop = round((right.start + margin) * _RATE)
        iterator, _ = model_call(
            model.transcribe, audio[start:stop], language="zh", beam_size=beam_size,
            word_timestamps=True, vad_filter=False, condition_on_previous_text=False,
            temperature=0.0,
        )
        try:
            segments = []
            while (s := model_call(next, iterator, None)) is not None:
                segments.append(s)
            return _anchored_words(segments, left, right, start / _RATE)
        finally:
            close = getattr(iterator, "close", None)
            if close:
                close()

    try:
        first = decode(3.0)
        if not first:
            return left, right
        second = decode(2.5)
    except RuntimeError:
        logger.warning("Boundary verification unavailable at %.2fs, keeping first pass", left.end)
        return left, right
    extra = "".join(w.word for w in first)
    if (extra != "".join(w.word for w in second)
            or abs(first[0].start - second[0].start) > .2
            or abs(first[-1].end - second[-1].end) > .2):
        return left, right
    # Keep the longer pause as the sentence boundary. Assign recovered
    # words to the closer phrase before punctuation and line wrapping.
    if first[0].start - left.end > right.start - first[-1].end:
        corrected = copy(right)
        corrected.words = [*first, *right.words]
        corrected.text = extra + right.text.lstrip()
        corrected.start = first[0].start
        return left, corrected
    corrected = copy(left)
    corrected.words = [*left.words, *first]
    corrected.text = left.text.rstrip() + extra
    corrected.end = first[-1].end
    return corrected, right
