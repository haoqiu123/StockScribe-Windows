"""Conservative selection between two decodes of the same audio interval.

These are coverage and decoder-health checks, not measurements of word accuracy.
They do not require text agreement: a valid repair may change an incorrect word.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class _Quality:
    characters: int
    max_gap: float
    long_gap_seconds: float
    logprob: float
    compression: float


def _quality(segments, start: float, end: float) -> _Quality | None:
    spans = []
    characters = 0
    logprob_sum = 0.0
    compression = 0.0
    # Alignment uses a coarse timestamp grid; tolerate its small edge rounding,
    # but never accept a decode whose times belong to a different audio clip.
    tolerance = .25
    for segment in segments:
        text = str(segment.text).strip()
        count = sum(character.isalnum() for character in text)
        values = (segment.start, segment.end, segment.avg_logprob, segment.compression_ratio)
        if not all(math.isfinite(value) for value in values):
            return None
        if (segment.end <= segment.start or segment.start < start - tolerance
                or segment.end > end + tolerance):
            return None
        words = segment.words or []
        if count and not words:
            return None
        for word in words:
            if not all(math.isfinite(value) for value in (word.start, word.end)):
                return None
            if (word.end < word.start or word.start < start - tolerance
                    or word.end > end + tolerance
                    or word.start < segment.start - tolerance
                    or word.end > segment.end + tolerance):
                return None
            left, right = max(start, word.start), min(end, word.end)
            if count and right > left:
                spans.append((left, right))
        if not count:
            continue
        characters += count
        logprob_sum += count * segment.avg_logprob
        compression = max(compression, segment.compression_ratio)
    if not characters or not spans:
        return None
    cursor, max_gap, long_gap_seconds = start, 0.0, 0.0
    for left, right in sorted(spans):
        gap = max(0.0, left - cursor)
        max_gap = max(max_gap, gap)
        # Sum only the excess over the existing recovery gap threshold. Normal
        # inter-word pauses and small changes to alignment do not count as loss.
        long_gap_seconds += max(0.0, gap - 2.5)
        cursor = max(cursor, right)
    tail_gap = max(0.0, end - cursor)
    max_gap = max(max_gap, tail_gap)
    long_gap_seconds += max(0.0, tail_gap - 2.5)
    return _Quality(characters, max_gap, long_gap_seconds, logprob_sum / characters, compression)


def recovery_is_better(original, candidate, start: float, end: float) -> bool:
    """Accept an aligned, measurable repair without silently discarding good speech.

    All times must already be on the original audio timeline. Confidence here is
    only a decoder-health signal. Text differences, including financial numbers,
    must still be reviewed against audio when exact accuracy matters.
    """
    if not math.isfinite(start) or not math.isfinite(end) or end <= start:
        return False
    new = _quality(candidate, start, end)
    if new is None or new.compression > 2.4:
        return False
    old = _quality(original, start, end)
    if old is None:
        # An empty original can benefit from even a partial, uncertain recovery.
        if not original:
            return True
        # Invalid old alignment cannot serve as a coverage baseline. A valid
        # replacement must cover the clip and retain substantial source text;
        # confidence alone cannot justify replacing a long clip with one word.
        old_characters = sum(character.isalnum() for segment in original
                             for character in str(segment.text))
        return (new.logprob >= -1 and new.max_gap <= 2.5
                and new.characters >= .7 * old_characters)

    if new.logprob < old.logprob - .15 or new.max_gap > old.max_gap + .25:
        return False
    if new.long_gap_seconds > old.long_gap_seconds + .5:
        return False
    if new.logprob < -1 and new.logprob <= old.logprob:
        return False
    # Shorter text is not proof of a repair. A secondary pass sometimes skips an
    # entire sentence while retaining convincing timestamps around the remainder.
    # An existing gap does not make the rest of the recognized speech expendable.
    # Repetition repair is the exception: removing extra copies may be correct.
    if old.compression <= 2.4 and new.characters < .7 * old.characters:
        return False
    coverage_improved = old.max_gap - new.max_gap >= .5
    if new.characters > 1.75 * old.characters and not coverage_improved:
        return False

    return (coverage_improved or new.logprob - old.logprob >= .05
            or old.compression - new.compression >= .2)
