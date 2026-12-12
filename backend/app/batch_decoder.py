"""Batched CUDA decoding with targeted sequential recovery of incomplete clips."""
from __future__ import annotations

import logging
from types import SimpleNamespace

from .boundary_recovery import has_voiced_tail, recover_boundary
from .decode_quality import recovery_is_better

logger = logging.getLogger(__name__)


def needs_redecode(segments, start: float, end: float) -> bool:
    words = sorted((w for s in segments for w in (s.words or [])), key=lambda w: w.start)
    if not words:
        return True
    gaps = [words[0].start - start, end - words[-1].end]
    gaps.extend(b.start - a.end for a, b in zip(words, words[1:]))
    return max(gaps) > 2.5 or any(
        # A high no-speech probability alone is not evidence of bad text.
        # Like Whisper's fallback, retain speech with good token likelihood.
        s.compression_ratio > 2.4 or s.avg_logprob < -1
        for s in segments
    )


def checked_batch_decode(model, audio_path, *, language, multilingual, beam_size,
                         hotwords, batch_size, model_call, progress_callback=None,
                         verify_boundaries=False):
    from faster_whisper import BatchedInferencePipeline
    from faster_whisper.audio import decode_audio
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    audio = decode_audio(str(audio_path))
    # Keep short pauses and quiet speech; explicit original-time clips avoid
    # joining distant utterances into a synthetic continuous audio timeline.
    ranges = get_speech_timestamps(audio, VadOptions(
        threshold=.35, min_silence_duration_ms=2000, max_speech_duration_s=30,
    ))
    duration = len(audio) / 16000
    if not ranges:
        return iter(()), SimpleNamespace(duration=duration, language=language or 'unknown')
    clips = [{key: value / 16000 for key, value in clip.items()} for clip in ranges]
    progress = -1

    def report(value):
        nonlocal progress
        if progress_callback and value > progress:
            progress = value
            progress_callback(value)

    def collect(size):
        # BatchedInferencePipeline carries alignment state: instantiate per attempt.
        decoder = BatchedInferencePipeline(model)
        iterator = None
        groups = [[] for _ in clips]
        try:
            iterator, info = model_call(
                decoder.transcribe, audio, language=language, multilingual=multilingual,
                beam_size=beam_size, hotwords=hotwords, batch_size=size,
                word_timestamps=True, clip_timestamps=clips,
            )
            while (segment := model_call(next, iterator, None)) is not None:
                # seek remains the clip's original start even when alignment
                # moves the first word. Rounding is at the model's 100 Hz grid.
                index = min(range(len(clips)), key=lambda i: abs(clips[i]['start'] - segment.seek / 100))
                groups[index].append(segment)
                report(int((index + 1) / len(clips) * 65))
            return groups, info
        finally:
            if iterator is not None:
                close = getattr(iterator, 'close', None)
                if close:
                    close()

    # Keep the original grouping for short clips. Larger batches help on
    # long recordings, where there is enough speech for two full batches.
    if batch_size > 8 and len(clips) < 2 * batch_size:
        batch_size = 8
    while True:
        try:
            groups, info = collect(batch_size)
            break
        except RuntimeError as exc:
            if 'out of memory' not in str(exc).lower() or batch_size <= 1:
                raise
            # Release traceback-held feature arrays before reducing the batch.
            exc.__traceback__ = None
            batch_size = 8 if batch_size > 8 else max(1, batch_size // 2)
            logger.warning('CUDA memory exhausted; retrying batch size %s', batch_size)

    results = []
    retries = 0
    accepted = 0
    boundary_checks = 0
    repaired = 0
    for index, (clip, group) in enumerate(zip(clips, groups, strict=True)):
        if needs_redecode(group, clip['start'], clip['end']):
            retries += 1
            iterator = None
            try:
                # Use the sequential decoder's timestamp/fallback logic on this
                # clip. No guessed words or source-specific corrections are added.
                iterator, _ = model_call(
                    model.transcribe, audio[ranges[index]['start']:ranges[index]['end']],
                    language=None if multilingual else language, beam_size=beam_size,
                    word_timestamps=True, vad_filter=False, condition_on_previous_text=False,
                    hotwords=hotwords,
                )
                candidate = []
                while (segment := model_call(next, iterator, None)) is not None:
                    segment.start += clip['start']
                    segment.end += clip['start']
                    for word in segment.words or []:
                        word.start += clip['start']
                        word.end += clip['start']
                    candidate.append(segment)
                if recovery_is_better(group, candidate, clip['start'], clip['end']):
                    group = candidate
                    accepted += 1
            finally:
                if iterator is not None:
                    close = getattr(iterator, 'close', None)
                    if close:
                        close()
        # Only consecutive speech clips with a shared cut are candidates.
        # Limit extra work even on a noisy or badly aligned recording.
        if (verify_boundaries and language == "zh" and not multilingual
                and boundary_checks < 2 and index and group and results
                and ranges[index - 1]["end"] == ranges[index]["start"]
                and has_voiced_tail(audio, results[-1], group[0], clip["start"])):
            boundary_checks += 1
            previous = results[-1]
            following = group[0]
            results[-1], group[0] = recover_boundary(
                model, model_call, audio, previous, following, beam_size,
            )
            repaired += int(results[-1] is not previous or group[0] is not following)
        results.extend(group)
        report(65 + int((index + 1) / len(clips) * 30))
    logger.info('Checked batch decoding: %s clips, %s recovery attempts, %s accepted', len(clips), retries, accepted)
    if boundary_checks:
        logger.info("Speech boundaries checked=%s recovered=%s", boundary_checks, repaired)
    return iter(results), info
