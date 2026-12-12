from __future__ import annotations

import gc
import logging
import math
import platform
import wave
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from time import perf_counter

from .config import Settings
from .models import SubtitleSegment, TaskOptions, WordTiming

logger = logging.getLogger(__name__)

# mlx-whisper keeps its model in a process-global, unsynchronized ModelHolder.
_MLX_INFERENCE_LOCK = Lock()


class TranscriptionError(RuntimeError):
    pass


def bounded_hotwords(prompt: str, tokenizer, max_tokens: int = 128) -> str:
    """Keep priority terms at the front, without truncating a word or UTF-8 token."""
    selected = []
    for term in prompt.split("; "):
        candidate = "; ".join([*selected, term])
        if len(tokenizer.encode(candidate, add_special_tokens=False).ids) > max_tokens:
            # An oversized individual entry must not hide all later short terms.
            continue
        selected.append(term)
    return "; ".join(selected)


def local_model_source(model_name: str) -> str:
    """Use a complete cached snapshot directly, with normal download on a cache miss."""
    from faster_whisper.utils import download_model
    from huggingface_hub.errors import LocalEntryNotFoundError

    if Path(model_name).is_dir():
        return model_name
    try:
        snapshot = Path(download_model(model_name, local_files_only=True))
        required = ("model.bin", "config.json", "tokenizer.json", "preprocessor_config.json")
        if (all((snapshot / name).stat().st_size > 0 for name in required)
                and any(p.is_file() and p.stat().st_size for p in snapshot.glob("vocabulary.*"))):
            return str(snapshot)
    except (OSError, LocalEntryNotFoundError):
        pass
    return model_name


def audio_chunk_ranges(duration: float, chunk_seconds: float, overlap_seconds: float):
    if chunk_seconds and overlap_seconds >= chunk_seconds:
        raise TranscriptionError("分块重叠时长必须小于分块时长")
    start = 0.0
    while start < duration:
        end = min(duration, start + chunk_seconds + overlap_seconds) if chunk_seconds else duration
        yield start, end
        if end >= duration:
            break
        start += chunk_seconds


MLX_MODEL_REPOS = {
    "tiny": "mlx-community/whisper-tiny-mlx",
    "base": "mlx-community/whisper-base-mlx",
    "small": "mlx-community/whisper-small-mlx",
    "medium": "mlx-community/whisper-medium-mlx-8bit",
    "large": "mlx-community/whisper-large-mlx-8bit",
    "large-v2": "mlx-community/whisper-large-v2-mlx-8bit",
    "large-v3": "mlx-community/whisper-large-v3-mlx",
    "large-v3-turbo": "mlx-community/whisper-large-v3-turbo",
    "turbo": "mlx-community/whisper-large-v3-turbo",
}


def mlx_capabilities() -> tuple[bool, bool]:
    """Return (package available, Metal GPU available) without assuming macOS."""
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        return False, False
    try:
        import mlx.core as mx
        import mlx_whisper  # noqa: F401

        return True, bool(mx.metal.is_available())
    except Exception:
        return False, False


def mlx_model_repo(model_name: str, settings: Settings) -> str:
    if settings.mlx_model_repo:
        return settings.mlx_model_repo
    try:
        return MLX_MODEL_REPOS[model_name]
    except KeyError as exc:
        supported = "、".join(MLX_MODEL_REPOS)
        raise TranscriptionError(f"MLX 不支持模型 {model_name}；可选：{supported}") from exc


def resolve_engine(options: TaskOptions, settings: Settings) -> str:
    requested = options.engine if options.engine != "auto" else settings.whisper_engine
    device = options.device if options.device != "auto" else settings.whisper_device
    if device not in {"auto", "cpu", "cuda", "metal"}:
        raise TranscriptionError(f"无效的设备配置：{device}")
    if requested not in {"auto", "faster-whisper", "mlx"}:
        raise TranscriptionError(f"无效的识别引擎配置：{requested}")

    _, metal_available = mlx_capabilities()
    if requested == "auto":
        if device in {"cpu", "cuda"}:
            return "faster-whisper"
        if device == "metal":
            if not metal_available:
                raise TranscriptionError("已指定 Metal，但当前环境没有可用的 Apple Silicon GPU")
            return "mlx"
        return "mlx" if metal_available else "faster-whisper"

    if requested == "mlx":
        if device in {"cpu", "cuda"}:
            raise TranscriptionError("MLX 引擎使用 Apple Metal；设备请选 auto 或 metal")
        if not metal_available:
            raise TranscriptionError("MLX 需要 Apple Silicon Mac、Metal GPU 和 mlx-whisper")
        return "mlx"

    if device == "metal":
        raise TranscriptionError("faster-whisper 不支持 Metal；请改用 MLX 引擎")
    return "faster-whisper"


def resolve_device(options: TaskOptions, settings: Settings) -> tuple[str, str]:
    requested = options.device if options.device != "auto" else settings.whisper_device
    cuda_available = False
    try:
        import ctranslate2

        cuda_available = ctranslate2.get_cuda_device_count() > 0
    except Exception:
        pass
    if requested == "cuda" and not cuda_available:
        raise TranscriptionError("已指定 CUDA，但当前环境未检测到可用的 NVIDIA GPU")
    device = "cuda" if (requested == "cuda" or requested == "auto" and cuda_available) else "cpu"
    configured_compute = settings.whisper_compute_type
    if configured_compute != "auto":
        compute_type = configured_compute
    else:
        compute_type = "float16" if device == "cuda" else "int8"
    return device, compute_type


class WhisperTranscriber:
    """Use MLX/Metal on Apple Silicon and faster-whisper on CPU/CUDA."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._model = None
        self._model_key: tuple[str, str, str] | None = None
        self._lock = Lock()
        self._runtime = {"state": "idle", "model": None}
        # One shared queue bounds individual model calls across videos and
        # chunks. Collectors never run here: they queue each generator advance
        # separately so long pieces cannot monopolize a worker for minutes.
        self._decoder_workers = max(settings.max_concurrent_tasks, settings.whisper_parallel_chunks)
        self._decoder_executor = ThreadPoolExecutor(
            max_workers=self._decoder_workers, thread_name_prefix="whisper-decode"
        )

    def close(self) -> None:
        """Drain inference before its temporary audio can be removed at shutdown."""
        self._decoder_executor.shutdown(wait=True, cancel_futures=False)

    def runtime_status(self) -> dict:
        # Loading holds _lock for minutes; monitoring must never wait for it.
        return dict(self._runtime)

    def preload(self) -> None:
        """Warm a persistent faster-whisper model without delaying HTTP startup."""
        try:
            options = TaskOptions()
            if resolve_engine(options, self.settings) == "faster-whisper":
                device, compute_type = resolve_device(options, self.settings)
                self._get_model(self.settings.whisper_model, device, compute_type)
        except Exception:
            # A task can retry loading and receive the normal actionable error.
            logger.exception("Model preload failed; recognition will retry on demand")

    def _get_model(self, model_name: str, device: str, compute_type: str):
        key = (model_name, device, compute_type)
        with self._lock:
            if self._model is not None and self._model_key == key:
                return self._model
            try:
                self._runtime = {"state": "loading", "model": model_name}
                from faster_whisper import WhisperModel

                logger.info("Loading faster-whisper model=%s device=%s compute=%s", *key)
                started = perf_counter()
                self._model = WhisperModel(
                    local_model_source(model_name) if self.settings.app_env == "local" else model_name,
                    device=device, compute_type=compute_type,
                    cpu_threads=self.settings.whisper_cpu_threads,
                    # Python task threads alone still serialize inside CT2's
                    # default single worker. Share weights across decoder workers.
                    num_workers=1 if device == "cuda" and self.settings.whisper_batch_size > 1 else self._decoder_workers,
                )
                self._model_key = key
                self._runtime = {"state": "ready", "model": model_name}
                logger.info("faster-whisper model ready in %.2fs", perf_counter() - started)
                return self._model
            except Exception as exc:
                self._runtime = {"state": "error", "model": model_name}
                raise TranscriptionError(f"无法加载 faster-whisper 模型 {model_name}：{exc}") from exc

    def transcribe(
        self,
        audio_path: Path,
        options: TaskOptions,
        prompt: str,
        progress_callback: Callable[[int], None] | None = None,
    ) -> tuple[list[SubtitleSegment], str, str]:
        try:
            return self._transcribe(audio_path, options, prompt, progress_callback)
        finally:
            if not self.settings.whisper_keep_model_loaded:
                # Cloud instances are billed for resident memory between tasks.
                # Active decoders retain their own references until they finish.
                with self._lock:
                    self._model = None
                    self._model_key = None
                    self._runtime = {"state": "idle", "model": None}
                gc.collect()

    def _transcribe(
        self,
        audio_path: Path,
        options: TaskOptions,
        prompt: str,
        progress_callback: Callable[[int], None] | None = None,
    ) -> tuple[list[SubtitleSegment], str, str]:
        model_name = options.model or self.settings.whisper_model
        engine = resolve_engine(options, self.settings)
        decode = self._transcribe_mlx if engine == "mlx" else self._transcribe_faster
        parallel_decode = engine == "faster-whisper"

        def decode_audio(path, current_options, callback):
            return decode(path, model_name, current_options, prompt, callback)

        chunk_seconds = options.chunk_seconds if options.chunk_seconds is not None else self.settings.audio_chunk_seconds
        overlap = options.chunk_overlap_seconds if options.chunk_overlap_seconds is not None else self.settings.audio_chunk_overlap_seconds
        automatic_parallel_chunks = (
            parallel_decode and self.settings.whisper_parallel_chunks > 1
            and options.chunk_seconds is None and not options.condition_on_previous_text
        )
        if (parallel_decode and self.settings.whisper_parallel_chunks > 1
                and options.chunk_seconds is None and options.condition_on_previous_text):
            # Automatic speed settings must not silently reset an explicitly
            # requested transcript context. Explicit chunk sizes retain their
            # existing sequential, per-chunk context semantics.
            chunk_seconds = 0
        if not chunk_seconds:
            return decode_audio(audio_path, options, progress_callback)
        try:
            with wave.open(str(audio_path), "rb") as source:
                rate = source.getframerate()
                duration = source.getnframes() / rate
                if automatic_parallel_chunks:
                    # The configured duration is a minimum target for automatic
                    # splitting, not a repeating reset interval. Keep at most
                    # one long piece per worker to preserve more audio context.
                    piece_count = min(
                        self.settings.whisper_parallel_chunks,
                        source.getnframes(),
                        math.floor((duration + .05) / chunk_seconds),
                    )
                    if piece_count < 2:
                        return decode_audio(audio_path, options, progress_callback)
                    chunk_seconds = duration / piece_count
                    if overlap >= chunk_seconds:
                        raise TranscriptionError("分块重叠时长必须小于分块时长")
                    frame_count = source.getnframes()
                    overlap_frames = round(overlap * rate)
                    # Compute boundaries from the original frame count rather
                    # than accumulating floating seconds. The final core ends
                    # at the last real sample, with no zero-frame tail piece.
                    boundaries = [round(index * frame_count / piece_count) for index in range(piece_count + 1)]
                    ranges = [
                        (start / rate, min(frame_count, end + overlap_frames) / rate)
                        for start, end in zip(boundaries, boundaries[1:], strict=False)
                    ]
                else:
                    ranges = list(audio_chunk_ranges(duration, chunk_seconds, overlap))
                if len(ranges) <= 1:
                    return decode_audio(audio_path, options, progress_callback)
                results: dict[int, list[SubtitleSegment]] = {}
                detected_language = options.language or "unknown"
                used_model = model_name
                chunk_options = options
                progress_values = [0] * len(ranges)
                core_durations = [
                    (ranges[index + 1][0] if index + 1 < len(ranges) else duration) - start
                    for index, (start, _) in enumerate(ranges)
                ]
                progress_lock = Lock()
                last_progress = -1

                def report(index: int, value: int) -> None:
                    nonlocal last_progress
                    with progress_lock:
                        progress_values[index] = max(progress_values[index], min(95, max(0, value)))
                        current = min(95, int(sum(
                            length * percent for length, percent in zip(core_durations, progress_values, strict=True)
                        ) / duration))
                        if progress_callback and current > last_progress:
                            last_progress = current
                            progress_callback(current)

                def remember(index: int, result) -> None:
                    nonlocal detected_language, chunk_options, used_model
                    segments, language, used_model = result
                    start, end = ranges[index]
                    if segments and options.language in {None, "auto"} and detected_language in {"auto", "unknown"}:
                        detected_language = language
                        chunk_options = options.model_copy(update={"language": language})
                    for segment in segments:
                        segment.start += start
                        segment.end += start
                        segment.chunk_index = index
                        segment.chunk_start, segment.chunk_end = start, end
                        for word in segment.words:
                            word.start += start
                            word.end += start
                    results[index] = segments
                    report(index, 95)

                with TemporaryDirectory(prefix="asr-chunks-", dir=audio_path.parent) as temporary:
                    def prepare(index: int) -> Path:
                        start, end = ranges[index]
                        path = Path(temporary) / f"chunk-{index}.wav"
                        source.setpos(round(start * rate))
                        frames = source.readframes(round(end * rate) - round(start * rate))
                        with wave.open(str(path), "wb") as output:
                            output.setparams(source.getparams())
                            output.writeframes(frames)
                        return path

                    parallel = (
                        parallel_decode and self.settings.whisper_parallel_chunks > 1
                        and not options.condition_on_previous_text
                    )
                    next_index = 0
                    # An automatic language must be established by a nonempty
                    # first chunk before later chunks can share it safely.
                    while next_index < len(ranges) and (
                        not parallel or detected_language in {"auto", "unknown"}
                    ):
                        index = next_index
                        remember(index, decode_audio(
                            prepare(index), chunk_options,
                            lambda percent, index=index: report(index, percent),
                        ))
                        next_index += 1

                    with ThreadPoolExecutor(
                        max_workers=self.settings.whisper_parallel_chunks,
                        thread_name_prefix="whisper-piece",
                    ) as chunk_executor:
                        pending = {}
                        try:
                            while next_index < len(ranges) or pending:
                                while (next_index < len(ranges)
                                       and len(pending) < self.settings.whisper_parallel_chunks):
                                    index = next_index
                                    path = prepare(index)
                                    # These collectors queue individual native
                                    # calls in the global executor; placing a
                                    # collector there would cause nested deadlock.
                                    future = chunk_executor.submit(
                                        decode, path, model_name, chunk_options, prompt,
                                        lambda percent, index=index: report(index, percent),
                                    )
                                    pending[future] = index
                                    next_index += 1
                                completed, _ = wait(pending, return_when=FIRST_COMPLETED)
                                # Check every finished future before replenishing
                                # so an error does not launch more pieces.
                                completed_results = [(future, future.result()) for future in completed]
                                for future, result in completed_results:
                                    remember(pending.pop(future), result)
                        finally:
                            for future in pending:
                                future.cancel()
                            # Native inference cannot be cancelled mid-call. Its
                            # WAV must survive until every collector has exited.
                            wait(pending)
                raw = [segment for index in range(len(ranges)) for segment in results[index]]
                for index, segment in enumerate(raw, 1):
                    segment.id = index
                return raw, detected_language, used_model
        except (OSError, wave.Error) as exc:
            raise TranscriptionError(f"无法切分音频：{exc}") from exc

    def _transcribe_faster(
        self,
        audio_path: Path,
        model_name: str,
        options: TaskOptions,
        prompt: str,
        progress_callback: Callable[[int], None] | None,
    ) -> tuple[list[SubtitleSegment], str, str]:
        device, compute_type = resolve_device(options, self.settings)
        model = self._get_model(model_name, device, compute_type)
        hotwords = bounded_hotwords(prompt, model.hf_tokenizer) if prompt else None

        def model_call(function, *args, **kwargs):
            return self._decoder_executor.submit(function, *args, **kwargs).result()

        segments_iter = None
        try:
            batched = device == "cuda" and self.settings.whisper_batch_size > 1 and options.use_vad and not options.condition_on_previous_text
            if batched:
                from .batch_decoder import checked_batch_decode
                segments_iter, info = checked_batch_decode(
                    model, audio_path, language=None if options.language in {None, "auto"} else options.language,
                    multilingual=self.settings.whisper_multilingual and options.language in {None, "auto", "zh"},
                    beam_size=self.settings.whisper_beam_size, hotwords=hotwords,
                    batch_size=self.settings.whisper_batch_size, model_call=model_call,
                    verify_boundaries=options.profile == "finance",
                    progress_callback=progress_callback,
                )
            else:
                segments_iter, info = model_call(
                    model.transcribe,
                    str(audio_path),
                    language=None if options.language in {None, "auto"} else options.language,
                    beam_size=self.settings.whisper_beam_size,
                    vad_filter=options.use_vad,
                    word_timestamps=self.settings.whisper_word_timestamps or options.word_timestamps or bool(options.vocabulary),
                    hotwords=hotwords,
                    condition_on_previous_text=options.condition_on_previous_text,
                    multilingual=self.settings.whisper_multilingual and options.language in {None, "auto", "zh"},
                )
            duration = max(float(getattr(info, "duration", 0) or 0), 1)
            segments: list[SubtitleSegment] = []
            last_progress = 95 if batched else -1
            while True:
                # Await each call before moving the same generator to another
                # worker; never concurrently advance or eagerly materialize it.
                segment = model_call(next, segments_iter, None)
                if segment is None:
                    break
                text = str(segment.text).strip()
                if not text:
                    continue
                confidence = max(0.0, min(1.0, math.exp(float(segment.avg_logprob))))
                segments.append(
                    SubtitleSegment(
                        id=len(segments) + 1,
                        start=max(0.0, float(segment.start)),
                        end=max(float(segment.end), float(segment.start) + 0.01),
                        text=text,
                        confidence=round(confidence, 4),
                        words=[WordTiming(text=w.word, start=max(0, w.start), end=max(0, w.end), probability=w.probability)
                               for w in getattr(segment, "words", None) or []],
                    )
                )
                current = min(95, int(float(segment.end) / duration * 100))
                if progress_callback and current >= last_progress + 2:
                    progress_callback(current)
                    last_progress = current
            language = str(getattr(info, "language", options.language or "unknown"))
            return segments, language, f"{model_name} ({device}/{compute_type})"
        except TranscriptionError:
            raise
        except Exception as exc:
            raise TranscriptionError(f"语音识别失败：{exc}") from exc
        finally:
            # A callback or output validation can fail after a generator has
            # yielded. Its traceback may retain the suspended frame and audio
            # features, so release it explicitly even on exceptional exits.
            try:
                close_iterator = getattr(segments_iter, "close", None)
                if close_iterator is not None:
                    close_iterator()
            except Exception:
                logger.warning("Unable to close transcription iterator", exc_info=True)

    def _transcribe_mlx(
        self,
        audio_path: Path,
        model_name: str,
        options: TaskOptions,
        prompt: str,
        progress_callback: Callable[[int], None] | None,
    ) -> tuple[list[SubtitleSegment], str, str]:
        repo = mlx_model_repo(model_name, self.settings)
        try:
            import mlx.core as mx
            import mlx_whisper

            if not mx.metal.is_available():
                raise TranscriptionError("MLX 已安装，但 Metal GPU 当前不可用")
            logger.info("Loading MLX Whisper model=%s device=metal", repo)
            audio = self._load_pcm_wav(audio_path)
            with _MLX_INFERENCE_LOCK:
                mx.set_default_device(mx.gpu)
                result = mlx_whisper.transcribe(
                    audio,
                    path_or_hf_repo=repo,
                    verbose=False,
                    language=None if options.language in {None, "auto"} else options.language,
                    word_timestamps=options.word_timestamps or bool(options.vocabulary),
                    initial_prompt=prompt,
                    condition_on_previous_text=options.condition_on_previous_text,
                    fp16=True,
                )
            segments: list[SubtitleSegment] = []
            for raw in result.get("segments", []):
                text = str(raw.get("text", "")).strip()
                start = max(0.0, float(raw.get("start", 0)))
                end = max(float(raw.get("end", start)), start + 0.01)
                if not text:
                    continue
                avg_logprob = raw.get("avg_logprob")
                confidence = None
                if avg_logprob is not None:
                    confidence = round(
                        max(0.0, min(1.0, math.exp(float(avg_logprob)))), 4
                    )
                segments.append(
                    SubtitleSegment(
                        id=len(segments) + 1,
                        start=start,
                        end=end,
                        text=text,
                        confidence=confidence,
                        words=[WordTiming(text=w.get("word", ""), start=max(0, w.get("start", 0)),
                                          end=max(0, w.get("end", 0)), probability=w.get("probability"))
                               for w in raw.get("words", [])],
                    )
                )
            if progress_callback:
                progress_callback(95)
            language = str(result.get("language") or options.language or "unknown")
            return segments, language, f"{model_name} (mlx/metal-gpu)"
        except TranscriptionError:
            raise
        except Exception as exc:
            raise TranscriptionError(f"MLX Metal 语音识别失败：{exc}") from exc

    @staticmethod
    def _load_pcm_wav(audio_path: Path):
        """Load the pipeline's mono 16 kHz PCM WAV without spawning another FFmpeg."""
        try:
            import numpy as np

            with wave.open(str(audio_path), "rb") as source:
                channels = source.getnchannels()
                sample_width = source.getsampwidth()
                sample_rate = source.getframerate()
                frames = source.readframes(source.getnframes())
            if channels != 1 or sample_width != 2 or sample_rate != 16000:
                raise TranscriptionError(
                    "MLX 输入必须是单声道 16 kHz 16-bit PCM WAV；请重新执行音频预处理"
                )
            return np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
        except TranscriptionError:
            raise
        except (OSError, wave.Error) as exc:
            raise TranscriptionError(f"无法读取 MLX 音频输入：{exc}") from exc
