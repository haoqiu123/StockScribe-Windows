import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app.config import Settings
from app.models import SubtitleSegment, TaskRecord, TaskStatus
from app.task_manager import TaskManager


class ProgressPersistenceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.now = 0.0
        self.addCleanup(patch.stopall)
        patch("app.task_manager.monotonic", side_effect=lambda: self.now).start()
        patch("app.task_manager.resolve_engine", return_value="faster-whisper").start()
        self.transcriber = SimpleNamespace(transcribe=None)
        self.manager = TaskManager(
            Settings(_env_file=None, data_dir=self.directory),
            media=SimpleNamespace(), transcriber=self.transcriber,
            glossary=SimpleNamespace(prompt=lambda **kwargs: ""), run_async=False,
        )
        self.addCleanup(self.manager.close)
        self.task = TaskRecord(id="a" * 32, source_type="upload", source="sample.wav")
        self.manager._tasks[self.task.id] = self.task
        self.saved = []
        original = self.manager._persist

        def persist(task):
            original(task)
            self.saved.append((self.now, task.model_copy(deep=True)))

        patch.object(self.manager, "_persist", side_effect=persist).start()

    @staticmethod
    def result():
        return [SubtitleSegment(start=0, end=1, text="测试字幕")], "zh", "test-model"

    def run_recognition(self, decode):
        self.transcriber.transcribe = decode
        return self.manager._transcribe(self.task, Path("unused.wav"))

    def read_saved(self):
        return json.loads(
            (self.directory / "tasks" / self.task.id / "task.json").read_text(encoding="utf-8")
        )

    def test_fast_callbacks_update_ui_but_only_write_endpoints(self):
        visible_progress = []

        def decode(audio, options, prompt, report):
            for percent in range(96):
                self.now = percent / 100
                report(percent)
                visible = self.manager.get(self.task.id)
                visible_progress.append(visible.progress)
                self.assertEqual(visible.stage, f"正在语音识别 · {percent}%")
                self.assertEqual(visible.progress, 48 + int(percent * .38))
            return self.result()

        self.run_recognition(decode)
        self.assertEqual(visible_progress, sorted(visible_progress))
        self.assertEqual([task.progress for _, task in self.saved], [48, 84])
        self.assertEqual(len(self.task.logs), 2)
        self.assertEqual(self.read_saved()["progress"], 84)

    def test_time_and_displayed_progress_both_gate_writes(self):
        events = [(2, 1), (4, 2), (5, 3), (8, 4), (10, 5), (10.5, 6),
                  (12, 7), (12.1, 8), (14, 9), (14.1, 10), (16, 11)]

        def decode(audio, options, prompt, report):
            for self.now, percent in events:
                report(percent)
            return self.result()

        self.run_recognition(decode)
        self.assertEqual([task.progress for _, task in self.saved], [48, 49, 50, 51, 52, 84])
        self.assertEqual([at for at, _ in self.saved], [0, 5, 10.5, 14, 16, 16])
        self.assertEqual(len(self.task.logs), len(self.saved))

    def test_decoder_retries_cannot_move_progress_or_stage_backwards(self):
        visible = []

        def decode(audio, options, prompt, report):
            for self.now, percent in [(2, 30), (3, 10), (4, 0), (5, 35), (6, 95), (7, 45)]:
                report(percent)
                visible.append((self.task.progress, self.task.stage))
            return self.result()

        self.run_recognition(decode)
        self.assertEqual([p for p, _ in visible], [59, 59, 59, 61, 84, 84])
        self.assertEqual(visible[0:3], [visible[0]] * 3)
        self.assertEqual(visible[-2:], [visible[-1]] * 2)
        self.assertEqual([task.progress for _, task in self.saved], [48, 59, 61, 84])

    def test_completion_without_final_callback_and_stage_changes_persist_immediately(self):
        def decode(audio, options, prompt, report):
            self.now = .1
            report(10)
            return self.result()

        self.run_recognition(decode)
        self.assertEqual(self.read_saved()["progress"], 84)
        self.manager._set_status(self.task, TaskStatus.POSTPROCESSING)
        self.assertEqual(self.read_saved()["status"], "postprocessing")
        self.manager._set_status(self.task, TaskStatus.COMPLETED)
        self.assertEqual(self.read_saved()["status"], "completed")
        self.assertEqual([task.progress for _, task in self.saved], [48, 84, 88, 100])

    def test_failure_during_throttled_progress_is_durable(self):
        failure = RuntimeError("decoder interrupted")

        def decode(audio, options, prompt, report):
            self.now = .1
            report(50)
            self.assertEqual(self.read_saved()["progress"], 48)
            raise failure

        with self.assertRaisesRegex(RuntimeError, "decoder interrupted"):
            self.run_recognition(decode)
        self.manager._fail(self.task, failure)
        saved = self.read_saved()
        self.assertEqual(saved["status"], "failed")
        self.assertEqual(saved["error"], str(failure))
        self.assertEqual(saved["progress"], 100)
        self.assertEqual(len(self.saved), 2)


if __name__ == "__main__":
    unittest.main()
