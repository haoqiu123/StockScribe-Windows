import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app.config import Settings
from app.models import SubtitleSegment, SubtitleUpdate, TaskHeader, TaskOptions, TaskRecord, TaskStatus
from app.subtitles import export_task
from app.task_manager import TaskManager, TaskNotFoundError


class HistoryStartupTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.settings = Settings(_env_file=None, data_dir=Path(tmp.name))
        self.settings.ensure_directories()
        self.index = self.settings.cache_dir / "task-history-v1.json"
        cue = SubtitleSegment(start=0, end=2, text="营收为33.5亿美元")
        self.task = TaskRecord(
            id="a" * 32, title="历史财报", source_type="youtube", source="https://youtu.be/example",
            status=TaskStatus.COMPLETED, progress=100, review_policy_version=1,
            segments=[cue], raw_segments=[cue], transcript_segments=[cue],
        )

    def save(self, task):
        directory = self.settings.tasks_dir / task.id
        directory.mkdir(exist_ok=True)
        path = directory / "task.json"
        path.write_text(task.model_dump_json(), encoding="utf-8")
        return path

    def manager(self):
        manager = TaskManager(self.settings, transcriber=Mock(), media=Mock(), run_async=False)
        self.addCleanup(manager.close)
        return manager

    def test_warm_start_and_existing_exports_never_read_full_records(self):
        path = self.save(self.task)
        paths = export_task(self.task, path.parent)
        with patch.object(TaskRecord, "model_validate_json", side_effect=AssertionError("loaded transcript")):
            self.assertEqual(len(self.manager().list_tasks()), 1)
            with patch.object(TaskHeader, "model_validate_json", side_effect=AssertionError("ignored index")):
                warm = self.manager()
                self.assertEqual(warm.list_tasks()[0]["id"], self.task.id)
                self.assertEqual(warm.export_path(self.task.id, "srt"), paths["srt"])
        self.assertNotIn(self.task.segments[0].text, self.index.read_text(encoding="utf-8"))
        self.assertEqual(warm.get(self.task.id).raw_segments, self.task.raw_segments)
        paths["srt"].unlink()
        self.assertIn("33.5亿美元", warm.export_path(self.task.id, "srt").read_text(encoding="utf-8"))
        self.assertTrue(warm.export_path(self.task.id, "raw_json").is_file())
        self.assertNotIsInstance(warm._tasks[self.task.id], TaskRecord)

    def test_edited_history_and_reused_transcripts_survive_restart(self):
        self.task.cache_signature = self.manager()._cache_signature()
        self.save(self.task)
        manager = self.manager()
        self.assertEqual(manager.create_url_task(self.task.source, TaskOptions()).segments, self.task.segments)
        update = SubtitleUpdate(segments=[SubtitleSegment(start=0, end=2, text="人工校对")])
        manager.update_subtitles(self.task.id, update)
        manager = self.manager()
        self.assertEqual(manager.get(self.task.id).segments[0].text, "人工校对")
        self.assertEqual(manager.get(self.task.id).raw_segments, self.task.raw_segments)
        reformatted = manager.create_url_task(self.task.source, TaskOptions(max_chars=25))
        self.assertEqual(reformatted.reused_from_task_id, self.task.id)
        self.assertEqual(reformatted.status, TaskStatus.COMPLETED)
        self.assertNotIsInstance(manager._tasks[reformatted.id], TaskRecord)

    def test_rebuilds_missing_corrupt_stale_or_removed_entries(self):
        path = self.save(self.task)
        self.manager()
        for index_content in ("invalid {", json.dumps({self.task.id: {"stamp": "invalid"}})):
            self.index.write_text(index_content, encoding="utf-8")
            self.assertEqual(self.manager().get(self.task.id).title, self.task.title)
        entry = json.loads(self.index.read_bytes())
        entry[self.task.id]["header"]["id"] = "b" * 32
        self.index.write_text(json.dumps(entry), encoding="utf-8")
        self.assertEqual(self.manager().list_tasks()[0]["id"], self.task.id)
        self.task.title = "刚刚修改过的历史标题"
        self.save(self.task)
        self.assertEqual(self.manager().list_tasks()[0]["title"], self.task.title)
        path.unlink()
        self.assertEqual(self.manager().list_tasks(), [])

    def test_interrupted_and_legacy_records_migrate_without_losing_text(self):
        self.task.review_policy_version = 0
        self.save(self.task)
        interrupted = self.task.model_copy(update={"id": "b" * 32, "status": TaskStatus.TRANSCRIBING})
        path = self.save(interrupted)
        manager = self.manager()
        self.assertEqual(manager.get(self.task.id).review_policy_version, 1)
        self.assertEqual(manager.get(self.task.id).segments[0].text, self.task.segments[0].text)
        disk = TaskRecord.model_validate_json(path.read_bytes())
        self.assertEqual(disk.status, TaskStatus.FAILED)
        self.assertEqual(disk.progress, 100)
        self.assertIn("中断", disk.error)
        self.assertEqual(manager.runtime_status()["running_tasks"], 0)

    def test_corrupt_details_cannot_be_reused_as_an_empty_transcript(self):
        self.task.cache_signature = self.manager()._cache_signature()
        path = self.save(self.task)
        manager = self.manager()
        path.write_text("corrupt", encoding="utf-8")
        with self.assertRaises(TaskNotFoundError):
            manager.get(self.task.id)
        with patch.object(manager, "_process_url") as process:
            fresh = manager.create_url_task(self.task.source, TaskOptions())
            process.assert_called_once()
            self.assertNotEqual(fresh.id, self.task.id)
