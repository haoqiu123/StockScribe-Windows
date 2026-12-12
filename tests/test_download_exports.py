import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'backend'))
from app.batches import BatchManager
from app.config import Settings
from app.models import SubtitleSegment, SubtitleUpdate, TaskRecord, TaskStatus
from app.subtitles import export_paths, export_task, render_srt
from app.task_manager import TaskManager, TaskNotFoundError


class DownloadExportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.settings = Settings(_env_file=None, data_dir=self.root)
        self.settings.ensure_directories()
        self.manager = TaskManager(self.settings, media=Mock(), transcriber=Mock(), glossary=Mock())
        self.addCleanup(self.manager.close)
        segment = SubtitleSegment(id=1, start=0, end=3, text='中文财经字幕')
        self.task = TaskRecord(id='a' * 32, source_type='youtube',
                               source='https://www.youtube.com/watch?v=abcdefghij1',
                               status=TaskStatus.COMPLETED, title='财经视频',
                               segments=[segment], raw_segments=[segment.model_copy(deep=True)])
        self.manager._tasks[self.task.id] = self.task
        self.directory = self.settings.tasks_dir / self.task.id
        self.directory.mkdir()
        self.files = export_task(self.task, self.directory)

    def test_existing_export_does_not_copy_task_or_rewrite_other_files(self):
        before = {key: path.stat().st_mtime_ns for key, path in self.files.items()}
        with patch.object(self.manager, 'get', side_effect=AssertionError('large copy')), \
             patch('app.task_manager.export_task', side_effect=AssertionError('unneeded export')):
            self.assertEqual(self.manager.export_path(self.task.id, 'srt'), self.files['srt'])
            self.assertEqual(self.manager.export_path(self.task.id, 'txt'), self.files['txt'])
        self.assertEqual(before, {key: path.stat().st_mtime_ns for key, path in self.files.items()})

    def test_missing_srt_renders_only_requested_format(self):
        self.files['srt'].unlink()
        json_before = self.files['json'].read_bytes()
        with patch('app.subtitles.render_json', side_effect=AssertionError('large JSON')), \
             patch('app.task_manager.export_task', wraps=export_task) as export:
            path = self.manager.export_path(self.task.id, 'srt')
        self.assertEqual(path.read_text(encoding='utf-8'), render_srt(self.task.segments))
        self.assertEqual(export.call_args.kwargs, {'kinds': ('srt',)})
        self.assertEqual(self.files['json'].read_bytes(), json_before)

    def test_empty_txt_is_repaired(self):
        self.files['txt'].write_bytes(b'')
        with patch('app.subtitles.render_json', side_effect=AssertionError('large JSON')):
            path = self.manager.export_path(self.task.id, 'txt')
        self.assertIn('中文财经字幕', path.read_text(encoding='utf-8'))

    def test_download_after_edit_returns_current_subtitles(self):
        self.manager.update_subtitles(self.task.id, SubtitleUpdate(
            segments=[SubtitleSegment(start=0, end=3, text='已校对的财经字幕')]))
        path = self.manager.export_path(self.task.id, 'srt')
        self.assertIn('已校对的财经字幕', path.read_text(encoding='utf-8'))
        self.assertNotIn('中文财经字幕', path.read_text(encoding='utf-8'))

    def test_invalid_format_or_task_does_not_generate_files(self):
        with patch('app.task_manager.export_task', side_effect=AssertionError('unneeded export')):
            with self.assertRaises(ValueError):
                self.manager.export_path(self.task.id, '../unknown')
            with self.assertRaises(TaskNotFoundError):
                self.manager.export_path('b' * 32, 'srt')
            self.task.status = TaskStatus.PENDING
            with self.assertRaises(ValueError):
                self.manager.export_path(self.task.id, 'srt')

    def test_307_video_archive_reuses_exports_and_has_complete_crc(self):
        queue = BatchManager(self.manager)
        batch = dict(id='b' * 32, title='307视频合集', url='playlist', running=False, error=None, entries=[])
        for index in range(307):
            task = self.task.model_copy(update={'id': f'{index:032x}', 'title': f'财经视频{index}'})
            self.manager._tasks[task.id] = task
            directory = self.settings.tasks_dir / task.id
            directory.mkdir(exist_ok=True)
            export_task(task, directory, kinds=('srt', 'txt'))
            batch['entries'].append(dict(video_id=f'{index:011d}', task_id=task.id,
                title=task.title, url=task.source, selected=True, status='completed', progress=100, error=None))
        queue.batches[batch['id']] = batch
        with patch.object(self.manager, 'get', side_effect=AssertionError('large copy')), \
             patch('app.task_manager.export_task', side_effect=AssertionError('unneeded export')):
            archive = queue.archive(batch['id'])
        self.addCleanup(archive.unlink, missing_ok=True)
        with zipfile.ZipFile(archive) as output:
            self.assertIsNone(output.testzip())
            names = output.namelist()
            self.assertEqual(len(names), 615)
            self.assertEqual(sum(name.endswith('.srt') for name in names), 307)
            self.assertEqual(sum(name.endswith('.txt') for name in names), 307)
            manifest = json.loads(output.read('清单.json'))
            self.assertEqual(len(manifest['entries']), 307)
            for entry in batch['entries']:
                self.assertTrue(any(entry['video_id'] in name for name in names))


if __name__ == '__main__':
    unittest.main()
