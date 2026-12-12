import sys
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'backend'))
from app.config import Settings
from app.models import SubtitleMethod, SubtitleSegment, TaskOptions, TaskStatus
from app.task_manager import TaskManager


class ContextCacheTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.settings = Settings(
            _env_file=None, data_dir=self.root,
            glossary_file=self.root / 'builtin.json',
            custom_glossary_file=self.root / 'custom.json',
            whisper_engine='faster-whisper', whisper_device='cpu')
        self.settings.ensure_directories()
        self.manager = TaskManager(self.settings, media=Mock(), transcriber=Mock(), run_async=False)
        self.addCleanup(self.manager.close)
        self.processed = []

        def finish(task, segments):
            task.raw_segments = segments
            task.segments = segments
            task.status = TaskStatus.COMPLETED
            task.method = SubtitleMethod.WHISPER
            task.model = 'large-v3 (cpu/int8)'
            self.manager._persist(task)

        def process(task):
            self.processed.append(task.id)
            finish(task, [SubtitleSegment(start=0, end=2, text='财报测试内容')])

        self.manager._process_upload = process
        self.manager._finish = finish

    def upload(self, filename, **options):
        directory = self.settings.tasks_dir / uuid.uuid4().hex
        directory.mkdir()
        source = directory / 'upload.wav'
        source.write_bytes(b'identical-audio-for-cache-test')
        return self.manager.create_upload_task(filename, source, TaskOptions(**options))

    def test_same_audio_with_different_ticker_hints_is_recognized_again(self):
        first = self.upload('AMD earnings.wav')
        second = self.upload('PLTR earnings.wav')
        self.assertNotEqual(first.id, second.id)
        self.assertIsNone(second.reused_from_task_id)
        self.assertEqual(len(self.processed), 2)

    def test_renamed_audio_with_same_effective_hints_reuses_result(self):
        first = self.upload('AMD earnings.wav')
        second = self.upload('AMD analysis.wav')
        self.assertEqual(first.id, second.id)
        self.assertEqual(len(self.processed), 1)

    def test_general_profile_renaming_still_reuses_without_context_comparison(self):
        first = self.upload('AMD earnings.wav', profile='general')
        with patch.object(self.manager.glossary, 'prompt', side_effect=AssertionError('no finance hints')):
            second = self.upload('PLTR analysis.wav', profile='general')
        self.assertEqual(first.id, second.id)
        self.assertEqual(len(self.processed), 1)

    def test_layout_change_cannot_reuse_audio_with_different_title_hints(self):
        first = self.upload('AMD earnings.wav')
        second = self.upload('PLTR earnings.wav', max_chars=30)
        self.assertNotEqual(first.id, second.id)
        self.assertIsNone(second.reused_from_task_id)
        self.assertEqual(len(self.processed), 2)

    def test_layout_change_with_same_hints_reuses_original_transcript(self):
        first = self.upload('AMD earnings.wav')
        second = self.upload('AMD analysis.wav', max_chars=30)
        self.assertNotEqual(first.id, second.id)
        self.assertEqual(second.reused_from_task_id, first.id)
        self.assertEqual(second.title, 'AMD analysis')
        self.assertEqual(len(self.processed), 1)

    def test_general_layout_change_with_renamed_file_reuses_transcript(self):
        first = self.upload('AMD earnings.wav', profile='general')
        second = self.upload('PLTR analysis.wav', profile='general', max_chars=30)
        self.assertEqual(second.reused_from_task_id, first.id)
        self.assertEqual(len(self.processed), 1)

    def test_old_pipeline_cache_rejected_before_comparing_prompts(self):
        first = self.upload('AMD earnings.wav')
        first.cache_signature = 'old-pipeline-signature'
        with patch.object(self.manager.glossary, 'prompt', side_effect=AssertionError('old cache must short-circuit')):
            second = self.upload('PLTR earnings.wav')
        self.assertNotEqual(first.id, second.id)
        self.assertEqual(len(self.processed), 2)

    def test_transcription_receives_title_hints(self):
        task = self.upload('AMD earnings.wav')
        self.manager.transcriber.transcribe.return_value = (
            [SubtitleSegment(start=0, end=2, text='财报测试内容')], 'zh', 'fake-model')
        self.manager._transcribe(task, self.root / 'dummy.wav')
        prompt = self.manager.transcriber.transcribe.call_args.args[2]
        self.assertEqual(prompt, '财经术语：AMD')


if __name__ == '__main__':
    unittest.main()
