import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'backend'))
from app.models import SubtitleSegment, TaskOptions
from app.task_manager import TaskManager, platform_captions_are_sparse


class PlatformCaptionCoverageTests(unittest.TestCase):
    def test_single_correction_is_not_full_transcript(self):
        correction = SubtitleSegment(id=1, start=1400.00, end=1408.00,
                                     text='示例更正说明')
        self.assertTrue(platform_captions_are_sparse([correction], 1800))
        self.assertFalse(platform_captions_are_sparse([correction], None))
        self.assertFalse(platform_captions_are_sparse([correction], float('nan')))
        short = SubtitleSegment(id=1, start=0, end=8, text='短视频字幕')
        self.assertFalse(platform_captions_are_sparse([short], 10))

    def test_coverage_uses_union_and_keeps_normal_tracks(self):
        normal = [SubtitleSegment(id=i+1, start=i*10, end=i*10+8, text='正常字幕')
                  for i in range(18)]
        self.assertFalse(platform_captions_are_sparse(normal, 180))
        overlapping = [SubtitleSegment(id=i+1, start=0, end=8, text='注释')
                       for i in range(10)]
        self.assertTrue(platform_captions_are_sparse(overlapping, 180))

    def test_sparse_track_falls_back_to_audio_instead_of_finishing(self):
        with tempfile.TemporaryDirectory() as directory:
            manager = TaskManager.__new__(TaskManager)
            manager.settings = SimpleNamespace(tasks_dir=Path(directory), app_env='local')
            manager.media = Mock()
            manager.media.probe_youtube.return_value = {
                'title': '会员视频', 'duration': 1800,
                'subtitles': {'zh': [{'ext': 'vtt'}]}}
            manager._set_status = Mock()
            manager._transcribe = Mock(return_value=['full transcription'])
            manager._finish = Mock()
            manager._fail = Mock()
            task = SimpleNamespace(id='a'*32, source='https://www.youtube.com/watch?v=TestClip004',
                                   options=TaskOptions())
            correction = SubtitleSegment(id=1, start=1400.00, end=1408.00, text='口误更正')
            with patch('app.task_manager.parse_subtitle_file', return_value=[correction]):
                manager._process_url(task)
            manager._fail.assert_not_called()
            manager.media.download_audio.assert_called_once()
            manager._transcribe.assert_called_once()
            manager._finish.assert_called_once_with(task, ['full transcription'])


if __name__ == '__main__':
    unittest.main()
