import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'backend'))
from app.config import Settings
from app.models import TaskOptions, SubtitleSegment, WordTiming
from app.glossary import finance_profile
from app.subtitles import postprocess_segments
from app.transcript_cleanup import flag_uncertain_terms
from app.transcriber import WhisperTranscriber, bounded_hotwords, local_model_source, TranscriptionError


class CharacterTokenizer:
    def encode(self, text, **kwargs):
        return SimpleNamespace(ids=list(text))


def segment(text='完整结果'):
    return SimpleNamespace(text=text,start=0.,end=1.,avg_logprob=-.1,words=[SimpleNamespace(word=text,start=0.,end=1.,probability=.9)])


class OptimizationTests(unittest.TestCase):
    def test_cached_model_is_used_only_when_all_desktop_weights_are_present(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp, patch('faster_whisper.utils.download_model', return_value=tmp) as lookup:
            directory = Path(tmp)
            for name in ('model.bin', 'config.json', 'tokenizer.json', 'vocabulary.json'):
                (directory / name).write_bytes(b'test')
            self.assertEqual(local_model_source('large-v3'), 'large-v3')
            (directory / 'preprocessor_config.json').write_bytes(b'test')
            self.assertEqual(local_model_source('large-v3'), tmp)
            lookup.assert_called_with('large-v3', local_files_only=True)
            lookup.reset_mock()
            self.assertEqual(local_model_source(tmp), tmp)
            lookup.assert_not_called()
            lookup.side_effect = FileNotFoundError
            self.assertEqual(local_model_source('large-v3'), 'large-v3')

    def test_priority_terms_survive_budget_without_cutting_words(self):
        prompt = '优先词; ' + '; '.join(['术语甲', '术语乙'] * 100)
        result = bounded_hotwords(prompt, CharacterTokenizer(), 12)
        self.assertEqual(result, '优先词; 术语甲')
        self.assertLessEqual(len(result),12)
        self.assertEqual(bounded_hotwords('过长' * 100 + '; 短词',CharacterTokenizer(),12),'短词')

    def test_chinese_does_not_imply_finance(self):
        self.assertFalse(finance_profile(TaskOptions(profile='auto',language='zh')))
        self.assertTrue(finance_profile(TaskOptions(profile='finance',language='en')))

    def test_decoder_preserves_context_vad_and_language_choice(self):
        for language, multilingual in [('zh',True),('en',False)]:
            worker=WhisperTranscriber(Settings(_env_file=None,whisper_word_timestamps=True,whisper_multilingual=True))
            self.addCleanup(worker.close)
            calls=[]
            def decode(path,**kwargs):
                calls.append(kwargs)
                return iter([segment()]),SimpleNamespace(duration=1,language=language)
            model=SimpleNamespace(hf_tokenizer=CharacterTokenizer(),transcribe=decode)
            with patch('app.transcriber.resolve_device',return_value=('cuda','float16')), patch.object(worker,'_get_model',return_value=model):
                result=worker._transcribe_faster(Path('audio.wav'),'large-v3',TaskOptions(language=language,condition_on_previous_text=True,use_vad=False),'priority; term',None)
            self.assertTrue(calls[0]['condition_on_previous_text'])
            self.assertFalse(calls[0]['vad_filter'])
            self.assertTrue(calls[0]['word_timestamps'])
            self.assertEqual(calls[0]['multilingual'],multilingual)
            self.assertEqual(calls[0]['hotwords'],'priority; term')
            self.assertTrue(result[0][0].words)

    def test_cuda_parallel_chunks_offsets_and_context_opt_out(self):
        import tempfile, wave
        from app.models import WordTiming
        worker=WhisperTranscriber(Settings(_env_file=None,whisper_parallel_chunks=4,audio_chunk_seconds=2,audio_chunk_overlap_seconds=.5))
        self.addCleanup(worker.close)
        with tempfile.TemporaryDirectory() as directory:
            audio=Path(directory)/'sample.wav'
            with wave.open(str(audio),'wb') as f:
                f.setparams((1,2,16000,0,'NONE','not compressed'))
                f.writeframes(b'\0\0'*16000*8)
            calls=[]
            def decode(path,model,options,prompt,callback):
                with wave.open(str(path),'rb') as f:
                    duration=f.getnframes()/16000
                calls.append((str(path),duration))
                callback(95)
                return [SubtitleSegment(text='测试',start=0,end=duration,words=[WordTiming(text='测试',start=0,end=duration)])],'zh','test'
            with patch('app.transcriber.resolve_engine',return_value='faster-whisper'), patch.object(worker,'_transcribe_faster',side_effect=decode):
                progress=[]
                result=worker.transcribe(audio,TaskOptions(language='zh'),'',progress.append)[0]
                self.assertEqual([s.start for s in result],[0,2,4,6])
                self.assertEqual([s.end for s in result],[2.5,4.5,6.5,8])
                self.assertEqual([s.words[0].start for s in result],[0,2,4,6])
                self.assertEqual(progress,sorted(set(progress)))
                self.assertTrue(all(not Path(p).exists() for p,d in calls))
                calls.clear()
                result=worker.transcribe(audio,TaskOptions(condition_on_previous_text=True),'',lambda p:None)[0]
                self.assertEqual(calls,[(str(audio),8)])
                self.assertIsNone(result[0].chunk_index)

    def test_word_alignment_and_uncertainty_are_local_to_cue(self):
        words=[WordTiming(text=c,start=i,end=i+.4,probability=.95 if i<4 else .2)
               for i,c in enumerate('甲乙丙丁戊己庚辛')]
        source=SubtitleSegment(text='甲乙丙丁戊己庚辛',start=0,end=8,confidence=.95,words=words)
        flag_uncertain_terms(source,[],.55)
        result=postprocess_segments([source],lambda t:t,max_chars=4,max_line_chars=2,normalize_text=False)
        self.assertEqual([(s.start,s.end) for s in result],[(0,3.4),(4,7.4)])
        self.assertEqual([s.low_confidence for s in result],[False,True])
        self.assertEqual(source.confidence,.95)

    def test_subtitle_boundary_preserves_multichar_word_timing(self):
        words=[WordTiming(text=w,start=i*2,end=i*2+1,probability=.9)
               for i,w in enumerate(['你好','爱荷华','大学'])]
        source=SubtitleSegment(text='你好爱荷华大学',start=0,end=5,words=words)
        result=postprocess_segments([source],lambda t:t,max_chars=4,max_line_chars=4,normalize_text=False)
        self.assertEqual([s.text for s in result],['你好','爱荷华','大学'])
        self.assertEqual([(s.start,s.end) for s in result],[(0,1),(2,3),(4,5)])


if __name__ == '__main__':
    unittest.main()
