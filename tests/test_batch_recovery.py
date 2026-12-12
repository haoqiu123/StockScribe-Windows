import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'backend'))
from app.batch_decoder import checked_batch_decode, needs_redecode


def segment(start,end,text='正常',**overrides):
    data=dict(start=start,end=end,text=text,seek=int(start*100),avg_logprob=-.1,
              compression_ratio=1.2,no_speech_prob=.01,
              words=[SimpleNamespace(start=start,end=end,word=text,probability=.9)])
    return SimpleNamespace(**(data|overrides))


class RecoveryTests(unittest.TestCase):
    def test_incomplete_coverage_repetition_and_low_score_trigger_recovery(self):
        self.assertFalse(needs_redecode([segment(0,29)],0,30))
        self.assertTrue(needs_redecode([segment(0,10)],0,30))
        self.assertTrue(needs_redecode([segment(0,30,compression_ratio=3)],0,30))
        self.assertTrue(needs_redecode([segment(0,30,avg_logprob=-1.2)],0,30))
        self.assertTrue(needs_redecode([],0,30))

    def test_no_speech_probability_alone_does_not_retry_clear_speech(self):
        self.assertFalse(needs_redecode([segment(0,30,no_speech_prob=.9)],0,30))
        self.assertTrue(needs_redecode([segment(0,30,no_speech_prob=.9,avg_logprob=-1.2)],0,30))

    def test_long_recordings_use_larger_batches_and_fall_back_to_eight_on_oom(self):
        import numpy as np
        for count, expected_sizes in [(12, [8]), (28, [14, 8])]:
            with self.subTest(count=count):
                sizes = []
                ranges = [dict(start=i*16000, end=(i+1)*16000) for i in range(count)]

                def batch(audio, **kwargs):
                    size = kwargs["batch_size"]
                    sizes.append(size)
                    if size == 14:
                        raise RuntimeError("CUDA out of memory")
                    return iter(segment(i, i+1) for i in range(count)), SimpleNamespace(duration=count)

                with patch("faster_whisper.audio.decode_audio", return_value=np.zeros(count*16000)), \
                        patch("faster_whisper.vad.get_speech_timestamps", return_value=ranges), \
                        patch("faster_whisper.BatchedInferencePipeline", return_value=SimpleNamespace(transcribe=batch)):
                    iterator, _ = checked_batch_decode(
                        SimpleNamespace(), "test.wav", language="zh", multilingual=False, beam_size=5,
                        hotwords=None, batch_size=14, model_call=lambda f, *a, **k: f(*a, **k),
                    )
                self.assertEqual([s.start for s in iterator], list(range(count)))
                self.assertEqual(sizes, expected_sizes)

    def test_empty_sequential_retry_does_not_delete_original(self):
        import numpy as np
        original=segment(0,4,'仍有可用字幕')
        with patch('faster_whisper.audio.decode_audio',return_value=np.zeros(160000)), \
             patch('faster_whisper.vad.get_speech_timestamps',return_value=[dict(start=0,end=160000)]), \
             patch('faster_whisper.BatchedInferencePipeline',return_value=SimpleNamespace(
                 transcribe=lambda *a,**kw:(iter([original]),SimpleNamespace(language='zh',duration=10)))):
            iterator,_=checked_batch_decode(SimpleNamespace(transcribe=lambda *a,**kw:(iter([]),None)),
                'test.wav',language='zh',multilingual=False,beam_size=5,hotwords=None,
                batch_size=8,model_call=lambda f,*a,**k:f(*a,**k))
            self.assertEqual([s.text for s in iterator],['仍有可用字幕'])

    def test_only_bad_clip_is_replaced_and_times_are_restored(self):
        import numpy as np
        calls=[]
        def batch(*args,**kwargs):
            return iter([segment(0,5),segment(5,6,'提前结束')]),SimpleNamespace(language='zh',duration=10)
        def sequential(audio,**kwargs):
            calls.append((len(audio),kwargs))
            return iter([segment(0,5,'恢复结果')]),None
        with patch('faster_whisper.audio.decode_audio',return_value=np.zeros(160000)), \
             patch('faster_whisper.vad.get_speech_timestamps',return_value=[dict(start=0,end=80000),dict(start=80000,end=160000)]), \
             patch('faster_whisper.BatchedInferencePipeline',return_value=SimpleNamespace(transcribe=batch)):
            progress=[]
            iterator,_=checked_batch_decode(SimpleNamespace(transcribe=sequential),'test.wav',language='zh',multilingual=True,
                beam_size=5,hotwords=None,batch_size=8,model_call=lambda f,*a,**k:f(*a,**k),progress_callback=progress.append)
            result=list(iterator)
        self.assertEqual([s.text for s in result],['正常','恢复结果'])
        self.assertEqual((result[1].start,result[1].end),(5,10))
        self.assertEqual((result[1].words[0].start,result[1].words[0].end),(5,10))
        self.assertEqual(len(calls),1)
        self.assertIsNone(calls[0][1]['language'])
        self.assertEqual(progress,sorted(set(progress)))
        self.assertEqual(progress[-1],95)

    def test_oom_restarts_batch_without_partial_duplicates(self):
        import numpy as np
        sizes=[]
        closed=[]
        def batch(*args,**kwargs):
            size=kwargs['batch_size'];sizes.append(size)
            def generate():
                try:
                    yield segment(0,5)
                    if size==8:
                        raise RuntimeError('CUDA out of memory')
                finally:
                    closed.append(size)
            return generate(),SimpleNamespace(language='zh',duration=5)
        with patch('faster_whisper.audio.decode_audio',return_value=np.zeros(80000)), \
             patch('faster_whisper.vad.get_speech_timestamps',return_value=[dict(start=0,end=80000)]), \
             patch('faster_whisper.BatchedInferencePipeline',return_value=SimpleNamespace(transcribe=batch)):
            iterator,_=checked_batch_decode(SimpleNamespace(),'test.wav',language='zh',multilingual=False,
                beam_size=5,hotwords=None,batch_size=8,model_call=lambda f,*a,**k:f(*a,**k))
            self.assertEqual(len(list(iterator)),1)
        self.assertEqual(sizes,[8,4])
        self.assertEqual(closed,[8,4])


if __name__=='__main__':
    unittest.main()
