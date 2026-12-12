import sys, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'backend'))
from app.models import TaskOptions,TaskRecord,SubtitleSegment,WordTiming
from app.subtitles import postprocess_segments
from app.transcript_cleanup import flag_uncertain_terms,uncertain_review_word,refresh_review_annotations


class FinanceDefaultsTests(unittest.TestCase):
    def test_defaults_are_full_model_finance_chinese(self):
        options=TaskOptions()
        self.assertEqual((options.model,options.profile,options.language),('large-v3','finance','zh'))
        self.assertTrue(options.word_timestamps)

    def test_subwords_do_not_spread_review_flags_or_lose_timing(self):
        text='营收850亿元NVIDIA上涨'
        parts=['营收','8','50','亿元','N','VID','IA','上涨']
        words=[WordTiming(text=w,start=i,end=i+.5,probability=.1 if w=='上涨' else .95)
               for i,w in enumerate(parts)]
        source=SubtitleSegment(text=text,start=0,end=8,confidence=.9,words=words)
        flag_uncertain_terms(source,[],.55,True)
        result=postprocess_segments([source],lambda s:s,max_chars=8,max_line_chars=8,normalize_text=False,finance=True)
        self.assertEqual(''.join(s.text for s in result),text)
        self.assertEqual(sum(len(s.words) for s in result),len(words))
        self.assertTrue(all(not s.low_confidence for s in result[:-1]))
        self.assertTrue(result[-1].low_confidence)
        self.assertEqual(result[0].end,3.5)

    def test_financial_quantities_and_direction_keep_sensitive_threshold(self):
        def word(text,p):return WordTiming(text=text,start=0,end=1,probability=p)
        self.assertFalse(uncertain_review_word(word('的',.4),.55,True))
        for text in ['850','下跌','不','买入','三百万元']:
            self.assertTrue(uncertain_review_word(word(text,.4),.55,True),text)
        self.assertTrue(uncertain_review_word(word('公司',.1),.55,True))

    def test_financial_phrases_stay_whole_across_both_lines_and_cues(self):
        text = '现报-12.5个百分点下期营收133.8亿美元增加到8,530万元再说半导体成分股'
        words = [WordTiming(text=char, start=i, end=i+1, probability=.95)
                 for i, char in enumerate(text)]
        source = SubtitleSegment(text=text, start=0, end=len(text), words=words)
        rows = postprocess_segments([source], lambda s: s, finance=True, protected_terms=['半导体', '成分股'],
                                    max_chars=13, max_line_chars=7, normalize_text=False)
        lines = [line for row in rows for line in row.text.splitlines()]
        self.assertEqual(''.join(lines), text)
        for phrase in ('-12.5个百分点', '133.8亿美元', '8,530万元', '半导体', '成分股'):
            self.assertTrue(any(phrase in line for line in lines), phrase)
        self.assertEqual([w for row in rows for w in row.words], words)
        self.assertEqual(rows[-1].end, len(text))
        self.assertTrue(all(a.end <= b.start for a, b in zip(rows, rows[1:])))

    def test_history_review_refresh_preserves_saved_content_and_raw(self):
        source=SubtitleSegment(text='营收850亿元',start=0,end=2,confidence=.9,
            words=[WordTiming(text='850',start=.5,end=1,probability=.4)])
        cue=SubtitleSegment(text='营收850亿元',start=0,end=2,confidence=.9,low_confidence=True,
            review_flags=['low_confidence_word: 这个','low_confidence_word: 850'])
        task=TaskRecord(id='test',source_type='upload',source='sample',raw_segments=[source],segments=[cue])
        raw=task.raw_segments[0].model_dump()
        refresh_review_annotations(task,.55)
        self.assertEqual(task.segments[0].review_flags,['low_confidence_word: 850'])
        self.assertEqual((cue.text,cue.start,cue.end,cue.confidence),('营收850亿元',0,2,.9))
        self.assertEqual(task.raw_segments[0].model_dump(),raw)
        task.quality_metrics['user_edited']=True
        cue.review_flags=['manual'];refresh_review_annotations(task,.55)
        self.assertEqual(cue.review_flags,['manual'])

if __name__=='__main__':unittest.main()
