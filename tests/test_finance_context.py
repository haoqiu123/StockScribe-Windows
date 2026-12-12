import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.models import SubtitleSegment, TaskOptions, WordTiming
from app.subtitles import postprocess_segments
from app.transcript_cleanup import cleanup_transcript


def cue(text, start=0):
    return SubtitleSegment(text=text, start=start, end=start + 2)


def cleaned(text, **kwargs):
    output, _, _ = cleanup_transcript([cue(text)], TaskOptions(**kwargs))
    return output[0].text


class FinanceContextTests(unittest.TestCase):
    def test_percentage_estimate_is_not_split_across_cues_or_lines(self):
        text = "估计营收会有百分之二十几的增长"
        result = postprocess_segments([cue(text)], lambda s: s, finance=True,
                                      max_chars=9, max_line_chars=6)
        self.assertTrue(any("百分之二十几" in seg.text for seg in result))
        self.assertEqual("".join(seg.text.replace("\n", "") for seg in result), text + "。")

    def test_homophones_require_market_evidence(self):
        cases = [
            ("纳指和标谱的回调", "纳指和标普的回调"),
            ("半导体板块的费办跌了7.8%", "半导体板块的费半跌了7.8%"),
            ("道指的指数成本股下跌", "道指的指数成分股下跌"),
            ("职位空缺反映了劳动率需求", "职位空缺反映了劳动力需求"),
            ("反弹后确认出没出底", "反弹后确认触没触底"),
            ("看红矿中的图表", "看红框中的图表"),
            ("选举结果公布前的市场压轴情况", "选举结果公布前的市场押注情况"),
            ("交易迎面较大", "交易赢面较大"),
        ]
        for original, expected in cases:
            with self.subTest(original=original):
                self.assertEqual(cleaned(original), expected)
                self.assertEqual(cleaned(original, profile="general"), original)
                self.assertEqual(cleaned(original, language="en"), original)
                self.assertEqual(cleaned(original, vocabulary=[original]), original)
                manual, changes, _ = cleanup_transcript([cue(original)], TaskOptions(), asr=False)
                self.assertEqual(manual[0].text, original)
                self.assertEqual(changes, [])

    def test_no_unconditional_substitution_or_distant_context(self):
        for text in ("半导体行业大会免费办理通行证", "投资数据中心和垃圾收集中心的建设",
                     "投资数据中心和信息收集中心的建设", "交易员迎面大笑", "看红矿的每股收益",
                     "交易员迎面走来", "指数与股票成本股价变化", "谈论晚会的压轴情况", "标谱与色谱"):
            self.assertEqual(cleaned(text), text)
        source = [cue("数据中心的需求"), cue("收集中心的建设", start=100)]
        result, _, _ = cleanup_transcript(source, TaskOptions())
        self.assertEqual(result[1].text, source[1].text)

    def test_neighbor_evidence_preserves_raw_timing_probability_and_numbers(self):
        first = cue("大型收集中心的扩张要投入13.5亿美元")
        words = [" 大型收", "集", "中心", "的扩张要投入", "13", ".5", "亿美元"]
        first.words = [WordTiming(text=word, start=i*.25, end=(i+1)*.25, probability=.86)
                       for i, word in enumerate(words)]
        raw = first.model_dump()
        nearby = cue("当地限制建设数据中心", start=3)
        result, changes, _ = cleanup_transcript([first, nearby], TaskOptions())
        self.assertEqual(changes[0]["type"], "finance_context")
        self.assertEqual(first.model_dump(), raw)
        self.assertEqual(result[0].text, "大型数据中心的扩张要投入13.5亿美元")
        displayed = postprocess_segments(result, lambda s: s, normalize_text=False, finance=True)
        self.assertEqual("".join(w.text for w in displayed[0].words).strip(), result[0].text)
        self.assertEqual([(w.start,w.end,w.probability) for w in displayed[0].words],
                         [(w.start,w.end,w.probability) for w in first.words])
        protected, _, _ = cleanup_transcript([first, nearby], TaskOptions(), protected_terms=["收集中心"])
        self.assertEqual(protected[0].text, first.text)
