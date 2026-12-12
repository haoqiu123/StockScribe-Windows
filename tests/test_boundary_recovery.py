import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'backend'))
from app.boundary_recovery import has_voiced_tail, recover_boundary


def word(text, start, end, p=.99):
    return SimpleNamespace(word=text, start=start, end=end, probability=p)


def segment(text, start, end):
    return SimpleNamespace(text=text, start=start, end=end, words=[word(text, start, end)])


class BoundaryRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.left = segment("刚才说的净利润", 0, 8)
        self.right = segment("下面我们来分析", 9.3, 15)
        self.audio = np.full(16000 * 15, .1, dtype=np.float32)

    def test_silence_short_gaps_and_off_boundary_are_ignored(self):
        self.assertTrue(has_voiced_tail(self.audio, self.left, self.right, 9.3))
        self.assertFalse(has_voiced_tail(self.audio, self.left, self.right, 8.8))
        self.assertFalse(has_voiced_tail(self.audio, self.left, self.right, 9.7))
        self.audio[8 * 16000:round(9.3 * 16000)] = 0
        self.assertFalse(has_voiced_tail(self.audio, self.left, self.right, 9.3))

    def verify(self, results):
        calls = []

        def decode(audio, **kwargs):
            margin = (len(audio) / 16000 - 1.3) / 2
            calls.append(margin)
            text, probability, shift = results[len(calls) - 1]
            if text is None:
                raise RuntimeError('decoder unavailable')
            words = [word("下面我们来分析刚才说的净利润", 0, margin),
                     word(text, margin + .15 + shift, margin + .6 + shift, probability),
                     word("下面我们来分析", margin + 1.2, 2 * margin)]
            return iter([SimpleNamespace(words=words)]), None

        return recover_boundary(SimpleNamespace(transcribe=decode), lambda fn, *a, **k: fn(*a, **k),
                                self.audio, self.left, self.right, 5)

    def test_both_windows_agree_with_times_and_anchors(self):
        result, right = self.verify([("另外", .98, 0), ("另外", .92, .05)])
        self.assertIs(right, self.right)
        self.assertEqual(result.text, "刚才说的净利润另外")
        self.assertEqual((result.words[-1].start, result.end), (8.15, 8.6))
        self.assertEqual(self.left.text, "刚才说的净利润")
        self.assertEqual(len(self.left.words), 1)

    def test_pause_before_recovered_words_keeps_them_with_the_next_phrase(self):
        left, result = self.verify([("同时", .98, .45), ("同时", .93, .49)])
        self.assertIs(left, self.left)
        self.assertEqual((result.start, result.text), (8.6, "同时下面我们来分析"))
        self.assertEqual(result.words[0].word, "同时")
        self.assertEqual(self.right.start, 9.3)

    def test_disagreements_and_risky_insertions_keep_original(self):
        first = ("另外", .98, 0)
        for bad in [("同时", .99, 0), ("另外", .45, 0), ("另外", .99, .45),
                    ("另外", .99, -.3), ("另外", .99, 1), (None, 0, 0)]:
            self.assertEqual(self.verify([first, bad]), (self.left, self.right))
        for bad in ["20%", "五十", "不会", "买入", "下跌", "净利润", "下面", ""]:
            self.assertEqual(self.verify([(bad, .99, 0)] * 2), (self.left, self.right))

    def test_no_insertions_with_wrong_anchor(self):
        self.right.text = "开始新的讨论"
        self.assertEqual(self.verify([("另外", .99, 0)] * 2), (self.left, self.right))
