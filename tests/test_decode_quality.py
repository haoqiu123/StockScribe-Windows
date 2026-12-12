import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'backend'))
from app.decode_quality import recovery_is_better


def decode(text='公司营收增长百分之五', start=10., end=20., logprob=-.2, compression=1.2):
    return [SimpleNamespace(
        text=text, start=start, end=end, avg_logprob=logprob,
        compression_ratio=compression,
        words=[SimpleNamespace(start=start, end=end)],
    )]


class RecoverySelectionTests(unittest.TestCase):
    def test_empty_recovery_cannot_erase_successful_first_pass(self):
        self.assertFalse(recovery_is_better(decode(), [], 10, 20))

    def test_recovered_financial_sentence_can_have_higher_compression(self):
        # Real 27-second finance clip: the batch retained only the final clause.
        # Restoring 20 seconds of speech raises compression, without repetition.
        original = decode(text='合同总比增长6%', start=20.14, end=26.76,
                          logprob=-.590, compression=.645)
        candidate = decode(text='美国商业收入9.84亿同比增长148%环比29%首次超过美国政府收入',
                           start=0, end=26.76, logprob=-.274, compression=1.324)
        self.assertTrue(recovery_is_better(original, candidate, 0, 27.024))

    def test_real_gap_recovery_can_change_transcript(self):
        original = decode(text='公司营收', end=14.)
        candidate = decode(text='公司营收增长百分之五', logprob=-.25)
        self.assertTrue(recovery_is_better(original, candidate, 10, 20))

    def test_different_words_can_win_without_string_matching(self):
        self.assertTrue(recovery_is_better(
            decode(text='公司营收增长百分之五', logprob=-.6),
            decode(text='公司净利润下降百分之九', logprob=-.25), 10, 20))

    def test_shorter_confident_recovery_cannot_drop_already_covered_sentence(self):
        original = decode(text='公司营收增长百分之五但是净利润下降百分之九')
        candidate = decode(text='公司营收增长', logprob=-.01)
        self.assertFalse(recovery_is_better(original, candidate, 10, 20))

    def test_worse_alignment_cannot_win_on_confidence_alone(self):
        self.assertFalse(recovery_is_better(decode(), decode(end=15., logprob=-.01), 10, 20))

    def test_multiple_new_gaps_cannot_hide_behind_same_maximum_gap(self):
        original = (decode('第一段原有文本应当保留', start=0, end=10, logprob=-.4)
                    + decode('第二段原有文本应当保留', start=15, end=30, logprob=-.4))
        candidate = []
        for start, end in [(0, 1), (6, 7), (12, 13), (18, 19), (24, 30)]:
            candidate.extend(decode('这段文本长度保持', start=start, end=end, logprob=-.1))
        # Both have a five-second maximum gap and the candidate has more text,
        # but its total long gaps omit far more of the original audio interval.
        self.assertFalse(recovery_is_better(original, candidate, 0, 30))

    def test_shorter_recovery_cannot_drop_text_when_original_has_one_gap(self):
        original = decode('原本识别的完整长句子不能因为有一处空白就全部丢掉',
                          start=0, end=25, logprob=-.4)
        candidate = decode('只剩少量字', start=0, end=30, logprob=-.1)
        self.assertFalse(recovery_is_better(original, candidate, 0, 30))

    def test_normal_interword_pauses_do_not_count_as_cumulative_loss(self):
        original = decode('第一句第二句第三句第四句第五句', start=0, end=10, logprob=-.4)
        candidate = decode('第一句第二句第三句第四句第五句', start=0, end=10, logprob=-.1)
        candidate[0].words = [SimpleNamespace(start=start, end=end)
                              for start, end in [(0, 1), (1.2, 3), (3.2, 5), (5.2, 7), (7.2, 10)]]
        self.assertTrue(recovery_is_better(original, candidate, 0, 10))

    def test_hallucinated_repetition_cannot_replace_good_text(self):
        self.assertFalse(recovery_is_better(decode(), decode(compression=3.1, logprob=-.01), 10, 20))
        self.assertFalse(recovery_is_better(decode(), decode(text='公司营收增长百分之五' * 3, logprob=-.01), 10, 20))

    def test_repetition_repair_may_remove_extra_copies(self):
        self.assertTrue(recovery_is_better(
            decode(text='公司营收增长百分之五' * 3, compression=3.1), decode(), 10, 20))

    def test_worse_decoder_likelihood_does_not_win_just_by_filling_time(self):
        self.assertFalse(recovery_is_better(decode(end=14.), decode(logprob=-1.5), 10, 20))

    def test_ties_keep_original(self):
        self.assertFalse(recovery_is_better(decode(), decode(), 10, 20))

    def test_empty_original_allows_partial_recovery(self):
        self.assertTrue(recovery_is_better([], decode(end=16., logprob=-1.2), 10, 20))

    def test_invalid_nonempty_original_does_not_allow_confident_truncation(self):
        original = decode('这是一段接近三十秒的完整文本需要予以保留', start=0, end=30.3)
        self.assertFalse(recovery_is_better(original, decode('甲乙', start=0, end=1), 0, 30))
        self.assertFalse(recovery_is_better(original, decode('甲乙', start=0, end=30), 0, 30))
        self.assertTrue(recovery_is_better(
            original, decode(original[0].text, start=0, end=30), 0, 30))

    def test_invalid_timestamps_never_accepted(self):
        for candidate in [decode(start=0., end=10.), decode(end=25.), decode(start=float('nan'))]:
            with self.subTest(candidate=candidate):
                self.assertFalse(recovery_is_better(decode(), candidate, 10, 20))
        candidate = decode(logprob=-.01)
        candidate[0].words[0].end = 99.
        self.assertFalse(recovery_is_better(decode(), candidate, 10, 20))

    def test_punctuation_only_segments_cannot_hide_invalid_timestamps(self):
        candidate = decode(logprob=-.01) + decode('。', start=float('nan'), end=float('nan'))
        self.assertFalse(recovery_is_better(decode(), candidate, 10, 20))

    def test_missing_alignment_never_accepted(self):
        candidate = decode(logprob=-.01)
        candidate[0].words = []
        self.assertFalse(recovery_is_better(decode(), candidate, 10, 20))


if __name__ == '__main__':
    unittest.main()
