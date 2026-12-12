import sys, unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'backend'))
from app.subtitles import normalize_financial_numbers, chinese_number_to_arabic
from app.transcript_cleanup import _similarity, tokens, merge_transcript_text
from app.glossary import GlossaryService
from app.config import Settings
from app.models import TaskOptions


class AccuracyGuardsTests(unittest.TestCase):
    def test_unambiguous_financial_values_remain_supported(self):
        cases = {
            '百分之零点五': '0.5%', '百分之一百零二': '102%',
            '百分之一百二十三': '123%', '三块五元': '3.5元',
            '三块五毛钱': '3.5元', '三块钱': '3元',
            '二十倍市盈率': '20倍市盈率', '五百万元营收': '500万元营收',
            '五百万营收': '500万营收',
            '股票代码是六零零五一九': '股票代码是600519',
        }
        for original, expected in cases.items():
            with self.subTest(original=original):
                self.assertEqual(normalize_financial_numbers(original), expected)

    def test_ambiguous_or_malformed_values_are_never_guessed(self):
        for text in ['一百二倍市盈率', '二三十倍市盈率', '二三倍市盈率',
                     '百分之一千二', '百分之二三点五', '百分之一万二',
                     '一万二千万元市值', '一百百万元营收', '三点五块五',
                     '股票代码六零零五一九零', '代码六零零五一九8']:
            with self.subTest(text=text):
                self.assertEqual(normalize_financial_numbers(text), text)
        self.assertIsNone(chinese_number_to_arabic('一百二'))
        self.assertIsNone(chinese_number_to_arabic('二三十'))
        self.assertEqual(chinese_number_to_arabic('一千零二十'), '1020')

    def test_approximate_percentages_stay_approximate(self):
        self.assertEqual(normalize_financial_numbers(
            '从百分之二十几的增长回到百分之十几，随后降到百分之五'),
            '从百分之二十几的增长回到百分之十几，随后降到5%')
        for text in ('百分之十 几', '百分之二十多', '百分之三十余', '百分之十来个点', '百分之零点几'):
            self.assertEqual(normalize_financial_numbers(text), text)

    def test_decoder_shorthand_needs_evidence_of_an_estimate(self):
        cases = {
            '从20%几掉到了10%几': '从百分之二十几掉到了百分之十几',
            '10%几 20%的增长': '百分之十几、20%的增长',
            '30%几的增长': '百分之三十几的增长',
        }
        for raw, expected in cases.items():
            self.assertEqual(normalize_financial_numbers(raw, asr=True), expected)
            self.assertEqual(normalize_financial_numbers(raw), raw)
            self.assertEqual(normalize_financial_numbers(expected, asr=True), expected)
        for raw in ('30%几乎翻倍', '30%几天后', '跌了1.8%几', '2.10%几的增长',
                    '-20%几的增长', '120%几的增长', '20%几掉到10%几乎腰斩'):
            self.assertEqual(normalize_financial_numbers(raw, asr=True), raw)

    def test_fuzzy_matching_cannot_erase_financial_meaning(self):
        prefix='公司最新发布年度财报显示本期主营业务的'
        for left, right in [('净利润增长', '净利润下降'), ('不建议买入', '建议买入'),
                            ('三百万元', '五百万元'), ('净利润亏损', '净利润盈利'),
                            ('二十美元', '二十港元'), ('收益率+5%', '收益率-5%'),
                            ('利润>0', '利润<0'), ('预期上调', '预期下调')]:
            a, b = prefix + left, prefix + right
            self.assertEqual(_similarity(tokens(a), tokens(b)), 0, (a,b))
            merged, overlap = merge_transcript_text(a,b)
            self.assertIsNone(overlap)
            self.assertIn(b, merged)

    def test_exact_overlap_still_merges(self):
        text='公司净利润增长百分之五'
        merged, overlap = merge_transcript_text(text,text)
        self.assertEqual(merged,text)
        self.assertEqual(overlap.similarity,1)

    def test_support_and_resistance_do_not_replace_grammatical_wei(self):
        optimize = GlossaryService(Settings(_env_file=None)).optimizer()
        for text in ('上行的压力为什么变大', '以这个压力为例', '以强支撑为主'):
            self.assertEqual(optimize(text), text)

    def test_hotword_budget_covers_categories_and_preserves_user_priority(self):
        service=GlossaryService(Settings(_env_file=None))
        data=dict(categories={'market':['市场一','市场二','市场三'],
                              'metric':['指标一','指标二'], 'company':['公司一']},
                  builtin_terms=['市场一','市场二','市场三','指标一','指标二','公司一'],
                  custom_terms=['自定义'])
        with patch.object(service,'get_all',return_value=data):
            prompt=service.prompt(options=TaskOptions(vocabulary=['优先']))
        self.assertEqual(prompt,'财经术语：优先; 自定义; 市场一; 指标一; 公司一; 市场二; 指标二; 市场三')


if __name__ == '__main__':
    unittest.main()
