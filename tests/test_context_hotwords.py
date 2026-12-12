import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'backend'))
from app.config import Settings
from app.glossary import GlossaryService
from app.models import TaskOptions


class ContextHotwordTests(unittest.TestCase):
    def setUp(self):
        self.service = GlossaryService(Settings(_env_file=None))
        self.data = dict(
            categories={'market': ['A股', '港股', '港股通'],
                        'metric': ['市盈率', 'PE'],
                        'company': ['英伟达', 'NVIDIA', 'Meta']},
            custom_terms=['用户长期词'], builtin_replacements={}, custom_replacements={})

    def terms(self, context='', **options):
        with patch.object(self.service, 'get_all', return_value=self.data):
            prompt = self.service.prompt(context=context, options=TaskOptions(**options))
        return prompt.split('：', 1)[-1].split('; ')

    def test_empty_context_preserves_balanced_default_and_user_priority(self):
        self.assertEqual(self.terms(vocabulary=['用户本次词']), [
            '用户本次词', '用户长期词', 'A股', '市盈率', '英伟达', '港股', 'PE', 'NVIDIA', '港股通', 'Meta'])

    def test_only_literal_title_hints_move_before_defaults(self):
        terms = self.terms('本期分析英伟达的市盈率，AMD 和 PLTR', vocabulary=['用户本次词'])
        self.assertEqual(terms[:6], ['用户本次词', '用户长期词', '英伟达', '市盈率', 'AMD', 'PLTR'])
        self.assertEqual(terms[6], 'A股')
        self.assertNotIn('本期分析英伟达的市盈率，AMD 和 PLTR', terms)
        self.assertNotIn('超威半导体', terms)

    def test_ascii_boundary_prevents_substring_promotion(self):
        terms = self.terms('PEPPER / PENNY / H264 / XPE / PE2 / PE_suffix')
        self.assertEqual(terms[1], 'PENNY')  # Explicit standalone uppercase token.
        self.assertGreater(terms.index('PE'), terms.index('A股'))
        self.assertNotIn('H', terms)
        self.assertNotIn('H264', terms)

    def test_chinese_adjacent_tickers_and_parenthesized_acronyms_are_supported(self):
        terms = self.terms('AMD财报（PLTR）AAPL上涨，PE估值')
        self.assertEqual(terms[:5], ['用户长期词', 'AMD', 'PLTR', 'AAPL', 'PE'])

    def test_lowercase_unknown_tickers_not_guessed(self):
        terms = self.terms('amd pltr aapl Nvidia')
        self.assertEqual(terms[1], 'NVIDIA')
        self.assertNotIn('AMD', terms)
        self.assertNotIn('PLTR', terms)

    def test_context_is_ignored_outside_finance(self):
        for profile in ['general', 'auto']:
            with self.subTest(profile=profile), patch.object(self.service, 'get_all', return_value=self.data):
                options = TaskOptions(profile=profile, language='en', vocabulary=['explicit'])
                self.assertEqual(
                    self.service.prompt(options=options, context='英伟达 AMD PLTR'),
                    'Vocabulary: explicit; 用户长期词')

    def test_context_cannot_crowd_out_entire_balanced_dictionary(self):
        tokens = ['AA', 'AB', 'AC', 'AD', 'AE', 'AF', 'AG', 'AH', 'AI', 'AJ', 'AK', 'AL', 'AM', 'AN']
        terms = self.terms(' '.join(tokens))
        self.assertEqual(terms[1:13], tokens[:12])
        self.assertEqual(terms[13], 'A股')
        self.assertNotIn('AM', terms)

    def test_user_terms_remain_first_even_when_the_title_repeats_them(self):
        terms = self.terms('AMD AMD AMD 英伟达', vocabulary=['AMD', '用户长期词'])
        self.assertEqual(terms[:3], ['AMD', '用户长期词', '英伟达'])
        self.assertEqual(terms.count('AMD'), 1)

    def test_nested_chinese_terms_prioritize_the_longest_literal_match(self):
        terms = self.terms('港股通行情')
        self.assertEqual(terms[:3], ['用户长期词', '港股通', 'A股'])

    def test_generic_market_label_does_not_displace_company_hints(self):
        self.data['categories']['market'].append('美股')
        terms = self.terms('美股 A股 港股 AMD财报')
        self.assertEqual(terms[:3], ['用户长期词', 'AMD', 'A股'])

    def test_sector_terms_are_limited_to_a_matching_chinese_finance_title(self):
        self.data['categories']['industry'] = ['半导体']
        self.data['topic_hints'] = {'半导体': ['费半', '成分股']}
        terms = self.terms('半导体 AMD', vocabulary=['本次自选词'])
        self.assertEqual(terms[:6], ['本次自选词', '用户长期词', '半导体', 'AMD', '费半', '成分股'])
        self.assertNotIn('费半', self.terms('就业数据'))
        self.assertNotIn('费半', self.terms('半导体', profile='general'))
        self.assertNotIn('费半', self.terms('半导体', language='en'))

    def test_hints_obey_existing_total_prompt_limit(self):
        with patch.object(self.service, 'get_all', return_value=self.data):
            result = self.service.prompt(max_chars=30, options=TaskOptions(), context='AMD PLTR AAPL 英伟达')
        self.assertLessEqual(len(result), 30)
        self.assertNotIn('本期', result)


if __name__ == '__main__':
    unittest.main()
