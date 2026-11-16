"""GSM8K and MATH-500 answer graders: box extraction, numeric and LaTeX normalization (CPU, no torch)."""
from pathlib import Path
import sys
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import answer_grading as G


def gsm(answer):
    return dict(question='q', answer=f'Some steps.\n#### {answer}')


def math_row(answer):
    return dict(problem='p', solution=f'\\boxed{{{answer}}}', answer=answer)


class Boxed(unittest.TestCase):
    def test_nested_braces(self):
        self.assertEqual(G.last_boxed('so \\boxed{\\frac{1}{2}} done'), '\\frac{1}{2}')
        self.assertEqual(G.last_boxed('\\boxed{\\sqrt{\\frac{a}{b}}}'), '\\sqrt{\\frac{a}{b}}')

    def test_last_box_wins(self):
        self.assertEqual(G.last_boxed('\\boxed{3} then \\boxed{4}.'), '4')

    def test_escaped_braces(self):
        self.assertEqual(G.last_boxed('\\boxed{\\{1,2\\}}'), '\\{1,2\\}')

    def test_unclosed_or_missing(self):
        self.assertIsNone(G.last_boxed('\\boxed{3} then \\boxed{\\frac{1}{'))
        self.assertIsNone(G.last_boxed('the answer is \\boxed'))
        self.assertIsNone(G.last_boxed('the answer is 7'))
        self.assertIsNone(G.last_boxed(''))

    def test_old_space_form(self):
        self.assertEqual(G.last_boxed('$\\boxed 5$'), '5')


class Gsm8k(unittest.TestCase):
    def check(self, boxed, answer, passed=True):
        result = G.grade_gsm8k(gsm(answer), f'Work.\n\\boxed{{{boxed}}}')
        self.assertEqual(result['passed'], passed, result)
        return result

    def test_plain_and_decimal(self):
        self.check('18', '18')
        self.check('18.00', '18')
        self.check('-4', '-4')

    def test_commas_and_currency(self):
        self.check('1,080', '1,080')
        self.check('1080', '1,080')
        self.check('\\$1,080.00', '1080')
        self.check('$18$', '18')

    def test_units_and_text(self):
        self.check('18 \\text{ dollars}', '18')
        self.check('\\text{18 dollars}', '18')
        self.check('18 dollars.', '18')
        self.check('25\\%', '25')
        self.check('x = 18', '18')

    def test_fractions(self):
        self.check('\\dfrac{36}{2}', '18')
        self.check('\\frac{3}{4}', '0.75')
        self.check('1\\frac{1}{2}', '1.5')
        self.check('36/2', '18')

    def test_wrong_and_unparsed(self):
        self.assertEqual(self.check('17', '18', passed=False)['status'], 'wrong')
        result = self.check('5 \\text{ hours and } 30 \\text{ minutes}', '330', passed=False)
        self.assertEqual(result['status'], 'unparsed')

    def test_no_answer_keeps_last_number(self):
        result = G.grade_gsm8k(gsm('18'), 'The total is 1,018 and then 18.')
        self.assertEqual((result['passed'], result['status'], result['last_number']), (False, 'no-answer', '18'))

    def test_expected_value(self):
        self.assertEqual(G.gsm8k_expected(gsm('1,450,000')), 1450000)


class Math500(unittest.TestCase):
    def check(self, boxed, answer, passed=True):
        result = G.grade_math500(math_row(answer), f'Work.\n\\boxed{{{boxed}}}')
        self.assertEqual(result['passed'], passed, (boxed, answer, result))
        return result

    def test_fracs(self):
        self.check('\\dfrac{3}{56}', '\\frac{3}{56}')
        self.check('\\frac{4}{3}', '\\frac43')
        self.check('\\frac{270}{7}', '\\frac{270}7\\text{ degrees}')
        self.check('0.5', '\\frac{1}{2}')
        self.check('4/3', '\\frac{4}{3}')
        self.check('\\frac{4}{3}', '\\frac{3}{4}', passed=False)

    def test_degrees_units_currency(self):
        self.check('90', '90^\\circ')
        self.check('90^{\\circ}', '90^\\circ')
        self.check('864', '864 \\mbox{ inches}^2')
        self.check('5.4', '5.4 \\text{ cents}')
        self.check('32348', '\\$32,\\!348')
        self.check('10080', '10,\\!080')
        self.check('18.9', '\\$18.90')

    def test_text_and_choices(self):
        self.check('\\text{Evelyn}', '\\text{Evelyn}')
        self.check('Evelyn', '\\text{Evelyn}')
        self.check('C', '\\text{(C)}')
        self.check('\\textbf{(C)}', '\\text{(C)}')
        self.check('B', '\\text{(C)}', passed=False)

    def test_equations_and_prefix(self):
        self.check('5', 'x=5')
        self.check('x = 5', '5')
        self.check('[-2, 7]', 'x \\in [-2,7]')

    def test_intervals_tuples_sets(self):
        self.check('(3, 4]', '(3,4]')
        self.check('[3, 4]', '(3,4]', passed=False)
        self.check('(3,\\dfrac{\\pi}{2})', '\\left( 3, \\frac{\\pi}{2} \\right)')
        self.check('(0, 9) \\cup (9, 36)', '(0,9) \\cup (9,36)')
        self.check('(0, 9) \\cup (9, 35)', '(0,9) \\cup (9,36)', passed=False)
        self.check('-2, 1', '1,-2')
        self.check('\\{-2, 1\\}', '1,-2')
        self.check('(1,-2)', '1,-2', passed=False)

    def test_numeric_check(self):
        self.assertEqual(self.check('\\sqrt{117}', '3\\sqrt{13}')['match'], 'numeric')
        self.check('\\frac{1}{\\sqrt3}', '\\frac{\\sqrt{3}}{3}')
        self.check('\\frac{9}{5}', '1\\frac{4}{5}')
        self.check('0.15', '0.15')
        self.check('\\frac{3}{20}', '0.15')
        self.check('6.72 \\times 10^{-5}', '.0000672')
        self.check('-5i + 6', '6 - 5i')
        self.check('-0.09', '\\frac{9}{100}', passed=False)
        self.check('1.732', '\\sqrt{3}', passed=False)

    def test_matrices(self):
        ref = '\\begin{pmatrix} 16/49 \\\\ 48/49 \\\\ 24/49 \\end{pmatrix}'
        self.check('\\begin{pmatrix} \\dfrac{16}{49} \\\\ \\frac{48}{49} \\\\ \\frac{24}{49} \\end{pmatrix}', ref)
        self.check('\\text{proj} = \\frac{8}{49} \\begin{pmatrix} 2 \\\\ 6 \\\\ 3 \\end{pmatrix}', ref)
        self.check('\\frac{8}{49} \\begin{pmatrix} 2 \\\\ 6 \\\\ 4 \\end{pmatrix}', ref, passed=False)
        self.check('\\begin{pmatrix} 16/49 \\\\ 48/49 \\end{pmatrix}', ref, passed=False)

    def test_no_answer(self):
        result = G.grade_math500(math_row('5'), 'I think it is 5 but the output was cut')
        self.assertEqual((result['passed'], result['status'], result['predicted']), (False, 'no-answer', None))

    def test_wrong(self):
        self.assertEqual(self.check('7', '5', passed=False)['status'], 'wrong')

    def test_parser_limits(self):
        started = time.perf_counter()
        self.assertIsNone(G.to_sympy('2^{1000000}'))
        self.assertIsNone(G.to_sympy('x+1'))
        self.assertIsNone(G.to_sympy('\\frac{1}{0}'))
        self.assertLess(time.perf_counter() - started, 5)

    def test_reference_is_equivalent_to_itself(self):
        for answer in ('\\left( 3, \\frac{\\pi}{2} \\right)', '\\begin{pmatrix} -1 & 0 \\\\ 0 & -1 \\end{pmatrix}',
                       '\\{1\\pm\\sqrt{5},-2\\}', '(-\\infty, 2) \\cup (3, \\infty)', '4210_{5}', 'p - q'):
            self.check(answer, answer)


if __name__ == '__main__':
    unittest.main()
