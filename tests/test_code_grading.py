"""HumanEval and MBPP graders: code extraction, program construction, sandbox runs."""
from pathlib import Path
import os
import shutil
import sys
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import code_grading as G

HAS_BWRAP = shutil.which('bwrap') is not None
NO_BWRAP = 'bwrap is not installed: sandbox tests cannot run model code in isolation'

HE_PROMPT = '''from typing import List


def helper(xs: List[int]) -> int:
    return len(xs)


def total(xs: List[int]) -> int:
    """Return the sum of xs.
    >>> total([1, 2])
    3
    """
'''
HE_ROW = dict(task_id='Toy/0', prompt=HE_PROMPT, entry_point='total', canonical_solution='    return sum(xs)\n',
              test='def check(candidate):\n    assert candidate([1, 2]) == 3\n    assert candidate([]) == 0\n    assert helper([4]) == 1\n')
MB_ROW = dict(task_id=0, prompt='Write a function to add two numbers.', code='def add_nums(a, b):\n    return a + b\n',
              test_imports=[], test_list=['assert add_nums(1, 2) == 3', 'assert add_nums(-1, 1) == 0'])
SUM_ROW = dict(task_id=126, prompt='Write a function to add the items of two lists.', code='def sum(a, b):\n    return 0\n',
               test_imports=[], test_list=['assert sum([1, 2], [3]) == 6'])


def fence(code, closed=True):
    return 'Here is the code:\n\n```python\n' + code + ('```\n\nIt works.' if closed else '')


class Extraction(unittest.TestCase):
    def test_blocks_closed_unclosed_and_other_tags(self):
        text = '```bash\nls\n```\n```python\na = 1\n```\ntext\n```py\nb = 2\n'
        self.assertEqual(G.python_blocks(text), [('a = 1\n', True), ('b = 2\n', False)])

    def test_unclosed_block_is_cut_to_a_parsable_prefix(self):
        code = 'def f(x):\n    return x\n\nprint(f(\n'
        self.assertEqual(G.repair_truncated(code, closed=False), 'def f(x):\n    return x\n\n')
        self.assertEqual(G.repair_truncated(code, closed=True), code)

    def test_sanitize_keeps_needed_definitions_only(self):
        code = ('import math\nK = 2\nUNUSED = 3\n\ndef g(x):\n    return x * K\n\n'
                'def f(x):\n    return g(x)\n\nprint(f(1))\nassert f(1) == 99\n'
                'if __name__ == "__main__":\n    f(input())\n')
        out = G.sanitize(code, {'f'})
        for kept in ('import math', 'K = 2', 'def g', 'def f'):
            self.assertIn(kept, out)
        for dropped in ('UNUSED', 'print', 'assert', '__main__', 'input'):
            self.assertNotIn(dropped, out)

    def test_humaneval_selects_defining_block_and_adds_prompt_context(self):
        text = '```python\nprint(total([1]))\n```\n' + fence('def total(xs: List[int]) -> int:\n    return sum(xs)\n')
        program, kind = G.humaneval_program(HE_ROW, text)
        self.assertEqual(kind, 'full-function')
        self.assertIn('from typing import List', program)
        self.assertIn('def helper', program)
        self.assertNotIn('print(total', program)
        self.assertTrue(program.rstrip().endswith('check(total)'))

    def test_humaneval_completion_when_no_block_defines_entry(self):
        program, kind = G.humaneval_program(HE_ROW, fence('    return sum(xs)\n'))
        self.assertEqual(kind, 'completion')
        self.assertTrue(program.startswith(HE_PROMPT + '    return sum(xs)'))

    def test_no_code(self):
        self.assertEqual(G.grade_humaneval(HE_ROW, 'I do not know.')['status'], 'no-code')
        self.assertEqual(G.grade_mbpp(MB_ROW, 'I do not know.')['status'], 'no-code')

    def test_alias_skips_helper_written_first(self):
        text = fence('def is_small(v):\n    return v < 10\n\ndef add(a, b):\n    return a + b if is_small(a) else 0\n')
        program, aliased = G.mbpp_program(MB_ROW, text)
        self.assertTrue(aliased)
        self.assertIn('add_nums = add\n', program)

    def test_alias_of_builtin_name_does_not_shadow_the_builtin(self):
        program, aliased = G.mbpp_program(SUM_ROW, fence('def add_lists(a, b):\n    return sum(a) + sum(b)\n'))
        self.assertTrue(aliased)
        self.assertNotIn('\nsum = ', program)
        self.assertIn("_test_globals['sum'] = add_lists", program)

    def test_missing_bwrap_raises(self):
        with mock.patch.object(G.shutil, 'which', return_value=None):
            with self.assertRaises(RuntimeError):
                G.grade_mbpp(MB_ROW, fence(MB_ROW['code']))


@unittest.skipUnless(HAS_BWRAP, NO_BWRAP)
class Sandbox(unittest.TestCase):
    def test_humaneval_pass_and_fail(self):
        full = HE_PROMPT + HE_ROW['canonical_solution']
        result = G.grade_humaneval(HE_ROW, fence(full))
        self.assertTrue(result['passed'], result)
        result = G.grade_humaneval(HE_ROW, fence('def total(xs):\n    return sum(xs)\n', closed=False))
        self.assertTrue(result['passed'], result)
        result = G.grade_humaneval(HE_ROW, fence('def total(xs):\n    return None\n'))
        self.assertEqual((result['passed'], result['status']), (False, 'failed'))

    def test_mbpp_alias_and_builtin_name(self):
        result = G.grade_mbpp(MB_ROW, fence('def plus(x, y):\n    return x + y\n\nprint(plus(2, 2))\n'))
        self.assertEqual((result['passed'], result['aliased']), (True, True), result)
        result = G.grade_mbpp(SUM_ROW, fence('def add_lists(a, b):\n    return sum(a) + sum(b)\n'))
        self.assertTrue(result['passed'], result)

    def test_syntax_error_status(self):
        result = G.grade_mbpp(MB_ROW, fence('def add_nums(a, b)\n    return a + b\n'))
        self.assertEqual((result['passed'], result['status']), (False, 'syntax-error'))

    def test_infinite_loop_times_out(self):
        result = G.grade_mbpp(MB_ROW, fence('def add_nums(a, b):\n    while True:\n        pass\n'))
        self.assertEqual((result['passed'], result['status']), (False, 'timeout'))

    def test_no_writes_outside_tmp_and_no_network(self):
        target = ROOT / 'tests' / 'sandbox_escape_probe.txt'
        code = (f'import socket\ndef add_nums(a, b):\n    open({str(target)!r}, "w").write("x")\n    return a + b\n')
        result = G.grade_mbpp(MB_ROW, fence(code))
        self.assertFalse(result['passed'])
        self.assertFalse(target.exists())
        code = 'import socket\ndef add_nums(a, b):\n    socket.create_connection(("1.1.1.1", 80), timeout=2)\n    return a + b\n'
        result = G.grade_mbpp(MB_ROW, fence(code))
        self.assertFalse(result['passed'])
        self.assertIn('Network is unreachable', result['stderr_tail'])


if __name__ == '__main__':
    unittest.main()
