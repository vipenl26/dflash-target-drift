"""Completed-answer checks for MDPD data selection."""
from decimal import Decimal, InvalidOperation
import ast
import copy
import os
import re
import shutil
import subprocess


def code_prompt(row):
    """Expose the required public interface without giving the solution body."""
    tree = ast.parse(row['code'])
    signatures = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            interface = copy.deepcopy(node)
            interface.body = [ast.Pass()]
            interface.decorator_list = []
            signatures.append(ast.unparse(ast.fix_missing_locations(interface)))
    if not signatures:
        raise ValueError('MBPP reference has no function interface')
    return ('Write Python code for this task. Return the code in a Python code block.\n'+
            row['prompt']+'\nUse this function interface:\n```python\n'+
            '\n\n'.join(signatures)+'\n```')


def math_answer(text, reference=False):
    if reference and '####' in text:
        candidate = text.rsplit('####', 1)[1].strip()
    else:
        boxed = re.findall(r'\\boxed\{([^{}]+)\}', text)
        if not boxed:
            return None
        candidate = boxed[-1].strip()
    candidate = candidate.replace(',', '').replace('$', '').strip()
    # Restrict the first diagnostic to plain numeric answers. No eval of text.
    try:
        value = Decimal(candidate)
        return value if value.is_finite() else None
    except InvalidOperation:
        return None


def code_source(text):
    fenced = re.findall(r'```(?:python|py)?\s*\n(.*?)```', text, re.S)
    return '\n\n'.join(fenced) if fenced else text


def sandbox_command(source):
    if not shutil.which('bwrap'):
        raise RuntimeError('bwrap is required for isolated training code tests')
    limits = ('import resource\n'
              'resource.setrlimit(resource.RLIMIT_CPU, (3, 3))\n'
              'resource.setrlimit(resource.RLIMIT_AS, (536870912, 536870912))\n'
              'resource.setrlimit(resource.RLIMIT_FSIZE, (1048576, 1048576))\n'
              'resource.setrlimit(resource.RLIMIT_NPROC, (16, 16))\n')
    return ['bwrap', '--unshare-all', '--die-with-parent', '--new-session',
            '--ro-bind', '/usr', '/usr', '--ro-bind', '/lib', '/lib',
            '--ro-bind', '/lib64', '/lib64', '--symlink', 'usr/bin', '/bin',
            '--tmpfs', '/tmp', '--proc', '/proc', '--dev', '/dev', '--chdir', '/tmp',
            '/usr/bin/python3', '-I', '-S', '-c', limits + source]


def alias_preamble(source, tests, setup=''):
    """For bare prompts (official MBPP format) the model cannot know the test's function name.

    When the tests call exactly one name that neither the model's code nor the setup
    defines, and the model defines at least one top-level function, bind that name to
    the model's first top-level function. Returns the preamble to append after the
    model's code, or '' when no aliasing applies.
    """
    import builtins
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return ''
    defined = {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
    defined |= {t.id for n in tree.body if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}
    defined |= {a.asname or a.name.split('.')[0] for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
    try:
        setup_tree = ast.parse(setup) if setup else None
    except SyntaxError:
        setup_tree = None
    if setup_tree is not None:
        defined |= {n.name for n in setup_tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
        defined |= {a.asname or a.name.split('.')[0] for n in setup_tree.body if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
    functions = [n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    called = set()
    for test in tests:
        try:
            for node in ast.walk(ast.parse(test)):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                    called.add(node.func.id)
        except SyntaxError:
            return ''
    missing = sorted(n for n in called if n not in defined and not hasattr(builtins, n))
    if len(missing) == 1 and functions and missing[0] not in functions:
        return f'\n{missing[0]} = {functions[0]}\n'
    return ''


def check_answer(row, text, completed):
    if not completed:
        return dict(passed=False, status='incomplete')
    if row['domain'] == 'math':
        actual, expected = math_answer(text), math_answer(row['answer'], reference=True)
        passed = actual is not None and expected is not None and actual == expected
        return dict(passed=passed, status='numeric-final-answer',
                    predicted=str(actual), expected=str(expected))
    if row['domain'] == 'code':
        tests = row.get('test_list', [])
        if not tests:
            return dict(passed=False, status='missing-training-tests')
        if os.environ.get('TD_SKIP_CODE_TESTS') == '1' and not shutil.which('bwrap'):
            # Hosts without bwrap (praj): never run model code unisolated; rescore the saved outputs elsewhere.
            return dict(passed=None, status='skipped-no-sandbox')
        model_code = code_source(text)
        alias = alias_preamble(model_code, tests, row.get('test_setup_code', '')) if row.get('alias_function') else ''
        source = row.get('test_setup_code', '') + '\n' + model_code + alias + '\n' + '\n'.join(tests)
        try:
            result = subprocess.run(sandbox_command(source), capture_output=True, timeout=8)
            return dict(passed=result.returncode == 0, status='isolated-training-tests' + ('-aliased' if alias else ''),
                        returncode=result.returncode, stderr=result.stderr.decode(errors='replace')[-2000:])
        except subprocess.TimeoutExpired:
            return dict(passed=False, status='training-tests-timeout')
    return dict(passed=False, status='no-general-language-judge')
