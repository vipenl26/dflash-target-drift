"""Grade saved HumanEval and MBPP outputs in the bwrap sandbox.

The graders take the HF dataset row and the decoded model text. They build one
test program and run it with mdpd_checks.sandbox_command (bwrap, no network,
read-only /usr, tmpfs /tmp, rlimits CPU 3 s and 512 MB). Model code never runs
outside the sandbox. If bwrap is missing, the graders raise RuntimeError.

Code extraction (both datasets):
- Split the text into fenced blocks line by line. Accept the tags '', python,
  py, python3 and py3. An opening fence with no closing fence (output cut at the
  token limit) gives one unclosed block with the text after that fence.
- If no fence is found, use mdpd_checks.code_source(text) (inline fences, or the
  raw text) when it parses.
- If an unclosed block does not parse, cut lines from its end until it parses.
  A closed block that does not parse stays as it is and gives 'syntax-error'.

Sanitizing (EvalPlus style): from the selected block keep all top-level imports
and only the top-level functions, classes and assignments that the tested
function needs (transitive name references). Drop all other top-level
statements: example calls, print calls, asserts by the model, loops and
'if __name__ == "__main__":' blocks. If the block does not parse, use it as is.

HumanEval ('full-function'): select the first block with a top-level
'def {entry_point}('. Program = prompt context + sanitized code + test +
'check({entry_point})'. The prompt context is the prompt without the stub of the
entry point: its imports, helper functions (HumanEval/10, 32, 38, 50) and
constants (HumanEval/64). The model code comes after it, so model definitions
replace prompt definitions.
HumanEval ('completion'): if no block defines the entry point, program =
prompt + first block (no sanitizing) + test + check.

MBPP: select the first block that defines a name the tests call, else the first
block with a top-level function. Program = test_imports + sanitized code +
alias + test_list. mdpd_checks.alias_preamble decides if an alias is necessary
and which name the tests need. Two changes to its result:
- Target: alias_preamble binds the first top-level function. This module binds
  the first function that accepts the positional argument count of the test
  calls and that no other top-level function uses (so not a helper). If no
  function qualifies, it keeps the first function.
- Builtin names: if the reference code defines the tested function with a
  builtin name (MBPP 126 'sum'), alias_preamble skips it. This module then runs
  the tests with exec in a copy of the globals that holds the binding, so the
  builtin stays unchanged inside the model code.

Status: 'passed' (exit 0), 'failed' (other exit), 'timeout' (wall clock 10 s,
or the CPU rlimit kill: bwrap exit 137 or 152), 'syntax-error' (Python could not
compile the program; no traceback header), 'no-code' (no code found).
The functions keep no shared state and are safe to call from many threads.
"""
from pathlib import Path
import ast
import builtins
import re
import shutil
import subprocess
import sys
import warnings

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mdpd_checks import alias_preamble, code_source, sandbox_command  # noqa: E402

# Model code with regexes gives invalid-escape warnings at parse time. They do not change grading.
warnings.filterwarnings('ignore', category=SyntaxWarning, module='<unknown>')

TIMEOUT_SECONDS = 10
CPU_KILL_CODES = {128 + 9, 128 + 24}  # bwrap reports a signal death as 128 + signal (SIGKILL, SIGXCPU).
STDERR_TAIL = 1500
PYTHON_TAGS = {'', 'python', 'py', 'python3', 'py3'}
FENCE = re.compile(r'^\s*```\s*([\w+#.-]*)\s*$')


def python_blocks(text):
    """Return [(code, closed)] for each Python fenced block, in text order."""
    blocks, current, tag = [], None, None
    for line in text.splitlines():
        match = FENCE.match(line)
        if current is None:
            if match:
                current, tag = [], match.group(1).lower()
        elif match and not match.group(1):
            if tag in PYTHON_TAGS:
                blocks.append(('\n'.join(current) + '\n', True))
            current = None
        else:
            current.append(line)
    if current is not None and tag in PYTHON_TAGS:
        blocks.append(('\n'.join(current) + '\n', False))
    return blocks


def parses(source):
    try:
        ast.parse(source)
        return True
    except (SyntaxError, ValueError):
        return False


def longest_parsable_prefix(source, before=''):
    """Cut lines from the end of source until before + source parses. Return '' if no prefix parses."""
    lines = source.splitlines()
    for end in range(len(lines), 0, -1):
        candidate = '\n'.join(lines[:end]) + '\n'
        if parses(before + candidate):
            return candidate
    return ''


def repair_truncated(code, closed):
    if closed or parses(code):
        return code
    return longest_parsable_prefix(code)


def candidate_blocks(text):
    blocks = python_blocks(text)
    if blocks:
        return blocks
    fallback = code_source(text)
    return [(fallback, True)] if fallback.strip() and parses(fallback) else []


def top_level_defines(code, name):
    return re.search(rf'^(?:async\s+)?(?:def|class)\s+{re.escape(name)}\b', code, re.M) is not None


def defined_names(node):
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return {node.name}
    targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) and node.value is not None else []
    names = set()
    while targets:
        target = targets.pop()
        if isinstance(target, ast.Name):
            names.add(target.id)
        elif isinstance(target, (ast.Tuple, ast.List)):
            targets.extend(target.elts)
        elif isinstance(target, ast.Starred):
            targets.append(target.value)
    return names


def node_source(lines, node):
    start = min([node.lineno] + [d.lineno for d in getattr(node, 'decorator_list', [])])
    return '\n'.join(lines[start - 1:node.end_lineno])


def sanitize(code, roots):
    """Keep imports and the definitions that the root names need. Return code unchanged if it does not parse."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return code
    definitions = [(node, defined_names(node)) for node in tree.body
                   if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Assign, ast.AnnAssign))]
    definitions = [(node, names) for node, names in definitions if names]
    all_names = set().union(*(names for _, names in definitions)) if definitions else set()
    needed = set(roots) & all_names or all_names
    queue = list(needed)
    while queue:
        name = queue.pop()
        for node, names in definitions:
            if name in names:
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Name) and sub.id in all_names and sub.id not in needed:
                        needed.add(sub.id)
                        queue.append(sub.id)
    keep = {id(node) for node, names in definitions if names & needed}
    lines = code.splitlines()
    kept = [node_source(lines, node) for node in tree.body
            if isinstance(node, (ast.Import, ast.ImportFrom)) or id(node) in keep]
    return '\n\n'.join(kept) + '\n'


def run_program(program):
    """Run the program in the sandbox. Return (status, returncode, stderr_tail)."""
    if not shutil.which('bwrap'):
        raise RuntimeError('bwrap is required: model code must not run outside the sandbox')
    try:
        result = subprocess.run(sandbox_command(program), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                stderr=subprocess.PIPE, timeout=TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        return 'timeout', None, ''
    stderr = result.stderr.decode(errors='replace')
    if stderr.startswith('bwrap:'):
        raise RuntimeError(f'Sandbox setup failed: {stderr.strip()[:500]}')
    tail = stderr[-STDERR_TAIL:]
    if result.returncode == 0:
        return 'passed', 0, tail
    if result.returncode in CPU_KILL_CODES:
        return 'timeout', result.returncode, tail
    last = stderr.strip().splitlines()[-1] if stderr.strip() else ''
    if 'Traceback (most recent call last)' not in stderr and re.match(r'(SyntaxError|IndentationError|TabError)\b', last):
        return 'syntax-error', result.returncode, tail
    return 'failed', result.returncode, tail


def prompt_context(prompt, entry_point):
    """Return the prompt text without the stub of the entry point (imports, helpers, constants)."""
    tree = ast.parse(prompt)
    lines = prompt.splitlines()
    return '\n\n'.join(node_source(lines, node) for node in tree.body
                       if not (isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == entry_point))


def humaneval_program(row, text, clean=True):
    """Return (program, program_kind). program is None when no code is found."""
    entry = row['entry_point']
    blocks = candidate_blocks(text)
    full = [(code, closed) for code, closed in blocks if top_level_defines(code, entry)]
    if not blocks:
        # Unfenced output: accept a bare body completion when it parses after the prompt.
        if text.strip() and parses(row['prompt'] + text):
            blocks = [(text, True)]
        else:
            return None, 'none'
    if full:
        code = repair_truncated(*full[0])
        if clean:
            code = sanitize(code, {entry})
        context = prompt_context(row['prompt'], entry)
        program, kind = (context + '\n\n' if context else '') + code, 'full-function'
    else:
        code, closed = blocks[0]
        if not closed and not parses(row['prompt'] + code):
            code = longest_parsable_prefix(code, before=row['prompt'])
        program, kind = row['prompt'] + code, 'completion'
    if not code.strip():
        return None, 'none'
    return program + '\n\n' + row['test'] + f'\n\ncheck({entry})\n', kind


def tested_names(row):
    """Names the MBPP tests call that are not builtins, or that the reference code defines."""
    reference = set()
    try:
        reference = {n.name for n in ast.parse(row['code']).body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    except (SyntaxError, ValueError):
        pass
    called = []
    for test in row['test_list']:
        for node in ast.walk(ast.parse(test)):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                name = node.func.id
                if (name in reference or not hasattr(builtins, name)) and name not in called:
                    called.append(name)
    return called


def accepts(function, count):
    """True when the function takes count positional arguments."""
    args = function.args
    total = len(args.posonlyargs) + len(args.args)
    required = total - len(args.defaults)
    return required <= count and (count <= total or args.vararg is not None)


def call_counts(tests, name):
    counts = set()
    for test in tests:
        for node in ast.walk(ast.parse(test)):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == name:
                if any(isinstance(a, ast.Starred) for a in node.args):
                    return set()
                counts.add(len(node.args))
    return counts


def alias_target(tree, tests, name):
    """Select the model function to bind to the tested name.

    alias_preamble binds the first top-level function. When the model writes a
    helper first, that is wrong. Select the first function that accepts the
    positional argument counts of the test calls and that no other top-level
    function calls. If none is found, keep the first function.
    """
    functions = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    counts = call_counts(tests, name)
    fits = [f for f in functions if all(accepts(f, c) for c in counts)]
    called_by_other = {sub.id for f in functions for sub in ast.walk(f)
                       if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load) and sub.id != f.name}
    roots = [f for f in fits if f.name not in called_by_other]
    return (roots or fits or functions)[0].name


def mbpp_alias(code, row, called):
    """Return (name, target, shadows_builtin) or None when no alias applies."""
    tests = row['test_list']
    alias = alias_preamble(code, tests, '\n'.join(row['test_imports']))
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return None
    if alias:
        name = alias.split('=')[0].strip()
        return name, alias_target(tree, tests, name), False
    # Extension: the reference defines the tested function with a builtin name (MBPP 126 'sum').
    functions = [n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    shadowed = [n for n in called if hasattr(builtins, n) and n not in functions]
    if len(called) == 1 and shadowed and functions:
        return shadowed[0], alias_target(tree, tests, shadowed[0]), True
    return None


def mbpp_program(row, text, clean=True):
    """Return (program, aliased). program is None when no code is found."""
    called = tested_names(row)
    blocks = candidate_blocks(text)
    chosen = next((b for b in blocks if any(top_level_defines(b[0], n) for n in called)), None)
    chosen = chosen or next((b for b in blocks if re.search(r'^(?:async\s+)?def\s', b[0], re.M)), None)
    if chosen is None:
        return None, False
    code = repair_truncated(*chosen)
    if not code.strip():
        return None, False
    alias = mbpp_alias(code, row, called)
    if clean:
        code = sanitize(code, set(called) | ({alias[1]} if alias else set()))
    imports = '\n'.join(row['test_imports'])
    tests = '\n'.join(row['test_list']) + '\n'
    if alias is None:
        body = code + '\n' + tests
    elif not alias[2]:
        body = code + f'\n{alias[0]} = {alias[1]}\n\n' + tests
    else:
        # A global binding of a builtin name would also change that builtin inside the model code.
        # Run the tests in a copy of the globals where only the tests see the binding.
        body = code + f'\n_test_globals = dict(globals())\n_test_globals[{alias[0]!r}] = {alias[1]}\nexec({tests!r}, _test_globals)\n'
    return (imports + '\n' if imports else '') + body, alias is not None


def grade_humaneval(row, text):
    program, kind = humaneval_program(row, text)
    if program is None:
        return dict(passed=False, status='no-code', returncode=None, stderr_tail='', program_kind=kind)
    status, code, tail = run_program(program)
    return dict(passed=status == 'passed', status=status, returncode=code, stderr_tail=tail, program_kind=kind)


def grade_mbpp(row, text):
    program, aliased = mbpp_program(row, text)
    if program is None:
        return dict(passed=False, status='no-code', returncode=None, stderr_tail='', aliased=False)
    status, code, tail = run_program(program)
    return dict(passed=status == 'passed', status=status, returncode=code, stderr_tail=tail, aliased=aliased)
