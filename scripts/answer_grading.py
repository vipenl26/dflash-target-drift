r"""Final-answer graders for GSM8K and MATH-500.

Both graders read the last \boxed{...} in the model output. The brace scan is
balanced, so nested groups such as \boxed{\frac{1}{2}} stay whole.

GSM8K: the expected value is the number after '####'. The grader removes
currency signs, percent signs, \text{} wrappers, unit words and thousands
commas, then compares exact rational values (18 equals 18.00).

MATH-500: the grader applies the Hendrycks MATH normalization (strip_string)
with a few additions, then compares strings. If the strings differ, it tries
an exact sympy check on a small LaTeX subset that this module parses itself
(numbers, \frac, \sqrt, \pi, i, + - * / ^, \cdot, \times, groups). Tuples,
intervals, sets, unions and matrices compare element by element. Any
expression outside the subset keeps the string result.

Neither grader falls back to "the last number in the text". The GSM8K grader
records that number as `last_number` for diagnostics only.
"""
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import re

BOX_COMMANDS = ('\\boxed', '\\fbox')


# ---------------------------------------------------------------- extraction

def _group_end(text, start):
    """Return the index after the brace group that opens at `start`, or None if it does not close."""
    depth, i = 0, start
    while i < len(text):
        ch = text[i]
        if ch == '\\':
            i += 2  # Skip escaped characters such as \{ and \}.
            continue
        if ch == '{':
            depth += 1
        elif ch == '}':
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return None


def last_boxed(text):
    r"""Return the content of the last \boxed{...} (or \fbox{...}) in `text`.

    Return None if there is no box or if the last box does not close (a cut output).
    The old form "\boxed 5" gives the token after the space.
    """
    if not text:
        return None
    idx, cmd = max((text.rfind(c), c) for c in BOX_COMMANDS)
    if idx < 0:
        return None
    i = idx + len(cmd)
    while i < len(text) and text[i] in ' \t':
        i += 1
    if i < len(text) and text[i] == '{':
        end = _group_end(text, i)
        return None if end is None else text[i + 1:end - 1].strip()
    if i > idx + len(cmd):
        token = re.match(r'[^\s$]+', text[i:])
        return token.group(0) if token else None
    return None


def _unwrap(s, commands=('textbf', 'textit', 'textrm', 'text', 'mathrm', 'mathbf', 'mbox', 'boxed')):
    r"""Replace \text{X} (and similar wrappers) with X. Nested groups stay balanced."""
    pattern = re.compile(r'\\(?:' + '|'.join(commands) + r')\s*\{')
    while True:
        m = pattern.search(s)
        if not m:
            return s
        end = _group_end(s, m.end() - 1)
        if end is None:
            return s
        s = s[:m.start()] + s[m.end():end - 1] + s[end:]


LAST_NUMBER_RE = re.compile(r'-?\d[\d,]*(?:\.\d+)?')


def last_number(text):
    """Return the last number in `text` without commas (diagnostic only)."""
    found = LAST_NUMBER_RE.findall(text or '')
    return found[-1].replace(',', '').rstrip('.') if found else None


# ---------------------------------------------------------------- numbers

THOUSANDS_RE = re.compile(r'[-+]?\d{1,3}(?:,\d{3})+(?:\.\d+)?')


def plain_number(s):
    r"""Parse an integer, a decimal, a/b, \frac{a}{b} or a mixed number a\frac{b}{c}. Return a Fraction or None."""
    s = s.strip()
    if THOUSANDS_RE.fullmatch(s):
        s = s.replace(',', '')
    sign = 1
    if s[:1] in '+-' and s[:1]:
        sign = -1 if s[0] == '-' else 1
        s = s[1:].strip()
    if re.fullmatch(r'\d+(?:\.\d*)?|\.\d+', s):
        try:
            return sign * Fraction(Decimal(s))
        except (InvalidOperation, ValueError):
            return None
    m = re.fullmatch(r'(\d+)\s*/\s*(\d+)', s)
    if m and int(m.group(2)):
        return sign * Fraction(int(m.group(1)), int(m.group(2)))
    m = re.fullmatch(r'(?:(\d+)\s*)?\\frac\s*\{\s*(\d+)\s*\}\s*\{\s*(\d+)\s*\}', s)
    if m and int(m.group(3)):
        whole, num, den = int(m.group(1) or 0), int(m.group(2)), int(m.group(3))
        if m.group(1) is not None and num >= den:
            return None  # "2\frac{5}{3}" is not a mixed number; leave it to the caller.
        return sign * (whole + Fraction(num, den))
    return None


GSM8K_DROP = ('\\$', '$', '\\%', '%', '\\!', '\\,', '\\;', '\\:', '\\ ', '^{\\circ}', '^\\circ', '°',
              '\\left', '\\right', '\\displaystyle', '{,}')


def gsm8k_number(s):
    """Normalize a GSM8K answer string and parse it as one number. Return a Fraction or None."""
    if s is None:
        return None
    s = _unwrap(s)
    for tok in GSM8K_DROP:
        s = s.replace(tok, ',' if tok == '{,}' else '')
    s = s.replace('\\dfrac', '\\frac').replace('\\tfrac', '\\frac').replace('\u2212', '-')
    if '=' in s:
        s = s.rsplit('=', 1)[1]
    s = s.strip().rstrip('.').strip()
    # Drop unit words after the number ("18 dollars", "5 hours").
    s = re.sub(r'(?<=[\d}])\s*[A-Za-z][A-Za-z .\-/]*$', '', s).strip().rstrip('.').strip()
    return plain_number(s)


def gsm8k_expected(row):
    return gsm8k_number(row['answer'].rsplit('####', 1)[1])


def _fraction_text(value):
    if value is None:
        return None
    return str(value.numerator) if value.denominator == 1 else f'{value.numerator}/{value.denominator}'


def grade_gsm8k(row, text):
    """Grade one GSM8K output. `row` is the HF row (question, answer)."""
    expected = gsm8k_expected(row)
    if expected is None:
        raise ValueError(f"GSM8K reference has no numeric '####' answer: {row['answer'][-80:]!r}")
    boxed = last_boxed(text)
    value = gsm8k_number(boxed)
    if boxed is None:
        status = 'no-answer'
    elif value is None:
        status = 'unparsed'
    else:
        status = 'correct' if value == expected else 'wrong'
    return dict(passed=status == 'correct', status=status, predicted=boxed,
                predicted_value=_fraction_text(value), expected=_fraction_text(expected),
                last_number=last_number(text))


# ---------------------------------------------------------------- MATH normalization

def _brace_arg(s, i):
    """Read one TeX argument at s[i]: a brace group or one character. Return (content, next index) or None."""
    while i < len(s) and s[i] == ' ':
        i += 1
    if i >= len(s):
        return None
    if s[i] == '{':
        end = _group_end(s, i)
        return None if end is None else (s[i + 1:end - 1], end)
    if s[i] == '\\':
        m = re.match(r'\\[A-Za-z]+', s[i:])
        if m:
            return m.group(0), i + m.end()
    return s[i], i + 1


def fix_fracs(s):
    r"""Rewrite \frac12, \frac1{72}, \frac{270}7 as \frac{1}{2}, \frac{1}{72}, \frac{270}{7}."""
    out, i = [], 0
    while True:
        j = s.find('\\frac', i)
        if j < 0:
            out.append(s[i:])
            return ''.join(out)
        out.append(s[i:j + 5])
        a = _brace_arg(s, j + 5)
        b = _brace_arg(s, a[1]) if a else None
        if not (a and b):
            out.append(s[j + 5:])
            return ''.join(out)
        out.append('{' + fix_fracs(a[0]) + '}{' + fix_fracs(b[0]) + '}')
        i = b[1]


def fix_sqrt(s):
    r"""Rewrite \sqrt2 as \sqrt{2}; keep \sqrt{..} and \sqrt[n]{..}."""
    return re.sub(r'\\sqrt\s*([^\s{\[\\])', r'\\sqrt{\1}', s)


def fix_a_slash_b(s):
    """Rewrite a plain "a/b" of integers as \\frac{a}{b} (Hendrycks rule)."""
    m = re.fullmatch(r'(-?\d+)/(\d+)', s)
    return '\\frac{' + m.group(1) + '}{' + m.group(2) + '}' if m else s


RIGHT_UNITS_RE = re.compile(r'\\text\{\s+[A-Za-z][A-Za-z ]*\}(?:\^\{?\d\}?)?\s*$')
MC_RE = re.compile(r'\(?([A-E])\)?')


def strip_math(s):
    """Hendrycks MATH strip_string with a few additions (marked "added")."""
    s = s.replace('\n', '').strip()
    s = s.replace('\\!', '')
    s = s.replace('\\\\', '\\')
    s = s.replace('tfrac', 'frac').replace('dfrac', 'frac')
    s = s.replace('\\left', '').replace('\\right', '')
    s = s.replace('^{\\circ}', '').replace('^\\circ', '')
    s = s.replace('\\$', '')
    s = s.replace('$', '')  # added: inline math delimiters
    s = s.replace('\\mbox{', '\\text{')  # added
    s = RIGHT_UNITS_RE.sub('', s)  # Hendrycks _remove_right_units, limited to a trailing unit word.
    s = s.replace('\\%', '').replace('%', '')
    s = _unwrap(s)  # added: \text{Evelyn} -> Evelyn, \textbf{(C)} -> (C)
    for tok in ('\\displaystyle', '\\,', '\\;', '\\:', '\\ ', '~', '$', '°'):  # added
        s = s.replace(tok, '')
    s = s.replace('\u2212', '-')  # added: Unicode minus
    s = s.replace(' .', ' 0.').replace('{.', '{0.')
    if not s:
        return s
    if s[0] == '.':
        s = '0' + s
    s = fix_sqrt(s)
    s = s.replace(' ', '')
    parts = s.split('=')
    if len(parts) == 2 and len(parts[0]) <= 2:
        s = parts[1]
    s = re.sub(r'^[A-Za-z]\\in', '', s)  # added: "x \in [-2,7]" -> "[-2,7]"
    s = fix_fracs(s)
    if s == '0.5':
        s = '\\frac{1}{2}'
    s = fix_a_slash_b(s)
    s = s.replace('{,}', ',')  # added
    if THOUSANDS_RE.fullmatch(s):  # added: 10,080 -> 10080
        s = s.replace(',', '')
    s = re.sub(r'_\{(\w+)\}', r'_\1', s)  # added: 4210_{5} -> 4210_5
    s = s.rstrip('.')  # added: a final full stop
    m = MC_RE.fullmatch(s)  # added: (C) -> C
    if m:
        s = m.group(1)
    return s


# ---------------------------------------------------------------- sympy subset

_TOKEN_RE = re.compile(r'(\d+\.\d*|\.\d+|\d+|\\frac|\\sqrt|\\pi|\\cdot|\\times|[-+*/^(){}\[\]i])')
_ATOM_START = {'\\frac', '\\sqrt', '\\pi', 'i', '(', '{'}
MAX_EXPONENT = 64


class _Parser:
    """Recursive-descent parser for the small LaTeX subset. Raise ValueError outside it."""

    def __init__(self, tokens, sympy):
        self.t, self.k, self.sp = tokens, 0, sympy

    def peek(self):
        return self.t[self.k] if self.k < len(self.t) else None

    def take(self, expected=None):
        tok = self.peek()
        if tok is None or (expected is not None and tok != expected):
            raise ValueError(f'expected {expected!r}, got {tok!r}')
        self.k += 1
        return tok

    def parse(self):
        value = self.expr()
        if self.peek() is not None:
            raise ValueError('trailing tokens')
        return value

    def expr(self):
        sign = 1
        if self.peek() in ('+', '-'):
            sign = -1 if self.take() == '-' else 1
        value = sign * self.term()
        while self.peek() in ('+', '-'):
            op = self.take()
            rhs = self.term()
            value = value + rhs if op == '+' else value - rhs
        return value

    def term(self):
        value = self.factor()
        while True:
            tok = self.peek()
            if tok in ('*', '\\cdot', '\\times'):
                self.take()
                value = value * self.factor()
            elif tok == '/':
                self.take()
                value = value / self.factor()
            elif tok is not None and (tok in _ATOM_START or tok[0].isdigit() or tok[0] == '.'):
                value = value * self.factor()  # implicit product: 2\sqrt{3}, 3\pi
            else:
                return value

    def factor(self):
        base = self.atom()
        if self.peek() == '^':
            self.take()
            sign = 1
            if self.peek() in ('+', '-'):
                sign = -1 if self.take() == '-' else 1
            exp = sign * self.atom()
            if not (exp.is_rational and abs(exp) <= MAX_EXPONENT):
                raise ValueError('exponent outside the safe range')
            base = base ** exp
        return base

    def group(self):
        self.take('{')
        value = self.expr()
        self.take('}')
        return value

    def atom(self):
        sp, tok = self.sp, self.peek()
        if tok is None:
            raise ValueError('unexpected end')
        if tok[0].isdigit() or tok[0] == '.':
            self.take()
            if len(tok) > 40:
                raise ValueError('number too long')
            return sp.Rational(tok)
        if tok == '\\pi':
            self.take()
            return sp.pi
        if tok == 'i':
            self.take()
            return sp.I
        if tok == '\\frac':
            self.take()
            num = self.group()
            return num / self.group()
        if tok == '\\sqrt':
            self.take()
            if self.peek() == '[':
                self.take()
                index = self.expr()
                self.take(']')
                if not (index.is_integer and 2 <= index <= MAX_EXPONENT):
                    raise ValueError('root index outside the safe range')
                return sp.root(self.group(), index)
            return sp.sqrt(self.group())
        if tok == '(':
            self.take()
            value = self.expr()
            self.take(')')
            return value
        if tok == '{':
            return self.group()
        raise ValueError(f'unexpected token {tok!r}')


def to_sympy(s):
    """Parse a normalized answer in the small subset. Return a finite sympy number or None."""
    if not s or len(s) > 200:
        return None
    m = re.fullmatch(r'(-?)(\d+)\\frac\{(\d+)\}\{(\d+)\}', s)
    if m and int(m.group(4)) and int(m.group(3)) < int(m.group(4)):
        import sympy
        value = sympy.Integer(int(m.group(2))) + sympy.Rational(int(m.group(3)), int(m.group(4)))
        return -value if m.group(1) else value  # a mixed number such as 1\frac{4}{5}
    tokens, pos = [], 0
    while pos < len(s):
        m = _TOKEN_RE.match(s, pos)
        if not m:
            return None
        tokens.append(m.group(1))
        pos = m.end()
    import sympy
    try:
        value = _Parser(tokens, sympy).parse()
    except (ValueError, TypeError, ZeroDivisionError, ArithmeticError):
        return None
    if not value.is_number or value.has(sympy.zoo, sympy.nan, sympy.oo, -sympy.oo):
        return None
    return value


def numeric_equal(a, b):
    """True if both strings parse in the subset and have the same exact value."""
    va, vb = to_sympy(a), to_sympy(b)
    if va is None or vb is None:
        return False
    import sympy
    try:
        return sympy.simplify(va - vb) == 0
    except Exception:  # noqa: BLE001 - any sympy failure keeps the string result
        return False


# ---------------------------------------------------------------- MATH structure

def split_top(s, sep=','):
    """Split on `sep` outside (), [], {} groups."""
    parts, depth, cur, i = [], 0, [], 0
    while i < len(s):
        ch = s[i]
        if ch == '\\' and i + 1 < len(s) and s[i + 1] in '{}':
            cur.append(s[i:i + 2])
            depth += 1 if s[i + 1] == '{' else -1
            i += 2
            continue
        if ch in '([{':
            depth += 1
        elif ch in ')]}':
            depth -= 1
        if ch == sep and depth == 0:
            parts.append(''.join(cur))
            cur = []
        else:
            cur.append(ch)
        i += 1
    parts.append(''.join(cur))
    return parts


MATRIX_RE = re.compile(r'\\begin\{([pbvB]?matrix)\}(.*)\\end\{\1\}', re.S)


def matrix_parts(s):
    r"""Split "[lhs =] [scalar] \begin{pmatrix}..\end{pmatrix}" into (scalar text, rows of cells).

    Return None if `s` is not one matrix. The scalar text is '' if there is no factor.
    """
    s = s.replace('$', '').replace('\\left', '').replace('\\right', '').strip()
    m = MATRIX_RE.search(s)
    if not m or s[m.end():].strip().strip('.,'):
        return None
    prefix = s[:m.start()]
    if '=' in prefix:  # "\text{proj}_{b} a = \frac{8}{49} \begin{pmatrix}..": keep the right side
        prefix = prefix.rsplit('=', 1)[1]
    rows = [[c.strip() for c in row.split('&')] for row in re.split(r'\\\\', m.group(2)) if row.strip()]
    return prefix.strip(), rows


def _scalar(text):
    import sympy
    norm = strip_math(text) if text else ''
    if norm in ('', '+'):
        return sympy.Integer(1)
    if norm == '-':
        return sympy.Integer(-1)
    return to_sympy(norm)


def _matrix_equiv(pa, pb):
    """Compare two matrices cell by cell. A scalar factor needs exact values in every cell."""
    (sa, ra), (sb, rb) = pa, pb
    if [len(r) for r in ra] != [len(r) for r in rb]:
        return None
    pairs = [(strip_math(x), strip_math(y)) for xa, yb in zip(ra, rb) for x, y in zip(xa, yb)]
    if not sa and not sb:
        return 'structure' if all(_leaf_equiv(x, y) for x, y in pairs) else None
    import sympy
    ka, kb = _scalar(sa), _scalar(sb)
    if ka is None or kb is None:
        return None
    for x, y in pairs:
        vx, vy = to_sympy(x), to_sympy(y)
        if vx is None or vy is None or sympy.simplify(ka * vx - kb * vy) != 0:
            return None
    return 'numeric'


def _leaf_equiv(a, b):
    if a == b:
        return 'string'
    if re.fullmatch(r'[A-Za-z]{2,}', a) and a.lower() == b.lower():
        return 'string'
    return 'numeric' if numeric_equal(a, b) else None


def _bracketed(s):
    """Return (open, inner, close) if `s` is wrapped by one bracket pair, else None."""
    for op, cl in (('\\{', '\\}'), ('(', ')'), ('[', ']'), ('(', ']'), ('[', ')')):
        if s.startswith(op) and s.endswith(cl) and len(s) >= len(op) + len(cl):
            inner = s[len(op):len(s) - len(cl)]
            # The outer pair must enclose everything: "(1,2)\cup(3,4)" is not one pair.
            if op in '([' and _group_balance_ok(inner):
                return op, inner, cl
            if op == '\\{':
                return op, inner, cl
    return None


def _group_balance_ok(inner):
    depth = 0
    for ch in inner:
        if ch in '([{':
            depth += 1
        elif ch in ')]}':
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def _unordered_match(xs, ys):
    remaining = list(ys)
    for x in xs:
        hit = next((k for k, y in enumerate(remaining) if _leaf_equiv(x, y)), None)
        if hit is None:
            return False
        remaining.pop(hit)
    return not remaining


def _struct_equiv(a, b):
    """Compare normalized strings. Return the match kind or None."""
    kind = _leaf_equiv(a, b)
    if kind:
        return kind
    if '\\cup' in a or '\\cup' in b:
        pa, pb = a.split('\\cup'), b.split('\\cup')
        return 'structure' if len(pa) == len(pb) and all(_struct_equiv(x, y) for x, y in zip(pa, pb)) else None
    ba, bb = _bracketed(a), _bracketed(b)
    set_a = ba[1] if ba and ba[0] == '\\{' else None
    set_b = bb[1] if bb and bb[0] == '\\{' else None
    if ba and bb and set_a is None and set_b is None:
        if (ba[0], ba[2]) != (bb[0], bb[2]):
            return None
        xa, xb = split_top(ba[1]), split_top(bb[1])
        return 'structure' if len(xa) == len(xb) and all(_leaf_equiv(x, y) for x, y in zip(xa, xb)) else None
    # Sets and bare lists compare without order: "\{1,-2\}", "1,-2" and "-2,1" match.
    xa, xb = split_top(set_a if set_a is not None else a), split_top(set_b if set_b is not None else b)
    if (len(xa) > 1 or set_a is not None) and (len(xb) > 1 or set_b is not None) and (ba is None or set_a is not None) \
            and (bb is None or set_b is not None):
        return 'structure' if len(xa) == len(xb) and _unordered_match(xa, xb) else None
    return None


def math_equiv(predicted, expected):
    """Return the match kind ('string', 'numeric', 'structure') or None."""
    if predicted is None or expected is None:
        return None
    ma, mb = matrix_parts(predicted), matrix_parts(expected)
    if ma is not None or mb is not None:
        return _matrix_equiv(ma, mb) if ma is not None and mb is not None else None
    return _struct_equiv(strip_math(predicted), strip_math(expected))


def grade_math500(row, text):
    """Grade one MATH-500 output. `row` is the HF row (problem, solution, answer, ...)."""
    expected = row['answer']
    boxed = last_boxed(text)
    kind = math_equiv(boxed, expected) if boxed is not None else None
    status = 'no-answer' if boxed is None else ('correct' if kind else 'wrong')
    return dict(passed=bool(kind), status=status, predicted=boxed, expected=expected, match=kind,
                predicted_norm=strip_math(boxed) if boxed is not None else None, expected_norm=strip_math(expected))


GRADERS = {'gsm8k': grade_gsm8k, 'math500': grade_math500}
