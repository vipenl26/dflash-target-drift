"""dflash10-v1 prompt builder (scripts/dflash10_prompts.py): mix, determinism, filters, template, dev rows (CPU).

The tests build tiny raw sources (Nemotron-like parquet files, a CodeAlpaca json, benchmark cache files, a fake
co-align-v1 source run) in a temporary folder. They use the real Qwen3-4B tokenizer (skipped when it is missing).
"""
from pathlib import Path
import json
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import common
import dflash10_prompts as P
import dr_v1_collect as D

TOK_PATH = common.BASE
HAVE_TOK = (Path(TOK_PATH) / 'tokenizer.json').is_file()
_TOK = None
GSM_Q = ('Janet has 16 ducks that lay eggs every day and she sells the remainder at the market for two dollars '
         'each, how much does she make?')
MBPP_Q = 'Write a python function to find the volume of a triangular prism.'
HE_BODY = 'def add(a, b):\n    """Return the sum of a and b, two integers given by the caller of this small function."""'


def tok():
    global _TOK
    if _TOK is None:
        _TOK = P.load_tokenizer(TOK_PATH)
    return _TOK


def write_parquet(path, rows):
    import pyarrow as pa
    import pyarrow.parquet as pq
    schema = pa.schema([('uuid', pa.string()), ('category', pa.string()),
                        ('messages', pa.list_(pa.struct([('role', pa.string()), ('content', pa.string())])))])
    table = pa.table({'uuid': [r[0] for r in rows], 'category': ['x'] * len(rows),
                      'messages': [r[1] for r in rows]}, schema=schema)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)


def conv(user, system='', later=True):
    m = [dict(role='system', content=system), dict(role='user', content=user)]
    if later:
        m += [dict(role='assistant', content='answer'), dict(role='user', content='LATER TURN')]
    return m


def make_world(root):
    """Raw sources, benchmark files and a co-align-v1 source run under root. Returns (data_root, dev rollouts)."""
    root = Path(root)
    raw = root / 'hf' / 'raw'
    nd = raw / P.NEMOTRON_DIR
    chat = [(f'c{k}', conv(f'  Chat question number {k} about topic {k * 7}.  ')) for k in range(14)]
    chat += [('c-plant', conv(f'Please help. {GSM_Q} Thanks a lot.')),       # 13-gram hit (gsm8k)
             ('c-dup', conv('Chat question number 3 about topic 21.')),      # duplicate of c3 (after strip)
             ('c-empty', conv('   ')),                                       # empty
             ('c-nouser', [dict(role='system', content='sys only')]),        # no user message
             ('c-coalign', conv('Co-align prompt that is already used.')),   # identical to a co-align-v1 prompt
             ('c-long', conv('word ' * 3000)),                               # too long
             ('c-wrapper', conv(P.HUMANEVAL_PREFIX + 'def unrelated():\n    pass\n```'))]  # wrapper text only: kept
    write_parquet(nd / 'chat-00000-of-00002.parquet', chat[:10])
    write_parquet(nd / 'chat-00001-of-00002.parquet', chat[10:])
    write_parquet(nd / 'code-00000-of-00001.parquet',
                  [(f'k{k}', conv(f'Write code for problem {k}.')) for k in range(6)]
                  + [('k-mbpp', conv(MBPP_Q.upper()))])                     # exact hit (mbpp), case only differs
    write_parquet(nd / 'math-00000-of-00001.parquet',
                  [(f'm{k}', conv(f'Solve {k} + {k} = ?')) for k in range(6)]
                  + [('m-short', conv(f'Note: {MBPP_Q} Then stop.'))])       # short-turn hit (mbpp, 12 words)
    write_parquet(nd / 'stem-00000-of-00001.parquet',
                  [(f's{k}', conv(f'Stem question {k}: what is a cell?', system='be nice')) for k in range(6)]
                  + [('s-he', conv('Look: ' + HE_BODY))])                    # 13-gram hit (humaneval)
    write_parquet(nd / 'multilingual-00000-of-00001.parquet', [('ml', conv('Bonjour'))])  # ignored
    ca = [dict(instruction=f'  Write a function {k}. ', input='' if k % 2 else f' x = {k} ', output='y')
          for k in range(8)]
    (raw / 'code-alpaca-20k').mkdir(parents=True)
    (raw / P.CODEALPACA_FILE).write_text(json.dumps(ca))
    bench = root / 'dflash-cache'
    bench.mkdir()
    (bench / 'gsm8k.jsonl').write_text(json.dumps({'turns': [GSM_Q + P.MATH_SUFFIX]}) + '\n')
    (bench / 'math500.jsonl').write_text(json.dumps({'turns': ['Compute 1+1.' + P.MATH_SUFFIX]}) + '\n')
    (bench / 'humaneval.jsonl').write_text(json.dumps({'turns': [P.HUMANEVAL_PREFIX + HE_BODY + P.HUMANEVAL_SUFFIX]}) + '\n')
    (bench / 'mbpp.jsonl').write_text(json.dumps({'turns': [MBPP_Q]}) + '\n')
    (bench / 'mt-bench.jsonl').write_text(json.dumps({'turns': ['Tell me a story about a dog.', 'Shorter.']}) + '\n')
    # co-align-v1: train rows and dev rows; the dev lines have odd spacing so a byte copy can be told apart.
    ca_dir = root / 'co-align-v1'
    ca_dir.mkdir()
    plines, rlines = [], []
    texts = ['Co-align prompt that is already used.', 'Train prompt two.', 'Dev prompt A.', 'Dev prompt B.']
    for k, t in enumerate(texts):
        part = 'train' if k < 2 else 'validation'
        row = dict(id=f'r{k}', domain='math', prompt=t, answer=None, input_ids=P.chat_ids(tok(), t),
                   source_split='train', partition=part, source='x')
        plines.append(json.dumps(row) if part == 'train' else json.dumps(row, indent=None, separators=(', ', ':  ')))
        rlines.append('{"prompt_id": "r%d",   "partition": "%s", "step": 0, "output_ids": [1, 151645], '
                      '"completed": true}' % (k, part))
    (ca_dir / 'prompts.jsonl').write_text(''.join(x + '\n' for x in plines))
    dev_roll = root / 'coalign-rollouts.jsonl'
    dev_roll.write_text(''.join(x + '\n' for x in [rlines[2], rlines[0], rlines[3], rlines[1]]))
    return root, dev_roll


def build(root, dev_roll, run='dflash10-v1', total=12, seed=17, **kw):
    return P.build(data_root=root, raw_root=root / 'hf' / 'raw', bench_dir=root / 'dflash-cache',
                   tokenizer_path=TOK_PATH, dev_rollouts=dev_roll, run=run, total=total, seed=seed,
                   max_prompt_tokens=kw.pop('max_prompt_tokens', 1024), workers=kw.pop('workers', 1),
                   log=lambda m: None, **kw)


class Mix(unittest.TestCase):
    SIZES = dict(chat=627720, code=175000, math=239467, stem=355000, codealpaca=20022)

    def test_proportional_counts_of_the_real_sources(self):
        c = P.mix_counts(self.SIZES, 80000)
        self.assertEqual(c, dict(chat=35434, code=9879, math=13518, stem=20039, codealpaca=1130))
        self.assertEqual(sum(c.values()), 80000)

    def test_counts_always_sum_to_total_and_explicit_counts_are_kept(self):
        for total in (1, 7, 999, 80001):
            self.assertEqual(sum(P.mix_counts(self.SIZES, total).values()), total)
        w = P.parse_mix('chat=40000,code=10000,math=15000,stem=14000,codealpaca=1000')
        self.assertEqual(P.mix_counts(w, 80000), dict(chat=40000, code=10000, math=15000, stem=14000, codealpaca=1000))
        self.assertIsNone(P.parse_mix('proportional'))
        for bad in ('chat=1', 'chat=1,code=1,math=1,stem=1,codealpaca=1,foo=1', 'chat=-1,code=1,math=1,stem=1,codealpaca=1'):
            with self.assertRaises(ValueError):
                P.parse_mix(bad)


class Formatting(unittest.TestCase):
    def test_codealpaca_prompt(self):
        self.assertEqual(P.codealpaca_prompt(dict(instruction=' Sort a list. ', input='')), 'Sort a list.')
        self.assertEqual(P.codealpaca_prompt(dict(instruction='Sort a list.', input=' [3, 1] ')), 'Sort a list.\n\n[3, 1]')
        self.assertEqual(P.codealpaca_prompt(dict(instruction='Sort.', input='   ')), 'Sort.')

    def test_first_user_message_only(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'chat-00000-of-00001.parquet'
            write_parquet(path, [('a', conv('first', system='S')), ('b', [dict(role='system', content='x')]),
                                 ('c', [dict(role='user', content='u1'), dict(role='user', content='u2')]),
                                 ('d', [])])
            rows, n_sys = P.read_nemotron(path)
        self.assertEqual(rows, [('a', 'first'), ('b', None), ('c', 'u1'), ('d', None)])
        self.assertEqual(n_sys, 2)


class Decontamination(unittest.TestCase):
    def setUp(self):
        self.dec = P.Decontaminator({'gsm8k': [GSM_Q], 'mbpp': [MBPP_Q], 'mt': ['Shorter.'],
                                     'he': [P.strip_wrapper(P.HUMANEVAL_PREFIX + HE_BODY + P.HUMANEVAL_SUFFIX,
                                                            P.HUMANEVAL_PREFIX, P.HUMANEVAL_SUFFIX)]})

    def test_rules(self):
        self.assertEqual(self.dec.hits('Intro words. ' + GSM_Q), {('gsm8k', 'ngram')})
        self.assertIn(('mbpp', 'exact'), self.dec.hits(MBPP_Q.upper()))
        self.assertEqual(self.dec.hits(f'Please: {MBPP_Q} ok'), {('mbpp', 'short')})
        self.assertEqual(self.dec.hits('shorter'), {('mt', 'exact')})
        self.assertEqual(self.dec.hits('Make it shorter please.'), set())       # under 8 words: exact only
        self.assertEqual(self.dec.hits(P.HUMANEVAL_PREFIX + 'def f():\n    pass\n```'), set())  # wrapper alone
        # 12 consecutive words of the gsm8k question are not sufficient.
        w = P.words(GSM_Q)
        self.assertEqual(self.dec.hits(' '.join(w[:12])), set())
        self.assertEqual(self.dec.hits(' '.join(w[:13])), {('gsm8k', 'ngram')})

    def test_workers_give_the_same_hits(self):
        texts = ['a b c', 'x ' + GSM_Q, MBPP_Q, 'nothing here'] * 5
        self.assertEqual(P.decontam_all(self.dec, texts, workers=1, chunk=3),
                         P.decontam_all(self.dec, texts, workers=2, chunk=3))


@unittest.skipUnless(HAVE_TOK, 'Qwen3-4B tokenizer missing')
class Build(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root, cls.dev_roll = make_world(cls.tmp.name)
        cls.m = build(cls.root, cls.dev_roll)
        cls.out = cls.root / 'dflash10-v1'

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def rows(self, run='dflash10-v1'):
        return [json.loads(x) for x in (self.root / run / 'prompts.jsonl').read_text().splitlines()]

    def test_filters_and_decontamination_counts(self):
        d = self.m['counts']['dropped']
        self.assertEqual(d['chat'], {'empty': 2, 'duplicate': 1, 'co-align-v1': 1, 'too_long': 1, 'decontamination': 1})
        self.assertEqual(d['code']['decontamination'], 1)
        self.assertEqual(d['math']['decontamination'], 1)
        self.assertEqual(d['stem']['decontamination'], 1)
        hits = self.m['decontamination']['hits']
        self.assertEqual(hits['gsm8k']['rows'], 1)
        self.assertEqual(hits['mbpp']['rows'], 2)
        self.assertEqual(hits['humaneval']['rows'], 1)
        self.assertEqual(self.m['counts']['raw'], dict(chat=21, code=7, math=7, stem=7, codealpaca=8))
        self.assertEqual(self.m['counts']['available'], dict(chat=15, code=6, math=6, stem=6, codealpaca=8))
        self.assertEqual(sum(self.m['counts']['chosen'].values()), 12)
        self.assertEqual(self.m['counts']['chosen'], self.m['counts']['requested'])
        texts = {r['prompt'] for r in self.rows()}
        self.assertFalse(any(GSM_Q in t or 'LATER TURN' in t or 'Bonjour' in t for t in texts))

    def test_rows_layout_and_template(self):
        rows = self.rows()
        dev, train = rows[:2], rows[2:]
        self.assertEqual([r['partition'] for r in dev], ['validation', 'validation'])
        self.assertEqual(len(train), 12)
        t = tok()
        for r in train:
            self.assertEqual(r['partition'], 'train')
            self.assertEqual(r['source'], 'dflash10-v1')
            self.assertIsNone(r['answer'])
            self.assertEqual(r['input_ids'], P.chat_ids(t, r['prompt']))
            self.assertEqual(r['input_ids'][-4:], [151667, 271, 151668, 271])
            self.assertIn(r['domain'], ('chat', 'code', 'math', 'stem'))
            if r['id'].startswith('codealpaca:'):
                k = int(r['id'].split(':')[1])
                self.assertEqual(r['prompt'], f'Write a function {k}.' + ('' if k % 2 else f'\n\nx = {k}'))
                self.assertEqual(r['domain'], 'code')
            else:
                self.assertEqual(r['domain'], r['id'].split(':')[0].split('-')[1])
                self.assertEqual(r['prompt'], r['prompt'].strip())

    def test_dev_rows_are_byte_identical(self):
        src = (self.root / 'co-align-v1' / 'prompts.jsonl').read_bytes().split(b'\n')
        out = (self.out / 'prompts.jsonl').read_bytes().split(b'\n')
        self.assertEqual(out[:2], src[2:4])
        roll = (self.out / 'rollouts.jsonl').read_bytes()
        dev = self.dev_roll.read_bytes().split(b'\n')
        self.assertEqual(roll, dev[0] + b'\n' + dev[2] + b'\n')

    def test_manifest_hashes(self):
        o = self.m['outputs']
        self.assertEqual(o['prompts_sha256'], P.file_sha256(self.out / 'prompts.jsonl'))
        self.assertEqual(o['rollouts_sha256'], P.file_sha256(self.out / 'rollouts.jsonl'))
        self.assertEqual((o['train_rows'], o['dev_rows']), (12, 2))
        self.assertIn('utc', self.m['created'])
        self.assertIn('ist', self.m['created'])

    def test_deterministic_and_seed_dependent(self):
        build(self.root, self.dev_roll, run='again')
        self.assertEqual((self.root / 'again' / 'prompts.jsonl').read_bytes(),
                         (self.out / 'prompts.jsonl').read_bytes().replace(b'"source": "dflash10-v1"', b'"source": "again"'))
        self.assertEqual((self.root / 'again' / 'rollouts.jsonl').read_bytes(), (self.out / 'rollouts.jsonl').read_bytes())
        build(self.root, self.dev_roll, run='seed5', seed=5)
        self.assertNotEqual([r['id'] for r in self.rows('seed5')], [r['id'] for r in self.rows()])
        with self.assertRaises(SystemExit):     # exists, no force
            build(self.root, self.dev_roll, run='again')

    def test_too_many_requested_stops(self):
        with self.assertRaises(SystemExit):
            build(self.root, self.dev_roll, run='big', total=200)

    def test_collector_reads_the_run(self):
        rows, dev_lines, _ = D.load_source(self.root, 'dflash10-v1')
        self.assertEqual(len(dev_lines), 2)
        self.assertEqual(len(D.train_rows(rows)), 12)
        got = sorted(r['id'] for k in range(4) for r in D.shard_rows(rows, k, 4))
        self.assertEqual(got, sorted(r['id'] for r in D.train_rows(rows)))
        self.assertEqual(D.main(['--mode', 'delta4', '--dry-run', '--data-root', str(self.root), '--source-run',
                                 'dflash10-v1', '--run', 'dflash10-delta4', '--num-shards', '4', '--shard', '1']), 0)
        self.assertFalse((self.root / 'dflash10-delta4').exists())

    def test_collect_merge_with_experiment_id(self):
        """Fake decode through the collector's shard loop and merge; levers_train reads the result."""
        from unittest import mock
        import levers_train as T
        rows, _, _ = D.load_source(self.root, 'dflash10-v1')
        run, n = 'dflash10-delta4-test', 4
        for k in range(n):
            s = dict(mode='delta4', source_run='dflash10-v1', max_new_tokens=512, stop_ids=list(D.STOP_IDS),
                     num_shards=n, limit=None, block_size=16, temperature=0.0, top_p=None, seed=None,
                     batch_prompts=None, drafter=dict(path='/d', sha256='ab'), rule=None,
                     experiment_id='dflash10-rollouts')
            D.ensure_meta(D.meta_path(self.root, run, k, n), dict(settings=s, starts=[dict(n=0)]))
            D.collect_rows(D.shard_rows(rows, k, n),
                           lambda r: dict(output_ids=[5] * 9 + [151645], trace=[10], rounds=1, admissions=[],
                                          admission=dict(admissions=0, committed_tokens=10)),
                           D.shard_path(self.root, run, k, n), 'delta4', D.STOP_IDS, log=lambda m: None,
                           experiment_id='dflash10-rollouts')
        m = D.merge(self.root, run, 'dflash10-v1', n, log=lambda m: None)
        self.assertEqual(m['experiment_id'], 'dflash10-rollouts')
        self.assertEqual(m['stats']['train_rollouts'], 12)
        lines = (self.root / run / 'rollouts.jsonl').read_bytes().split(b'\n')
        self.assertEqual(b'\n'.join(lines[:2]) + b'\n', (self.out / 'rollouts.jsonl').read_bytes())
        self.assertEqual({json.loads(x)['source'] for x in lines[2:] if x}, {'dflash10-rollouts delta4'})
        with mock.patch.object(common, 'DATA', self.root):
            self.assertEqual(len(T.load_rollouts(run, ('train',), 0)), 12)
            self.assertEqual(len(T.load_rollouts(run, ('validation', 'monitor'), 0)), 2)
        self.assertEqual(D.base_record(rows[0], 'delta4', [1], D.STOP_IDS)['source'], 'drafter-rollouts-v1 delta4')


@unittest.skipUnless(HAVE_TOK and (common.DATA / 'co-align-v1' / 'prompts.jsonl').is_file(), 'co-align-v1 missing')
class RealTemplate(unittest.TestCase):
    def test_co_align_v1_prompts_tokenize_the_same(self):
        rows = [json.loads(x) for x in (common.DATA / 'co-align-v1' / 'prompts.jsonl').read_text().splitlines()]
        pick = rows[::400] + [r for r in rows if r['partition'] != 'train'][:8]
        self.assertEqual(P.check_template_rule(tok(), pick), [])


if __name__ == '__main__':
    unittest.main()
