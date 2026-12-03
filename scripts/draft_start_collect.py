"""draft-start-v1, stages 0 and 1: data collector for the draft-start oracle.

Plan: docs/draft-start-selection-plan-2026-12-02.md (sections 6, 8, 10, 12, 13).

The drafter stays frozen. Only the pinned DFlash drafter (z-lab/Qwen3-4B-DFlash-b16, revision b74e3a3) with its
original weights is used. Nothing in this script trains a model.

Subcommands (data root <data>/draft-start-v1, results results/draft-start-v1, logs logs/draft-start-v1):

  prepare   CPU, tokenizer only. Writes prompts.jsonl and prompt-manifest.json: 64 main prompts (32 calibration,
            32 pilot) and 8 smoke prompts, seed 17. Sources: guarded-rl-v1/train.jsonl (math, gsm8k, mbpp) and
            dflash10-v1/prompts.jsonl (Nemotron V2 chat, partition train; English only by a fixed rule, before
            the sampling; --chat-any-language turns the rule off).
  generate  GPU. Strict greedy DFlash (cap 512 new tokens, stop ids 151643 and 151645) with a recording copy of
            the vendored dflash_generate loop. Writes responses-<set>.jsonl (one line per prompt, resume-safe).
            --ar-check (default on for smoke) also runs plain greedy decoding of the target (HF generate).
  table     GPU. One target forward per text, then drafter proposals at every response anchor a in [0, L-1]
            (absolute position P+a) with the target context visible only at positions < P+a.
            Writes table-<set>.npz and table-<set>.json.
  parity    CPU. Reads the saved files. Writes results/draft-start-v1/parity-<set>.json.

Terminal convention (the same as ov_t_draftability.score_batch). L = response length (response tokens only).
If the response ends with a stop id, the terminal is N = L-1 (no round at the stop position). Otherwise (the
output cap) N = L. Rounds happen at states i < N. A proposal is compared only with known positions <= L-1.
Progress after a round with m matched proposals: j = min(N, i + m + 1).

Times in logs and manifests are IST only.

Use (GPU steps need user approval):
  python scripts/draft_start_collect.py prepare
  python scripts/draft_start_collect.py generate --set smoke >> logs/draft-start-v1/generate-smoke.log 2>&1
  python scripts/draft_start_collect.py table --set smoke >> logs/draft-start-v1/table-smoke.log 2>&1
  python scripts/draft_start_collect.py parity --set smoke >> logs/draft-start-v1/parity-smoke.log 2>&1
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import random
import re
import socket
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('HF_DATASETS_OFFLINE', '1')

import numpy as np
import torch

import common

if str(common.ROOT / 'third_party/dflash') not in sys.path:
    sys.path.insert(0, str(common.ROOT / 'third_party/dflash'))

import grl_data as G
import levers
import ov_t_draftability as OVT

EXPERIMENT = 'draft-start-v1'
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
DATA_ROOT = common.DATA / EXPERIMENT
RESULTS = common.ROOT / 'results' / EXPERIMENT
LOGS = common.ROOT / 'logs' / EXPERIMENT
STOP_IDS = (151643, 151645)  # <|endoftext|>, <|im_end|>
CAP = 512
SEED = 17
MAX_PROMPT_TOKENS = 400
BLOCK = 16
MASK_ID = 151669
TARGET_NAME = 'Qwen3-4B'
DRAFTER_NAME = 'Qwen3-4B-DFlash-b16'
SETS = ('smoke', 'main')
SOURCES = ('math', 'gsm8k', 'mbpp', 'chat')
DOMAIN_OF = dict(math='math', gsm8k='math', mbpp='code', chat='general')
MAIN_SPLIT = dict(math=(6, 6), gsm8k=(6, 6), mbpp=(12, 12), chat=(8, 8))  # (calibration, pilot)
SMOKE = dict(math=2, gsm8k=1, mbpp=3, chat=2)
PARITY_TOLERANCE = 0.01
POSITION_CONVENTION = ('response-relative state i: x[i] is the pending token (anchor of normal DFlash); absolute '
                       'position = P + i (P = prompt length); target KV holds positions < P+i; a draft at anchor a '
                       'sees target context only at absolute positions < P+a; RoPE uses absolute positions')
TERMINAL_CONVENTION = ('L = response length; N = L-1 if the response ends with a stop id, else N = L (cap); rounds '
                       'at states i < N; proposals compared only with known positions <= L-1; j = min(N, i+m+1)')
DEFAULT_SOURCES = dict(
    grl_train=common.DATA / 'guarded-rl-v1' / 'train.jsonl',
    grl_dev=common.DATA / 'guarded-rl-v1' / 'dev.jsonl',
    dev_official=common.DATA / 'fresh-pools' / 'dev-official.jsonl',
    dflash10=common.DATA / 'dflash10-v1' / 'prompts.jsonl')


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def stamp(when=None):
    when = dt.datetime.now(IST) if when is None else when
    return f'{when.astimezone(IST):%Y-%m-%d %H:%M:%S} IST'


def log(message):
    print(f'[{stamp()}] {message}', flush=True)


def sha256_text(text):
    return hashlib.sha256(str(text).encode('utf-8')).hexdigest()


def ids_hash(ids):
    """sha256 of the token ids as JSON (json.dumps of a list of ints, default separators)."""
    return sha256_text(json.dumps([int(x) for x in ids]))


def file_sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(chunk), b''):
            h.update(block)
    return h.hexdigest()


def read_jsonl(path):
    return G.read_jsonl(path)


def strip_suffix(text):
    return text[:-len(G.SUFFIX)] if text.endswith(G.SUFFIX) else text


def norm_forms(text):
    """Normalized text with and without the grl answer suffix."""
    return {G.norm_text(text), G.norm_text(strip_suffix(text))}


def sync(device):
    if torch.device(device).type == 'cuda':
        torch.cuda.synchronize()


# ---------------------------------------------------------------------------
# prepare: the prompt set (CPU)
# ---------------------------------------------------------------------------

# English filter for the chat source (no language-ID package is installed in viplol; this fixed rule is used).
# ENGLISH: English function words that are not common words in German, French, Spanish, Italian, Portuguese or
# Dutch (so 'a', 'in', 'is', 'was', 'to', 'on', 'or' are left out). FOREIGN: common function words of those
# languages that are rare in English text.
ENGLISH_WORDS = frozenset('''
the of and with that this these those from for are were been being it its you your he she they them their we our
us my his her him what which who whom how why when where can could would should does did have has had not if then
than there here about into by but as any some all more most other such only just very'''.split())
FOREIGN_WORDS = frozenset('''
der das und ist nicht ein eine einen auf mit sie ich wie auch oder aber sind wir dem zum vom beim zu
le les la et est une un des du dans pour que qui pas avec sur sont nous vous je tu ces cette aux ce ne mais
el los las con por una del para como pero se lo al en de es mi
di che sono gli della nel il per
het een niet voor ook
uma voce isso muito mais'''.split())
ENGLISH_RULE = ('English if (1) every letter is ASCII (non-letter Unicode such as smart quotes, dashes, emoji is '
                'allowed), (2) at least 1 distinct word from ENGLISH_WORDS, (3) fewer than 2 distinct words from '
                'FOREIGN_WORDS, and (4) more distinct ENGLISH_WORDS than FOREIGN_WORDS. Words = regex [a-z]+ on the '
                'lower-case text.')


def english_verdict(text):
    """None if the text passes the English rule (ENGLISH_RULE), else the reason it fails."""
    if any(c.isalpha() and ord(c) > 127 for c in text):
        return 'non-ascii-letter'
    words = set(re.findall(r'[a-z]+', text.lower()))
    english, foreign = words & ENGLISH_WORDS, words & FOREIGN_WORDS
    if not english:
        return 'no-english-function-word'
    if len(foreign) >= 2 or len(english) <= len(foreign):
        return 'foreign-function-words'
    return None


def english_only(rows):
    """Keep the rows whose text passes the English rule. Returns (kept rows, rejected counts by reason)."""
    kept, rejected = [], Counter()
    for c in rows:
        reason = english_verdict(c['text'])
        if reason is None:
            kept.append(c)
        else:
            rejected[reason] += 1
    return kept, dict(sorted(rejected.items()))


def candidate_pools(grl_rows, dflash10_rows):
    """Candidates per source: dicts with id, source, text (the user message), input_ids, origin."""
    pools = {s: [] for s in SOURCES}
    for r in grl_rows:
        if r.get('domain') not in ('math', 'gsm8k', 'mbpp'):
            continue
        pools[r['domain']].append(dict(id=r['id'], source=r['domain'], text=r['turn'], input_ids=list(r['input_ids']),
                                       origin=dict(row_file='guarded-rl-v1/train.jsonl', source=r.get('source'))))
    for r in dflash10_rows:
        if r.get('domain') != 'chat' or r.get('partition') != 'train':
            continue
        pools['chat'].append(dict(id=r['id'], source='chat', text=r['prompt'], input_ids=list(r['input_ids']),
                                  origin=dict(row_file='dflash10-v1/prompts.jsonl', source=r.get('origin'))))
    return pools


def exclusion_sets(grl_dev_rows, dev_official_rows, dflash10_rows):
    """Ids and normalized texts that must not be used: guarded-rl-v1 dev rows, fresh-pools/dev-official rows
    (id and source_id), and the non-train rows of dflash10-v1 (the co-align-v1 dev rows)."""
    ids, texts, counts = set(), set(), Counter()
    for name, rows, field in (('grl_dev', grl_dev_rows, 'turn'), ('dev_official', dev_official_rows, 'prompt'),
                              ('dflash10_dev', [r for r in dflash10_rows if r.get('partition') != 'train'], 'prompt')):
        for r in rows:
            ids.add(r['id'])
            if r.get('source_id'):
                ids.add(r['source_id'])
            texts |= norm_forms(r.get(field) or '')
            counts[name] += 1
    texts.discard('')
    return ids, texts, dict(counts)


def select_prompts(pools, *, seed=SEED, main_split=None, smoke=None, max_tokens=MAX_PROMPT_TOKENS,
                   excluded_ids=frozenset(), excluded_texts=frozenset(), eval_texts=frozenset()):
    """Pick the main and smoke prompts.

    Per source (order math, gsm8k, mbpp, chat): sort the pool by id, shuffle it with random.Random(f'{seed}:{source}'),
    walk the shuffled order and take the first rows that pass the filters (too long, dev id, dev text, eval text,
    normalized duplicate of a row taken earlier, empty). The first n_cal rows are calibration, the next n_pilot rows
    are pilot (set main), the next rows are smoke. Returns (picked rows, skipped counts per source and reason).
    """
    main_split = MAIN_SPLIT if main_split is None else main_split
    smoke = SMOKE if smoke is None else smoke
    skipped = {s: Counter() for s in SOURCES}
    seen = set()
    picked = []
    for s in SOURCES:
        order = sorted(pools.get(s, []), key=lambda c: c['id'])
        random.Random(f'{seed}:{s}').shuffle(order)
        n_cal, n_pilot = main_split[s]
        need = n_cal + n_pilot + smoke[s]
        taken = []
        for c in order:
            if len(taken) == need:
                break
            forms = norm_forms(c['text'])
            if len(c['input_ids']) > max_tokens:
                reason = 'too-long'
            elif c['id'] in excluded_ids:
                reason = 'dev-id'
            elif forms & excluded_texts:
                reason = 'dev-text'
            elif forms & eval_texts:
                reason = 'eval-text'
            elif not G.norm_text(c['text']):
                reason = 'empty'
            elif forms & seen:
                reason = 'duplicate'
            else:
                seen |= forms
                taken.append(c)
                continue
            skipped[s][reason] += 1
        if len(taken) < need:
            raise SystemExit(f'{s}: only {len(taken)} usable rows, {need} needed')
        for k, c in enumerate(taken):
            if k < n_cal:
                where = ('main', 'calibration')
            elif k < n_cal + n_pilot:
                where = ('main', 'pilot')
            else:
                where = ('smoke', 'smoke')
            picked.append(dict(c, set=where[0], split=where[1]))
    picked.sort(key=lambda c: (SETS.index(c['set']), SOURCES.index(c['source'])))  # stable: keeps pick order
    return picked, {s: dict(sorted(v.items())) for s, v in skipped.items()}


def prompt_row(c):
    return dict(id=c['id'], set=c['set'], split=c['split'], domain=DOMAIN_OF[c['source']], source=c['source'],
                input_ids=[int(x) for x in c['input_ids']], prompt=c['text'], prompt_tokens=len(c['input_ids']),
                prompt_sha256=sha256_text(c['text']), input_hash=ids_hash(c['input_ids']), origin=c['origin'])


def expected_counts(main_split=None, smoke=None):
    main_split = MAIN_SPLIT if main_split is None else main_split
    smoke = SMOKE if smoke is None else smoke
    out = Counter()
    for s in SOURCES:
        out[('main', 'calibration', s)] = main_split[s][0]
        out[('main', 'pilot', s)] = main_split[s][1]
        out[('smoke', 'smoke', s)] = smoke[s]
    return out


def check_prompt_rows(rows, *, retokenize, eval_texts, excluded_ids, excluded_texts, max_tokens=MAX_PROMPT_TOKENS,
                      main_split=None, smoke=None, chat_english=True):
    """Checks of the final prompt rows. Returns (checks, failures)."""
    checks, failures = {}, []
    if chat_english:
        checks['chat_non_english'] = sum(english_verdict(r['prompt']) is not None for r in rows
                                         if r['source'] == 'chat')
        if checks['chat_non_english']:
            failures.append(f"{checks['chat_non_english']} chat prompts fail the English rule")
    else:
        checks['chat_non_english'] = 'not checked: --chat-any-language'
    ids = [r['id'] for r in rows]
    checks['unique_ids'] = len(set(ids)) == len(ids)
    smoke_ids = {r['id'] for r in rows if r['set'] == 'smoke'}
    main_ids = {r['id'] for r in rows if r['set'] == 'main'}
    checks['smoke_main_disjoint'] = not (smoke_ids & main_ids)
    norms = [G.norm_text(r['prompt']) for r in rows]
    checks['normalized_duplicates'] = len(norms) - len(set(norms))
    if eval_texts is None:
        checks['eval_overlap'] = 'not checked: eval references unavailable offline'
    else:
        checks['eval_overlap'] = sum(bool(norm_forms(r['prompt']) & eval_texts) for r in rows)
    checks['dev_overlap'] = sum(r['id'] in excluded_ids or bool(norm_forms(r['prompt']) & excluded_texts)
                                for r in rows)
    checks['max_prompt_tokens'] = max((r['prompt_tokens'] for r in rows), default=0)
    bad_tok = [r['id'] for r in rows if [int(x) for x in retokenize(r)] != r['input_ids']]
    checks['retokenize_mismatches'] = len(bad_tok)
    checks['hash_mismatches'] = sum(r['input_hash'] != ids_hash(r['input_ids']) or
                                    r['prompt_sha256'] != sha256_text(r['prompt']) for r in rows)
    got = Counter((r['set'], r['split'], r['source']) for r in rows)
    checks['counts_as_planned'] = got == expected_counts(main_split, smoke)
    if not checks['unique_ids']:
        failures.append('ids are not unique')
    if not checks['smoke_main_disjoint']:
        failures.append('smoke and main share ids')
    if checks['normalized_duplicates']:
        failures.append(f"{checks['normalized_duplicates']} normalized duplicate prompts")
    if isinstance(checks['eval_overlap'], int) and checks['eval_overlap']:
        failures.append(f"{checks['eval_overlap']} prompts equal an eval turn")
    if checks['dev_overlap']:
        failures.append(f"{checks['dev_overlap']} prompts are dev rows")
    if checks['max_prompt_tokens'] > max_tokens:
        failures.append(f"a prompt has {checks['max_prompt_tokens']} tokens (> {max_tokens})")
    if bad_tok:
        failures.append(f're-tokenized ids differ for {len(bad_tok)} rows: {bad_tok[:3]}')
    if checks['hash_mismatches']:
        failures.append('hash mismatch')
    if not checks['counts_as_planned']:
        failures.append(f'counts differ from the plan: {dict(got)}')
    checks['passed'] = not failures
    return checks, failures


def real_encoders(tokenizer):
    """Prompt ids by the rule of each source: grl rows -> vd_v1_fullset.build_prompts (grl_data.encoder);
    chat rows -> apply_chat_template([user], add_generation_prompt=True, enable_thinking=False)."""
    import dflash10_prompts
    grl = G.encoder(tokenizer)
    return dict(grl=lambda source, text: grl(source, text), chat=lambda text: dflash10_prompts.chat_ids(tokenizer, text))


def retokenizer(encoders):
    def retokenize(row):
        if row['source'] == 'chat':
            return encoders['chat'](row['prompt'])
        return encoders['grl'](row['source'], row['prompt'])
    return retokenize


def load_eval_references():
    """(normalized eval texts, info) from grl_data.eval_references; (None, reason) when it can not run offline."""
    try:
        texts, mbpp_ids, info = G.eval_references()
    except Exception as e:  # offline cache missing
        return None, dict(available=False, reason=f'{type(e).__name__}: {e}')
    all_texts = set().union(*texts.values())
    return all_texts, dict(available=True, function='grl_data.eval_references', sets=info,
                           normalized_texts=len(all_texts), rule='lower case; runs of non a-z0-9 -> one space')


def source_manifest(path):
    path = Path(path)
    m = path.parent / 'manifest.json'
    return json.loads(m.read_text()) if m.is_file() else None


def cmd_prepare(a, encoders=None, eval_refs=None):
    out = Path(a.out)
    paths = dict(grl_train=Path(a.grl_train), grl_dev=Path(a.grl_dev), dev_official=Path(a.dev_official),
                 dflash10=Path(a.dflash10))
    log('reading sources: ' + ', '.join(f'{k}={v}' for k, v in paths.items()))
    rows = {k: read_jsonl(v) for k, v in paths.items()}
    tokenizer_info = dict(kind='injected (test)')
    if encoders is None:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(common.BASE), local_files_only=True)
        encoders = real_encoders(tok)
        tokenizer_info = dict(path=str(common.BASE), files={n: file_sha256(common.BASE / n) for n in
                                                            ('tokenizer.json', 'tokenizer_config.json', 'vocab.json',
                                                             'merges.txt') if (common.BASE / n).is_file()})
    if eval_refs is None:
        eval_refs = load_eval_references()
    eval_texts, eval_info = eval_refs
    log('eval references: ' + ('unavailable: ' + eval_info.get('reason', '') if eval_texts is None
                               else f'{len(eval_texts)} normalized turns'))
    pools = candidate_pools(rows['grl_train'], rows['dflash10'])
    chat_english = not a.chat_any_language
    language = dict(applied=chat_english, source='chat', rule=ENGLISH_RULE, pool_before=len(pools['chat']))
    if chat_english:
        # Before the sampling: the draw stays a seeded random draw from the filtered pool.
        pools['chat'], rejected = english_only(pools['chat'])
        language.update(pool_after=len(pools['chat']), rejected=sum(rejected.values()), rejected_by_reason=rejected,
                        english_words=sorted(ENGLISH_WORDS), foreign_words=sorted(FOREIGN_WORDS),
                        note='no language-ID package (langid, langdetect, fasttext, lingua, cld) is installed in the '
                             'viplol env; this fixed rule is used')
        log(f"English rule on chat: kept {len(pools['chat'])} of {language['pool_before']}, rejected "
            f"{language['rejected']} {json.dumps(rejected)}")
    ex_ids, ex_texts, ex_counts = exclusion_sets(rows['grl_dev'], rows['dev_official'], rows['dflash10'])
    grl_dev_ids = {r['id'] for r in rows['grl_dev']}
    devoff_ids = {r['id'] for r in rows['dev_official']} | {r['source_id'] for r in rows['dev_official']
                                                            if r.get('source_id')}
    grl_ids = {c['id'] for s in ('math', 'gsm8k', 'mbpp') for c in pools[s]}
    picked, skipped = select_prompts(pools, seed=a.seed, max_tokens=a.max_prompt_tokens, excluded_ids=ex_ids,
                                     excluded_texts=ex_texts, eval_texts=eval_texts or set())
    prompt_rows = [prompt_row(c) for c in picked]
    checks, failures = check_prompt_rows(prompt_rows, retokenize=retokenizer(encoders), eval_texts=eval_texts,
                                         excluded_ids=ex_ids, excluded_texts=ex_texts, max_tokens=a.max_prompt_tokens,
                                         chat_english=chat_english)
    checks['source_ids_disjoint'] = dict(grl_train_vs_grl_dev=len(grl_ids & grl_dev_ids),
                                         grl_train_vs_dev_official=len(grl_ids & devoff_ids))
    if failures:
        raise SystemExit('prepare checks failed: ' + '; '.join(failures))
    text = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in prompt_rows)
    target = out / 'prompts.jsonl'
    if target.is_file() and target.read_text() != text and not a.force:
        raise SystemExit(f'{target} exists with other content; use --force to replace it (responses depend on it)')
    out.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + '.tmp')
    tmp.write_text(text)
    tmp.replace(target)
    counts = dict(total=len(prompt_rows))
    for key in ('set', 'split', 'source', 'domain'):
        counts[f'by_{key}'] = dict(Counter(r[key] for r in prompt_rows))
    counts['by_split_source'] = {sp: dict(Counter(r['source'] for r in prompt_rows if r['split'] == sp))
                                 for sp in ('calibration', 'pilot', 'smoke')}
    counts['by_split_domain'] = {sp: dict(Counter(r['domain'] for r in prompt_rows if r['split'] == sp))
                                 for sp in ('calibration', 'pilot', 'smoke')}
    counts['prompt_tokens'] = {st: dict(min=min(v), max=max(v), mean=round(sum(v) / len(v), 1)) for st in SETS
                               for v in [[r['prompt_tokens'] for r in prompt_rows if r['set'] == st]]}
    grl_m, d10_m = source_manifest(paths['grl_train']), source_manifest(paths['dflash10'])
    manifest = dict(
        experiment_id=EXPERIMENT, kind='draft-start-v1 prompt set (stages 0 and 1)', created=stamp(),
        host=socket.gethostname(), script='scripts/draft_start_collect.py',
        script_sha256=file_sha256(Path(__file__)), seed=a.seed, max_prompt_tokens=a.max_prompt_tokens,
        plan=dict(main=dict((s, dict(calibration=MAIN_SPLIT[s][0], pilot=MAIN_SPLIT[s][1])) for s in SOURCES),
                  smoke=dict(SMOKE), domains=dict(DOMAIN_OF)),
        selection=('per source (math, gsm8k, mbpp, chat): pool sorted by id, random.Random(f"{seed}:{source}")'
                   '.shuffle, walk the order and take the first rows that pass the filters; first n_cal -> '
                   'calibration, next n_pilot -> pilot, next -> smoke'),
        filters=dict(before_sampling=['non-english (chat only; see language_filter)'],
                     order=['too-long', 'dev-id', 'dev-text', 'eval-text', 'empty', 'duplicate'],
                     note='the filters in "order" are counted only for rows looked at before the quota of the '
                          'source was full'),
        language_filter=language,
        skipped_before_sampling=dict(chat={'non-english': language.get('rejected', 0)}),
        skipped=skipped, exclusions=dict(rows=ex_counts, ids=len(ex_ids), normalized_texts=len(ex_texts),
                                         note='grl dev, fresh-pools dev-official (id and source_id), dflash10-v1 '
                                              'non-train rows (co-align-v1 dev rows)'),
        counts=counts, checks=checks, eval_references=eval_info,
        near_duplicate_limits=('Only exact normalized text (lower case, each run of characters that are not a-z or '
                               '0-9 -> one space) is checked between our prompts, against the dev rows and against '
                               'the eval turns. Near duplicates (paraphrases, small edits, shared long n-grams) are '
                               'not checked here. Earlier filters: grl_data.py exact normalized eval text; '
                               'dflash10_prompts.py exact + 13-gram + short-turn eval decontamination for chat rows.'),
        chat_language_note=('English only (language_filter): the Nemotron V2 chat subset has non-English prompts; '
                            'the evaluation workload is English' if chat_english else
                            'no language filter (--chat-any-language)'),
        prompt_format=dict(
            math='MATH train problem + official boxed suffix; vd_v1_fullset.build_prompts (enable_thinking False)',
            gsm8k='GSM8K train question + official boxed suffix; vd_v1_fullset.build_prompts (enable_thinking False)',
            mbpp='bare MBPP task text; vd_v1_fullset.build_prompts (enable_thinking False)',
            chat='first user message; apply_chat_template([user], add_generation_prompt=True, enable_thinking=False)'),
        hash_rules=dict(prompt_sha256='sha256 of the UTF-8 prompt text (the user message)',
                        input_hash='sha256 of json.dumps(input_ids) (list of ints, default separators)'),
        sources={k: dict(file=str(v), sha256=file_sha256(v), rows=len(rows[k])) for k, v in paths.items()},
        source_revisions=dict(
            guarded_rl_v1=(grl_m or {}).get('sources'),
            dflash10_v1=((d10_m or {}).get('sources') or {}).get('nemotron'),
            dflash10_raw_manifest=((d10_m or {}).get('sources') or {}).get('raw_manifest')),
        candidates={s: len(v) for s, v in pools.items()}, tokenizer=tokenizer_info,
        outputs={'prompts.jsonl': dict(rows=len(prompt_rows), sha256=file_sha256(target))})
    common.write_json(out / 'prompt-manifest.json', manifest)
    log(f"wrote {target} ({len(prompt_rows)} rows) and prompt-manifest.json")
    log('counts by split and source: ' + json.dumps(counts['by_split_source']))
    log('checks: ' + json.dumps(checks))
    return 0


def load_prompts(root, set_name):
    path = Path(root) / 'prompts.jsonl'
    rows = [r for r in read_jsonl(path) if r['set'] == set_name]
    if not rows:
        raise SystemExit(f'no {set_name} prompts in {path}')
    return rows


# ---------------------------------------------------------------------------
# generate: strict DFlash with a recording copy of the vendored loop
# ---------------------------------------------------------------------------

@torch.inference_mode()
def record_generate(model, target, input_ids, max_new_tokens, stop_token_ids, block_size=None, mask_token_id=None):
    """Greedy dflash_generate (third_party/dflash/dflash/model.py) with per-round records.

    The model operations are the same as the vendored function, in the same order (temperature 0; the timing calls
    are left out). Extra: per round the start (response-relative), the drafted block-1 tokens (after the drafter,
    before verification), the acceptance length (accepted drafts + 1), and the target and drafter cache lengths
    after the round (absolute).
    """
    from dflash.model import extract_context_feature, sample
    from transformers import DynamicCache
    num_input_tokens = input_ids.shape[1]
    max_length = num_input_tokens + max_new_tokens
    block_size = model.block_size if block_size is None else block_size
    mask_token_id = model.mask_token_id if mask_token_id is None else mask_token_id

    output_ids = torch.full(
        (1, max_length + block_size), mask_token_id, dtype=torch.long, device=target.device,
    )
    position_ids = torch.arange(output_ids.shape[1], device=target.device).unsqueeze(0)
    past_key_values_target = DynamicCache()
    past_key_values_draft = DynamicCache()

    output = target(
        input_ids,
        position_ids=position_ids[:, :num_input_tokens],
        past_key_values=past_key_values_target,
        use_cache=True,
        logits_to_keep=1,
        output_hidden_states=block_size > 1,
    )

    output_ids[:, :num_input_tokens] = input_ids
    output_ids[:, num_input_tokens:num_input_tokens + 1] = sample(output.logits, 0.0)
    if block_size > 1:
        target_hidden = extract_context_feature(output.hidden_states, model.target_layer_ids)

    acceptance_lengths = []
    round_starts, drafts, target_cache, draft_cache = [], [], [], []  # records only
    start = num_input_tokens

    while start < max_length:
        block_output_ids = output_ids[:, start: start + block_size].clone()
        block_position_ids = position_ids[:, start: start + block_size]
        if block_size > 1:
            noise_embedding = target.model.embed_tokens(block_output_ids)
            draft_logits = target.lm_head(model(
                target_hidden=target_hidden,
                noise_embedding=noise_embedding,
                position_ids=position_ids[:, past_key_values_draft.get_seq_length(): start + block_size],
                past_key_values=past_key_values_draft,
                use_cache=True,
                is_causal=False,
            )[:, 1 - block_size:, :])
            past_key_values_draft.crop(start)
            block_output_ids[:, 1:] = sample(draft_logits)
        round_starts.append(start - num_input_tokens)  # record
        drafts.append(block_output_ids[0, 1:].clone())  # record: the drafted tokens before verification

        output = target(
            block_output_ids,
            position_ids=block_position_ids,
            past_key_values=past_key_values_target,
            use_cache=True,
            output_hidden_states=block_size > 1,
        )

        posterior = sample(output.logits, 0.0)
        acceptance_length = (block_output_ids[:, 1:] == posterior[:, :-1]).cumprod(dim=1).sum(dim=1)[0].item()
        output_ids[:, start: start + acceptance_length + 1] = block_output_ids[:, : acceptance_length + 1]
        output_ids[:, start + acceptance_length + 1] = posterior[:, acceptance_length]
        start += acceptance_length + 1
        past_key_values_target.crop(start)
        acceptance_lengths.append(acceptance_length + 1)
        target_cache.append(past_key_values_target.get_seq_length())  # record
        draft_cache.append(past_key_values_draft.get_seq_length())  # record

        if block_size > 1:
            target_hidden = extract_context_feature(output.hidden_states, model.target_layer_ids)[:, :acceptance_length + 1, :]

        if stop_token_ids is not None and any(
            stop_token_id in output_ids[:, num_input_tokens:] for stop_token_id in stop_token_ids
        ):
            break

    output_ids = output_ids[:, :min(start + 1, max_length)]
    if stop_token_ids is not None:
        stop_token_ids = torch.tensor(stop_token_ids, device=output_ids.device)
        stop_token_indices = torch.isin(output_ids[0][num_input_tokens:], stop_token_ids).nonzero(as_tuple=True)[0]
        if stop_token_indices.numel() > 0:
            output_ids = output_ids[:, : num_input_tokens + stop_token_indices[0] + 1]

    return SimpleNamespace(output_ids=output_ids, num_input_tokens=num_input_tokens,
                           acceptance_lengths=acceptance_lengths, round_starts=round_starts,
                           drafts=[d.tolist() for d in drafts], target_cache=target_cache, draft_cache=draft_cache)


@torch.inference_mode()
def ar_generate(target, input_ids, max_new_tokens, stop_token_ids):
    """Plain greedy decoding of the target (HF generate, no sampling, a fresh generation config).
    Returns the response ids up to and with the first stop id.

    use_model_defaults=False is needed: otherwise HF copies the model defaults (Qwen3: do_sample True, temperature
    0.6, top_k 20) over the values of our config that equal the global defaults, and the decoding samples."""
    from transformers import GenerationConfig
    stops = [int(s) for s in stop_token_ids]
    config = GenerationConfig(max_new_tokens=max_new_tokens, do_sample=False, num_beams=1, eos_token_id=stops,
                              pad_token_id=stops[0])
    out = target.generate(input_ids, attention_mask=torch.ones_like(input_ids), generation_config=config,
                          use_model_defaults=False)
    resp = out[0, input_ids.shape[1]:].tolist()
    for k, t in enumerate(resp):
        if t in stops:
            return resp[:k + 1]
    return resp


def first_divergence(a, b):
    """First index where two token lists differ (the shorter length if one is a prefix of the other); None if equal."""
    for k, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return k
    return None if len(a) == len(b) else min(len(a), len(b))


def check_record(rec, block):
    """Internal consistency of one decoder record (raises on a problem)."""
    acc, starts = rec['acceptance_lengths'], rec['round_starts']
    P = rec['prompt_tokens']
    if not acc or starts[0] != 0 or len(starts) != len(acc) or len(rec['drafts']) != len(acc):
        raise RuntimeError(f"{rec['id']}: bad round records")
    for k in range(len(acc)):
        if k + 1 < len(acc) and starts[k + 1] != starts[k] + acc[k]:
            raise RuntimeError(f"{rec['id']}: round starts do not follow the acceptance lengths")
        if rec['target_cache'][k] != P + starts[k] + acc[k] or rec['draft_cache'][k] != P + starts[k]:
            raise RuntimeError(f"{rec['id']}: cache lengths differ from the round starts")
        if len(rec['drafts'][k]) != block - 1:
            raise RuntimeError(f"{rec['id']}: a draft has {len(rec['drafts'][k])} tokens")
    if not (rec['ended'] or rec['cap_hit']):
        raise RuntimeError(f"{rec['id']}: neither a stop id nor the cap")


def generate_record(target, drafter, prompt, *, cap=CAP, stop_ids=STOP_IDS, ar_check=False):
    """One prompt: recording strict DFlash (and optional AR greedy). Returns the JSONL record."""
    if int(drafter.mask_token_id) in set(int(x) for x in stop_ids):
        # The vendored loop fills the output buffer with the mask id: a stop id equal to it ends the loop at once.
        raise ValueError(f'stop ids {stop_ids} include the mask id {drafter.mask_token_id}')
    device = target.device
    ids = torch.tensor([prompt['input_ids']], dtype=torch.long, device=device)
    sync(device)
    t0 = time.perf_counter()
    res = record_generate(drafter, target, ids, cap, list(stop_ids))
    sync(device)
    seconds = time.perf_counter() - t0
    P = ids.shape[1]
    out = res.output_ids[0, P:].tolist()
    ended = bool(out) and out[-1] in set(stop_ids)
    rec = dict(id=prompt['id'], set=prompt['set'], split=prompt['split'], domain=prompt['domain'],
               source=prompt['source'], input_hash=prompt['input_hash'], prompt_tokens=P, cap=cap,
               stop_ids=list(stop_ids), output_ids=out, output_tokens=len(out),
               acceptance_lengths=[int(x) for x in res.acceptance_lengths], round_starts=res.round_starts,
               drafts=res.drafts, target_cache=res.target_cache, draft_cache=res.draft_cache, ended=ended,
               cap_hit=(not ended) and len(out) == cap, rounds=len(res.acceptance_lengths),
               seconds=round(seconds, 4))
    check_record(rec, len(res.drafts[0]) + 1 if res.drafts else BLOCK)
    if ar_check:
        sync(device)
        t0 = time.perf_counter()
        ar = ar_generate(target, ids, cap, stop_ids)
        sync(device)
        rec.update(ar_output_ids=ar, ar_equal=ar == out, ar_first_divergence=first_divergence(out, ar),
                   ar_seconds=round(time.perf_counter() - t0, 4))
    return rec


def read_done(path, prompts_by_id, cap, stop_ids, repair=True):
    """Records already in a responses file, by id. Drops a truncated last line (a crash mid-write)."""
    path = Path(path)
    if not path.exists():
        return {}
    data = path.read_bytes()
    end = data.rfind(b'\n') + 1
    if end < len(data):
        log(f'{path}: drop a truncated last line ({len(data) - end} bytes)')
        if repair:
            with open(path, 'r+b') as f:
                f.truncate(end)
    done = {}
    for raw in data[:end].split(b'\n')[:-1]:
        if not raw.strip():
            continue
        rec = json.loads(raw)
        p = prompts_by_id.get(rec['id'])
        if p is None or p['input_hash'] != rec['input_hash']:
            raise SystemExit(f"{path}: record {rec['id']} does not match the prompt file")
        if rec['cap'] != cap or list(rec['stop_ids']) != list(stop_ids):
            raise SystemExit(f"{path}: record {rec['id']} has another cap or other stop ids")
        if rec['id'] in done:
            raise SystemExit(f"{path}: record {rec['id']} occurs two times")
        done[rec['id']] = rec
    return done


# ---------------------------------------------------------------------------
# Run manifest (plan section 13)
# ---------------------------------------------------------------------------

def cached_sha256(path, cache_file):
    """sha256 of a big file, cached by path, size and mtime in a small JSON file."""
    path = Path(path).resolve()
    st = path.stat()
    cache_file = Path(cache_file)
    cache = json.loads(cache_file.read_text()) if cache_file.is_file() else {}
    hit = cache.get(str(path))
    if hit and hit['size'] == st.st_size and hit['mtime_ns'] == st.st_mtime_ns:
        return hit['sha256']
    digest = file_sha256(path)
    cache[str(path)] = dict(size=st.st_size, mtime_ns=st.st_mtime_ns, sha256=digest, computed=stamp())
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_file.with_name(cache_file.name + '.tmp')
    tmp.write_text(json.dumps(cache, indent=1) + '\n')
    tmp.replace(cache_file)
    return digest


def download_revision(model_dir, name):
    meta = Path(model_dir) / '.cache' / 'huggingface' / 'download' / f'{name}.metadata'
    return meta.read_text().split('\n')[0].strip() if meta.is_file() else None


def model_identity(name, patterns, cache_file):
    """Repo id, pinned revision (configs/model-sources.json), and sha256 of the checkpoint files."""
    src = common.model_source(name)
    d = Path(src['local_dir'])
    files = {}
    for pattern in patterns:
        for f in sorted(d.glob(pattern)):
            files[f.name] = dict(size=f.stat().st_size, sha256=cached_sha256(f, cache_file),
                                 download_revision=download_revision(d, f.name))
    if not files:
        raise FileNotFoundError(f'no checkpoint files {patterns} in {d}')
    revs = {v['download_revision'] for v in files.values() if v['download_revision']}
    match = (revs == {src['revision']}) if revs else None
    if match is False:
        raise RuntimeError(f'{name}: local files come from revision(s) {sorted(revs)}, pinned {src["revision"]}')
    return dict(repo_id=src['repo_id'], revision=src['revision'], local_dir=str(d), files=files,
                download_revision_matches_pin=match)


def code_identity():
    def git(*args):
        r = subprocess.run(['git', '-C', str(common.ROOT), *args], capture_output=True, text=True)
        return r.stdout.strip()
    files = ('scripts/draft_start_collect.py', 'scripts/ov_t_draftability.py', 'scripts/levers.py',
             'scripts/common.py', 'scripts/vd_v1_fullset.py', 'scripts/grl_data.py',
             'third_party/dflash/dflash/model.py')
    return dict(commit=git('rev-parse', 'HEAD'),
                files={f: dict(sha256=file_sha256(common.ROOT / f),
                               git_status=git('status', '--porcelain', '--', f) or 'clean') for f in files},
                vendored_dflash_revision=common.vendor_revision())


def environment():
    import platform
    import transformers
    env = dict(host=socket.gethostname(), python=platform.python_version(), executable=sys.executable,
               conda_env=os.environ.get('CONDA_DEFAULT_ENV'), torch=torch.__version__, cuda=torch.version.cuda,
               cudnn=torch.backends.cudnn.version(), transformers=transformers.__version__)
    if torch.cuda.is_available():
        env['gpu'] = torch.cuda.get_device_name(0)
        env['gpu_total_gib'] = round(torch.cuda.get_device_properties(0).total_memory / 2 ** 30, 2)
    for key, args in (('nvidia_smi_gpu', ['--query-gpu=name,driver_version,memory.total,memory.used',
                                          '--format=csv,noheader']),
                      ('nvidia_smi_processes_at_start', ['--query-compute-apps=pid,process_name,used_memory',
                                                         '--format=csv,noheader'])):
        try:
            r = subprocess.run(['nvidia-smi', *args], capture_output=True, text=True, timeout=30)
            env[key] = r.stdout.strip().splitlines()
        except Exception as e:  # no nvidia-smi
            env[key] = f'unavailable: {e}'
    if isinstance(env.get('nvidia_smi_gpu'), list) and env['nvidia_smi_gpu']:
        env['driver'] = env['nvidia_smi_gpu'][0].split(',')[1].strip()
    return env


class RunManifest:
    """results/draft-start-v1/run-manifest-<stage>-<set>.json; an earlier run of the same file goes to previous_runs."""

    def __init__(self, stage, set_name, results_dir, settings):
        self.path = Path(results_dir) / f'run-manifest-{stage}-{set_name}.json'
        previous = []
        if self.path.is_file():
            old = json.loads(self.path.read_text())
            previous = old.pop('previous_runs', []) + [old]
        self.t0 = time.time()
        self.m = dict(experiment_id=EXPERIMENT, stage=stage, plan_stages='0 (smoke) and 1 (main)', set=set_name,
                      status='running', failure_reason=None, started=stamp(), ended=None, duration_seconds=None,
                      command=[sys.executable] + sys.argv, settings=settings, previous_runs=previous)
        self.write()

    def update(self, **kw):
        self.m.update(kw)
        self.write()

    def write(self):
        common.write_json(self.path, self.m)

    def finish(self, status, reason=None, **kw):
        self.m.update(status=status, failure_reason=reason, ended=stamp(),
                      duration_seconds=round(time.time() - self.t0, 1), **kw)
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            self.m['peak_memory_gib'] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 3)
        self.write()


def base_settings(a, root, stage):
    prompts = Path(root) / 'prompts.jsonl'
    pm = Path(root) / 'prompt-manifest.json'
    return dict(data_root=str(root), prompt_file=str(prompts), prompt_file_sha256=file_sha256(prompts),
                prompt_manifest_sha256=file_sha256(pm) if pm.is_file() else None,
                seed=json.loads(pm.read_text()).get('seed') if pm.is_file() else None,
                cap=CAP, stop_ids=list(STOP_IDS), mask_id=MASK_ID, block_size=BLOCK, temperature=0.0,
                thinking='off (prompts carry the chat template with enable_thinking False)',
                position_convention=POSITION_CONVENTION, terminal_convention=TERMINAL_CONVENTION,
                candidate_offsets='not used in this stage (collection only)', stage_detail=stage)


def load_run_models(manifest, root):
    """Target and drafter as the 3090 full-set strict runs load them (vd_v1_fullset.load_models: vendored
    dflash.model.DFlashDraftModel, sdpa, bfloat16, cuda:0). Records their identity in the manifest."""
    import vd_v1_fullset as F
    cache_file = Path(root) / 'checkpoint-sha256-cache.json'
    log('hashing checkpoint files (cached by path, size and mtime)')
    identity = dict(
        target=model_identity(TARGET_NAME, ('*.safetensors', 'model.safetensors.index.json', 'config.json',
                                            'generation_config.json'), cache_file),
        drafter=model_identity(DRAFTER_NAME, ('model.safetensors', 'config.json'), cache_file),
        tokenizer=dict(path=str(common.BASE), files={n: file_sha256(common.BASE / n) for n in
                                                     ('tokenizer.json', 'tokenizer_config.json', 'vocab.json',
                                                      'merges.txt') if (common.BASE / n).is_file()},
                       chat_template='tokenizer_config.json chat_template (hash above); prompts are pre-tokenized'))
    manifest.update(models=identity, code=code_identity(), environment=environment())
    log('loading target and drafter (vd_v1_fullset.load_models)')
    target, drafter = F.load_models()
    target.requires_grad_(False)
    drafter.requires_grad_(False)
    meta = levers.draft_meta(drafter)
    if meta['block'] != BLOCK or meta['mask'] != MASK_ID:
        raise RuntimeError(f'drafter constants {meta} differ from block {BLOCK} mask {MASK_ID}')
    manifest.update(runtime=dict(
        loader='vd_v1_fullset.load_models (vendored dflash.model.DFlashDraftModel; drafter frozen, original weights)',
        target_attention=target.config._attn_implementation, drafter_attention=drafter.config._attn_implementation,
        target_dtype=str(next(target.parameters()).dtype), drafter_dtype=str(next(drafter.parameters()).dtype),
        device=str(target.device), taps=meta['taps'], block_size=meta['block'], mask_id=meta['mask']))
    return target, drafter, meta


def cmd_generate(a):
    root = Path(a.data_root)
    ar_check = a.ar_check if a.ar_check is not None else a.set == 'smoke'
    prompts = load_prompts(root, a.set)
    by_id = {p['id']: p for p in prompts}
    out_path = root / f'responses-{a.set}.jsonl'
    settings = dict(base_settings(a, root, 'strict greedy DFlash with per-round records'), ar_check=ar_check,
                    ar_decoder='HF generate (do_sample False, num_beams 1, same cap and stop ids)' if ar_check else None,
                    output_file=str(out_path),
                    seconds_note='per-prompt seconds are informational only; this is not a speed measurement')
    manifest = RunManifest('generate', a.set, a.results_dir, settings)
    try:
        done = read_done(out_path, by_id, CAP, STOP_IDS)
        todo = [p for p in prompts if p['id'] not in done]
        if a.limit is not None:
            todo = todo[:a.limit]
        log(f'generate {a.set}: {len(prompts)} prompts, {len(done)} done, {len(todo)} to do, ar_check={ar_check}')
        target, drafter, meta = load_run_models(manifest, root)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        for k, p in enumerate(todo, 1):
            rec = generate_record(target, drafter, p, cap=CAP, stop_ids=STOP_IDS, ar_check=ar_check)
            with open(out_path, 'a') as f:
                f.write(json.dumps(rec) + '\n')
                f.flush()
                os.fsync(f.fileno())
            msg = (f"[{k}/{len(todo)}] {p['id']} ({p['source']}) P={rec['prompt_tokens']} L={rec['output_tokens']} "
                   f"rounds={rec['rounds']} tok/round={sum(rec['acceptance_lengths']) / rec['rounds']:.2f} "
                   f"{'eos' if rec['ended'] else 'cap'} {rec['seconds']:.1f}s")
            if ar_check:
                msg += f" ar_equal={rec['ar_equal']} first_div={rec['ar_first_divergence']}"
            log(msg)
        all_done = read_done(out_path, by_id, CAP, STOP_IDS, repair=False)
        manifest.finish('completed' if len(all_done) == len(prompts) else 'partial',
                        outputs={out_path.name: dict(path=str(out_path), rows=len(all_done),
                                                     sha256=file_sha256(out_path))})
        log(f'done: {len(all_done)}/{len(prompts)} records in {out_path}')
    except BaseException as e:
        manifest.finish('failed', reason=f'{type(e).__name__}: {e}')
        raise
    return 0


# ---------------------------------------------------------------------------
# table: drafter proposals at every response anchor
# ---------------------------------------------------------------------------

class ScoredHead:
    """lm_head wrapper for ov_t_draftability.propose: returns the same logits (so propose takes the same argmax) and
    keeps the softmax probability of the argmax token (float32, rows in small steps to save memory)."""

    def __init__(self, lm_head, rows_per_step=16):
        self.lm_head, self.rows = lm_head, rows_per_step
        self.p1 = None

    def __call__(self, h):
        logits = self.lm_head(h)
        parts = []
        for r0 in range(0, logits.shape[0], self.rows):
            x = logits[r0:r0 + self.rows].float()
            parts.append(torch.exp(x.max(-1).values - torch.logsumexp(x, -1)))
        self.p1 = torch.cat(parts) if parts else logits.new_zeros(logits.shape[:-1], dtype=torch.float32)
        return logits


@torch.no_grad()
def text_forward(target, ids, taps):
    """One target forward over a full text: (tapped features (1, S, taps*H), final normed hidden states (S, H)).
    The final state is last_hidden_state (after the final norm); lm_head on it gives the model logits."""
    base = levers.base_of(target)
    out = base.model(ids[None], use_cache=False, output_hidden_states=True)
    feats = levers.features_from_hidden(out.hidden_states, taps)
    return feats, out.last_hidden_state[0]


@torch.no_grad()
def text_table(target, draft, meta, prompt_ids, resp_ids, chunk=128):
    """Per-anchor rows of one text (anchor a in [0, L-1], absolute position P+a).

    proposals (L, block-1): drafter argmax for positions a+1 .. a+block-1, context visible only at positions < P+a.
    draft_p1 (L, block-1): softmax probability of each proposal. target_gap (L,): target top-1 minus top-2 logit at
    position P+a (the logits that predict x[a+1]). target_agree (L,): target argmax at P+a equals x[a+1] (False at
    a = L-1). Anchors run in chunks of `chunk` rows that share the text's context keys and values.
    """
    base = levers.base_of(target)
    device = next(base.parameters()).device
    P, L = len(prompt_ids), len(resp_ids)
    ids = torch.tensor(list(prompt_ids) + list(resp_ids), dtype=torch.long, device=device)
    S = P + L
    feats, last = text_forward(target, ids, meta['taps'])
    logits = base.lm_head(last[P:S])
    top2 = logits.topk(2, dim=-1).values.float()
    gap = (top2[:, 0] - top2[:, 1]) if logits.shape[-1] > 1 else torch.zeros(L, device=device)
    arg = logits.argmax(-1)
    agree = torch.zeros(L, dtype=torch.bool, device=device)
    agree[:L - 1] = arg[:L - 1] == ids[P + 1:S]
    del logits, last
    kv = OVT.context_kv(draft, feats, S)
    del feats
    positions = torch.arange(S, device=device)
    props, p1 = [], []
    for c0 in range(0, L, chunk):
        anchors = torch.arange(c0, min(L, c0 + chunk), device=device)
        starts = P + anchors
        R = anchors.numel()
        kv_rows = [(k.expand(R, -1, -1, -1), v.expand(R, -1, -1, -1)) for k, v in kv]
        head = ScoredHead(base.lm_head)
        q = OVT.propose(draft, head, base.model.embed_tokens, kv_rows, ids[starts], starts,
                        positions[None] < starts[:, None], meta['block'], meta['mask'])
        props.append(q.cpu())
        p1.append(head.p1.cpu())
    return dict(proposals=torch.cat(props).numpy().astype(np.int32),
                draft_p1=torch.cat(p1).numpy().astype(np.float16),
                target_gap=gap.cpu().numpy().astype(np.float16),
                target_agree=agree.cpu().numpy().astype(bool))


def assemble_table(text_ids, responses, ended, tabs, block, mask_id):
    """The table-<set>.npz arrays (the format the oracle analyzer reads)."""
    lengths = [len(r) for r in responses]
    offsets = np.zeros(len(responses) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(lengths)
    width = block - 1
    return dict(
        text_ids=np.array([str(t) for t in text_ids], dtype=str),
        resp_offsets=offsets,
        resp_tokens=(np.concatenate([np.asarray(r, dtype=np.int32) for r in responses])
                     if responses else np.zeros(0, np.int32)),
        ended=np.asarray(ended, dtype=bool),
        proposals=np.concatenate([t['proposals'] for t in tabs]) if tabs else np.zeros((0, width), np.int32),
        draft_p1=np.concatenate([t['draft_p1'] for t in tabs]) if tabs else np.zeros((0, width), np.float16),
        target_gap=np.concatenate([t['target_gap'] for t in tabs]) if tabs else np.zeros(0, np.float16),
        target_agree=np.concatenate([t['target_agree'] for t in tabs]) if tabs else np.zeros(0, bool),
        block_size=np.int64(block), mask_id=np.int64(mask_id))


def save_npz(path, arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + '.tmp.npz')
    np.savez(tmp, **arrays)
    tmp.replace(path)


def load_responses(root, set_name, prompts):
    path = Path(root) / f'responses-{set_name}.jsonl'
    if not path.is_file():
        raise SystemExit(f'{path} does not exist: run generate --set {set_name} first')
    recs = read_jsonl(path)
    by_id = {p['id']: p for p in prompts}
    seen = set()
    for r in recs:
        p = by_id.get(r['id'])
        if p is None or p['input_hash'] != r['input_hash']:
            raise SystemExit(f"{path}: record {r['id']} does not match the prompt file")
        if r['id'] in seen:
            raise SystemExit(f"{path}: record {r['id']} occurs two times")
        seen.add(r['id'])
    missing = [p['id'] for p in prompts if p['id'] not in seen]
    if missing:
        raise SystemExit(f'{path}: {len(missing)} prompts have no response yet (run generate first): {missing[:3]}')
    return path, recs


def cmd_table(a):
    root = Path(a.data_root)
    prompts = load_prompts(root, a.set)
    by_id = {p['id']: p for p in prompts}
    resp_path, recs = load_responses(root, a.set, prompts)
    npz_path, json_path = root / f'table-{a.set}.npz', root / f'table-{a.set}.json'
    settings = dict(base_settings(a, root, 'per-anchor proposal table from one full-text target forward'),
                    anchor_chunk=a.anchor_chunk, responses_file=str(resp_path),
                    responses_sha256=file_sha256(resp_path),
                    visibility='anchor a of a text: drafter context = target features of absolute positions < P+a',
                    features='one target forward over prompt + response (causal), tapped layers of the drafter')
    manifest = RunManifest('table', a.set, a.results_dir, settings)
    try:
        target, drafter, meta = load_run_models(manifest, root)
        tabs, texts = [], []
        t_all = time.perf_counter()
        for k, r in enumerate(recs, 1):
            p = by_id[r['id']]
            sync(target.device)
            t0 = time.perf_counter()
            tab = text_table(target, drafter, meta, p['input_ids'], r['output_ids'], chunk=a.anchor_chunk)
            sync(target.device)
            sec = time.perf_counter() - t0
            tabs.append(tab)
            L = len(r['output_ids'])
            agree = int(tab['target_agree'][:L - 1].sum())
            texts.append(dict(id=r['id'], set=p['set'], split=p['split'], domain=p['domain'], source=p['source'],
                              P=len(p['input_ids']), L=L, ended=bool(r['ended']), cap_hit=bool(r['cap_hit']),
                              input_hash=p['input_hash'], response_sha256=ids_hash(r['output_ids']),
                              teacher_forced_agree=agree, teacher_forced_positions=max(L - 1, 0),
                              collection_seconds=round(sec, 4)))
            log(f"[{k}/{len(recs)}] {r['id']} P={len(p['input_ids'])} L={L} anchors={L} "
                f"teacher-forced agree {agree}/{max(L - 1, 0)} {sec:.2f}s")
        arrays = assemble_table([r['id'] for r in recs], [r['output_ids'] for r in recs], [r['ended'] for r in recs],
                                tabs, meta['block'], meta['mask'])
        save_npz(npz_path, arrays)
        offsets = arrays['resp_offsets']
        for t, row in enumerate(texts):
            row['row_offset'] = int(offsets[t])
        sidecar = dict(
            experiment_id=EXPERIMENT, kind='draft-start-v1 proposal table', set=a.set, created=stamp(),
            npz=str(npz_path), npz_sha256=file_sha256(npz_path),
            arrays=dict(
                text_ids='(T,) prompt ids, same order as the responses file',
                resp_offsets='(T+1,) int64; response tokens of text t = resp_tokens[resp_offsets[t]:resp_offsets[t+1]];'
                             ' row resp_offsets[t] + a of the per-anchor arrays = anchor a of text t',
                resp_tokens='(sum L,) int32', ended='(T,) bool: the response ends with a stop id',
                proposals='(sum L, block-1) int32: drafter argmax for positions a+1 .. a+block-1',
                draft_p1='(sum L, block-1) float16: softmax probability of each proposal',
                target_gap='(sum L,) float16: target top-1 minus top-2 logit at position a (predicts x[a+1])',
                target_agree='(sum L,) bool: target argmax at a equals x[a+1] (False at a = L-1)',
                block_size='int scalar', mask_id='int scalar'),
            block_size=meta['block'], mask_id=meta['mask'], taps=meta['taps'], cap=CAP, stop_ids=list(STOP_IDS),
            position_convention=POSITION_CONVENTION, terminal_convention=TERMINAL_CONVENTION,
            visibility=settings['visibility'], replay_provenance=settings['features'],
            prompt_file_sha256=settings['prompt_file_sha256'], responses_sha256=settings['responses_sha256'],
            anchor_chunk=a.anchor_chunk, collection_seconds=round(time.perf_counter() - t_all, 2),
            collection_cost_note='research cost of the offline table, not an inference cost',
            run_manifest=str(manifest.path), texts=texts)
        common.write_json(json_path, sidecar)
        manifest.finish('completed', outputs={npz_path.name: dict(path=str(npz_path), sha256=sidecar['npz_sha256'],
                                                                  rows=int(offsets[-1]), texts=len(texts)),
                                              json_path.name: dict(path=str(json_path),
                                                                   sha256=file_sha256(json_path))})
        log(f'wrote {npz_path} ({int(offsets[-1])} anchor rows, {len(texts)} texts) and {json_path.name}')
    except BaseException as e:
        manifest.finish('failed', reason=f'{type(e).__name__}: {e}')
        raise
    return 0


# ---------------------------------------------------------------------------
# parity (CPU, saved files only)
# ---------------------------------------------------------------------------

def match_len(q, resp, s):
    """Matched prefix length of proposals q (for positions s+1, s+2, ...) against the known response tokens."""
    L = len(resp)
    avail = max(0, min(len(q), L - 1 - s))
    m = 0
    while m < avail and int(q[m]) == int(resp[s + 1 + m]):
        m += 1
    return m


def normal_schedule(props, resp, ended):
    """Normal DFlash rounds replayed from a proposal table (offset 0). Returns (round starts, matched counts)."""
    L = len(resp)
    N = L - 1 if ended else L
    i, starts, matched = 0, [], []
    while i < N:
        m = match_len(props[i], resp, i)
        starts.append(i)
        matched.append(m)
        i += m + 1
    return starts, matched


def _summary(rows):
    rr = sum(x['replay_rounds'] for x in rows)
    real = sum(x['real_rounds'] for x in rows)
    rc = sum(x['replay_committed'] for x in rows)
    realc = sum(x['real_committed'] for x in rows)
    length = sum(x['L'] for x in rows)
    tpr_replay = rc / rr if rr else None
    tpr_real = realc / real if real else None
    return dict(texts=len(rows), rounds_equal=sum(x['replay_rounds'] == x['real_rounds'] for x in rows),
                rounds_sequence_equal=sum(x['accepted_equal'] for x in rows),
                texts_with_real_round_at_terminal=sum(x['real_rounds_at_terminal'] > 0 for x in rows),
                replay_rounds=rr, real_rounds=real, rounds_ratio=(rr / real) if real else None,
                tokens_per_round_replay=tpr_replay, tokens_per_round_real=tpr_real,
                tokens_per_round_ratio=(tpr_replay / tpr_real) if tpr_replay and tpr_real else None,
                length_per_round_ratio=((length / rr) / (length / real)) if rr and real and length else None)


def _dist(values):
    if not values:
        return None
    v = np.asarray(values, dtype=float)
    return dict(n=len(values), min=float(v.min()), p25=float(np.percentile(v, 25)), median=float(np.median(v)),
                p75=float(np.percentile(v, 75)), max=float(v.max()), mean=round(float(v.mean()), 3))


def parity_report(recs, table, tolerance=PARITY_TOLERANCE):
    """Parity of the proposal table with the real decoder records. `table`: dict of the npz arrays."""
    text_ids = [str(t) for t in table['text_ids']]
    if text_ids != [r['id'] for r in recs]:
        raise SystemExit('table text order differs from the responses file')
    off = np.asarray(table['resp_offsets'])
    resp_all = np.asarray(table['resp_tokens'])
    props_all = np.asarray(table['proposals'])
    agree_all = np.asarray(table['target_agree'])
    rows, by_domain = [], {}
    b_tokens = b_equal_tokens = b_rounds = b_full = b_prefix_equal = b_draft_vs_real = b_draft_vs_real_n = 0
    tf_pos = tf_agree = 0
    cache_bad = 0
    ar_rows = []
    for t, r in enumerate(recs):
        resp = resp_all[off[t]:off[t + 1]].tolist()
        if resp != list(r['output_ids']):
            raise SystemExit(f"{r['id']}: table response tokens differ from the responses file")
        if bool(table['ended'][t]) != bool(r['ended']):
            raise SystemExit(f"{r['id']}: ended flag differs")
        props = props_all[off[t]:off[t + 1]]
        L = len(resp)
        _, matched = normal_schedule(props, resp, r['ended'])
        real_acc = list(r['acceptance_lengths'])
        real_m = [x - 1 for x in real_acc]
        # Sequence equality: every round equal, except that the real last round may count drafts past the output.
        seq_equal = (len(matched) == len(real_m) and matched[:-1] == real_m[:-1]
                     and (not matched or matched[-1] <= real_m[-1]))
        # Extra terminal work of the real decoder: a round at a state >= N (only when x[0] is already a stop id;
        # the vendored loop checks the stop ids after a round, not before the first one).
        N = L - 1 if r['ended'] else L
        extra = sum(s >= N for s in r['round_starts'])
        row = dict(id=r['id'], domain=r['domain'], split=r['split'], L=L, ended=bool(r['ended']),
                   cap_hit=bool(r['cap_hit']), replay_rounds=len(matched), real_rounds=len(real_acc),
                   replay_committed=sum(m + 1 for m in matched), real_committed=sum(real_acc),
                   accepted_equal=bool(seq_equal), real_rounds_at_terminal=int(extra))
        # (b) proposals at the real round starts against the recorded drafts.
        agree_tokens = full = prefix_equal = 0
        for k, s in enumerate(r['round_starts']):
            q = [int(x) for x in props[s]]
            d = [int(x) for x in r['drafts'][k]]
            same = sum(x == y for x, y in zip(q, d))
            agree_tokens += same
            full += same == len(d)
            mq, md = match_len(q, resp, s), match_len(d, resp, s)
            prefix_equal += mq == md
            b_draft_vs_real += md == real_m[k]
            b_draft_vs_real_n += 1
            b_tokens += len(d)
        b_equal_tokens += agree_tokens
        b_rounds += len(r['round_starts'])
        b_full += full
        b_prefix_equal += prefix_equal
        row.update(draft_token_agreement=agree_tokens / max(1, len(r['round_starts']) * (props.shape[1] or 1)),
                   draft_full_block_equal=full)
        # (d) teacher-forced target agreement over a < L-1.
        tf = agree_all[off[t]:off[t + 1]][:max(L - 1, 0)]
        tf_pos += len(tf)
        tf_agree += int(tf.sum())
        bad = np.flatnonzero(~tf)
        row['teacher_forced_first_disagreement'] = int(bad[0]) if bad.size else None
        # cache records (plan stage 0): target cache = P + next start, drafter cache = P + start.
        P = r['prompt_tokens']
        for k, s in enumerate(r['round_starts']):
            if (r.get('target_cache') and r['target_cache'][k] != P + s + real_acc[k]) or \
                    (r.get('draft_cache') and r['draft_cache'][k] != P + s):
                cache_bad += 1
        # (c) AR identity.
        if r.get('ar_output_ids') is not None:
            div = first_divergence(list(r['output_ids']), list(r['ar_output_ids']))
            ar_rows.append(dict(id=r['id'], equal=div is None, first_divergence=div, L=L,
                                ar_L=len(r['ar_output_ids'])))
        rows.append(row)
        by_domain.setdefault(r['domain'], []).append(row)
    pooled = _summary(rows)
    passed = (pooled['tokens_per_round_ratio'] is not None and pooled['rounds_ratio'] is not None
              and abs(pooled['tokens_per_round_ratio'] - 1) <= tolerance and abs(pooled['rounds_ratio'] - 1) <= tolerance)
    lengths = [x['L'] for x in rows]
    return dict(
        a_normal_schedule=dict(
            rule=f'pass if |pooled tokens/round ratio - 1| <= {tolerance} and |rounds ratio - 1| <= {tolerance} '
                 '(replay / real; the ov_t --check-fullset rule)',
            passed=bool(passed), pooled=pooled, per_domain={d: _summary(v) for d, v in sorted(by_domain.items())},
            note='real tokens/round = sum(acceptance_lengths) / rounds; the real last round can count drafts past '
                 'the stop id or the cap, the replay can not (known positions only). texts_with_real_round_at_terminal'
                 ': the response is only a stop id; the real decoder still runs one round (extra terminal work, '
                 'plan section 6), the replay runs none. These rounds are in the real numbers.'),
        b_drafts_at_real_starts=dict(
            rounds=b_rounds, token_agreement=(b_equal_tokens / b_tokens) if b_tokens else None,
            full_block_equal_rate=(b_full / b_rounds) if b_rounds else None,
            matched_prefix_equal_rate=(b_prefix_equal / b_rounds) if b_rounds else None,
            real_draft_prefix_equals_real_acceptance_rate=(b_draft_vs_real / b_draft_vs_real_n)
            if b_draft_vs_real_n else None,
            note='matched prefix = drafts that equal the known response tokens (positions <= L-1), for the table '
                 'proposal and for the recorded real draft'),
        c_ar_identity=dict(texts_with_ar=len(ar_rows), equal=sum(x['equal'] for x in ar_rows),
                           decoder='HF generate greedy (see the generate run manifest)', per_text=ar_rows),
        d_teacher_forced=dict(positions=tf_pos, agree=tf_agree, rate=(tf_agree / tf_pos) if tf_pos else None,
                              texts_all_agree=sum(x['teacher_forced_first_disagreement'] is None for x in rows),
                              note='target argmax of one full-text forward at position a equals x[a+1], a < L-1'),
        e_coverage=dict(texts=len(rows), ended=sum(x['ended'] for x in rows), cap_hit=sum(x['cap_hit'] for x in rows),
                        output_length=_dist(lengths),
                        per_domain={d: dict(texts=len(v), ended=sum(x['ended'] for x in v),
                                            cap_hit=sum(x['cap_hit'] for x in v), output_length=_dist([x['L'] for x in v]))
                                    for d, v in sorted(by_domain.items())},
                        cache_record_mismatches=cache_bad),
        per_text=rows)


def cmd_parity(a):
    root = Path(a.data_root)
    prompts = load_prompts(root, a.set)
    resp_path, recs = load_responses(root, a.set, prompts)
    npz_path = root / f'table-{a.set}.npz'
    with np.load(npz_path) as z:
        table = {k: z[k] for k in z.files}
    rep = parity_report(recs, table)
    out = Path(a.results_dir) / f'parity-{a.set}.json'
    report = dict(experiment_id=EXPERIMENT, kind='draft-start-v1 stage 0/1 parity', set=a.set, generated=stamp(),
                  inputs=dict(responses=str(resp_path), responses_sha256=file_sha256(resp_path), table=str(npz_path),
                              table_sha256=file_sha256(npz_path)), **rep)
    common.write_json(out, report)
    p = rep['a_normal_schedule']['pooled']
    b = rep['b_drafts_at_real_starts']
    log(f"parity {a.set}: rounds equal {p['rounds_equal']}/{p['texts']}, tokens/round replay "
        f"{p['tokens_per_round_replay']:.4f} real {p['tokens_per_round_real']:.4f} ratio "
        f"{p['tokens_per_round_ratio']:.4f}, rounds ratio {p['rounds_ratio']:.4f} -> "
        f"{'PASS' if rep['a_normal_schedule']['passed'] else 'FAIL'} (1 %)")
    log(f"drafts at real starts: token agreement {b['token_agreement']}, full block {b['full_block_equal_rate']}, "
        f"matched prefix equal {b['matched_prefix_equal_rate']}")
    c, d, e = rep['c_ar_identity'], rep['d_teacher_forced'], rep['e_coverage']
    log(f"AR identity {c['equal']}/{c['texts_with_ar']}; teacher-forced agreement {d['rate']}; "
        f"eos {e['ended']}, cap {e['cap_hit']}; wrote {out}")
    return 0 if rep['a_normal_schedule']['passed'] else 4


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = p.add_subparsers(dest='cmd', required=True)
    q = sub.add_parser('prepare', help='write prompts.jsonl and prompt-manifest.json (CPU)')
    q.add_argument('--out', default=str(DATA_ROOT))
    q.add_argument('--grl-train', default=str(DEFAULT_SOURCES['grl_train']))
    q.add_argument('--grl-dev', default=str(DEFAULT_SOURCES['grl_dev']))
    q.add_argument('--dev-official', default=str(DEFAULT_SOURCES['dev_official']))
    q.add_argument('--dflash10', default=str(DEFAULT_SOURCES['dflash10']))
    q.add_argument('--seed', type=int, default=SEED)
    q.add_argument('--max-prompt-tokens', type=int, default=MAX_PROMPT_TOKENS)
    q.add_argument('--force', action='store_true', help='replace a prompts.jsonl with other content')
    q.add_argument('--chat-any-language', action='store_true',
                   help='do not apply the English rule to the chat source (default: English only)')
    for name, helptext in (('generate', 'strict DFlash with per-round records (GPU)'),
                           ('table', 'per-anchor proposal table (GPU)'), ('parity', 'parity report (CPU)')):
        q = sub.add_parser(name, help=helptext)
        q.add_argument('--set', choices=SETS, required=True)
        q.add_argument('--data-root', default=str(DATA_ROOT))
        q.add_argument('--results-dir', default=str(RESULTS))
        if name == 'generate':
            q.add_argument('--ar-check', action=argparse.BooleanOptionalAction, default=None,
                           help='also run plain target greedy decoding (default: on for smoke, off for main)')
            q.add_argument('--limit', type=int, help='at most this many new prompts')
        if name == 'table':
            q.add_argument('--anchor-chunk', type=int, default=128, help='anchors per drafter call')
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    return dict(prepare=cmd_prepare, generate=cmd_generate, table=cmd_table, parity=cmd_parity)[a.cmd](a)


if __name__ == '__main__':
    sys.exit(main())
