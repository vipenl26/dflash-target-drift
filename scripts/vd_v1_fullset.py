"""vd-v1 full-set correctness run: every prompt of four official sets under each admission arm.

The script loads the target and the DFlash drafter once. For each prompt it runs
every arm in the given order (prompt-major), so partial results stay paired.
Each arm calls the pinned official decoder with an admission hook
(admission.generate_with_admission). The strict arm uses the hook too: its
config disables admission, so it equals the official decoder.

Prompts: all lines of the DFlash cache file of each set (no shuffle), first turn
only, built with the official chat template (enable_thinking False). The
input_hash is the hash that run_dflash_baseline.py records.

Output: one JSONL file per (arm, set, shard),
<output-dir>/<arm>/<set>.shard<K>of<N>.jsonl, one line per prompt (RECORD_KEYS).
Prompt i belongs to shard i % N. The script flushes each line. On start it reads
the shard files and skips the (arm, set, index) lines that exist; it drops a
truncated last line and runs that prompt again. <output-dir>/manifest.json holds
the settings; a manifest with different settings stops the run.

Judge arms (vd-v1 D3): an arm whose config has a sibling configs/vd-v1/<arm>.spec.json
gets that judge (admission.judge_from_spec) and token_class=admission.token_class_fn(tokenizer),
the same token classes as the D1 features that trained the judges. The records of a judge
arm also have "scored" (per round with a scored candidate: start and the candidates with t,
gap, omega, score, admit) and "judge" (calls, seconds of the judge's own time; wall time on a
shared GPU, for information only). Arms without a spec file write the same records as before.

--identity-dir DIR --identity-arms A ... (D3 smoke): after the run, the outputs of these arms
must equal the outputs of the same arm in DIR (matched by set, index and input hash), else
exit code 4. It shows that the numerics did not change since the run in DIR.

This run measures correctness and rounds, not speed: no warm-up, no AR pass.
The "seconds" field is wall time for information only.

Overnight 2026-10-29 options (all optional; without them the run is as before):
--target-adapter DIR      a PEFT LoRA adapter, merged into the BF16 target in memory (safe_merge), as
                          run_dflash_baseline.py --adapter does.
--target-checkpoint DIR   a full target checkpoint (HF directory) instead of the pinned Qwen3-4B. The
                          tokenizer stays the pinned one, so the prompts and input hashes do not change.
--drafter-checkpoint DIR  a trained drafter directory (config.json and model.safetensors) instead of the
                          pinned drafter.
--arm-labels L ...        one output arm folder per --arms entry. The records of arm i go to
                          <output-dir>/<L_i>/<set>.shard<K>of<N>.jsonl with "arm" = L_i and "rule" = the
                          config name. Each label folder gets its own manifest.json (with the model
                          overrides), so different models can share one --output-dir. With labels,
                          --identity-arms names rules: the label folder is compared with
                          <identity-dir>/<rule>.

DSpark drafter (2026-11-28, results/dspark-g4-3090; all optional, without them the run is as before):
--drafter-kind dspark     the official DSpark drafter (deepseek-ai/dspark_qwen3_4b_block7) in place of the DFlash
                          drafter. The script loads the target (with --target-adapter merged as before), then the
                          DSpark drafter with the embedding and lm_head of that target
                          (dspark_model.load_dspark_shared; checked bit for bit). The decoder is
                          dspark_speculation.dspark_generate (the official DFlash loop with DSpark proposals; the
                          same hook and record contract). A round verifies the current token + 7 drafts, so the
                          block size is 8. --drafter-checkpoint names the DSpark directory (default: the official
                          checkpoint, configs/model-sources.json 'dspark_qwen3_4b_block7'). The manifest records
                          settings.drafter_kind 'dspark', settings.block_size 8, models.drafter (the DSpark repo and
                          revision) and dspark_drafter (path, sha256 of model.safetensors, source). A resume with
                          the other drafter kind thus stops (ManifestMismatch). --drafter-kind dflash (the default)
                          writes the same manifest as before (no new key).
--identity-max-mismatches N  the identity check (--identity-dir) accepts up to N outputs that differ (default 0, as
                          before). A missing output still stops. For the DSpark smoke against the DFlash records:
                          the verify width differs (8 against 16), thus the BF16 rounding differs, and long greedy
                          outputs can differ at a near-tie of the two best target tokens (28 Nov smoke: 7 of 8
                          differ, all near-ties; scripts/dspark_near_tie_check.py checks this).
"""
import common
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import random
import socket
import statistics
import sys
import time

sys.path.insert(0, str(common.ROOT / 'third_party/dflash'))
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('HF_DATASETS_OFFLINE', '1')

import numpy as np
import torch

import admission as ADM

DEFAULT_DATASETS = ('gsm8k', 'math500', 'humaneval', 'mbpp')
DEFAULT_ARMS = ('strict', 'delta-2-k1-m2-ledger', 'delta-4-k1-m2-ledger', 'delta-1-k0')
ARM_DIR = 'configs/vd-v1'
REFERENCE_DIR = 'results/dflash-baseline-praj'
BLOCK_SIZE = 16
ATTENTION = 'sdpa'  # run_dflash_baseline.py patches official._get_transformers_attn_impl to return this
PROGRESS_EVERY = 25
RECORD_KEYS = ('dataset', 'index', 'arm', 'input_hash', 'input_tokens', 'output_ids', 'output_tokens', 'completed',
               'acceptance_lengths', 'rounds', 'admission', 'admissions', 'seconds')
JUDGE_RECORD_KEYS = ('scored', 'judge')  # added after RECORD_KEYS in the records of judge arms only
# A resumed run must agree with the manifest on these keys ('judges' exists only when an arm has a judge).
MANIFEST_KEYS = ('settings', 'arms', 'datasets', 'models', 'vendor_revision', 'versions', 'gpu', 'judges')
TOKEN_CLASS = 'admission.token_class_fn(tokenizer)'
EXIT_IDENTITY = 4
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))


# Manifest keys of the overnight options (absent in older manifests, so older runs still resume).
MANIFEST_KEYS = MANIFEST_KEYS + ('arm_labels', 'target_override', 'drafter_override')
# DSpark drafter (2026-11-28): present only with --drafter-kind dspark, so DFlash manifests stay as before.
MANIFEST_KEYS = MANIFEST_KEYS + ('dspark_drafter',)
DRAFTER_KINDS = ('dflash', 'dspark')
DSPARK_SOURCE = 'dspark_qwen3_4b_block7'  # configs/model-sources.json key of the official DSpark checkpoint
DSPARK_DRAFTS = 7  # drafts per round of the released checkpoint
DSPARK_BLOCK_SIZE = DSPARK_DRAFTS + 1  # verify block: the current token + 7 drafts
DSPARK_DECODER = 'dspark_speculation.dspark_generate (official DFlash loop, DSpark proposals, + admission hook)'
DSPARK_SHARED = 'embed_tokens and lm_head of the target (dspark_model.load_dspark_shared, checked bit for bit)'


def dspark_default_dir():
    """The local directory of the official DSpark checkpoint."""
    return common.model_source(DSPARK_SOURCE)['local_dir']


def drafter_kind_of(a):
    return getattr(a, 'drafter_kind', None) or 'dflash'


def block_size_of(a):
    """The verify block size of the run: 16 for DFlash (as before), 8 for DSpark."""
    return DSPARK_BLOCK_SIZE if drafter_kind_of(a) == 'dspark' else BLOCK_SIZE


def dspark_identity(path):
    """The manifest record of a DSpark drafter directory: path, sha256 of model.safetensors, the official source."""
    source = common.model_source(DSPARK_SOURCE)
    return dict(kind='dspark', decoder=DSPARK_DECODER, drafts_per_round=DSPARK_DRAFTS, block_size=DSPARK_BLOCK_SIZE,
                shared=DSPARK_SHARED, **dir_identity(path, ('model.safetensors',)),
                source=dict(repo_id=source['repo_id'], revision=source['revision']))


class ManifestMismatch(RuntimeError):
    pass


def stamp():
    now = dt.datetime.now(dt.timezone.utc)
    return f'{now:%Y-%m-%d %H:%M:%S} UTC | {now.astimezone(IST):%H:%M:%S} IST'


def log(message):
    print(f'[{stamp()}] {message}', flush=True)


def official():
    """The pinned official benchmark module (imported on first use)."""
    from dflash import benchmark
    return benchmark


def input_hash(input_ids):
    """The hash that run_dflash_baseline.py records: sha256 of the int64 token bytes."""
    return hashlib.sha256(input_ids.cpu().numpy().tobytes()).hexdigest()


def shard_path(output_dir, arm, dataset, shard, num_shards):
    return Path(output_dir) / arm / f'{dataset}.shard{shard}of{num_shards}.jsonl'


def select_shard(prompts, shard, num_shards):
    """Prompt i (0-based line index of its set) belongs to shard i % num_shards."""
    return [p for p in prompts if p['index'] % num_shards == shard]


def load_arms(names):
    arms = {}
    for name in names:
        path = common.ROOT / ARM_DIR / f'{name}.json'
        if not path.is_file():
            raise FileNotFoundError(f'Arm config missing: {path}')
        arms[name] = ADM.AdmissionConfig.from_file(path)
    return arms


def spec_path(name):
    """configs/vd-v1/<name>.spec.json: the judge of arm <name>. An arm without this file has no judge."""
    return common.ROOT / ARM_DIR / f'{name}.spec.json'


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def repo_path(path):
    """The path relative to the repository root when it is inside it, else the absolute path."""
    path = Path(path).resolve()
    try:
        return str(path.relative_to(common.ROOT))
    except ValueError:
        return str(path)


def load_judges(arms):
    """({name: judge or None}, {name: description}) for the arms of load_arms (same order).

    An arm has a judge when configs/vd-v1/<name>.spec.json exists. Without a judge the score is 1.0. The
    fixed rules (AdmissionConfig.delta) use theta 0, which a score of 1.0 always passes; every judge config
    has another theta (D2 and D3 write the matched-count threshold). Thus an enabled config with theta != 0
    and no spec file is a missing judge (it would admit all or nothing), and it stops the run.
    The description (for the manifest and the log) has the spec, its sha256 and, for an "mlp" judge, the
    sha256 of the weights file.
    """
    judges, info = {}, {}
    for name, cfg in arms.items():
        path = spec_path(name)
        if not path.is_file():
            if cfg.enabled and cfg.theta != 0.0:
                raise FileNotFoundError(f'{name}: theta {cfg.theta:g} needs a judge, but {path} is missing')
            judges[name] = None
            continue
        spec = json.loads(path.read_text())
        judge = ADM.judge_from_spec(spec)
        d = dict(spec_file=repo_path(path), spec_sha256=file_sha256(path), type=spec.get('type', 'constant'),
                 use_hidden=bool(getattr(judge, 'use_hidden', False)), token_class=TOKEN_CLASS, spec=spec)
        weights = spec.get('weights')
        if d['type'] == 'mlp' and isinstance(weights, str):
            w = Path(weights) if Path(weights).is_absolute() else common.ROOT / weights
            d.update(weights_file=repo_path(w), weights_sha256=file_sha256(w))
        judges[name], info[name] = judge, d
    return judges, info


def make_hooks(arms, judges=None, token_class=None):
    """One AdmissionHook per arm. An arm with a judge also gets token_class.

    The D1 features that trained the judges were recorded with admission.token_class_fn(tokenizer). Without
    token_class, class_c and class_r are -1 and the judge sees other inputs than in training, so a judge arm
    without token_class stops the run. Arms without a judge get no token_class (it is used only by judges).
    """
    judges = judges or {}
    hooks = {}
    for name, cfg in arms.items():
        judge = judges.get(name)
        if judge is not None and token_class is None:
            raise ValueError(f'arm {name} has a judge but no token_class; pass {TOKEN_CLASS}')
        hooks[name] = ADM.AdmissionHook(cfg, judge=judge, token_class=token_class if judge is not None else None)
    return hooks


def read_outputs(directory, arm, dataset):
    """{index: (input_hash, output_ids)} from all shard files of one arm and set (complete lines only)."""
    out = {}
    for path in sorted((Path(directory) / arm).glob(f'{dataset}.shard*of*.jsonl')):
        data = path.read_bytes()
        for raw in data[:data.rfind(b'\n') + 1].split(b'\n')[:-1]:
            rec = json.loads(raw)
            out[rec['index']] = (rec['input_hash'], rec['output_ids'])
    return out


def identity_check(output_dir, identity_dir, arms, prompts, reference_arms=None):
    """Outputs of `arms` in output_dir against the same arm in identity_dir, for the given prompts.

    A prompt counts when both directories hold it with the prompt's input hash. Returns dict(compared,
    equal, missing (prompts without an output in one of the directories), mismatches (arm, set, index,
    first differing token, output tokens here and there)). ``reference_arms`` (optional) maps an arm of
    output_dir to its arm folder in identity_dir (default: the same name).
    """
    reference_arms = reference_arms or {}
    out = dict(compared=0, equal=0, missing=[], mismatches=[])
    for arm in arms:
        for dataset in dict.fromkeys(p['dataset'] for p in prompts):
            ours = read_outputs(output_dir, arm, dataset)
            theirs = read_outputs(identity_dir, reference_arms.get(arm, arm), dataset)
            for p in (p for p in prompts if p['dataset'] == dataset):
                a, b = ours.get(p['index']), theirs.get(p['index'])
                if a is None or b is None or a[0] != p['input_hash'] or b[0] != p['input_hash']:
                    out['missing'].append([arm, dataset, p['index']])
                    continue
                out['compared'] += 1
                if a[1] == b[1]:
                    out['equal'] += 1
                    continue
                first = next((i for i, (x, y) in enumerate(zip(a[1], b[1])) if x != y), min(len(a[1]), len(b[1])))
                out['mismatches'].append([arm, dataset, p['index'], first, len(a[1]), len(b[1])])
    return out


def identity_passes(res, max_mismatches=0):
    """identity_check result is good: something compared, no output missing, at most max_mismatches outputs differ."""
    return res['compared'] > 0 and not res['missing'] and len(res['mismatches']) <= max_mismatches


def load_turns(name):
    """First turns of all lines of the DFlash cache file of one set, and the set's identity."""
    B = official()
    B.CACHE_DIR = common.DATA / 'dflash-cache'
    path = B.CACHE_DIR / f'{name}.jsonl'
    revision = json.loads((common.DATA / 'dataset-manifest.json').read_text())[name]['revision']
    sidecar = B.CACHE_DIR / f'{name}.revision'
    # Do not download here: run_dflash_baseline.py builds the cache for the pinned revision.
    if not path.is_file():
        raise FileNotFoundError(f'DFlash cache missing: {path}')
    if not sidecar.is_file() or sidecar.read_text().strip() != revision:
        raise RuntimeError(f'DFlash cache {path} is not for the pinned revision {revision}')
    rows = B.load_and_process_dataset(name)
    multi = [i for i, row in enumerate(rows) if len(row['turns']) != 1]
    if multi:
        raise ValueError(f'{name} is not single-turn (lines {multi[:5]})')
    info = dict(revision=revision, cache_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), lines=len(rows))
    return [row['turns'][0] for row in rows], info


def build_prompts(tokenizer, name, turns, limit=None):
    """Tokenize turns as the official _run_transformers loop does (first turn, enable_thinking False)."""
    B = official()
    prompts = []
    for index, turn in enumerate(turns[:limit] if limit else turns):
        messages = [{'role': 'user', 'content': turn}]
        text = B._apply_chat_template(tokenizer, messages, False)
        ids = tokenizer.encode(text, return_tensors='pt')
        prompts.append(dict(dataset=name, index=index, input_ids=ids, input_hash=input_hash(ids),
                            input_tokens=int(ids.shape[1])))
    return prompts


def reference_hashes(reference_dir, name):
    """Input hashes of the selected prompts of an earlier run_dflash_baseline.py run, or None."""
    path = Path(reference_dir) / f'{name}.json'
    if not path.is_file():
        return None
    return {r['input_hash'] for r in json.loads(path.read_text())['records']}


def read_done(path, dataset, arm, expected, log=log, repair=True):
    """Output tokens of the lines already in one shard file, by prompt index.

    ``expected`` maps each index of this shard to its input_hash. A last line
    without a newline is a crash mid-write: the function drops it (and cuts it
    from the file when ``repair`` is true). Any other bad line stops the run.
    """
    path = Path(path)
    if not path.exists():
        return {}
    data = path.read_bytes()
    end = data.rfind(b'\n') + 1
    if end < len(data):
        log(f'{path}: drop a truncated last line ({len(data) - end} bytes); this run does that prompt again')
        if repair:
            with open(path, 'r+b') as f:
                f.truncate(end)
    done = {}
    for number, raw in enumerate(data[:end].split(b'\n')[:-1], 1):
        try:
            rec = json.loads(raw)
        except ValueError as e:
            raise ValueError(f'{path}:{number}: bad JSON line ({e}); repair or remove the file') from None
        index = rec.get('index')
        if rec.get('dataset') != dataset or rec.get('arm') != arm or index not in expected:
            raise ValueError(f'{path}:{number}: line is not for this file (dataset {rec.get("dataset")}, '
                             f'arm {rec.get("arm")}, index {index})')
        if rec.get('input_hash') != expected[index]:
            raise ValueError(f'{path}:{number}: input_hash of index {index} differs from the prompt')
        if index in done:
            raise ValueError(f'{path}:{number}: index {index} occurs two times')
        done[index] = rec['output_tokens']
    return done


def generate_one(generate, target, drafter, prompt, arm, hook, *, max_new_tokens, stop_token_ids, block_size,
                 rule=None):
    """One official-decoder call with the arm's admission hook; returns the JSONL record."""
    hook.reset()
    ids = prompt['input_ids'].to(target.device)
    cuda = ids.device.type == 'cuda'
    if cuda:
        torch.cuda.synchronize()
    started = time.perf_counter()
    # The same argument conventions as the official benchmark call, plus admission=.
    result = generate(drafter, target=target, input_ids=ids, max_new_tokens=max_new_tokens,
                      stop_token_ids=stop_token_ids, temperature=0.0, block_size=block_size,
                      return_stats=True, admission=hook)
    if cuda:
        torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    output_ids = result.output_ids[0, result.num_input_tokens:].tolist()
    lengths = [int(x) for x in result.acceptance_lengths]
    # The hook must see each verify round once.
    if len(hook.rounds) != len(lengths) or any(r['accepted'] + 1 != n for r, n in zip(hook.rounds, lengths)):
        raise RuntimeError('admission hook rounds differ from the decoder acceptance lengths')
    if result.num_input_tokens != prompt['input_tokens'] or result.num_output_tokens != len(output_ids):
        raise RuntimeError('decoder token counts differ from the prompt or the output')
    stops = set(stop_token_ids)
    rec = dict(dataset=prompt['dataset'], index=prompt['index'], arm=arm, input_hash=prompt['input_hash'],
               input_tokens=prompt['input_tokens'], output_ids=output_ids, output_tokens=len(output_ids),
               completed=any(t in stops for t in output_ids), acceptance_lengths=lengths, rounds=len(lengths),
               admission=ADM.admission_summary(hook.rounds, result.num_output_tokens),
               admissions=[dict(start=r['start'], admissions=r['admissions']) for r in hook.rounds if r['admissions']],
               seconds=seconds)
    if rule is not None:  # --arm-labels only: the record names its admission config
        rec['rule'] = rule
    if hook.judge is not None:
        rec['scored'] = [dict(start=r['start'], scored=r['scored']) for r in hook.rounds if r.get('scored')]
        rec['judge'] = dict(calls=hook.judge_calls, seconds=hook.judge_seconds)
    return rec


def run_loop(target, drafter, prompts, arms, output_dir, *, max_new_tokens, stop_token_ids, shard=0, num_shards=1,
             block_size=BLOCK_SIZE, generate=None, log=log, judges=None, token_class=None, rules=None):
    """Run every arm on every prompt of this shard (prompt-major) and append one JSONL line per call.

    ``prompts``: dicts from build_prompts (dataset, index, input_ids, input_hash,
    input_tokens) in run order. ``arms``: {name: AdmissionConfig} in run order.
    ``judges``: {name: judge or None} (load_judges); ``token_class``: the token
    class function for the judge arms (make_hooks).
    ``generate``: the decoder (default admission.generate_with_admission).
    ``rules``: {arm: config name} for --arm-labels (adds "rule" to each record), else None.
    Returns {(arm, dataset): lines written by this call}. An exception on one
    call stops the loop with a clear message; the next start resumes.
    """
    generate = generate or ADM.generate_with_admission
    mine = select_shard(prompts, shard, num_shards)
    hooks = make_hooks(arms, judges, token_class)
    cuda = target.device.type == 'cuda'
    written = {}
    started = time.time()
    for dataset in dict.fromkeys(p['dataset'] for p in mine):
        todo = [p for p in mine if p['dataset'] == dataset]
        expected = {p['index']: p['input_hash'] for p in todo}
        done, tokens, files = {}, {}, {}
        for arm in arms:
            done[arm] = read_done(shard_path(output_dir, arm, dataset, shard, num_shards), dataset, arm, expected, log)
            tokens[arm] = list(done[arm].values())
            written[(arm, dataset)] = 0
        finished = sum(all(p['index'] in done[arm] for arm in arms) for p in todo)
        log(f'{dataset} shard {shard}/{num_shards}: {len(todo)} prompts, {finished} done before this start')
        try:
            for p in todo:
                if all(p['index'] in done[arm] for arm in arms):
                    continue
                for arm in arms:
                    if p['index'] in done[arm]:
                        continue
                    try:
                        rec = generate_one(generate, target, drafter, p, arm, hooks[arm], max_new_tokens=max_new_tokens,
                                           stop_token_ids=stop_token_ids, block_size=block_size,
                                           rule=rules.get(arm) if rules else None)
                    except Exception as e:
                        message = (f'STOP: {type(e).__name__} on {dataset} index {p["index"]} arm {arm} '
                                   f'({p["input_tokens"]} input tokens): {e}')
                        if cuda and isinstance(e, torch.cuda.OutOfMemoryError):
                            message += (f' [allocated {torch.cuda.memory_allocated() / 2**30:.2f} GiB, '
                                        f'reserved {torch.cuda.memory_reserved() / 2**30:.2f} GiB]')
                        log(message)
                        raise RuntimeError(message) from e
                    if arm not in files:
                        path = shard_path(output_dir, arm, dataset, shard, num_shards)
                        path.parent.mkdir(parents=True, exist_ok=True)
                        files[arm] = open(path, 'a')
                    files[arm].write(json.dumps(rec, allow_nan=False, separators=(',', ':')) + '\n')
                    files[arm].flush()
                    done[arm][p['index']] = rec['output_tokens']
                    tokens[arm].append(rec['output_tokens'])
                    written[(arm, dataset)] += 1
                finished += 1
                if finished % PROGRESS_EVERY == 0 or finished == len(todo):
                    means = ' '.join(f'{arm} {statistics.fmean(tokens[arm]):.1f}' for arm in arms if tokens[arm])
                    peak = f' | peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB' if cuda else ''
                    log(f'{dataset} shard {shard}/{num_shards}: {finished}/{len(todo)} prompts | mean output tokens '
                        f'{means} | elapsed {dt.timedelta(seconds=int(time.time() - started))}{peak}')
        finally:
            for f in files.values():
                f.close()
    return written


def ensure_manifest(path, manifest):
    """Write the manifest once; stop if one with different settings exists.

    Concurrent shards race here: a hard link creates the file in one step, so
    no process reads a half-written manifest or replaces another one.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(manifest, indent=2, ensure_ascii=False) + '\n'
    if not path.exists():
        tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
        tmp.write_text(text)
        try:
            os.link(tmp, path)
        except FileExistsError:
            pass
        except OSError:  # a file system without hard links
            try:
                with open(path, 'x') as f:
                    f.write(text)
            except FileExistsError:
                pass
        finally:
            tmp.unlink()
    existing = json.loads(path.read_text())
    ours = json.loads(text)
    diff = [k for k in MANIFEST_KEYS if existing.get(k) != ours.get(k)]
    if diff:
        raise ManifestMismatch(f'{path} exists with different {", ".join(diff)}; '
                               'use another --output-dir or the same settings')
    return existing


def dir_identity(path, weights):
    """Path and sha256 of the weight files of a model directory (the files that exist of `weights`)."""
    path = Path(path).resolve()
    files = {}
    for name in weights:
        for f in sorted(path.glob(name)):
            files[f.name] = file_sha256(f)
    if not files:
        raise FileNotFoundError(f'no weight file ({", ".join(weights)}) in {path}')
    return dict(path=str(path), sha256=files)


def model_overrides(a):
    """(target_override, drafter_override) for the manifest; None when the pinned model is used."""
    target = drafter = None
    if a.target_adapter:
        target = dict(kind='lora-adapter', merge='PEFT safe_merge into the BF16 target in memory',
                      **dir_identity(a.target_adapter, ('adapter_model.safetensors',)))
        cfg = Path(a.target_adapter) / 'adapter_config.json'
        if cfg.is_file():
            target['adapter_config'] = json.loads(cfg.read_text())
    elif a.target_checkpoint:
        target = dict(kind='full-checkpoint', **dir_identity(a.target_checkpoint, ('*.safetensors',)))
    # With --drafter-kind dspark, --drafter-checkpoint names the DSpark directory; build_manifest records it as
    # dspark_drafter (not as a DFlash drafter override).
    if a.drafter_checkpoint and drafter_kind_of(a) == 'dflash':
        drafter = dict(kind='drafter-checkpoint', **dir_identity(a.drafter_checkpoint, ('model.safetensors',)))
    return target, drafter


def build_manifest(a, arms, sets, stop_token_ids, vendor_revision, judges_info=None):
    from importlib.metadata import version
    label_rules = dict(zip(a.arm_labels, a.arms)) if getattr(a, 'arm_labels', None) else {}
    dspark = drafter_kind_of(a) == 'dspark'
    drafter_name = DSPARK_SOURCE if dspark else 'Qwen3-4B-DFlash-b16'
    sources = {role: common.model_source(name) for role, name in (('target', 'Qwen3-4B'), ('drafter', drafter_name))}
    settings = dict(datasets=list(a.datasets), arms=list(a.arms), max_new_tokens=a.max_new_tokens,
                    num_shards=a.num_shards, limit=a.limit, block_size=block_size_of(a), temperature=0.0,
                    enable_thinking=False, stop_token_ids=list(stop_token_ids), attention_implementation=ATTENTION,
                    dtype='bfloat16', order='prompt-major', shard_rule='index % num_shards',
                    prompts='all cache lines, first turn, no shuffle')
    extra = {}
    if dspark:  # only for DSpark, so a DFlash manifest stays as before
        settings['drafter_kind'] = 'dspark'
        extra['dspark_drafter'] = dspark_identity(a.drafter_checkpoint or dspark_default_dir())
        sources['drafter'] = dict(sources['drafter'], local_dir=extra['dspark_drafter']['path'])
    if judges_info:  # only with a judge arm, so a manifest without judges stays as before
        settings['token_class'] = TOKEN_CLASS
        extra['judges'] = judges_info
    # Overnight options: only present when used, so a default manifest stays as before.
    if getattr(a, 'arm_labels', None):
        settings['arm_labels'] = list(a.arm_labels)
        extra['arm_labels'] = dict(zip(a.arm_labels, a.arms))
    target_override, drafter_override = model_overrides(a) if hasattr(a, 'target_adapter') else (None, None)
    if target_override:
        extra['target_override'] = target_override
    if drafter_override:
        extra['drafter_override'] = drafter_override
    return dict(
        kind='vd-v1-fullset',
        settings=settings,
        **extra,
        arms={name: cfg.to_dict() for name, cfg in arms.items()},
        arm_files={name: f'{ARM_DIR}/{label_rules.get(name, name)}.json' for name in arms},
        datasets=sets,
        dataset_revisions={name: info['revision'] for name, info in sets.items()},
        models={role: dict(repo_id=s['repo_id'], revision=s['revision']) for role, s in sources.items()},
        model_dirs={role: s['local_dir'] for role, s in sources.items()},
        upstream_repo='https://github.com/z-lab/dflash',
        vendor_revision=vendor_revision,
        versions={x: version(x) for x in ('torch', 'transformers', 'tokenizers')},
        gpu=torch.cuda.get_device_name(0),
        started_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'),
        host=socket.gethostname(),
        record_keys=list(RECORD_KEYS),
        note=('Correctness and rounds only. The "seconds" field is wall time with other processes on the same GPU; '
              'it is not a speed measurement. Acceptance length includes one target-provided token. The last round '
              'can extend past the output cap or the stop token, so sum(acceptance_lengths) can exceed output_tokens.'))


def load_models(target_adapter=None, target_checkpoint=None, drafter_checkpoint=None):
    """Load target and drafter as the official _run_transformers does (bfloat16, cuda:0, sdpa).

    target_adapter: a PEFT LoRA directory, merged into the BF16 weights (safe_merge) before decoding.
    target_checkpoint: a full target directory instead of the pinned target. drafter_checkpoint: a drafter
    directory instead of the pinned drafter. All None: the pinned models (as before).
    """
    from dflash.model import DFlashDraftModel
    target = load_target(target_adapter, target_checkpoint)
    drafter = DFlashDraftModel.from_pretrained(str(drafter_checkpoint or common.DRAFT), attn_implementation=ATTENTION,
                                               dtype=torch.bfloat16).to(torch.device('cuda:0')).eval()
    if drafter.block_size != BLOCK_SIZE:
        raise RuntimeError(f'Drafter block size {drafter.block_size}, expected {BLOCK_SIZE}')
    return target, drafter


def load_target(target_adapter=None, target_checkpoint=None):
    """The target of load_models, without a drafter (2026-11-28: split out of load_models, same steps: seeds,
    cuDNN flags, bfloat16, cuda:0, sdpa, LoRA merged with safe_merge)."""
    from transformers import AutoModelForCausalLM
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.cuda.set_device(0)
    device = torch.device('cuda:0')
    target = AutoModelForCausalLM.from_pretrained(str(target_checkpoint or common.BASE), attn_implementation=ATTENTION,
                                                  dtype=torch.bfloat16).to(device).eval()
    if target_adapter:
        from peft import PeftModel
        adapted = PeftModel.from_pretrained(target, str(target_adapter), is_trainable=False)
        if not any('.lora_' in n for n, _ in adapted.named_parameters()):
            raise RuntimeError(f'{target_adapter} adds no LoRA parameters')
        target = adapted.merge_and_unload(safe_merge=True).eval()
        if any('.lora_' in n for n, _ in target.named_parameters()):
            raise RuntimeError('LoRA layers remain after the merge')
    return target


def load_dspark_models(target_adapter=None, target_checkpoint=None, dspark_dir=None):
    """The target as load_models loads it (LoRA merged with safe_merge), then the DSpark drafter with the embedding
    and lm_head of that target (dspark_model.load_dspark_shared, checked bit for bit). dspark_dir None: the official
    checkpoint (dspark_default_dir)."""
    from dspark_model import load_dspark_shared
    target = load_target(target_adapter, target_checkpoint)
    drafter = load_dspark_shared(str(dspark_dir or dspark_default_dir()), target, device='cuda:0')
    if drafter.block_size != DSPARK_DRAFTS:
        raise RuntimeError(f'DSpark block size {drafter.block_size}, expected {DSPARK_DRAFTS}')
    return target, drafter


def parse_args(argv=None):
    p = argparse.ArgumentParser(description='vd-v1 full-set correctness run (generation only).')
    p.add_argument('--datasets', nargs='+', default=list(DEFAULT_DATASETS))
    p.add_argument('--arms', nargs='+', default=list(DEFAULT_ARMS), help=f'Names of {ARM_DIR}/<arm>.json')
    p.add_argument('--max-new-tokens', type=int, default=2048)
    p.add_argument('--output-dir', default='results/vd-v1-fullset')
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--num-shards', type=int, default=1)
    p.add_argument('--limit', type=int, help='First L prompts per set (smoke tests)')
    p.add_argument('--reference-dir', default=REFERENCE_DIR, help='Earlier 32-prompt run for the input_hash check')
    p.add_argument('--identity-dir', help='Earlier full-set run: after the run, the --identity-arms outputs must '
                                          'equal its outputs (else exit 4)')
    p.add_argument('--identity-arms', nargs='+', default=[], help='Arms for the --identity-dir check')
    p.add_argument('--dry-run', action='store_true', help='Build the prompts and print the plan; load no model')
    p.add_argument('--target-adapter', help='PEFT LoRA adapter directory, merged into the BF16 target in memory')
    p.add_argument('--target-checkpoint', help='Full target checkpoint directory instead of the pinned target')
    p.add_argument('--drafter-checkpoint', help='Drafter directory (config.json, model.safetensors) instead of the '
                                                'pinned drafter')
    p.add_argument('--arm-labels', nargs='+', help='Output arm folder name for each --arms entry (same order)')
    p.add_argument('--drafter-kind', choices=DRAFTER_KINDS, default='dflash',
                   help='dflash (default, as before) or dspark (the DSpark drafter, block 8; --drafter-checkpoint is '
                        'then the DSpark directory, default the official checkpoint)')
    p.add_argument('--identity-max-mismatches', type=int, default=0,
                   help='--identity-dir: accept up to N outputs that differ (default 0)')
    a = p.parse_args(argv)
    if a.max_new_tokens < 1 or (a.limit is not None and a.limit < 1):
        p.error('--max-new-tokens and --limit must be positive')
    if a.num_shards < 1 or not 0 <= a.shard < a.num_shards:
        p.error('--shard must be in [0, --num-shards)')
    for name, values in (('--datasets', a.datasets), ('--arms', a.arms)):
        if len(set(values)) != len(values):
            p.error(f'{name} has a repeated name')
    if bool(a.identity_dir) != bool(a.identity_arms):
        p.error('--identity-dir and --identity-arms go together')
    if a.identity_max_mismatches < 0:
        p.error('--identity-max-mismatches must be 0 or more')
    if any(x not in a.arms for x in a.identity_arms):
        p.error('--identity-arms must be in --arms')
    if a.identity_dir and Path(a.identity_dir).resolve() == Path(a.output_dir).resolve():
        p.error('--identity-dir must differ from --output-dir')
    if a.target_adapter and a.target_checkpoint:
        p.error('use --target-adapter or --target-checkpoint, not both')
    if a.target_adapter and not (Path(a.target_adapter) / 'adapter_model.safetensors').is_file():
        p.error(f'adapter weights missing: {a.target_adapter}/adapter_model.safetensors')
    if a.target_checkpoint and not (Path(a.target_checkpoint) / 'config.json').is_file():
        p.error(f'target checkpoint config missing: {a.target_checkpoint}/config.json')
    if a.drafter_checkpoint and not all((Path(a.drafter_checkpoint) / f).is_file()
                                        for f in ('config.json', 'model.safetensors')):
        p.error(f'drafter checkpoint files missing in {a.drafter_checkpoint} (config.json, model.safetensors)')
    if a.drafter_kind == 'dspark' and not a.drafter_checkpoint and not all(
            (Path(dspark_default_dir()) / f).is_file() for f in ('config.json', 'model.safetensors')):
        p.error(f'DSpark checkpoint files missing in {dspark_default_dir()} (config.json, model.safetensors)')
    if a.arm_labels is not None:
        if len(a.arm_labels) != len(a.arms) or len(set(a.arm_labels)) != len(a.arm_labels):
            p.error('--arm-labels needs one distinct label per --arms entry')
        bad = [x for x in a.arm_labels if not x or '/' in x or x in ('.', '..') or x == 'manifest.json']
        if bad:
            p.error(f'--arm-labels must be plain folder names: {bad}')
    return a


def main(argv=None):
    a = parse_args(argv)
    output = common.ROOT / a.output_dir
    vendor_revision = common.vendor_revision()
    arms = load_arms(a.arms)
    judges, judges_info = load_judges(arms)
    rules = None  # {label: config name} with --arm-labels
    if a.arm_labels:
        rules = dict(zip(a.arm_labels, a.arms))
        arms = {label: arms[name] for label, name in rules.items()}
        judges = {label: judges[name] for label, name in rules.items()}
        judges_info = {label: judges_info[name] for label, name in rules.items() if name in judges_info}
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(common.BASE))
    stop_token_ids = [tokenizer.eos_token_id]
    token_class = ADM.token_class_fn(tokenizer) if judges_info else None
    block_size = block_size_of(a)
    log(f'vd-v1 full set | vendor {vendor_revision} | max_new_tokens {a.max_new_tokens} | block {block_size} | '
        f'stop ids {stop_token_ids} | shard {a.shard}/{a.num_shards} | limit {a.limit} | output {output}'
        + (f' | drafter DSpark {a.drafter_checkpoint or dspark_default_dir()}' if a.drafter_kind == 'dspark' else ''))
    if a.target_adapter or a.target_checkpoint or a.drafter_checkpoint or rules:
        log(f'overrides: target adapter {a.target_adapter} | target checkpoint {a.target_checkpoint} | drafter '
            f'{a.drafter_checkpoint} | arm labels {rules}')
    for name, cfg in arms.items():
        log(f'arm {name}: {json.dumps(cfg.to_dict())}')
        if name in judges_info:
            j = judges_info[name]
            log(f"arm {name}: judge {j['spec_file']} (type {j['type']}, hidden states {j['use_hidden']}, spec sha256 "
                f"{j['spec_sha256'][:12]}" + (f", weights {j['weights_file']} sha256 {j['weights_sha256'][:12]}"
                                              if 'weights_file' in j else '') + f') | token_class {TOKEN_CLASS}')
    sets, prompts = {}, []
    for name in a.datasets:
        turns, sets[name] = load_turns(name)
        part = build_prompts(tokenizer, name, turns, a.limit)
        prompts += part
        n = [p['input_tokens'] for p in part]
        mine = select_shard(part, a.shard, a.num_shards)
        ref = reference_hashes(common.ROOT / a.reference_dir, name)
        hashes = {p['input_hash'] for p in part}
        match = f'{len(ref & hashes)}/{len(ref)}' if ref is not None else 'reference missing'
        log(f'{name}: {sets[name]["lines"]} cache lines, {len(part)} prompts, {len(mine)} in this shard | input tokens '
            f'min {min(n)} median {statistics.median(n):g} mean {statistics.fmean(n):.1f} p95 '
            f'{float(np.percentile(n, 95)):.0f} max {max(n)} | reference prompts found by input_hash: {match} '
            f'| cache sha256 {sets[name]["cache_sha256"][:12]}')
    mine = select_shard(prompts, a.shard, a.num_shards)
    log(f'plan: {len(mine)} prompts x {len(arms)} arms = {len(mine) * len(arms)} decoder calls in this shard '
        f'(all shards: {len(prompts) * len(arms)})')
    if a.dry_run:
        for name in a.datasets:
            expected = {p['index']: p['input_hash'] for p in mine if p['dataset'] == name}
            state = []
            for arm in arms:
                path = shard_path(output, arm, name, a.shard, a.num_shards)
                state.append(f'{arm} {len(read_done(path, name, arm, expected, repair=False))}/{len(expected)}')
            log(f'{name} existing lines: {", ".join(state)}')
            for arm in a.identity_arms:
                theirs = read_outputs(common.ROOT / a.identity_dir, arm, name)  # identity arms name rules
                found = sum(theirs.get(i, ('',))[0] == h for i, h in expected.items())
                log(f'{name} identity reference {a.identity_dir}/{arm}: {found}/{len(expected)} prompts found by index '
                    'and input hash')
        hooks = make_hooks(arms, judges, token_class)
        log('hooks: ' + ', '.join(f'{n} judge {type(h.judge).__name__ if h.judge is not None else "none"} token_class '
                                  f'{"set" if h.token_class is not None else "none"}' for n, h in hooks.items()))
        log('dry run: no model load, nothing written')
        return
    if not torch.cuda.is_available():
        raise SystemExit('CUDA is not available; use --dry-run on a CPU host')
    manifest = build_manifest(a, arms, sets, stop_token_ids, vendor_revision, judges_info)
    if rules:  # one manifest per label folder: different models can share one --output-dir
        for label in rules:
            ensure_manifest(output / label / 'manifest.json', manifest)
    else:
        ensure_manifest(output / 'manifest.json', manifest)
    log(f'GPU {torch.cuda.get_device_name(0)}; loading models')
    generate = None  # run_loop default: admission.generate_with_admission (DFlash)
    if a.drafter_kind == 'dspark':
        from dspark_speculation import dspark_generate as generate
        target, drafter = load_dspark_models(a.target_adapter, a.target_checkpoint, a.drafter_checkpoint)
        log(f'DSpark drafter loaded: {drafter.block_size} drafts per round, verify block {block_size}, embedding and '
            'lm_head shared with the target')
    else:
        target, drafter = load_models(a.target_adapter, a.target_checkpoint, a.drafter_checkpoint)
    log(f'models loaded; allocated {torch.cuda.memory_allocated() / 2**30:.2f} GiB')
    written = run_loop(target, drafter, prompts, arms, output, max_new_tokens=a.max_new_tokens,
                       stop_token_ids=stop_token_ids, shard=a.shard, num_shards=a.num_shards, judges=judges,
                       token_class=token_class, rules=rules, block_size=block_size, generate=generate)
    log(f'shard {a.shard}/{a.num_shards} complete: {sum(written.values())} lines written by this start; '
        f'peak allocated {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB')
    if a.identity_arms:
        if rules:  # compare the label folder of each identity rule with <identity-dir>/<rule>
            ours = [label for label, name in rules.items() if name in a.identity_arms]
            res = identity_check(output, common.ROOT / a.identity_dir, ours, mine, reference_arms=rules)
        else:
            res = identity_check(output, common.ROOT / a.identity_dir, a.identity_arms, mine)
        log(f"identity against {a.identity_dir} ({', '.join(a.identity_arms)}): {res['equal']}/{res['compared']} "
            f"outputs equal | missing {len(res['missing'])} | mismatches {res['mismatches'][:10]}"
            + (f" | allowed mismatches {a.identity_max_mismatches}" if a.identity_max_mismatches else ''))
        if not identity_passes(res, a.identity_max_mismatches):
            log('STOP: the outputs differ from the earlier run (or nothing was compared); the numerics or the '
                'setup changed')
            sys.exit(EXIT_IDENTITY)


if __name__ == '__main__':
    main()
