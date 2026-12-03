"""Overnight 2026-10-29, agent B2, steps 90-99: the vd-v1 D4 speed protocol (scripts/vd_v1_speed.py) with extra arms
that use other models or the post-answer hook.

Same arguments as vd_v1_speed.py plus --spec FILE: a JSON list of extra arms, each
  {"name": "<arm>", "rule": "<configs/vd-v1 config name, e.g. strict or delta-4-k1-m2-ledger>",
   "target_adapter": DIR | null, "target_checkpoint": DIR | null, "drafter": DIR | null,
   "post_answer": true | false, "reference": "<arm it is compared with>"}
Pass the extra arm names in --arms after the D4 arms (strict hook-strict delta-4 ...). Every arm runs in the same
process with the vd_v1_speed schedule (Latin or Williams squares), warm-up, exclusive gate and watcher. Arms with
another target or drafter call the decoder with those models (each distinct model directory is loaded once; the
pinned pair serves ar, strict, hook-strict, delta-4). A post-answer arm uses admission.PostAnswerHook: before the
timed window of each HumanEval or MBPP call the hook gets the pinned HF row (by the prompt's input hash); other calls
get no row. The manifest records the spec (with the sha256 of the weight files), so a resume with another spec stops.

The models of an arm are loaded as vd_v1_fullset.load_models loads them (LoRA adapters merged with safe_merge).

DSpark arms (2026-11-28, results/dspark-g4-3090): a spec arm with "drafter_kind": "dspark" uses the official DSpark
drafter ("drafter" = the DSpark directory; null = the official checkpoint, vd_v1_fullset.dspark_default_dir). The
drafter shares the embedding and lm_head of the arm's target (dspark_model.load_dspark_shared, checked bit for bit):
the pinned target for an arm without target_adapter / target_checkpoint, else the target with that adapter or
checkpoint. Each distinct target is loaded once (also when a DFlash spec arm has the same target), and each distinct
(target, DSpark directory) gets one DSpark drafter. The call is dspark_speculation.dspark_generate with verify block 8
(the current token + 7 drafts). A DSpark arm whose rule is disabled (strict) gets no hook: the plain DSpark loop, as
the strict arm uses the plain official DFlash decoder (the output is the greedy target output). A DSpark arm with an
enabled rule gets admission.AdmissionHook(rule). post_answer is not supported for DSpark arms. The manifest entry of a
DSpark arm records decoder, block_size 8, hook, drafter_kind and the sha256 of the DSpark model.safetensors. Spec arms
without "drafter_kind" (or with "dflash") behave as before.
"""
import argparse
import json
from pathlib import Path
import sys

import common  # noqa: F401
import admission as ADM
import vd_v1_correctness as C
import vd_v1_fullset as F
import vd_v1_speed as S

SPEC = []
STATE = dict(models={}, prompts=None, rows=None, decode=None, eos_ids=None, hash_to_prompt=None, targets={}, dspark={})
DRAFTER_KINDS = ('dflash', 'dspark')
DSPARK_BLOCK_SIZE = F.DSPARK_BLOCK_SIZE
DSPARK_DECODER = 'dspark_speculation.dspark_generate'


def spec_arm(name):
    return next((s for s in SPEC if s['name'] == name), None)


def model_key(s):
    return (s.get('target_adapter') or None, s.get('target_checkpoint') or None, s.get('drafter') or None)


def is_dspark(s):
    return (s.get('drafter_kind') or 'dflash') == 'dspark'


def dspark_dir(s):
    """The DSpark directory of a DSpark spec arm: "drafter", else the official checkpoint."""
    return str(s.get('drafter') or F.dspark_default_dir())


def target_for(s, pinned):
    """The target of a DSpark spec arm: the pinned target, a target that a DFlash spec arm loaded with the same
    adapter and checkpoint, or a new one (vd_v1_fullset.load_target; loaded once per (adapter, checkpoint))."""
    tkey = model_key(s)[:2]
    if tkey == (None, None):
        return pinned[0]
    for key, (t, _) in STATE['models'].items():
        if key[:2] == tkey:
            return t
    if tkey not in STATE['targets']:
        F.log(f"loading target for {s['name']}: adapter {tkey[0]} | checkpoint {tkey[1]}")
        STATE['targets'][tkey] = F.load_target(*tkey)
    return STATE['targets'][tkey]


def dspark_models_for(s, pinned):
    """(target, DSpark drafter) of a DSpark spec arm; one drafter per distinct (target, DSpark directory)."""
    target = target_for(s, pinned)
    key = (model_key(s)[:2], dspark_dir(s))
    if key not in STATE['dspark']:
        from dspark_model import load_dspark_shared
        F.log(f"loading DSpark drafter for {s['name']}: {key[1]} (embedding and lm_head of the target of {key[0]})")
        drafter = load_dspark_shared(key[1], target, device='cuda:0')
        if drafter.block_size != F.DSPARK_DRAFTS:
            raise RuntimeError(f'DSpark block size {drafter.block_size}, expected {F.DSPARK_DRAFTS}')
        STATE['dspark'][key] = (target, drafter)
    return STATE['dspark'][key]


def models_for(s, pinned):
    """(target, drafter) of a spec arm. Each distinct (adapter, checkpoint, drafter) is loaded once."""
    if is_dspark(s):
        return dspark_models_for(s, pinned)
    key = model_key(s)
    if key == (None, None, None):
        return pinned
    if key not in STATE['models']:
        F.log(f"loading models for {s['name']}: adapter {key[0]} | checkpoint {key[1]} | drafter {key[2]}")
        if key[0] or key[1]:
            STATE['models'][key] = F.load_models(key[0], key[1], key[2])
        else:  # only the drafter changes: the pinned target serves it
            import torch
            from dflash.model import DFlashDraftModel
            drafter = DFlashDraftModel.from_pretrained(str(key[2]), attn_implementation=F.ATTENTION,
                                                       dtype=torch.bfloat16).to('cuda:0').eval()
            if drafter.block_size != S.BLOCK_SIZE:
                raise RuntimeError(f'drafter block size {drafter.block_size}, expected {S.BLOCK_SIZE}')
            STATE['models'][key] = (pinned[0], drafter)
    return STATE['models'][key]


def context():
    if STATE['decode'] is None:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(common.BASE))
        STATE['decode'] = lambda ids: tok.decode(C.cut_at_stop(ids)[0], skip_special_tokens=True)
        STATE['eos_ids'] = sorted(set(C.STOP_IDS) | {int(tok.eos_token_id)})
    if STATE['rows'] is None:
        STATE['rows'] = {name: C.load_rows(name)[0] for name in ADM.POST_ANSWER_SETS}
    return STATE


_make_arms = S.make_arms
_timed_call = S.timed_call
_prepare_prompts = S.prepare_prompts
_build_manifest = S.build_manifest
_call_record = S.call_record


def make_arms(target, drafter, configs, stop_token_ids, **kwargs):
    """vd_v1_speed.make_arms, then the spec arms with their own models and hooks."""
    arms = _make_arms(target, drafter, configs, stop_token_ids, **kwargs)
    stop = list(stop_token_ids)
    for s in SPEC:
        cfg = configs[s['name']]
        t, d = models_for(s, (target, drafter))
        if is_dspark(s):
            from dspark_speculation import dspark_generate
            hook = ADM.AdmissionHook(cfg) if cfg.enabled else None  # strict: the plain DSpark loop

            def call(ids, n, t=t, d=d, hook=hook, generate=dspark_generate):
                return generate(d, target=t, input_ids=ids, max_new_tokens=n, stop_token_ids=stop, temperature=0.0,
                                block_size=DSPARK_BLOCK_SIZE, return_stats=True, admission=hook)
            arms[s['name']] = S.Arm(s['name'], call, DSPARK_BLOCK_SIZE, hook)
            continue
        if s.get('post_answer'):
            ctx = context()
            hook = ADM.PostAnswerHook(cfg, ctx['decode'], ctx['eos_ids'])
        else:
            hook = ADM.AdmissionHook(cfg)

        def call(ids, n, t=t, d=d, hook=hook):
            return ADM.generate_with_admission(d, target=t, input_ids=ids, max_new_tokens=n, stop_token_ids=stop,
                                               temperature=0.0, block_size=S.BLOCK_SIZE, return_stats=True,
                                               admission=hook)
        arms[s['name']] = S.Arm(s['name'], call, S.BLOCK_SIZE, hook)
    return arms


def timed_call(arm, ids, max_new_tokens, sync, cuda=False):
    """Give a post-answer hook its prompt row (outside the timed window), then vd_v1_speed.timed_call."""
    if isinstance(arm.hook, ADM.PostAnswerHook):
        found = (STATE['hash_to_prompt'] or {}).get(F.input_hash(ids))
        if found is not None and found[0] in ADM.POST_ANSWER_SETS:
            arm.hook.set_prompt(found[0], context()['rows'][found[0]][found[1]])
        else:
            arm.hook.set_prompt(None, None)
    return _timed_call(arm, ids, max_new_tokens, sync, cuda)


def call_record(call, prompt, arm, *args, **kwargs):
    """vd_v1_speed.call_record plus "post_answer" for a post-answer arm (outside the timed window)."""
    rec = _call_record(call, prompt, arm, *args, **kwargs)
    if isinstance(arm.hook, ADM.PostAnswerHook):
        rec['post_answer'] = arm.hook.post_answer_record()
    return rec


def prepare_prompts(tokenizer, limit=None, reference_dir=None):
    out = _prepare_prompts(tokenizer, limit, reference_dir)
    STATE['prompts'] = out[1]
    # first turns only: second MT-Bench turns are not code prompts
    STATE['hash_to_prompt'] = {p['input_hash']: (p['set'], p['line']) for p in out[1]}
    return out


def build_manifest(*args, **kwargs):
    m = _build_manifest(*args, **kwargs)
    extra = []
    for s in SPEC:
        e = dict(s)
        for k, files in (('target_adapter', ('adapter_model.safetensors',)), ('target_checkpoint', ('*.safetensors',)),
                         ('drafter', ('model.safetensors',))):
            if s.get(k):
                e[k + '_identity'] = F.dir_identity(s[k], files)
        if s.get('post_answer'):
            e['hook'] = 'admission.PostAnswerHook (plan section 7)'
        if is_dspark(s):  # only for DSpark arms, so a DFlash spec manifest stays as before
            enabled = m['arms'][s['name']]['config'].get('enabled', True)
            e['drafter_kind'] = 'dspark'
            e['drafter_identity'] = F.dspark_identity(dspark_dir(s))
            e['hook'] = 'admission.AdmissionHook(rule)' if enabled else 'none (strict rule: the plain DSpark loop)'
            m['arms'][s['name']].update(decoder=DSPARK_DECODER, block_size=DSPARK_BLOCK_SIZE, hook=e['hook'])
        extra.append(e)
        m['arms'][s['name']]['b2_spec'] = e
    m['settings']['b2_spec'] = extra
    m['harness'] = 'scripts/ov_b2_speed.py (vd_v1_speed with spec arms)'
    return m


def install(spec):
    for s in spec:
        kind = s.get('drafter_kind') or 'dflash'
        if kind not in DRAFTER_KINDS:
            raise SystemExit(f"spec arm {s.get('name')}: drafter_kind {kind!r} is not one of {DRAFTER_KINDS}")
        if kind == 'dspark' and s.get('post_answer'):
            raise SystemExit(f"spec arm {s.get('name')}: post_answer is not supported with the DSpark drafter")
    SPEC[:] = spec
    for s in spec:
        S.ARM_CONFIGS[s['name']] = s['rule']
    S.make_arms = make_arms
    S.timed_call = timed_call
    S.call_record = call_record
    S.prepare_prompts = prepare_prompts
    S.build_manifest = build_manifest


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--spec')
    known, rest = p.parse_known_args(argv)
    spec = json.loads(open(known.spec).read()) if known.spec else []
    names = [s['name'] for s in spec]
    if len(set(names)) != len(names) or any(n in S.ARMS for n in names):
        raise SystemExit(f'spec arm names must be distinct and new: {names}')
    install(spec)
    for s in spec:
        if is_dspark(s) and not all((Path(dspark_dir(s)) / f).is_file() for f in ('config.json', 'model.safetensors')):
            raise SystemExit(f"spec arm {s['name']}: DSpark files missing in {dspark_dir(s)} (config.json, "
                             'model.safetensors)')
    a = S.parse_args(rest)
    missing = [n for n in names if n not in a.arms]
    if missing:
        raise SystemExit(f'--arms must list the spec arms: {missing}')
    return S.main(rest)


if __name__ == '__main__':
    sys.exit(main())
