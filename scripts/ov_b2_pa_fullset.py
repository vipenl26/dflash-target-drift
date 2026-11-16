"""Overnight 2026-10-29, agent B2, arm PA-delta4 (plan section 7): the full-set harness with free acceptance after
the graded code answer.

This is scripts/vd_v1_fullset.py (same arguments, same records, same resume rules) with three changes, made in this
process only (the module file is not changed):

1. Hooks: every arm gets admission.PostAnswerHook instead of admission.AdmissionHook. Its rule is the arm's config
   (use --arms delta-4-k1-m2-ledger --arm-labels PA-delta4). Judges are not supported.
2. Before each decoder call the hook gets the prompt: HumanEval and MBPP prompts get their pinned HF row
   (vd_v1_correctness.load_rows; the full-set index is the row index), so the hook can find the end of the graded
   code block online (admission.graded_answer_end). GSM8K and MATH-500 prompts get no row: the hook is the plain
   rule there. A mismatch with a draft or target stop id (vd_v1_correctness.STOP_IDS and the decoder stop ids) is
   never free. Free admissions are not counted in the ledger.
3. Each record also has "post_answer" (PostAnswerHook.post_answer_record: free_from = output offset of the first
   draft of the first free round, answer_end_char, free_rounds, free_admissions, eos_blocked, trigger_checks), and
   the manifest settings have "post_answer" (the mode), so a resume with other settings stops.

The text that the trigger reads is the grader's text: decode(cut at the first stop id, skip_special_tokens).
"""
import sys

import common  # noqa: F401  (sets the HF cache paths before transformers is imported)
import admission as ADM
import vd_v1_correctness as C
import vd_v1_fullset as VF

POST_ANSWER = dict(
    mode='free acceptance of every mismatch after the end of the graded code block (plan section 7, arm PA-delta4)',
    sets=list(ADM.POST_ANSWER_SETS),
    trigger='admission.graded_answer_end: the graded block of vd_v1_admission_position.graded_block found online '
            '(HumanEval: first closed Python block that defines the entry point; MBPP: first closed Python block that '
            'defines a tested name, else the first closed Python block with a top-level def), closing fence line '
            'with its line break, checked at the start of each round on the committed output (grader text)',
    eos='a mismatch where the draft token or the target token is a stop id (vd_v1_correctness.STOP_IDS and the '
        'decoder stop ids) is never free: EOS is never admitted for free and the target EOS is never replaced',
    ledger='free admissions are not counted in the ledger, in per_block or in admission_summary',
    hook='admission.PostAnswerHook')

# Filled on first use; tests may set them.
CONTEXT = dict(decode=None, eos_ids=None, rows=None)


def _tokenizer_decode():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(common.BASE))
    return (lambda ids: tok.decode(C.cut_at_stop(ids)[0], skip_special_tokens=True)), tok.eos_token_id


def context():
    if CONTEXT['decode'] is None:
        decode, eos = _tokenizer_decode()
        CONTEXT['decode'] = decode
        CONTEXT['eos_ids'] = sorted(set(C.STOP_IDS) | {int(eos)})
    if CONTEXT['rows'] is None:
        CONTEXT['rows'] = {name: C.load_rows(name)[0] for name in ADM.POST_ANSWER_SETS}
    return CONTEXT


def make_hooks(arms, judges=None, token_class=None):
    """One PostAnswerHook per arm (replaces vd_v1_fullset.make_hooks)."""
    if judges and any(j is not None for j in judges.values()):
        raise ValueError('the post-answer harness does not support judge arms')
    ctx = context()
    return {name: ADM.PostAnswerHook(cfg, ctx['decode'], ctx['eos_ids']) for name, cfg in arms.items()}


_generate_one = VF.generate_one
_build_manifest = VF.build_manifest


def generate_one(generate, target, drafter, prompt, arm, hook, **kwargs):
    """vd_v1_fullset.generate_one with the prompt's row given to the hook and "post_answer" in the record."""
    name = prompt['dataset']
    rows = context()['rows']
    hook.set_prompt(name, rows[name][prompt['index']] if name in rows else None)
    rec = _generate_one(generate, target, drafter, prompt, arm, hook, **kwargs)
    info = hook.post_answer_record()
    out = rec['output_ids']
    if info['free_from'] is not None and info['free_from'] > len(out) + 1:
        raise RuntimeError(f'{name} {prompt["index"]}: free_from {info["free_from"]} is past the output ({len(out)})')
    if hook.out_ids[:len(out)] != out[:len(hook.out_ids)]:
        raise RuntimeError(f'{name} {prompt["index"]}: the hook view of the committed tokens differs from the output')
    rec['post_answer'] = info
    return rec


def build_manifest(*args, **kwargs):
    m = _build_manifest(*args, **kwargs)
    m['settings']['post_answer'] = POST_ANSWER
    m['harness'] = 'scripts/ov_b2_pa_fullset.py (vd_v1_fullset with admission.PostAnswerHook)'
    return m


def install():
    VF.make_hooks = make_hooks
    VF.generate_one = generate_one
    VF.build_manifest = build_manifest


def main(argv=None):
    a = VF.parse_args(argv)
    if not a.arm_labels:
        raise SystemExit('use --arm-labels (for example --arms delta-4-k1-m2-ledger --arm-labels PA-delta4)')
    if a.identity_arms:
        raise SystemExit('--identity-arms is not used here: code outputs differ by design; see ov_b2_pa_summary.py')
    install()
    return VF.main(argv)


if __name__ == '__main__':
    sys.exit(main())
