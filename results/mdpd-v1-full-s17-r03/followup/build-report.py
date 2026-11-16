"""Rebuild the final MDPD evidence report from preserved experiment records."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import numpy as np
from scipy.stats import beta

ROOT = Path('/home/vipen/Documents/viplol/target-drift')
RUN = 'mdpd-v1-full-s17-r03'
RESULTS = ROOT/'results'/RUN
FOLLOWUP = RESULTS/'followup'
MODELS = Path('/home/vipen/Documents/viplol/models/target-drift')/RUN
DATA = Path('/home/vipen/Documents/viplol/data/target-drift')/RUN


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    return [json.loads(line) for line in Path(path).open()]


def paired(old, new):
    assert len(old) == len(new) and old
    old, new = np.asarray(old, dtype=int), np.asarray(new, dtype=int)
    delta = new-old
    rng = np.random.default_rng(17)
    draws = rng.choice(delta, size=(10000, len(delta))).mean(axis=1)*100
    regressions = int(((old == 1) & (new == 0)).sum())
    # A zero-disagreement bootstrap can be falsely reassuring. Also report an
    # exact binomial upper bound on regression risk, which bounds net drop.
    bound = float(beta.ppf(.95, regressions+1, len(delta)-regressions))*100 if regressions < len(delta) else 100.
    return dict(examples=len(delta), base_correct=int(old.sum()), adapted_correct=int(new.sum()),
        base_percent=float(old.mean()*100), adapted_percent=float(new.mean()*100),
        delta_pp=float(delta.mean()*100), regressions=regressions,
        improvements=int(((old == 0) & (new == 1)).sum()),
        descriptive_paired_bootstrap_95_pp=np.quantile(draws, [.025, .975]).tolist(),
        one_sided_95_regression_risk_upper_pp=bound)


def quality_pair(base_path, adapted_path):
    base, adapted = read(base_path), read(adapted_path)
    for key in ['config', 'dataset_revisions', 'versions', 'smoke_limit']:
        assert base['target_drift'][key] == adapted['target_drift'][key], key
    for key in ['versions', 'n-shot', 'n-samples']:
        assert base[key] == adapted[key], key
    canonical = lambda value: re.sub(r' at 0x[0-9a-f]+>', ' at ADDRESS>', json.dumps(value, sort_keys=True))
    assert canonical(base['configs']) == canonical(adapted['configs']), 'task definitions'
    result = {}
    for task, task_rows in base['samples'].items():
        original = {(r['doc_id'], r['filter']): r for r in task_rows}
        changed = {(r['doc_id'], r['filter']): r for r in adapted['samples'][task]}
        assert original.keys() == changed.keys()
        filters = sorted({r['filter'] for r in task_rows})
        for filt in filters:
            pairs = [(r, changed[key]) for key, r in original.items() if key[1] == filt]
            for a, b in pairs:
                for key in ['doc_hash', 'prompt_hash', 'target_hash']:
                    assert a[key] == b[key], (task, key)
                assert a['arguments'] == b['arguments'], (task, 'model inputs')
            for metric in ['acc', 'acc_norm', 'exact_match']:
                if metric in pairs[0][0]:
                    result[f'{task}/{metric}/{filt}'] = paired(
                        [a[metric] for a,b in pairs], [b[metric] for a,b in pairs])
    return dict(base_inference=base['target_drift']['inference'],
        adapted_inference=adapted['target_drift']['inference'],
        limited=base['target_drift']['smoke_limit'] is not None, metrics=result)


training = read(ROOT/'artifacts'/f'{RUN}-training-status.json')
original_report = read(RESULTS/'report.json')
selected = read(RESULTS/'selected-checkpoint.json')
baseline = read(MODELS/'base-zero-adapter/validation.json')
cycles = {f'cycle-{i:02d}': read(MODELS/f'cycle-{i:02d}/validation.json') for i in [1,2]}
fit = read(RESULTS/'fitting-comparison.json')
prompts = rows(DATA/'prompts.jsonl')
by_id = {r['id']: r for r in prompts}
assert len(by_id) == len(prompts)
rollouts = rows(DATA/'rollouts.jsonl')
checks = rows(DATA/'continuation-checks.jsonl')
selected_blocks = rows(DATA/'selected-blocks.jsonl')
counters = training['counters']
audit = dict(prompt_partitions=dict(Counter(r['partition'] for r in prompts)),
    training_domains=dict(Counter(r['domain'] for r in prompts if r['partition']=='train')),
    unique_rollout_prompts=len({r['prompt_id'] for r in rollouts}), rollout_records=len(rollouts),
    rollout_steps=dict(Counter(r['step'] for r in rollouts)),
    rollout_output_tokens=sum(len(r['output_ids']) for r in rollouts),
    draft_proposals=sum(b['proposed_draft_tokens'] for r in rollouts for b in r['trace']),
    continuation_checks=len(checks), continuation_passes=sum(r['passed'] for r in checks),
    continuation_output_tokens=sum(len(r['normal_output_ids'])+len(r['edited_output_ids']) for r in checks),
    selected_block_records=len(selected_blocks),
    selected_block_domains=dict(Counter(r['domain'] for r in selected_blocks)),
    selected_block_collection_steps=dict(Counter(r['collection_step'] for r in selected_blocks)))
partition_prompts = {part:{r['prompt'].strip() for r in prompts if r['partition']==part}
                     for part in ['train','validation','monitor']}
audit['exact_prompt_intersections'] = {a+'/'+b:len(partition_prompts[a] & partition_prompts[b])
    for a,b in [('train','validation'), ('train','monitor'), ('validation','monitor')]}
assert not any(audit['exact_prompt_intersections'].values())
assert audit['rollout_output_tokens'] == counters['rollout_output_tokens']
assert audit['draft_proposals'] == counters['rollout_draft_proposals']
assert audit['continuation_checks'] == counters['continuation_pairs_checked']
assert audit['continuation_passes'] == counters['continuation_pairs_passed']
assert audit['continuation_output_tokens'] == counters['continuation_output_tokens']
assert all(by_id[r['prompt_id']]['partition']=='train' for r in selected_blocks)
assert all(by_id[r['prompt_id']]['partition']=='train' for r in checks)

speed = {}
for side in ['base', 'adapted']:
    repeats = [read(RESULTS/f'{side}-speed-r{i}.json') for i in range(3)]
    all_records = [r for d in repeats for r in d['records']]
    groups = defaultdict(list)
    for r in all_records:
        groups[r['id']].append(r)
    speed[side] = dict(spec_tps=sum(r['spec_tokens'] for r in all_records)/sum(r['spec_seconds'] for r in all_records),
        spec_seconds=sum(r['spec_seconds'] for r in all_records),
        ar_tps=sum(r['tokens'] for r in all_records)/sum(r['ar_seconds'] for r in all_records),
        spec_output_tokens=sum(r['spec_tokens'] for r in all_records),
        ar_output_tokens=sum(r['tokens'] for r in all_records), runs=len(all_records),
        exact_ar_spec_matches=sum(r['identical'] for r in all_records),
        capped_spec_runs=sum(r['spec_tokens']==512 for r in all_records),
        capped_ar_runs=sum(r['tokens']==512 for r in all_records),
        repeat_tps=[d['summary']['spec_tokens_per_second'] for d in repeats],
        mean_accepted_raw=repeats[0]['summary']['mean_accepted_draft_tokens'],
        groups={key:dict(tokens=sum(r['spec_tokens'] for r in group),
                          seconds=sum(r['spec_seconds'] for r in group)) for key,group in groups.items()})
keys = list(speed['base']['groups'])
assert set(keys) == set(speed['adapted']['groups'])
ratio = speed['adapted']['spec_tps']/speed['base']['spec_tps']
rng = np.random.default_rng(17)
draws = []
for _ in range(10000):
    selected_keys = rng.choice(keys, len(keys))
    tp = {}
    for side in ['base', 'adapted']:
        group = speed[side]['groups']
        tp[side] = sum(group[k]['tokens'] for k in selected_keys)/sum(group[k]['seconds'] for k in selected_keys)
    draws.append(tp['adapted']/tp['base'])
speed['adapted_over_base_ratio'] = ratio
speed['descriptive_prompt_cluster_bootstrap_95_ratio'] = np.quantile(draws,[.025,.975]).tolist()

functional = {}
for side in ['base','adapted']:
    p = FOLLOWUP/f'{side}-functional-complete.json'
    if not p.exists():
        raise RuntimeError('Functional completion pending: '+side)
    done = read(p)
    assert done['complete'] and len(done['records']) == 128
    partial = read(RESULTS/f'{side}-functional.json')
    assert done['records'][:len(partial['records'])] == partial['records']
    functional[side] = done
fp = {}
old = {r['id']: r for r in functional['base']['records']}
for domain in ['math','code']:
    pairs = [(old[r['id']],r) for r in functional['adapted']['records'] if r['domain']==domain]
    assert all(a['prompt']==b['prompt'] for a,b in pairs)
    fp[domain] = paired([a['check']['passed'] for a,b in pairs], [b['check']['passed'] for a,b in pairs])
quality = dict(overnight_unmerged_64=quality_pair(RESULTS/'base-quality.json',RESULTS/'adapted-quality.json'))
for name, base, adapted in [
    ('full_winogrande_merged', FOLLOWUP/'base-full-winogrande.json', FOLLOWUP/'adapted-full-winogrande.json'),
    ('merged_64', RESULTS/'base-quality.json', FOLLOWUP/'adapted-merged-quality-64.json')]:
    if not adapted.exists():
        raise RuntimeError('Quality check pending: '+name)
    quality[name] = quality_pair(base, adapted)
wino = quality['full_winogrande_merged']['metrics']['winogrande/acc/none']
merged_drift = read(FOLLOWUP/'selected-merged-drift.json')
zero = read(FOLLOWUP/'zero-merged-drift.json')
assert all(d['forward_kl_nats']==0 and d['argmax_flip_rate']==0 for d in zero['summary'].values())
assert all(r['identical'] for r in zero['generations'])
drift_pass = all(r['forward_kl_nats'] <= .0005 and r['tail_kl_nats'] <= .005 for r in merged_drift['summary'].values())
fitting = [dict(variant=r['variant'], learning_rate=r['learning_rate'],
    baseline=r['before']['mean_accepted_draft_tokens'], unmerged=r['fitted']['mean_accepted_draft_tokens'],
    merged=r['merged']['mean_accepted_draft_tokens'], merged_kl=r['merged']['drift'],
    monitor_pass=r['monitor']['meets_measured_drift_budgets']) for r in fit['results']]
report = dict(run_name=RUN, status='complete_with_limitations', built_utc=datetime.now(timezone.utc).isoformat(),
    conclusion='No demonstrated useful speed gain; the complete per-task quality criterion is not established.',
    quality_budget_certified=False, selected_checkpoint=selected, training=training,
    audit=audit, fitting=fitting, cycle_validation=cycles, baseline_validation=baseline,
    refresh=rows(RESULTS/'refresh-summary.jsonl'), speed=speed, functional=fp, quality=quality,
    unmerged_drift=read(RESULTS/'distribution-drift.json')['summary'],
    merged_drift=merged_drift['summary'], merged_drift_pass=drift_pass,
    original_jobs=original_report['jobs'], followup_jobs=read(FOLLOWUP/'status.json'),
    agent_tracker=read(FOLLOWUP/'goal-completion.json'),
    full_suite_missing=['ARC Challenge 1172', 'HellaSwag 10042', 'GSM8K 1319', 'MBPP 257'],
    uncertainty_note='Bootstrap intervals describe the observed paired sample. Fixed small subsets do not establish population noninferiority. Regression-risk bounds prevent zero-disagreement bootstrap intervals from being treated as proof.',
    source_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in [ROOT/'scripts/mdpd_functional_eval.py', ROOT/'scripts/evaluate_drift.py',
                             ROOT/'scripts/evaluate_quality.py', Path(__file__)]})
(RESULTS/'final-report.json').write_text(json.dumps(report,indent=2)+'\n')

lines = [f'# MDPD final report: {RUN}', '', f'Built: {report["built_utc"]}.', '',
    '**Result: no demonstrated useful speed gain. The complete per-task quality criterion is not established.**', '',
    f'The selected adapter is cycle-01, at step {selected["step"]}. Training ran 64 steps in two cycles.',
    'It stopped because the fresh/replay mixing rule supplied 31 checked blocks; the next cycle needs at least 32.',
    'Both cycles met the measured monitor and validation drift limits. No rollback was needed.', '',
    f'Speculative throughput was {speed["base"]["spec_tps"]:.3f} to {speed["adapted"]["spec_tps"]:.3f} tokens/second '
    f'({(ratio-1)*100:+.3f}%). The descriptive paired prompt bootstrap ratio interval is '
    f'{speed["descriptive_prompt_cluster_bootstrap_95_ratio"]}. This is a small eight-prompt workload.',
    'AR and speculative outputs did not always match exactly, so this timing does not establish lossless greedy decoding.', '',
    '## Run history and time', '',
    'The existing GPU compute job ended at about 03:29 IST. It was not stopped or changed.',
    'r01 passed its disposable GPU smoke test but stopped before an MDPD update. Code prompts omitted the required function names.',
    'The correction supplies function signatures with pass bodies; it does not supply solution bodies.',
    'r02 collected 144 responses and 21 checked blocks, below the required 32. It made no MDPD update.',
    'r03 reused that valid collection and the same validation/monitor partitions. Counters below include r02 once.',
    'The r03 training worker ran from 04:02:17 to 05:52:53 IST (1 h 50 min 35 s), including collection and checks.',
    'The original runner finished at 07:13:03 IST.',
    'The retained eight-hour deadline was 11:39:47 IST. The agent reached its usage limit; the independent runner continued.',
    'The user then requested continuation. Merged drift checks, completion of partial functional checks, full WinoGrande,',
    'and the merged 64-example harness were run after the original window. No further training was done.', '',
    'The goal tracker is complete. It recorded 502,058 agent tokens and 79 min 23 s of activity.',
    'These tracker figures are separate from experiment generation tokens and GPU job wall time.', '',
    '## Data generation and token counts', '',
    'Yes: MDPD generated draft proposals, target rollout responses, and paired checked continuations.',
    'It then trained the target adapter against projected soft teachers and original-target preservation teachers.',
    'The drafter and the original reference target were frozen. Forced prefixes were used only for data checks.', '',
    '| Item | Count |', '|---|---:|']
for key,value in counters.items():
    lines.append(f'| {key} | {value:,} |')
lines += ['', f'The three target-output counters sum to {counters["rollout_output_tokens"]+counters["continuation_output_tokens"]+counters["development_output_tokens"]:,} tokens.',
    'This excludes draft proposals, prompts, training forward/backward tokens, smoke checks, r01, and final evaluation generation.',
    'The 512,940 proposal tokens are speculative attempts, not additional committed target response tokens.',
    'rollouts.jsonl stores output token IDs and block traces. selected-blocks.jsonl stores the 175 checked block records',
    'and prefix plans. Full-vocabulary soft teachers are reconstructed from the frozen original target during updates;',
    'they are not stored as a second complete set of generated responses.',
    'The 596 rollout records are 548 initial responses (500 training, 24 validation, 24 monitor) plus two refreshes of 24.',
    'The 500 training prompts comprise 240 math, 64 code, and 196 general-language prompts.',
    'Training, validation, and monitor prompt IDs are disjoint. Final math/code checks use separate test splits.',
    f'There are {audit["selected_block_records"]} selected block records: '
    f'{audit["selected_block_domains"]}. The 260 passed pair checks include replay rechecks and are not 260 unique edits.',
    'General-language examples supplied preservation anchors, with no unchecked general-language edits.',
    'The counters were independently recomputed from saved rollout and continuation records and matched.', '',
    '## Fitting controls', '',
    'The fitting set had 32 checked blocks (29 math, 3 code) and 12 general monitor blocks.',
    'Its baseline was 1.954545 accepted draft tokens/block. This differs from the fixed validation baseline.',
    'Each control started from the original target and ran 32 steps on matched exposure. These are six independent models,',
    'not 192 cumulative updates to the selected adapter. Base tensors and LoRA were reset before the two-cycle pilot.', '',
    '| Loss | LR | Unmerged accepted/block | Merged BF16 accepted/block | Merged mean KL | Monitor |',
    '|---|---:|---:|---:|---:|---|']
for r in fitting:
    lines.append(f'| {r["variant"]} | {r["learning_rate"]:g} | {r["unmerged"]:.6f} | {r["merged"]:.6f} | {r["merged_kl"]["mean_kl"]:.8f} | pass |')
lines += ['', 'The projected teacher passed the fitting gate at LR 3e-5. Its merged gain was 0.386364 tokens/block.',
    'The monitor column uses unmerged PEFT. Merged KL in this table is pooled over the 44 diagnostic blocks.',
    'Hinge and CE had larger fitting gains at that LR. This does not show that MDPD outperforms those controls.', '',
    'The projected trial also had lower pooled merged KL. These trials match LR and exposure; they do not',
    'supply a full held-out comparison at equal measured drift.', '',
    '## Full pilot and fixed validation', '',
    '| Checkpoint | Step | Math | Code | General | Overall accepted/block | Drift budgets |',
    '|---|---:|---:|---:|---:|---:|---|']
for name,step,d in [('original',0,baseline)]+[(name,i*32,d) for i,(name,d) in enumerate(cycles.items(),1)]:
    ds=d['domains']
    lines.append(f'| {name} | {step} | {ds["math"]["mean_accepted_draft_tokens"]:.6f} | '
                 f'{ds["code"]["mean_accepted_draft_tokens"]:.6f} | {ds["general"]["mean_accepted_draft_tokens"]:.6f} | '
                 f'{d["mean_accepted_draft_tokens"]:.6f} | {d["meets_measured_drift_budgets"]} |')
lines += ['', 'Validation used 72 fixed blocks (24/domain) from 24 held-out training-split prompts, with unmerged PEFT inference.',
    'The improvement is three more accepted tokens across 72 blocks. Cycle 2 tied cycle 1, so the earlier checkpoint stayed selected.',
    'All three added validation tokens were in code. Math and general-language acceptance stayed unchanged.',
    'Both cycles retained development correctness: math 7/8 and code 5/8; no correct-to-incorrect regression was recorded.',
    'After cycle 1, refresh supplied 3 fresh and 59 replay blocks, mixed down to 35. After cycle 2 it supplied 5 fresh',
    'and 26 replay blocks, or 31 total. The run stopped at this selection gate.', '',
    'Settings: BF16 SDPA; rank-8/alpha-16 LoRA on o_proj/down_proj in layers 34/35; 303,104 trainable parameters.',
    'Frozen drafter feature taps: [1, 9, 17, 25, 33]. LR 3e-5; AdamW weight decay 0; gradient accumulation 4; clip 1.',
    'Projected edit/block preservation/ordinary anchor weights: 0.5/0.25/0.25. Margin 0.1; local cost cap 0.02;',
    'minimum planned gain 2; initial selector permits one changed decision per block. Rollout cap 512;',
    'continuation cap 2048; context cap 3072; 32 updates/cycle; at most 64 selected blocks/cycle.', '',
    'The training API reported peak allocated GPU memory of 9.239 GiB. This excludes allocator reserves and driver memory.',
    'There was one training seed (17). The three timing repeats measured that same trained model.', '',
    '## Drift after BF16 merging', '',
    'The zero-step control returned exactly zero KL and no argmax flips, and its short generations matched.',
    'The selected adapter was merged and compared with a separate immutable original target.',
    'The 64 reference contexts cover 22 code, 21 language, and 21 math contexts, for 9,242 teacher-forced tokens.',
    'Limits: mean forward KL <= 0.0005 nats/token and mean of the highest 10% token KL values <= 0.005, per domain.', '',
    '| Domain | Tokens | Mean forward KL | Top-10% mean KL | Argmax flips (%) |',
    '|---|---:|---:|---:|---:|']
for domain,r in merged_drift['summary'].items():
    lines.append(f'| {domain} | {r["tokens"]} | {r["forward_kl_nats"]:.8f} | {r["tail_kl_nats"]:.8f} | {r["argmax_flip_rate"]*100:.4f} |')
lines += ['', f'All measured merged drift limits passed: {drift_pass}. All 12 short (64-token cap) paired generations matched.',
    'The overnight unmerged mean KL was 0.00020939. The JSON report retains both inference modes.',
    'Teacher-forced KL and short generation matches do not establish task-quality noninferiority.', '',
    '## Throughput', '',
    'Three alternating base/adapted repeats used the same eight prompts: three math, three code, two MT-Bench first turns.',
    'Timing uses merged BF16 inference, includes prefill and host overhead, and caps each response at 512 tokens.', '',
    '| Model | Spec tokens/s, pooled | AR tokens/s, pooled | Spec output tokens | Exact AR/spec matches |',
    '|---|---:|---:|---:|---:|']
for side in ['base','adapted']:
    r=speed[side]
    lines.append(f'| {side} | {r["spec_tps"]:.3f} | {r["ar_tps"]:.3f} | {r["spec_output_tokens"]} | {r["exact_ar_spec_matches"]}/{r["runs"]} |')
lines += ['', f'Base repeat rates: {speed["base"]["repeat_tps"]}.', f'Adapted repeat rates: {speed["adapted"]["repeat_tps"]}.',
    'Each side reached the output cap on one workload per repeat (3/24 runs). Output lengths differ between models.',
    f'Raw accepted draft tokens/block changed from {speed["base"]["mean_accepted_raw"]:.6f} to {speed["adapted"]["mean_accepted_raw"]:.6f}.',
    'These raw statistics retain proposals beyond end-of-output caps. They are not the fixed validation statistic.',
    'Exact AR/spec agreement was 9/24 for base and 6/24 for adapted. The cause of each mismatch was not isolated.',
    'Do not treat these measurements as proof of lossless speculation or a reliable throughput win.', '',
    '## Functional diagnostics', '',
    'The overnight jobs timed out at 20 minutes each. The base had 64 math and 55 code outputs; the adapted model had',
    '64 math and 61 code outputs. Follow-up resumed only missing examples and preserved all prior outputs exactly.',
    'Both now have 64 math and 64 code examples, with greedy original/merged BF16 generation and a 2048-token cap.',
    'Math checks require a completed numeric boxed final answer. Code checks run cached tests in an isolated bwrap process.',
    'Code prompts expose required function signatures only. Tests have CPU, memory, process, file, and wall-time limits.', '',
    '| Domain | Base correct | Adapted correct | Change (pp) | Regressions | Paired bootstrap 95% (pp) |',
    '|---|---:|---:|---:|---:|---|']
for domain,r in fp.items():
    lines.append(f'| {domain} | {r["base_correct"]}/{r["examples"]} | {r["adapted_correct"]}/{r["examples"]} | '
                 f'{r["delta_pp"]:+.4f} | {r["regressions"]} | {r["descriptive_paired_bootstrap_95_pp"]} |')
lines += ['', 'These are local diagnostics, not full standard benchmark pass@1 scores. Incomplete outputs fail.',
    'The local functional math check and the harness use different samples, prompts, and answer rules.',
    'The code extractor combines fenced code blocks; extra demonstration code or absent imports can fail a test.',
    'Saved stderr records those failures. No final-test result was used to select training teachers.', '',
    '## Task-quality harness', '',
    'All harness pairs use identical task definitions, pinned dataset revisions, chat templates, limits, and seeds.',
    'ARC Challenge/HellaSwag/WinoGrande use the installed harness multiple-choice protocol; GSM8K uses five-shot',
    'generation with a 512-token cap. Its strict and flexible answer filters are shown separately.',
    'The original overnight adapted check used unmerged PEFT. The follow-up uses merged BF16, matching timing.', '',
    '| Evaluation | Task/metric/filter | N | Base (%) | Adapted (%) | Change (pp) | Regressions | Bootstrap 95% (pp) |',
    '|---|---|---:|---:|---:|---:|---:|---|']
for label,pair in quality.items():
    for task,r in pair['metrics'].items():
        lines.append(f'| {label} | {task} | {r["examples"]} | {r["base_percent"]:.4f} | {r["adapted_percent"]:.4f} | '
                     f'{r["delta_pp"]:+.4f} | {r["regressions"]} | {r["descriptive_paired_bootstrap_95_pp"]} |')
lines += ['', 'Merging changed decisions in the small samples: the unmerged WinoGrande drop and ARC gain were absent',
    'after merging on the same 64 examples. The full-set WinoGrande result also uses merged inference.',
    'The larger set alone therefore does not explain the change from the earlier unmerged diagnostic.', '',
    f'Full WinoGrande: {wino["base_correct"]}/{wino["examples"]} correct for base and '
    f'{wino["adapted_correct"]}/{wino["examples"]} for adapted. There were {wino["regressions"]} regressions and '
    f'{wino["improvements"]} improvements. The measured aggregate drop is within 1 pp for this complete task.',
    f'The one-sided 95% regression-risk upper bound is {wino["one_sided_95_regression_risk_upper_pp"]:.4f} pp under binomial sampling assumptions.',
    'The remaining harness tasks used only 64 examples each.',
    'Full ARC Challenge (1,172), HellaSwag (10,042), GSM8K (1,319), and MBPP (257) were not completed in this run.',
    'The complete one-percentage-point criterion is therefore not certified. Small-sample bootstrap intervals,',
    'especially [0,0] intervals from no observed changes, do not establish that criterion. The JSON also gives',
    'a one-sided 95% exact regression-risk upper bound; with zero regressions in 64 examples it is about 4.57 pp.', '',
    '## Jobs, failures, and records', '',
    '| Original job | Status |', '|---|---|']
lines += [f'| {j["name"]} | {j["status"]} |' for j in original_report['jobs']]
lines += ['', '| Follow-up job | Status |', '|---|---|']
lines += [f'| {j["name"]} | {j["status"]} |' for j in report['followup_jobs']['jobs']]
lines += ['', 'The original functional timeout records remain unchanged. Completed versions are in followup/.',
    'The two merged drift jobs and baseline functional completion were run directly; their JSON files and logs are also in followup/.',
    'The first nvitop command used an absent environment executable. /usr/bin/nvitop 1.5.2 then ran successfully.',
    'It confirmed the RTX 3090, driver 595.99.02, 24 GiB VRAM, and no other compute process before follow-up.',
    'The environment is viplol: torch 2.6.0+cu124, transformers 4.57.6, PEFT 0.18.1, lm_eval 0.4.13.',
    'All 34 CPU tests passed before training and after the follow-up code changes (artifacts/mdpd-final-tests.log).',
    'The functional resume path was compiled, rejected a mismatched adapter,',
    'and was checked against the original partial files after completing actual missing examples.', '',
    f'- [Selected adapter configuration]({MODELS}/cycle-01/adapter_config.json); '
    f'[adapter weights]({MODELS}/cycle-01/adapter_model.safetensors).',
    f'- Other checkpoints, optimizer/RNG state, source.zip, run config, and integrity manifest: `{MODELS}`.',
    f'- Prompts, anchors, rollouts, proposals, candidates, and checked continuations: `{DATA}`.',
    f'  [Rollouts]({DATA}/rollouts.jsonl), [selected blocks]({DATA}/selected-blocks.jsonl), '
    f'[continuation checks]({DATA}/continuation-checks.jsonl).',
    f'- Logs, fitting controls, monitors, original report, and this report: `{RESULTS}`.',
    '- Original and queued follow-up commands and job times: report.json and followup/status.json.',
    '- Direct merged drift and baseline completion settings: their JSON metadata and logs in followup/.',
    f'- [Machine-readable final analysis]({RESULTS}/final-report.json). '
    f'[Analysis source]({FOLLOWUP}/build-report.py).',
    '- Weight hashes: artifacts/mdpd-weight-integrity.json. All four model shards matched recorded SHA-256 hashes.',
    '  Target revision: 1cfa9a7208912126459214e8b04321603b3df60c.',
    '  Drafter revision: b74e3a329c4d963783143b1e970d95b002be72bd.', '',
    '## Interpretation', '',
    'The projected-teacher implementation passed numerical tests and could fit selected blocks with limited measured drift.',
    'The gain transferred weakly to fixed held-out blocks and gave only a 0.6% point estimate on the small timing workload.',
    'The fitting controls did not establish an advantage over hinge or CE. Quality evidence is incomplete, and exact',
    'AR/spec decoding agreement is not established. Keep the selected adapter as a research checkpoint; this run does',
    'not support a speed-and-quality success claim. A further large run should first resolve decoding agreement and',
    'increase the yield of fresh checked blocks, then use independent repeats and the full declared quality suites.', '']
(RESULTS/'final-report.md').write_text('\n'.join(lines))
print(json.dumps(dict(report=str(RESULTS/'final-report.md'), audit=audit, functional=fp,
                     speed_ratio=ratio, drift_pass=drift_pass),indent=2))
