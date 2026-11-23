"""vd-v1 stage D2: train and evaluate the admission judge on the D1 labels (CPU only).

Inputs:
- ``results/vd-v1/d1-labels.jsonl`` (written by ``vd_v1_d1_grade.py``): one row per branch, with the candidate
  scalars and the labels d_correct (branch pass - strict pass) and value_k8.
- ``<d1-dir>/features/<split>/<prompt id with ':' and '/' as '_'>.npz``: h_t and h_after (C, H) float16 and
  cid (C,) in candidate order. The script joins them to the labels by (prompt_id, cid).
- ``<d1-dir>/record/dev/`` and ``<d1-dir>/features/dev/``: the dev candidates for the online threshold.

Folds. 5 folds of prompts from a stable hash: fold = int(sha256('0:' + prompt_id)) mod 5.

Models (inputs: the scalars gap, best_logp, logp_c, entropy, rank_log, position, omega (standardised) and
the one-hot token classes of c and r; B and B_v also take h_t and h_after):
- A: multinomial logistic regression of d_correct (3 classes, balanced class weights), L2 strength by CV.
- B: MLP. h_t and h_after (standardised) each go through a linear layer 2560 -> 256; the two results and the
  scalars are concatenated; 2 hidden layers of 256 (ReLU, dropout); 3 outputs; class-weighted cross-entropy.
- A_v: ridge regression of value_k8 on the scalars, alpha by CV. B_v: the MLP of B with 1 output (MSE).
- Safety score m(x) = P(+1) - P(-1), the predicted E[d_correct | x]. The class weights change only the training
  loss: the export lowers the output bias of class c by log(w_c), so m(x) refers to the natural class rates.
  Value score = the predicted value_k8.

Cross-fitting (main analysis). For each fold k, each model is trained on the other 4 folds and scores fold k.
Hyperparameters come from those 4 folds only: A and A_v by inner CV over the 4 folds; B and B_v use fixed
pre-set hyperparameters, and the number of epochs comes from early stopping on one inner prompt fold
((k + 1) mod 5); the model is then trained again on all 4 folds for that number of epochs. All main metrics,
the policy check and the decision use the pooled out-of-fold scores of all prompts. Scores of different folds
come from different models, so pooled AUCs count only pairs inside one fold, and the policy check selects inside
each fold. Fold 4 alone (models trained on folds 0-3) is a secondary line.

Metrics (95% cluster-bootstrap CIs over prompts, prompts drawn inside each domain, 2000 resamples, seed 0):
- harm AUC: strict-pass rows; P(m of a d = -1 row < m of a d = 0 row), ties count one half; pairs inside a fold.
- help AUC: strict-fail rows; P(m of a d = +1 row > m of a d = 0 row); pairs inside a fold.
- within-prompt harm AUC: the harm AUC with pairs only inside one prompt, pooled over the prompts that have both
  labels (sum of concordant pairs / sum of pairs).
- value models: R^2 and Spearman of the predicted value_k8. All by domain and by gap tier too. AUCs and value
  metrics count each sampled branch once (no IPW).
- Policy check at a matched rate (IPW weights 1/incl_prob): inside each fold, r4 = the weighted share of the
  candidates with gap <= 4; the judge set = the weighted top-r4 share by score (one threshold per fold; rows tied
  at the threshold share the rest). Compared with the gap <= 4 set and with a random selection at the same rate
  (each candidate selected with probability r4: the mean over all candidates): mean d_correct (points per
  admission), value_k8, omega + 1 and d_len, and the differences.

Decision: see DECISION_TEXT (pre-registered). The 97.5% CIs are the 1.25 and 98.75 percentiles.

Online threshold, per model: the deployable model is trained on all 5 folds (hyperparameters by CV over all 5
folds). It scores all dev candidates; theta = the n4-th largest score, n4 = the number of dev candidates with
gap <= 4. Thus the number of dev candidates with score >= theta equals n4 (more only when scores tie at theta).
Outputs: ``configs/vd-v1/judge-<model>.json`` (AdmissionConfig), ``.spec.json`` and ``.npz`` (load with
``admission.judge_from_spec(spec_path)``), and ``results/vd-v1/d2-judge.md`` and ``.json``.
"""
import os

os.environ.setdefault('HF_DATASETS_OFFLINE', '1')
os.environ.setdefault('HF_HUB_OFFLINE', '1')

import argparse
import copy
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

import common
import admission as A
import vd_v1_correctness as C
import vd_v1_d1_grade as G

LABELS = 'results/vd-v1/d1-labels.jsonl'
D1_DIR = G.D1_DIR
OUTPUT_DIR = 'results/vd-v1'
CONFIGS_DIR = 'configs/vd-v1'
OUTPUT_NAME = 'd2-judge'
SCALARS = ('gap', 'best_logp', 'logp_c', 'entropy', 'rank_log', 'position', 'omega')
CLASSES = (-1, 0, 1)
SAFETY = ('A', 'B')
VALUE = ('A_v', 'B_v')
MODELS = SAFETY + VALUE
HIDDEN_MODELS = ('B', 'B_v')
N_FOLDS = 5
TEST_FOLD = 4
FOLD_SEED = 0
C_GRID = (0.001, 0.01, 0.1, 1.0, 10.0)
ALPHA_GRID = (0.1, 1.0, 10.0, 100.0, 1000.0)
MLP_CFG = dict(proj=256, hidden=256, layers=2, dropout=0.2, lr=1e-3, weight_decay=1e-4, batch=256, max_epochs=60,
               patience=8)
GAP_REF = 4.0
CONFIG_FIELDS = dict(enabled=True, max_gap=8.0, per_block=2, k_min=1, budget_rate=0.028, budget_base=2)
RESAMPLES = G.RESAMPLES
SEED = G.SEED
CHUNK = 250  # bootstrap resamples per block (limits memory)
THETA_NONE = 1e9  # theta when no dev candidate has gap <= 4: the judge admits nothing
GO_VALUE_RATIO = 1.03
GO_VALUE_MARGIN = -0.5  # points per admission
SCORE_CHUNK = 4096
STD_FLOOR = 1e-6

DECISION_TEXT = [
    'Pre-registered decision (set before the D1 data existed; the script computes it):',
    '- GO-safety if, for model A or model B: (i) the 95% CI lower bound of the within-prompt harm AUC is > 0.5, '
    'AND (ii) the judge-set minus gap<=4-set difference in mean d_correct has a 97.5% CI (Bonferroni over 2 '
    'models) entirely above 0.',
    '- GO-value if, for A_v or B_v: the ratio of mean value_k8 (judge set / gap<=4 set) is >= 1.03 with its '
    '97.5% CI lower bound > 1.0, AND the d_correct difference has a 97.5% CI lower bound >= -0.5 points per '
    'admission.',
    '- Otherwise NO-GO (outcome O2 of section 5: the fixed gate is the result).',
]
CROSSFIT_TEXT = (
    'Cross-fitting rule (set with the decision, before the data): 5 prompt folds from a stable hash of prompt_id '
    '(seed 0). For each fold k, every model is trained on the other 4 folds (hyperparameters chosen inside those 4 '
    'folds only) and scores fold k. All main metrics, the matched-rate policy check and the decision use the pooled '
    'out-of-fold scores of all prompts, with a cluster bootstrap over prompts. Scores of different folds come from '
    'different models and are not comparable in absolute terms. Thus the pooled harm and help AUCs count only pairs '
    'inside one fold, and the policy check applies the top-r4 selection inside each fold (threshold per fold at the '
    'weighted r4 share of that fold) and then pools the selected rows. Fold-4-only numbers (models trained on folds '
    '0-3) are a secondary line; they do not change the decision.')


# ---------------------------------------------------------------- data

def fold_of(prompt_id, seed=FOLD_SEED, n=N_FOLDS):
    return int(hashlib.sha256(f'{seed}:{prompt_id}'.encode()).hexdigest(), 16) % n


def load_label_rows(path):
    path = Path(path)
    if not path.is_file():
        raise G.MissingInput(f'{path} does not exist (run vd_v1_d1_grade.py first)')
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def stack_features(items, features_dir):
    """Join items [(prompt_id, cid, payload)] with the feature files. Return (kept payloads, h_t, h_after, missing)."""
    by_pid = {}
    for pid, cid, payload in items:
        by_pid.setdefault(pid, []).append((int(cid), payload))
    kept, hts, has = [], [], []
    missing = dict(no_file=0, no_cid=0)
    for pid in sorted(by_pid):
        path = Path(features_dir) / f'{G.sanitize_id(pid)}.npz'
        if not path.is_file():
            missing['no_file'] += len(by_pid[pid])
            continue
        with np.load(path) as z:
            cids, ht, ha = z['cid'].astype(np.int64), z['h_t'], z['h_after']
        pos = {int(c): i for i, c in enumerate(cids)}
        for cid, payload in by_pid[pid]:
            i = pos.get(cid)
            if i is None:
                missing['no_cid'] += 1
                continue
            kept.append(payload)
            hts.append(ht[i])
            has.append(ha[i])
    if not kept:
        return kept, None, None, missing
    return kept, np.stack(hts).astype(np.float32), np.stack(has).astype(np.float32), missing


def arrays_from_rows(rows, h_t, h_after):
    D = dict(scalars=np.asarray([[float(r[k]) for k in SCALARS] for r in rows], dtype=np.float64),
             class_c=np.asarray([int(r.get('class_c', -1)) for r in rows], dtype=np.int64),
             class_r=np.asarray([int(r.get('class_r', -1)) for r in rows], dtype=np.int64),
             h_t=h_t, h_after=h_after)
    if rows and 'd_correct' in rows[0]:
        D.update(d=np.asarray([int(r['d_correct']) for r in rows], dtype=np.int64),
                 value=np.asarray([float(r['value_k8']) for r in rows], dtype=np.float64),
                 gap=np.asarray([float(r['gap']) for r in rows], dtype=np.float64),
                 omega=np.asarray([float(r['omega']) for r in rows], dtype=np.float64),
                 d_len=np.asarray([float(r['d_len']) for r in rows], dtype=np.float64),
                 ipw=1.0 / np.asarray([float(r['incl_prob']) for r in rows], dtype=np.float64),
                 tier=np.asarray([-1 if r.get('tier') is None else int(r['tier']) for r in rows], dtype=np.int64),
                 strict_pass=np.asarray([bool(r['strict_pass']) for r in rows]),
                 domain=np.asarray([r['domain'] for r in rows]),
                 prompt_id=np.asarray([r['prompt_id'] for r in rows]),
                 fold=np.asarray([fold_of(r['prompt_id']) for r in rows], dtype=np.int64))
    return D


def load_dataset(labels_path, features_dir):
    rows = load_label_rows(labels_path)
    kept, ht, ha, missing = stack_features([(r['prompt_id'], r['cid'], r) for r in rows], features_dir)
    if not kept:
        raise G.MissingInput(f'no label row has features in {features_dir}')
    return arrays_from_rows(kept, ht, ha), dict(label_rows=len(rows), joined=len(kept), **missing)


def load_dev_candidates(d1_dir, split='dev'):
    """Dev candidates with features: (arrays with scalars, classes, h_t, h_after, gap; counts)."""
    info = G.load_records(d1_dir, split)
    items = [(pid, c['cid'], dict(c, prompt_id=pid)) for pid, rec in sorted(info['records'].items())
             for c in rec['candidates']]
    kept, ht, ha, missing = stack_features(items, Path(d1_dir) / 'features' / split)
    counts = dict(records=len(info['records']), candidates=len(items), joined=len(kept), **missing)
    if not kept:
        return None, counts
    D = arrays_from_rows(kept, ht, ha)
    D['gap'] = np.asarray([float(c['gap']) for c in kept], dtype=np.float64)
    return D, counts


def take(D, idx):
    return {k: (v[idx] if isinstance(v, np.ndarray) else v) for k, v in D.items()}


# ---------------------------------------------------------------- models

def scalar_stats(D, idx):
    x = D['scalars'][idx]
    std = x.std(axis=0)
    return dict(scalar_mean=x.mean(axis=0).astype(np.float32),
                scalar_std=np.where(std > STD_FLOOR, std, 1.0).astype(np.float32))


def hidden_stats(D, idx):
    out = {}
    for key, name in (('h_t', 'h_t'), ('h_after', 'h_a')):
        h = D[key][idx].astype(np.float64)
        std = h.std(axis=0)
        out[f'{name}_mean'] = h.mean(axis=0).astype(np.float32)
        out[f'{name}_std'] = np.where(std > STD_FLOOR, std, 1.0).astype(np.float32)
    return out


def linear_inputs(D, idx, stats):
    return A.mlp_scalar_inputs(D['scalars'][idx], D['class_c'][idx], D['class_r'][idx], stats['scalar_mean'],
                               stats['scalar_std'], True)


def balanced_weights(y):
    """{class: n / (K * n_class)} over the classes present (sklearn 'balanced')."""
    present, n_c = np.unique(y, return_counts=True)
    return {int(c): len(y) / (len(present) * k) for c, k in zip(present, n_c)}


def spec_for(model):
    hidden = model in HIDDEN_MODELS
    out = dict(type='mlp', scalars=list(SCALARS), class_onehot=True, use_hidden=hidden,
               output='expected_delta' if model in SAFETY else 'value')
    if model in SAFETY:
        out['classes'] = list(CLASSES)
    return out


def logistic_arrays(clf, cw, n_in):
    """Softmax layer over CLASSES from a fitted LogisticRegression, with the class-weight bias correction."""
    W = np.zeros((len(CLASSES), n_in), dtype=np.float64)
    b = np.full(len(CLASSES), -30.0)
    classes = [int(c) for c in clf.classes_]
    if len(classes) == 2:  # sklearn keeps one row: logit of classes[1] against classes[0]
        b[CLASSES.index(classes[0])] = 0.0
        W[CLASSES.index(classes[1])] = clf.coef_[0]
        b[CLASSES.index(classes[1])] = clf.intercept_[0]
    else:
        for k, c in enumerate(classes):
            W[CLASSES.index(c)] = clf.coef_[k]
            b[CLASSES.index(c)] = clf.intercept_[k]
    for c in classes:
        b[CLASSES.index(c)] -= math.log(cw[c])
    return dict(w0=W.astype(np.float32), b0=b.astype(np.float32))


def fit_linear(D, idx, model, hp):
    """Fit A (hp = C) or A_v (hp = alpha) on rows idx. Return (arrays, raw model, stats, class weights)."""
    from sklearn.linear_model import LogisticRegression, Ridge
    stats = scalar_stats(D, idx)
    X = linear_inputs(D, idx, stats)
    if model == 'A':
        y = D['d'][idx]
        cw = balanced_weights(y)
        clf = LogisticRegression(C=hp, class_weight=cw, max_iter=5000, tol=1e-6)
        clf.fit(X, y)
        return dict(stats, **logistic_arrays(clf, cw, X.shape[1])), clf, stats, cw
    reg = Ridge(alpha=hp)
    reg.fit(X, D['value'][idx])
    arrays = dict(stats, w0=np.asarray(reg.coef_, dtype=np.float32).reshape(1, -1),
                  b0=np.asarray([reg.intercept_], dtype=np.float32))
    return arrays, reg, stats, None


def linear_val_loss(D, tr, va, model, hp):
    """Validation loss of a linear model fitted on tr: class-weighted log loss (A) or squared error (A_v). (sum, n)."""
    _, raw, stats, cw = fit_linear(D, tr, model, hp)
    X = linear_inputs(D, va, stats)
    if model == 'A':
        y = D['d'][va]
        proba = raw.predict_proba(X)
        col = {int(c): k for k, c in enumerate(raw.classes_)}
        p = np.asarray([proba[i, col[c]] if c in col else 1e-15 for i, c in enumerate(y)])
        w = np.asarray([cw.get(int(c), 1.0) for c in y])
        return float(-(w * np.log(np.clip(p, 1e-15, 1.0))).sum()), float(w.sum())
    err = raw.predict(X) - D['value'][va]
    return float((err ** 2).sum()), float(len(va))


def select_linear(D, idx, model, cv_folds):
    """Choose C or alpha by CV over cv_folds (inside idx), then fit on all of idx."""
    grid = C_GRID if model == 'A' else ALPHA_GRID
    losses = {}
    for hp in grid:
        total, n = 0.0, 0.0
        for v in cv_folds:
            tr, va = idx[D['fold'][idx] != v], idx[D['fold'][idx] == v]
            if len(tr) and len(va):
                s, k = linear_val_loss(D, tr, va, model, hp)
                total, n = total + s, n + k
        losses[hp] = total / n if n else float('inf')
    best = min(grid, key=lambda h: (losses[h], grid.index(h)))
    arrays = fit_linear(D, idx, model, best)[0]
    return arrays, dict(selected=best, cv_loss={f'{h:g}': (None if not np.isfinite(v) else v) for h, v in losses.items()})


class JudgeNet(torch.nn.Module):
    """Model B: the forward pass equals admission.MlpJudge.forward (dropout is off at evaluation)."""

    def __init__(self, n_in, h_dim, n_out, cfg):
        super().__init__()
        self.proj_t = torch.nn.Linear(h_dim, cfg['proj'])
        self.proj_a = torch.nn.Linear(h_dim, cfg['proj'])
        dims = [n_in + 2 * cfg['proj']] + [cfg['hidden']] * cfg['layers']
        self.body = torch.nn.ModuleList(torch.nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))
        self.head = torch.nn.Linear(dims[-1], n_out)
        self.drop = torch.nn.Dropout(cfg['dropout'])

    def forward(self, x, ht, ha):
        z = torch.cat([x, self.proj_t(ht), self.proj_a(ha)], dim=1)
        for lin in self.body:
            z = self.drop(torch.relu(lin(z)))
        return self.head(z)


def mlp_tensors(D, idx, stats):
    x = torch.from_numpy(linear_inputs(D, idx, stats))
    ht = torch.from_numpy(((D['h_t'][idx] - stats['h_t_mean']) / stats['h_t_std']).astype(np.float32))
    ha = torch.from_numpy(((D['h_after'][idx] - stats['h_a_mean']) / stats['h_a_std']).astype(np.float32))
    return x, ht, ha


def train_mlp(D, tr, va, model, cfg, epochs=None, seed=SEED):
    """Train B (model 'B') or B_v ('B_v') on rows tr.

    epochs None: early stopping on rows va (patience cfg['patience'], at most cfg['max_epochs']); else train
    exactly `epochs` epochs. Return (net, stats, aux, best epoch, validation history).
    """
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    stats = dict(scalar_stats(D, tr), **hidden_stats(D, tr))
    x, ht, ha = mlp_tensors(D, tr, stats)
    safety = model in SAFETY
    if safety:
        cw = balanced_weights(D['d'][tr])
        weight = torch.tensor([cw.get(c, 1.0) for c in CLASSES], dtype=torch.float32)
        y = torch.from_numpy(D['d'][tr] + 1)
        loss_fn = torch.nn.CrossEntropyLoss(weight=weight)
        aux = dict(class_weights=cw)
    else:
        v = D['value'][tr]
        mu, sd = float(v.mean()), float(v.std()) or 1.0
        y = torch.from_numpy(((v - mu) / sd).astype(np.float32))[:, None]
        loss_fn = torch.nn.MSELoss()
        aux = dict(y_mean=mu, y_std=sd)
    net = JudgeNet(x.shape[1], ht.shape[1], len(CLASSES) if safety else 1, cfg)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    if epochs is None:
        xv, htv, hav = mlp_tensors(D, va, stats)
        yv = torch.from_numpy(D['d'][va] + 1) if safety else \
            torch.from_numpy(((D['value'][va] - aux['y_mean']) / aux['y_std']).astype(np.float32))[:, None]
    best, best_epoch, best_state, history, bad = float('inf'), 0, copy.deepcopy(net.state_dict()), [], 0
    n_epochs = cfg['max_epochs'] if epochs is None else int(epochs)
    for epoch in range(1, n_epochs + 1):
        net.train()
        order = torch.randperm(len(x), generator=gen)
        for lo in range(0, len(x), cfg['batch']):
            b = order[lo:lo + cfg['batch']]
            opt.zero_grad()
            loss = loss_fn(net(x[b], ht[b], ha[b]), y[b])
            loss.backward()
            opt.step()
        if epochs is not None:
            continue
        net.eval()
        with torch.no_grad():
            val = float(loss_fn(net(xv, htv, hav), yv))
        history.append(val)
        if val < best - 1e-9:
            best, best_epoch, best_state, bad = val, epoch, copy.deepcopy(net.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg['patience']:
                break
    if epochs is None:
        net.load_state_dict(best_state)
    else:
        best_epoch = n_epochs
    net.eval()
    return net, stats, aux, best_epoch, history


def mlp_arrays(net, stats, aux, model):
    """npz arrays of admission.MlpJudge from a trained JudgeNet (bias correction or target scale in the head)."""
    t = {k: v.detach().cpu().numpy().astype(np.float64) for k, v in net.state_dict().items()}
    arrays = dict(stats, proj_t_w=t['proj_t.weight'], proj_t_b=t['proj_t.bias'], proj_a_w=t['proj_a.weight'],
                  proj_a_b=t['proj_a.bias'])
    names = [f'body.{i}' for i in range(len(net.body))] + ['head']
    for i, name in enumerate(names):
        arrays[f'w{i}'], arrays[f'b{i}'] = t[f'{name}.weight'], t[f'{name}.bias']
    last = len(names) - 1
    if model in SAFETY:
        b = arrays[f'b{last}'].copy()
        for k, c in enumerate(CLASSES):
            if c in aux['class_weights']:
                b[k] -= math.log(aux['class_weights'][c])
        arrays[f'b{last}'] = b
    else:
        arrays[f'w{last}'] = arrays[f'w{last}'] * aux['y_std']
        arrays[f'b{last}'] = arrays[f'b{last}'] * aux['y_std'] + aux['y_mean']
    return {k: np.asarray(v, dtype=np.float32) for k, v in arrays.items()}


def select_mlp(D, idx, model, val_folds, cfg, seed=SEED):
    """Epochs by early stopping on each fold in val_folds (inside idx); median; train on all of idx."""
    best_epochs, histories = [], []
    for v in val_folds:
        tr, va = idx[D['fold'][idx] != v], idx[D['fold'][idx] == v]
        if not len(tr) or not len(va):
            continue
        _, _, _, e, hist = train_mlp(D, tr, va, model, cfg, seed=seed)
        best_epochs.append(max(e, 1))
        histories.append([round(h, 5) for h in hist])
    epochs = int(round(float(np.median(best_epochs)))) if best_epochs else cfg['max_epochs']
    net, stats, aux, _, _ = train_mlp(D, idx, None, model, cfg, epochs=epochs, seed=seed)
    return mlp_arrays(net, stats, aux, model), dict(val_folds=list(val_folds), best_epochs=best_epochs,
                                                    epochs=epochs, val_history=histories)


def fit_model(D, idx, model, cv_folds, cfg, seed=SEED, mlp_val_folds=None):
    if model in HIDDEN_MODELS:
        return select_mlp(D, idx, model, mlp_val_folds if mlp_val_folds is not None else cv_folds, cfg, seed)
    return select_linear(D, idx, model, cv_folds)


def judge_of(model, arrays):
    return A.MlpJudge(spec_for(model), arrays)


def score_rows(judge, D, idx=None):
    idx = np.arange(len(D['scalars'])) if idx is None else np.asarray(idx)
    out = np.empty(len(idx))
    for lo in range(0, len(idx), SCORE_CHUNK):
        part = idx[lo:lo + SCORE_CHUNK]
        out[lo:lo + len(part)] = judge.batch(
            D['scalars'][part], D['class_c'][part], D['class_r'][part],
            D['h_t'][part] if judge.use_hidden else None, D['h_after'][part] if judge.use_hidden else None)
    return out


def crossfit(D, model, cfg, seed=SEED, log=print):
    """Out-of-fold scores for all rows, and the selection per fold."""
    oof = np.full(len(D['d']), np.nan)
    info = []
    for k in range(N_FOLDS):
        test = np.flatnonzero(D['fold'] == k)
        train = np.flatnonzero(D['fold'] != k)
        if not len(test):
            info.append(dict(fold=k, n_test=0))
            continue
        inner = [f for f in range(N_FOLDS) if f != k]
        t0 = time.time()
        arrays, sel = fit_model(D, train, model, inner, cfg, seed, mlp_val_folds=[(k + 1) % N_FOLDS])
        oof[test] = score_rows(judge_of(model, arrays), D, test)
        info.append(dict(fold=k, n_train=len(train), n_test=len(test), seconds=round(time.time() - t0, 1), **sel))
        log(f'{model}: fold {k} done ({len(test)} test rows, {time.time() - t0:.1f} s)')
    return oof, info


# ---------------------------------------------------------------- statistics

def auc_parts(score, label, W):
    """Weighted pair sums over all pairs: (num, den) arrays of shape (r,). W: (r, n) row weights.

    num = sum over positive i and negative j of W_i W_j ([s_i > s_j] + 0.5 [s_i = s_j]); den = sum W_i * sum W_j.
    """
    order = np.argsort(score, kind='mergesort')
    s, lab = score[order], label[order].astype(bool)
    starts = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
    Wo = W[:, order]
    Gp = np.add.reduceat(Wo * lab, starts, axis=1)
    Gn = np.add.reduceat(Wo * ~lab, starts, axis=1)
    below = np.cumsum(Gn, axis=1) - Gn
    return (Gp * (below + 0.5 * Gn)).sum(axis=1), Gp.sum(axis=1) * Gn.sum(axis=1)


def chunks(counts, chunk=CHUNK):
    for lo in range(0, counts.shape[0], chunk):
        yield counts[lo:lo + chunk].astype(np.float64)


def ci_pair(values, level=0.95):
    lo, hi = G.ci(values, level)
    return [lo, hi]


def fold_auc(score, label, rows, fold, rp, counts):
    """AUC with pairs only inside one fold. rows: boolean mask of the rows that take part."""
    idx = np.flatnonzero(rows)
    out = dict(n_pos=int(label[idx].sum()), n_neg=int((~label[idx]).sum()), auc=None, ci=[None, None])
    if not out['n_pos'] or not out['n_neg']:
        return out
    groups = [idx[fold[idx] == f] for f in np.unique(fold[idx])]
    num = den = 0.0
    for g in groups:
        a, b = auc_parts(score[g], label[g], np.ones((1, len(g))))
        num, den = num + a[0], den + b[0]
    out['auc'] = float(num / den) if den else None
    boot = []
    for cw in chunks(counts):
        num, den = np.zeros(len(cw)), np.zeros(len(cw))
        for g in groups:
            a, b = auc_parts(score[g], label[g], cw[:, rp[g]])
            num, den = num + a, den + b
        with np.errstate(divide='ignore', invalid='ignore'):
            boot.append(num / den)
    out['ci'] = ci_pair(np.concatenate(boot))
    return out


def within_auc(score, label, rows, rp, counts):
    """AUC with pairs only inside one prompt, pooled over the prompts that have both labels."""
    idx = np.flatnonzero(rows)
    P = counts.shape[1]
    num_p, den_p = np.zeros(P), np.zeros(P)
    order = idx[np.argsort(rp[idx], kind='mergesort')]
    if len(order):
        cuts = np.flatnonzero(np.r_[True, rp[order][1:] != rp[order][:-1], True])
        for lo, hi in zip(cuts[:-1], cuts[1:]):
            g = order[lo:hi]
            lab = label[g]
            if lab.any() and (~lab).any():
                a, b = auc_parts(score[g], lab, np.ones((1, len(g))))
                num_p[rp[g[0]]], den_p[rp[g[0]]] = a[0], b[0]
    out = dict(prompts=int((den_p > 0).sum()), pairs=int(den_p.sum()), auc=None, ci=[None, None])
    if den_p.sum() > 0:
        out['auc'] = float(num_p.sum() / den_p.sum())
        with np.errstate(divide='ignore', invalid='ignore'):
            boot = (counts @ num_p) / (counts @ den_p)
        out['ci'] = ci_pair(boot)
    return out


def weighted_midranks(values, W):
    """Midranks of values when row i occurs W[:, i] times (ties share the mean rank). (r, n)."""
    order = np.argsort(values, kind='mergesort')
    v = values[order]
    new = np.r_[True, v[1:] != v[:-1]]
    starts, gid = np.flatnonzero(new), np.cumsum(new) - 1
    G = np.add.reduceat(W[:, order], starts, axis=1)
    rank = np.cumsum(G, axis=1) - G + (G + 1) / 2
    out = np.empty(W.shape)
    out[:, order] = rank[:, gid]
    return out


def weighted_corr(x, y, W):
    sw = W.sum(axis=1, keepdims=True)
    mx, my = (W * x).sum(axis=1, keepdims=True) / sw, (W * y).sum(axis=1, keepdims=True) / sw
    cov = (W * (x - mx) * (y - my)).sum(axis=1)
    vx, vy = (W * (x - mx) ** 2).sum(axis=1), (W * (y - my) ** 2).sum(axis=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        return cov / np.sqrt(vx * vy)


def value_cell(y, pred, rows, rp, counts):
    idx = np.flatnonzero(rows)
    out = dict(n=len(idx), r2=None, r2_ci=[None, None], spearman=None, spearman_ci=[None, None])
    if len(idx) < 3:
        return out
    yy, pp, rr = y[idx], pred[idx], rp[idx]
    P = counts.shape[1]
    sums = np.stack([np.bincount(rr, weights=w, minlength=P) for w in
                     (np.ones(len(idx)), yy, yy ** 2, (yy - pp) ** 2)], axis=1)  # (P, 4)

    def r2(S):
        sst = S[..., 2] - S[..., 1] ** 2 / S[..., 0]
        with np.errstate(divide='ignore', invalid='ignore'):
            return 1 - S[..., 3] / sst
    out['r2'] = G.finite(r2(sums.sum(axis=0)))
    out['r2_ci'] = ci_pair(r2(counts @ sums))
    one = np.ones((1, len(idx)))
    out['spearman'] = G.finite(weighted_corr(weighted_midranks(yy, one), weighted_midranks(pp, one), one)[0])
    boot = []
    for cw in chunks(counts):
        W = cw[:, rr]
        boot.append(weighted_corr(weighted_midranks(yy, W), weighted_midranks(pp, W), W))
    out['spearman_ci'] = ci_pair(np.concatenate(boot))
    return out


def top_share(score, W, share):
    """Selection weights in [0, 1]: per row of W, the top `share` of the total weight by score (one threshold).

    Rows tied at the threshold get the same fraction. W: (r, n); share: (r,).
    """
    order = np.argsort(-score, kind='mergesort')
    s = score[order]
    new = np.r_[True, s[1:] != s[:-1]]
    starts, gid = np.flatnonzero(new), np.cumsum(new) - 1
    Wo = W[:, order]
    G_ = np.add.reduceat(Wo, starts, axis=1)
    before = np.cumsum(G_, axis=1) - G_
    target = share[:, None] * Wo.sum(axis=1, keepdims=True)
    frac = np.clip((target - before) / np.where(G_ > 0, G_, 1.0), 0.0, 1.0)
    out = np.empty(W.shape)
    out[:, order] = frac[:, gid]
    return out


POLICY_METRICS = ('d_correct', 'value_k8', 'omega1', 'd_len', 'gap_gt4')
POLICY_SETS = ('judge', 'gap4', 'random')


def policy_sums(D, score, W, ref=GAP_REF):
    """Weighted sums per set for the matched-rate policy check. W: (r, n) cluster weights (IPW is applied here)."""
    ys = dict(d_correct=100.0 * D['d'], value_k8=D['value'], omega1=D['omega'] + 1.0, d_len=D['d_len'],
              gap_gt4=(D['gap'] > ref).astype(float))
    g4 = (D['gap'] <= ref).astype(float)
    r = W.shape[0]
    sums = {s: {m: np.zeros(r) for m in ('w',) + POLICY_METRICS} for s in POLICY_SETS}
    total, total4 = np.zeros(r), np.zeros(r)
    for f in np.unique(D['fold']):
        rows = np.flatnonzero(D['fold'] == f)
        Wf = W[:, rows] * D['ipw'][rows]
        tot = Wf.sum(axis=1)
        tot4 = (Wf * g4[rows]).sum(axis=1)
        r4 = np.divide(tot4, tot, out=np.zeros(r), where=tot > 0)
        sel = top_share(score[rows], Wf, r4)
        for name, S in (('judge', Wf * sel), ('gap4', Wf * g4[rows]), ('random', Wf * r4[:, None])):
            sums[name]['w'] += S.sum(axis=1)
            for m in POLICY_METRICS:
                sums[name][m] += S @ ys[m][rows]
        total, total4 = total + tot, total4 + tot4
    return sums, total, total4


def policy_means(sums, total, total4):
    with np.errstate(divide='ignore', invalid='ignore'):
        means = {s: {m: sums[s][m] / sums[s]['w'] for m in POLICY_METRICS} for s in POLICY_SETS}
        r4 = total4 / total
    return means, r4


def policy_check(D, score, rp, counts):
    """The matched-rate policy check with point values and cluster-bootstrap CIs (95% and 97.5%)."""
    point, ptot, ptot4 = policy_sums(D, score, np.ones((1, len(score))))
    pm, pr4 = policy_means(point, ptot, ptot4)
    boots = []
    for cw in chunks(counts):
        s, t, t4 = policy_sums(D, score, cw[:, rp])
        boots.append(policy_means(s, t, t4))
    bm = {s: {m: np.concatenate([b[0][s][m] for b in boots]) for m in POLICY_METRICS} for s in POLICY_SETS}
    br4 = np.concatenate([b[1] for b in boots])

    def cell(p, b):
        return dict(value=G.finite(p[0]), ci95=ci_pair(b, 0.95), ci975=ci_pair(b, 0.975))
    out = dict(n=len(score), r4=cell(pr4, br4), sets={}, diff_gap4={}, diff_random={})
    for s in POLICY_SETS:
        out['sets'][s] = {m: cell(pm[s][m], bm[s][m]) for m in POLICY_METRICS}
        out['sets'][s]['weight_share'] = G.finite(point[s]['w'][0] / ptot[0]) if ptot[0] else None
    for m in POLICY_METRICS:
        out['diff_gap4'][m] = cell(pm['judge'][m] - pm['gap4'][m], bm['judge'][m] - bm['gap4'][m])
        out['diff_random'][m] = cell(pm['judge'][m] - pm['random'][m], bm['judge'][m] - bm['random'][m])
    with np.errstate(divide='ignore', invalid='ignore'):
        ok_p = pm['gap4']['value_k8'] > 0
        ratio_p = np.where(ok_p, pm['judge']['value_k8'] / pm['gap4']['value_k8'], np.nan)
        ok_b = bm['gap4']['value_k8'] > 0
        ratio_b = np.where(ok_b, bm['judge']['value_k8'] / bm['gap4']['value_k8'], np.nan)
    out['ratio_value'] = cell(ratio_p, ratio_b)
    return out


def groups_of(D, tiers):
    out = [('pooled', np.ones(len(D['d']), dtype=bool))]
    out += [(f'domain {n}', D['domain'] == n) for n in G.DOMAINS if (D['domain'] == n).any()]
    out += [(f'tier {lab}', D['tier'] == k) for k, lab in enumerate(G.tier_labels(tiers)) if (D['tier'] == k).any()]
    return out


def evaluate(D, scores, tiers, models, resamples=RESAMPLES, seed=SEED):
    """All metrics on the rows of D (a subset), with a cluster bootstrap over its prompts."""
    keys = sorted({(d, p) for d, p in zip(D['domain'].tolist(), D['prompt_id'].tolist())})
    pos = {p: i for i, (_, p) in enumerate(keys)}
    rp = np.asarray([pos[p] for p in D['prompt_id'].tolist()], dtype=np.int64)
    counts = G.cluster_counts([d for d, _ in keys], resamples, seed)
    sp = D['strict_pass']
    harm_label, help_label = D['d'] == -1, D['d'] == 1
    out = dict(n=len(D['d']), prompts=len(keys), folds=sorted(set(D['fold'].tolist())), safety={}, value={},
               policy={})
    groups = groups_of(D, tiers)
    for m in models:
        s = scores[m]
        if m in SAFETY:
            out['safety'][m] = {g: dict(harm=fold_auc(-s, harm_label, mask & sp, D['fold'], rp, counts),
                                        help=fold_auc(s, help_label, mask & ~sp, D['fold'], rp, counts),
                                        within_harm=within_auc(-s, harm_label, mask & sp, rp, counts))
                                for g, mask in groups}
        else:
            out['value'][m] = {g: value_cell(D['value'], s, mask, rp, counts) for g, mask in groups}
        out['policy'][m] = policy_check(D, s, rp, counts)
    return out


def decide(ev):
    """The pre-registered decision from an evaluation (see DECISION_TEXT)."""
    out = dict(safety={}, value={})
    for m, cells in ev['safety'].items():
        wp = cells['pooled']['within_harm']
        diff = ev['policy'][m]['diff_gap4']['d_correct']
        i = wp['ci'][0] is not None and wp['ci'][0] > 0.5
        ii = diff['ci975'][0] is not None and diff['ci975'][0] > 0
        out['safety'][m] = dict(within_auc=wp['auc'], within_ci95_low=wp['ci'][0], i=bool(i),
                                d_correct_diff=diff['value'], d_correct_ci975=diff['ci975'], ii=bool(ii),
                                go=bool(i and ii))
    for m in ev['value']:
        ratio = ev['policy'][m]['ratio_value']
        diff = ev['policy'][m]['diff_gap4']['d_correct']
        a = ratio['value'] is not None and ratio['value'] >= GO_VALUE_RATIO and \
            ratio['ci975'][0] is not None and ratio['ci975'][0] > 1.0
        b = diff['ci975'][0] is not None and diff['ci975'][0] >= GO_VALUE_MARGIN
        out['value'][m] = dict(ratio=ratio['value'], ratio_ci975=ratio['ci975'], a=bool(a),
                               d_correct_diff=diff['value'], d_correct_ci975=diff['ci975'], b=bool(b),
                               go=bool(a and b))
    gs = [m for m, v in out['safety'].items() if v['go']]
    gv = [m for m, v in out['value'].items() if v['go']]
    parts = ([f'GO-safety ({", ".join(gs)})'] if gs else []) + ([f'GO-value ({", ".join(gv)})'] if gv else [])
    out['go_safety'], out['go_value'] = gs, gv
    out['outcome'] = ' and '.join(parts) if parts else 'NO-GO'
    return out


# ---------------------------------------------------------------- thresholds and configs

def theta_at_matched_count(scores, gaps, ref=GAP_REF):
    """theta = the n4-th largest score, n4 = number of candidates with gap <= ref."""
    scores, gaps = np.asarray(scores, dtype=float), np.asarray(gaps, dtype=float)
    n4 = int((gaps <= ref).sum())
    if n4 == 0:
        theta = THETA_NONE
    else:
        theta = float(np.sort(scores)[::-1][n4 - 1])
    return dict(theta=theta, n_dev=len(scores), n_gap4=n4, n_at_theta=int((scores >= theta).sum()))


def spec_path_text(path):
    path = Path(path).resolve()
    try:
        return str(path.relative_to(common.ROOT))
    except ValueError:
        return str(path)


def write_judge(configs_dir, model, arrays, theta):
    """Write judge-<model>.json (AdmissionConfig), .spec.json and .npz. Return the paths."""
    configs_dir = Path(configs_dir)
    configs_dir.mkdir(parents=True, exist_ok=True)
    stem = configs_dir / f'judge-{model}'
    npz = stem.with_suffix('.npz')
    np.savez(npz, **arrays)
    spec = dict(spec_for(model), weights=spec_path_text(npz))
    spec_path = Path(f'{stem}.spec.json')
    common.write_json(spec_path, spec)
    cfg = dict(CONFIG_FIELDS, theta=float(theta), name=f'judge-{model}')
    cfg_path = stem.with_suffix('.json')
    common.write_json(cfg_path, {k: cfg[k] for k in A.AdmissionConfig.__dataclass_fields__ if k in cfg})  # loop_guard (2026-11-18) not in CONFIG_FIELDS: default 0
    return dict(config=spec_path_text(cfg_path), spec=spec_path_text(spec_path), weights=spec_path_text(npz))


# ---------------------------------------------------------------- report

def f2(x, digits=3, signed=False):
    if x is None:
        return '-'
    return f'{x:+.{digits}f}' if signed else f'{x:.{digits}f}'


def with_ci(x, ci_, digits=3, signed=False):
    if x is None:
        return '-'
    if not ci_ or ci_[0] is None:
        return f2(x, digits, signed)
    return f'{f2(x, digits, signed)} [{f2(ci_[0], digits, signed)}, {f2(ci_[1], digits, signed)}]'


def ci_text(ci_, digits=3, signed=False):
    if not ci_ or ci_[0] is None:
        return '-'
    return f'[{f2(ci_[0], digits, signed)}, {f2(ci_[1], digits, signed)}]'


def met(flag):
    return 'met' if flag else 'not met'


def decision_lines(dec, label):
    out = [f'**{label}: {dec["outcome"]}**', '']
    for m, v in dec['safety'].items():
        out.append(f'- {m}: within-prompt harm AUC {f2(v["within_auc"])}, 95% CI lower bound '
                   f'{f2(v["within_ci95_low"])} ((i) {met(v["i"])}); d_correct judge - gap<=4 '
                   f'{f2(v["d_correct_diff"], 2, True)} pts, 97.5% CI {ci_text(v["d_correct_ci975"], 2, True)} '
                   f'((ii) {met(v["ii"])}). GO-safety: {"yes" if v["go"] else "no"}.')
    for m, v in dec['value'].items():
        out.append(f'- {m}: value_k8 ratio judge / gap<=4 {f2(v["ratio"])}, 97.5% CI {ci_text(v["ratio_ci975"])} '
                   f'(>= {GO_VALUE_RATIO} with lower bound > 1.0: {met(v["a"])}); d_correct difference '
                   f'{f2(v["d_correct_diff"], 2, True)} pts, 97.5% CI {ci_text(v["d_correct_ci975"], 2, True)} '
                   f'(lower bound >= {GO_VALUE_MARGIN}: {met(v["b"])}). GO-value: {"yes" if v["go"] else "no"}.')
    return out


def auc_table(ev, models):
    out = ['| model | group | harm AUC [95% CI] (pos/neg) | help AUC [95% CI] (pos/neg) | '
           'within-prompt harm AUC [95% CI] (prompts) |', '|---|---|---|---|---|']
    for m in models:
        for g, c in ev['safety'].get(m, {}).items():
            h, p, w = c['harm'], c['help'], c['within_harm']
            out.append(f'| {m} | {g} | {with_ci(h["auc"], h["ci"])} ({h["n_pos"]}/{h["n_neg"]}) | '
                       f'{with_ci(p["auc"], p["ci"])} ({p["n_pos"]}/{p["n_neg"]}) | '
                       f'{with_ci(w["auc"], w["ci"])} ({w["prompts"]}) |')
    return out


def value_table(ev, models):
    out = ['| model | group | rows | R^2 [95% CI] | Spearman [95% CI] |', '|---|---|---:|---|---|']
    for m in models:
        for g, c in ev['value'].get(m, {}).items():
            out.append(f'| {m} | {g} | {c["n"]} | {with_ci(c["r2"], c["r2_ci"])} | '
                       f'{with_ci(c["spearman"], c["spearman_ci"])} |')
    return out


def policy_table(ev, models):
    names = dict(d_correct=('d_correct (pts)', 2), value_k8=('value_k8', 2), omega1=('omega + 1', 2),
                 d_len=('d_len', 1), gap_gt4=('share gap > 4', 3))
    out = []
    for m in models:
        p = ev['policy'][m]
        out += [f'### {m} (r4 = {with_ci(p["r4"]["value"], p["r4"]["ci95"])}, rows {p["n"]})', '',
                '| quantity | judge set | gap<=4 set | random (rate r4) | judge - gap<=4 [95% CI] | 97.5% CI | '
                'judge - random [95% CI] |', '|---|---|---|---|---|---|---|']
        for k, (label, dg) in names.items():
            s = p['sets']
            d4, dr = p['diff_gap4'][k], p['diff_random'][k]
            c975 = ci_text(d4['ci975'], dg, True)
            out.append(f'| {label} | {f2(s["judge"][k]["value"], dg)} | {f2(s["gap4"][k]["value"], dg)} | '
                       f'{f2(s["random"][k]["value"], dg)} | {with_ci(d4["value"], d4["ci95"], dg, True)} | {c975} | '
                       f'{with_ci(dr["value"], dr["ci95"], dg, True)} |')
        rv = p['ratio_value']
        out += ['', f'value_k8 ratio judge / gap<=4: {with_ci(rv["value"], rv["ci95"])} (95%), 97.5% CI '
                f'{ci_text(rv["ci975"])}.', '']
    return out


def render(report):
    out = ['# vd-v1 D2: judge training and evaluation on the D1 labels', '',
           f'Generated: {report["generated"]}. Script: `scripts/vd_v1_d2_judge.py`. Labels: `{report["labels"]}`. '
           f'Features: `{report["features"]}`.', '',
           '## 1. Pre-registered decision', ''] + DECISION_TEXT + ['', CROSSFIT_TEXT, '']
    out += decision_lines(report['decision'], 'Decision (cross-fitted, all prompts)') + ['']
    if report.get('decision_fold4'):
        d4 = report['decision_fold4']
        out += [f'Secondary line, fold 4 only (models trained on folds 0-3): {d4["outcome"]}. '
                + '; '.join(f'{m}: within-prompt harm AUC {f2(v["within_auc"])} (95% lower {f2(v["within_ci95_low"])}), '
                            f'd_correct diff {f2(v["d_correct_diff"], 2, True)} pts' for m, v in d4['safety'].items())
                + ('; ' if d4['value'] else '')
                + '; '.join(f'{m}: value ratio {f2(v["ratio"])}' for m, v in d4['value'].items()) + '.', '']
    c = report['counts']
    out += ['## 2. Data', '',
            f'- Label rows: {c["label_rows"]}; joined with features: {c["joined"]} (no feature file: {c["no_file"]}, '
            f'no cid in the file: {c["no_cid"]}). Prompts: {c["prompts"]}.',
            '- Rows by fold: ' + ', '.join(f'{k}: {v}' for k, v in c['by_fold'].items()) +
            '. Rows by domain: ' + ', '.join(f'{k}: {v}' for k, v in c['by_domain'].items()) + '.',
            '- d_correct counts: ' + ', '.join(f'{k}: {v}' for k, v in c['d_counts'].items()) + '.',
            f'- Scalars: {", ".join(SCALARS)}, plus one-hot token classes of c and r. Hidden size: {c["h_dim"]}.', '',
            '## 3. Models and hyperparameters', '',
            f'- A: multinomial logistic regression, balanced class weights, C from {list(C_GRID)} by inner CV '
            '(class-weighted log loss). A_v: ridge, alpha from '
            f'{list(ALPHA_GRID)} by inner CV (squared error).',
            f'- B and B_v: fixed pre-set hyperparameters {report["mlp_cfg"]}, AdamW. The number of epochs comes from '
            'early stopping on one inner prompt fold ((k + 1) mod 5) of the 4 training folds; then the model is trained '
            'again on the 4 folds for that number of epochs. Deployable B, B_v: median best epoch of early stopping on '
            'each of the 5 folds, then training on all 5 folds.',
            '- Class weights change only the training loss. The export lowers the output bias of class c by log(w_c), '
            'so m(x) = P(+1) - P(-1) estimates E[d_correct | x] at the natural class rates.', '',
            '| model | fold | selected | epochs | seconds |', '|---|---|---|---|---:|']
    for m, info in report['selection'].items():
        for f in info['crossfit']:
            out.append(f'| {m} | {f["fold"]} | {f.get("selected", "-")} | {f.get("epochs", "-")} | '
                       f'{f.get("seconds", "-")} |')
        dep = info.get('deploy') or {}
        out.append(f'| {m} | all (deploy) | {dep.get("selected", "-")} | {dep.get("epochs", "-")} | '
                   f'{dep.get("seconds", "-")} |')
    ev = report['main']
    out += ['', '## 4. Safety models: AUCs (cross-fitted, all prompts)', '',
            'harm AUC: strict-pass rows, d = -1 against d = 0; 0.5 = no signal, above 0.5 = harmful admissions get '
            'lower scores. help AUC: strict-fail rows, d = +1 against d = 0. Pooled AUCs count pairs inside one fold '
            'only. Within-prompt: pairs inside one prompt only. Rows are the sampled branches (no IPW).', '']
    out += auc_table(ev, [m for m in SAFETY if m in ev['safety']])
    out += ['', '## 5. Value models (cross-fitted, all prompts)', '']
    out += value_table(ev, [m for m in VALUE if m in ev['value']])
    out += ['', '## 6. Policy check at a matched rate (cross-fitted, all prompts; main D2 result)', '',
            'IPW weights 1/incl_prob. Inside each fold: r4 = weighted share of candidates with gap <= 4; judge set = '
            'weighted top-r4 share by score (one threshold per fold); the selected rows of all folds are pooled. '
            'random = each candidate selected with probability r4 (the mean over all candidates). d_correct in points '
            'per admission. The gap<=4 set is the candidate set of a first-mismatch rule at 4 nats, not the full '
            'delta-4-k1-m2-ledger rule (a branch has one admission: no ledger, no second admission per block).', '']
    out += policy_table(ev, [m for m in MODELS if m in ev['policy']])
    f4 = report.get('fold4')
    if f4:
        out += ['## 7. Secondary: fold 4 only (models trained on folds 0-3)', '']
        table = auc_table(f4, [m for m in SAFETY if m in f4['safety']])
        out += table[:2] + [line for line in table[2:] if '| pooled |' in line] + ['']
        out += policy_table(f4, [m for m in MODELS if m in f4['policy']])
    out += ['## 8. Online thresholds (dev candidates)', '']
    th = report['thresholds']
    if not th:
        out += [f'No dev candidates with features: {report["dev_counts"]}. No config was written.', '']
    else:
        dc = report['dev_counts']
        out += [f'Dev: {dc["records"]} records, {dc["candidates"]} candidates, {dc["joined"]} with features. theta = '
                'the n4-th largest score of the deployable model, n4 = dev candidates with gap <= 4. Configs: '
                f'enabled, max_gap {CONFIG_FIELDS["max_gap"]}, per_block {CONFIG_FIELDS["per_block"]}, k_min '
                f'{CONFIG_FIELDS["k_min"]}, ledger {CONFIG_FIELDS["budget_rate"]} x committed + '
                f'{CONFIG_FIELDS["budget_base"]}. Not wired into any runner.', '',
                '| model | theta | dev candidates | gap <= 4 | score >= theta | config | spec |',
                '|---|---:|---:|---:|---:|---|---|']
        for m, t in th.items():
            out.append(f'| {m} | {t["theta"]:.6g} | {t["n_dev"]} | {t["n_gap4"]} | {t["n_at_theta"]} | '
                       f'`{t["paths"]["config"]}` | `{t["paths"]["spec"]}` |')
        out += ['']
    out += ['## 9. Limits', '',
            '- A label is one greedy path. Most outcome flips look like a new sample of a fragile prompt (proposal '
            'section 16), so single labels are noisy and the AUCs are expected to be near 0.5.',
            '- The policy check uses single-admission branches. An online judge at gap <= 8 also makes second '
            'admissions in a block and meets the ledger; only a GPU run measures that.',
            '- The online hidden states are bfloat16 on the GPU; the D1 features are float16. The judge casts both to '
            'float32. The small difference is not measured here.',
            '- theta matches the number of dev candidates of the gap <= 4 set, not the online admission rate under '
            'the ledger.']
    return '\n'.join(out) + '\n'


# ---------------------------------------------------------------- main

def run(labels_path, d1_dir, output_dir, configs_dir, models=MODELS, resamples=RESAMPLES, seed=SEED, mlp_cfg=None,
        split='train', write_configs=True, now=None, log=print):
    """Train, evaluate, decide and write the thresholds and configs. Return the report dict."""
    d1_dir, output_dir = Path(d1_dir), Path(output_dir)
    cfg = dict(MLP_CFG, **(mlp_cfg or {}))
    tiers = G.manifest_tiers(G.load_manifest(d1_dir))
    D, counts = load_dataset(labels_path, d1_dir / 'features' / split)
    counts.update(prompts=len(set(D['prompt_id'].tolist())), h_dim=int(D['h_t'].shape[1]),
                  by_fold={int(k): int((D['fold'] == k).sum()) for k in range(N_FOLDS)},
                  by_domain={n: int((D['domain'] == n).sum()) for n in G.DOMAINS},
                  d_counts={int(c): int((D['d'] == c).sum()) for c in CLASSES})
    scores, selection = {}, {}
    for m in models:
        scores[m], info = crossfit(D, m, cfg, seed, log)
        selection[m] = dict(crossfit=info)
    main = evaluate(D, scores, tiers, models, resamples, seed)
    test = np.flatnonzero(D['fold'] == TEST_FOLD)
    fold4 = evaluate(take(D, test), {m: s[test] for m, s in scores.items()}, tiers, models, resamples, seed) \
        if len(test) else None
    report = dict(generated=C.generated_stamp(now), labels=G.show(labels_path),
                  features=G.show(d1_dir / 'features' / split), counts=counts, mlp_cfg=cfg, resamples=resamples,
                  seed=seed, models=list(models), selection=selection, decision_text=DECISION_TEXT,
                  crossfit_text=CROSSFIT_TEXT, main=main, fold4=fold4, decision=decide(main),
                  decision_fold4=decide(fold4) if fold4 else None, thresholds={})
    dev, dev_counts = load_dev_candidates(d1_dir)
    report['dev_counts'] = dev_counts
    for m in models:
        t0 = time.time()
        arrays, sel = fit_model(D, np.arange(len(D['d'])), m, list(range(N_FOLDS)), cfg, seed,
                                mlp_val_folds=list(range(N_FOLDS)))
        selection[m]['deploy'] = dict(sel, seconds=round(time.time() - t0, 1))
        log(f'{m}: deployable model done ({time.time() - t0:.1f} s)')
        if dev is not None:
            th = theta_at_matched_count(score_rows(judge_of(m, arrays), dev), dev['gap'])
            if write_configs:
                th['paths'] = write_judge(configs_dir, m, arrays, th['theta'])
            report['thresholds'][m] = th
    output_dir.mkdir(parents=True, exist_ok=True)
    common.write_json(output_dir / f'{OUTPUT_NAME}.json', report)
    (output_dir / f'{OUTPUT_NAME}.md').write_text(render(report))
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--labels', default=LABELS)
    p.add_argument('--d1-dir', default=D1_DIR, help='D1 directory (features/, record/dev/, manifest.json)')
    p.add_argument('--output-dir', default=OUTPUT_DIR)
    p.add_argument('--configs-dir', default=CONFIGS_DIR)
    p.add_argument('--models', nargs='+', default=list(MODELS), choices=MODELS)
    p.add_argument('--resamples', type=int, default=RESAMPLES)
    p.add_argument('--seed', type=int, default=SEED)
    p.add_argument('--threads', type=int, default=8, help='torch CPU threads (the machine is shared)')
    p.add_argument('--max-epochs', type=int, default=MLP_CFG['max_epochs'])
    p.add_argument('--no-configs', action='store_true', help='do not write configs/vd-v1/judge-*')
    a = p.parse_args(argv)
    torch.set_num_threads(max(1, a.threads))
    try:
        report = run(G.resolve(a.labels), G.resolve(a.d1_dir), G.resolve(a.output_dir), G.resolve(a.configs_dir),
                     tuple(a.models), a.resamples, a.seed, dict(max_epochs=a.max_epochs),
                     write_configs=not a.no_configs)
    except G.MissingInput as exc:
        raise SystemExit(f'error: {exc}') from exc
    print(f'Decision: {report["decision"]["outcome"]}. Wrote {G.show(G.resolve(a.output_dir) / (OUTPUT_NAME + ".md"))}',
          flush=True)


if __name__ == '__main__':
    main()
