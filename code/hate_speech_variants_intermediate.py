# Code exported from notebook/hate_speech_variants_intermediate.ipynb (run the notebook in Colab; shell lines starting with ! are commented out)

# %% [markdown]
# # Same Language, Different Hate — Intermediate Experiments (CS5316)
# 
# Reproduction of Castillo-López, Riabi & Seddah (VarDial 2023) on **HaSCoSVa-2022** (xenophobia), plus the first version of both novelties.
# 
# | Section | What it produces | Report use |
# |---|---|---|
# | 1–3 | Setup, preprocessing, splits | Methodology |
# | 4 | Training/eval engine (one function used everywhere) | Methodology |
# | 5 | **Exp A** — mBERT vs BETO on the full corpus (paper Table 2) | Results: baseline |
# | 6 | **Exp B** — BETO Europe ↔ LatAm zero-shot transfer (paper Table 3) | Results: baseline |
# | 7 | **Exp C (Novelty 1)** — Europe + *k* LatAm tweets, with Europe-only control | Results: preliminary novelty |
# | 8 | Result tables (mean ± std, bootstrap 95% CI), F1-vs-k plot, LaTeX tables | Results |
# | 9 | **Novelty 2 (preliminary)** — hard errors, confidence, unseen-vocabulary analysis | Results: preliminary novelty |
# 
# **Before running:** `Runtime → Change runtime type → T4 GPU`. Then `Runtime → Run all`.
# Every finished run is written to Google Drive immediately, so if Colab disconnects just re-run all cells: finished runs are skipped.

# %% [markdown]
# ## 1. Setup

# %% [cell 2]
# !pip -q install wordsegment

import os, json, random, time, re, gc, copy
import numpy as np, pandas as pd, torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, precision_recall_fscore_support

assert torch.cuda.is_available(), "No GPU found. Runtime -> Change runtime type -> T4 GPU"
DEVICE = torch.device("cuda")
print(torch.cuda.get_device_name(0))

# %% [cell 3]
from google.colab import drive
drive.mount('/content/drive')

PROJECT_DIR = '/content/drive/MyDrive/hate_speech_project'
DATA_PATH   = f'{PROJECT_DIR}/hascosva_2022_anonymized.tsv'
OUT_DIR     = f'{PROJECT_DIR}/outputs'
PRED_DIR    = f'{OUT_DIR}/predictions'
RESULTS_CSV = f'{OUT_DIR}/results.csv'
os.makedirs(PRED_DIR, exist_ok=True)

# If the dataset is not in Drive yet, upload it once from your computer.
if not os.path.exists(DATA_PATH):
    from google.colab import files
    print('Upload hascosva_2022_anonymized.tsv')
    up = files.upload()
    name = list(up.keys())[0]
    with open(DATA_PATH, 'wb') as f:
        f.write(up[name])
print('Data:', DATA_PATH)

# %% [cell 4]
# ---- Experiment configuration (follows the paper unless noted) ----
MODELS = {
    'mBERT': 'bert-base-multilingual-cased',
    'BETO':  'dccuchile/bert-base-spanish-wwm-cased',
}
SEEDS          = [1, 2, 3, 4, 5]   # paper: 5 seeds
NOVELTY_SEEDS  = [1, 2, 3]         # preliminary novelty run (increase to 5 for the final report)
K_VALUES       = [50, 100, 250]    # k = 0 is Exp B (Europe -> LatAm); add 150, 200 for the final report
EPOCHS         = 5                 # paper: best of 5 epochs by dev macro-F1
MAX_LEN        = 128               # not given in paper
BATCH_SIZE     = 32                # not given in paper
LR             = 2e-5              # not given in paper (standard BERT fine-tuning value)
WARMUP_RATIO   = 0.1
SPLIT_SEED     = 42                # data split is fixed; only model init / k-sampling change with the seed

# %% [markdown]
# ## 2. Data and preprocessing
# As in the paper: URLs → `url`, mentions → `@user`, hashtags segmented into words with `wordsegment`.

# %% [cell 6]
from wordsegment import load as ws_load, segment
ws_load()

URL_RE     = re.compile(r'https?://\S+|www\.\S+')
MENTION_RE = re.compile(r'@\w+')
HASHTAG_RE = re.compile(r'#(\w+)')

def preprocess(t):
    t = str(t).replace('\\n', ' ').replace('\n', ' ')
    t = URL_RE.sub('url', t)
    t = MENTION_RE.sub('@user', t)
    t = HASHTAG_RE.sub(lambda m: ' '.join(segment(m.group(1))) or m.group(1), t)
    return re.sub(r'\s+', ' ', t).strip()

raw = pd.read_csv(DATA_PATH, sep='\t')
print('Raw:', raw.shape)
print(pd.crosstab(raw.variation, raw.label, margins=True))

df = raw.drop_duplicates(subset=['text']).reset_index(drop=True)   # 6 exact duplicates removed so no tweet is in train and test
df['clean'] = df['text'].map(preprocess)
df['uid'] = np.arange(len(df))
print(f'After removing duplicates: {len(df)} tweets')
df[['text', 'clean']].sample(5, random_state=0)

# %% [markdown]
# ## 3. Splits
# Per variant: stratified 70/30 train/test, then 20% of train as dev (paper Sec. 4).
# For the transfer experiments, Europe is undersampled to LatAm's size (**840 / 210 / 450**, paper Table 7).
# The Europe tweets left out by undersampling are used as the **control pool** in Novelty 1.

# %% [cell 8]
def split_variant(d):
    tr, te = train_test_split(d, test_size=0.30, stratify=d.label, random_state=SPLIT_SEED)
    tr, dv = train_test_split(tr, test_size=0.20, stratify=tr.label, random_state=SPLIT_SEED)
    return tr, dv, te

def undersample(d, n):
    if len(d) <= n: return d
    keep, _ = train_test_split(d, train_size=n, stratify=d.label, random_state=SPLIT_SEED)
    return keep

eu = df[df.variation == 'europe']; la = df[df.variation == 'latam']
eu_tr_full, eu_dv_full, eu_te_full = split_variant(eu)
la_tr, la_dv, la_te = split_variant(la)

# Comparable-size Europe subsets
eu_tr = undersample(eu_tr_full, len(la_tr))
eu_dv = undersample(eu_dv_full, len(la_dv))
eu_te = undersample(eu_te_full, len(la_te))
eu_control_pool = eu_tr_full[~eu_tr_full.uid.isin(eu_tr.uid)]   # unused Europe train tweets

SPLITS = {
    # full corpus (Exp A)
    'all_train': pd.concat([eu_tr_full, la_tr]), 'all_dev': pd.concat([eu_dv_full, la_dv]),
    'all_test':  pd.concat([eu_te_full, la_te]),
    # comparable-size variant splits (Exp B, C)
    'eu_train': eu_tr, 'eu_dev': eu_dv, 'eu_test': eu_te,
    'la_train': la_tr, 'la_dev': la_dv, 'la_test': la_te,
}
summary = pd.DataFrame({k: [len(v), int(v.label.sum()), f'{v.label.mean():.1%}'] for k, v in SPLITS.items()},
                       index=['n', 'hateful', '% hateful']).T
summary.loc['eu_control_pool'] = [len(eu_control_pool), int(eu_control_pool.label.sum()), f'{eu_control_pool.label.mean():.1%}']
summary

# %% [markdown]
# ## 4. Training / evaluation engine
# One function trains a model, keeps the epoch with the best dev macro-F1, evaluates on every test set, appends the scores to `results.csv` on Drive and saves per-tweet probabilities (needed for Novelty 2). Runs already in `results.csv` are skipped.

# %% [cell 10]
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup

RESULT_COLS = ['run_id', 'exp', 'model', 'source', 'condition', 'k', 'seed', 'test', 'n_train', 'best_epoch',
               'dev_macro_f1', 'macro_f1', 'micro_f1', 'hate_f1', 'hate_precision', 'hate_recall']

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

def done_run_ids():
    if not os.path.exists(RESULTS_CSV): return set()
    return set(pd.read_csv(RESULTS_CSV).run_id)

_tok_cache = {}
def get_tokenizer(name):
    if name not in _tok_cache: _tok_cache[name] = AutoTokenizer.from_pretrained(name)
    return _tok_cache[name]

def make_batches(tok, texts, labels=None, shuffle=False, seed=0):
    idx = np.arange(len(texts))
    if shuffle: np.random.RandomState(seed).shuffle(idx)
    for i in range(0, len(idx), BATCH_SIZE):
        b = idx[i:i + BATCH_SIZE]
        enc = tok([texts[j] for j in b], truncation=True, max_length=MAX_LEN, padding=True, return_tensors='pt')
        enc = {k: v.to(DEVICE) for k, v in enc.items()}
        y = torch.tensor([labels[j] for j in b], device=DEVICE) if labels is not None else None
        yield enc, y

@torch.no_grad()
def predict_proba(model, tok, texts):
    model.eval(); out = []
    for enc, _ in make_batches(tok, texts):
        with torch.autocast('cuda', dtype=torch.float16):
            logits = model(**enc).logits
        out.append(torch.softmax(logits.float(), -1)[:, 1].cpu().numpy())
    return np.concatenate(out)

def scores(y, p, thr=0.5):
    yhat = (p >= thr).astype(int)
    pr, rc, f1, _ = precision_recall_fscore_support(y, yhat, labels=[1], zero_division=0)
    return dict(macro_f1=100 * f1_score(y, yhat, average='macro'),
                micro_f1=100 * f1_score(y, yhat, average='micro'),
                hate_f1=100 * f1[0], hate_precision=100 * pr[0], hate_recall=100 * rc[0])

def run_experiment(run_id, model_key, train_df, dev_df, test_sets, seed, meta=None):
    if run_id in done_run_ids():
        print(f'skip {run_id} (done)'); return
    t0 = time.time(); set_seed(seed)
    name = MODELS[model_key]; tok = get_tokenizer(name)
    model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=2).to(DEVICE)
    Xtr, ytr = train_df.clean.tolist(), train_df.label.tolist()
    steps = EPOCHS * int(np.ceil(len(Xtr) / BATCH_SIZE))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    sch = get_linear_schedule_with_warmup(opt, int(WARMUP_RATIO * steps), steps)
    scaler = torch.amp.GradScaler('cuda')
    best_f1, best_state, best_ep = -1, None, None

    for ep in range(1, EPOCHS + 1):
        model.train()
        for enc, y in make_batches(tok, Xtr, ytr, shuffle=True, seed=seed * 100 + ep):
            opt.zero_grad()
            with torch.autocast('cuda', dtype=torch.float16):
                loss = model(**enc, labels=y).loss
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sch.step()
        dev_f1 = scores(dev_df.label.values, predict_proba(model, tok, dev_df.clean.tolist()))['macro_f1']
        if dev_f1 > best_f1:
            best_f1, best_ep = dev_f1, ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    rows = []
    for test_name, tdf in test_sets.items():
        p = predict_proba(model, tok, tdf.clean.tolist())
        pd.DataFrame({'uid': tdf.uid.values, 'label': tdf.label.values, 'prob': p}) \
          .to_csv(f'{PRED_DIR}/{run_id}__{test_name}.csv', index=False)
        rows.append(dict(run_id=run_id, model=model_key, seed=seed, test=test_name, best_epoch=best_ep,
                         dev_macro_f1=best_f1, n_train=len(train_df), **(meta or {}),
                         **scores(tdf.label.values, p)))
    res = pd.DataFrame(rows).reindex(columns=RESULT_COLS)   # fixed schema so every experiment appends cleanly
    res.to_csv(RESULTS_CSV, mode='a', header=not os.path.exists(RESULTS_CSV), index=False)
    print(f'{run_id}: ' + ', '.join(f"{r['test']}={r['macro_f1']:.1f}" for r in rows)
          + f'  (best ep {best_ep}, {time.time()-t0:.0f}s)')
    del model, opt, best_state; gc.collect(); torch.cuda.empty_cache()

# %% [markdown]
# ## 5. Exp A — mBERT vs BETO on the full corpus (paper Table 2)
# 10 runs, ~1–2 min each on a T4.

# %% [cell 12]
for model_key in ['mBERT', 'BETO']:
    for s in SEEDS:
        run_experiment(f'A_{model_key}_s{s}', model_key, SPLITS['all_train'], SPLITS['all_dev'],
                       {'all': SPLITS['all_test'], 'europe': eu_te_full, 'latam': la_te}, s,
                       meta=dict(exp='A', source='all'))

# %% [markdown]
# ## 6. Exp B — BETO zero-shot transfer between variants (paper Table 3)
# Each model is trained on one variant (dev = same variant) and tested on **both** variants. 10 runs.

# %% [cell 14]
for src in ['eu', 'la']:
    for s in SEEDS:
        run_experiment(f'B_BETO_{src}_s{s}', 'BETO', SPLITS[f'{src}_train'], SPLITS[f'{src}_dev'],
                       {'europe': SPLITS['eu_test'], 'latam': SPLITS['la_test']}, s,
                       meta=dict(exp='B', source={'eu': 'europe', 'la': 'latam'}[src]))

# %% [markdown]
# ## 7. Exp C — Novelty 1: bridging the variant gap
# Train on Europe (840) **+ k LatAm** tweets drawn from the LatAm *training* split (never test).
# **Control:** Europe + k *extra Europe* tweets from the unused Europe pool — separates "LatAm data helps" from "more data helps".
# Dev set stays Europe-only, so model selection never sees LatAm. The k tweets are re-drawn per seed (stratified by label).
# k = 0 is the Exp B Europe→LatAm run. Preliminary: 3 seeds × 3 k × 2 conditions = 18 runs.

# %% [cell 16]
def draw_k(pool, k, seed):
    if k >= len(pool): return pool
    take, _ = train_test_split(pool, train_size=k, stratify=pool.label, random_state=seed)
    return take

for k in K_VALUES:
    for cond, pool in [('latam', SPLITS['la_train']), ('control', eu_control_pool)]:
        for s in NOVELTY_SEEDS:
            extra = draw_k(pool, k, seed=1000 + s)
            train = pd.concat([SPLITS['eu_train'], extra])
            run_experiment(f'C_BETO_{cond}_k{k}_s{s}', 'BETO', train, SPLITS['eu_dev'],
                           {'europe': SPLITS['eu_test'], 'latam': SPLITS['la_test']}, s,
                           meta=dict(exp='C', source='europe', condition=cond, k=k))

# %% [markdown]
# ## 8. Results tables, bootstrap CIs and plot

# %% [cell 18]
R = pd.read_csv(RESULTS_CSV)
rng = np.random.RandomState(0)

def boot_ci(run_id, test, n=1000):
    p = pd.read_csv(f'{PRED_DIR}/{run_id}__{test}.csv')
    y, yhat = p.label.values, (p.prob.values >= 0.5).astype(int)
    vals = [f1_score(y[i], yhat[i], average='macro') for i in (rng.randint(0, len(y), len(y)) for _ in range(n))]
    return 100 * np.percentile(vals, 2.5), 100 * np.percentile(vals, 97.5)

def summarize(d, by):
    g = d.groupby(by)
    out = g.agg(macro_f1=('macro_f1', 'mean'), std=('macro_f1', 'std'), micro_f1=('micro_f1', 'mean'),
                hate_f1=('hate_f1', 'mean'), runs=('macro_f1', 'size'))
    ci = d.apply(lambda r: boot_ci(r.run_id, r.test), axis=1, result_type='expand')
    d = d.assign(ci_lo=ci[0], ci_hi=ci[1])
    out[['ci_lo', 'ci_hi']] = d.groupby(by)[['ci_lo', 'ci_hi']].mean()
    return out.round(1)

PAPER_T2 = {('mBERT', 'all'): 69.6, ('BETO', 'all'): 73.1}
PAPER_T3 = {('europe', 'europe'): 69.6, ('europe', 'latam'): 64.9, ('latam', 'europe'): 62.8, ('latam', 'latam'): 73.3}

print('=== Exp A (Table 2): macro-F1 on the full test set ===')
TA = summarize(R[(R.exp == 'A')], ['model', 'test'])
TA['paper'] = [PAPER_T2.get(i, np.nan) for i in TA.index]
display(TA)

print('=== Exp B (Table 3): BETO, rows = source, cols = target ===')
TB = summarize(R[R.exp == 'B'], ['source', 'test'])
TB['paper'] = [PAPER_T3.get(i) for i in TB.index]
display(TB)

# %% [cell 19]
import matplotlib.pyplot as plt

C = R[R.exp == 'C'].astype({'k': int})
k0 = R[(R.exp == 'B') & (R.source == 'europe') & R.seed.isin(NOVELTY_SEEDS)].assign(k=0)
ceiling = R[(R.exp == 'B') & (R.source == 'latam') & (R.test == 'latam')].macro_f1.mean()

TC = []
for cond in ['latam', 'control']:
    d = pd.concat([k0.assign(condition=cond), C[C.condition == cond]])
    TC.append(d.groupby(['condition', 'test', 'k']).macro_f1.agg(['mean', 'std', 'size']))
TC = pd.concat(TC).round(1).sort_index()

base = TC.loc[('latam', 'latam', 0), 'mean']
is_la = TC.index.get_level_values('test') == 'latam'
TC['gap_closed_%'] = np.where(is_la, (100 * (TC['mean'] - base) / (ceiling - base)).round(1), np.nan)
print(f'Gap on LatAm test: Europe-only {base:.1f} vs LatAm-trained ceiling {ceiling:.1f}')
display(TC)

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for ax, test in zip(axes, ['latam', 'europe']):
    for cond, mk, lab in [('latam', 'o-', 'Europe + k LatAm'), ('control', 's--', 'Europe + k Europe (control)')]:
        t = TC.loc[(cond, test)]
        ax.errorbar(t.index, t['mean'], yerr=t['std'], fmt=mk, capsize=3, label=lab)
    if test == 'latam':
        ax.axhline(ceiling, color='gray', ls=':', label='LatAm-trained (in-variant)')
    ax.set_title(f'Test: {test.capitalize()}'); ax.set_xlabel('k (added training tweets)'); ax.grid(alpha=.3)
axes[0].set_ylabel('Macro-F1'); axes[0].legend(fontsize=8)
plt.tight_layout(); plt.savefig(f'{OUT_DIR}/novelty1_f1_vs_k.pdf'); plt.savefig(f'{OUT_DIR}/novelty1_f1_vs_k.png', dpi=200)
plt.show()

# %% [cell 20]
# LaTeX tables to paste into the IEEE report (also saved to Drive)
def pm(m, s): return f'{m:.1f} $\\pm$ {s:.1f}'
lines = ['% Table: Exp A', '\\begin{tabular}{lcc}\\hline Model & Ours & Paper \\\\ \\hline']
for (m, t), r in TA.xs('all', level='test', drop_level=False).iterrows():
    lines.append(f"{m} & {pm(r.macro_f1, r['std'])} & {r.paper} \\\\")
lines += ['\\hline\\end{tabular}', '', '% Table: Exp B', '\\begin{tabular}{lcc}\\hline Source $\\rightarrow$ Target & Ours & Paper \\\\ \\hline']
for (s, t), r in TB.iterrows():
    lines.append(f"{s.capitalize()} $\\rightarrow$ {t.capitalize()} & {pm(r.macro_f1, r['std'])} & {r.paper} \\\\")
lines += ['\\hline\\end{tabular}', '', '% Table: Novelty 1 (LatAm test)', '\\begin{tabular}{lcc}\\hline k & +LatAm & +Europe (control) \\\\ \\hline']
for k in sorted(TC.loc[('latam', 'latam')].index):
    a, b = TC.loc[('latam', 'latam', k)], TC.loc[('control', 'latam', k)]
    lines.append(f"{k} & {pm(a['mean'], a['std'])} & {pm(b['mean'], b['std'])} \\\\")
lines.append('\\hline\\end{tabular}')
tex = '\n'.join(lines); print(tex)
open(f'{OUT_DIR}/tables.tex', 'w').write(tex)
TA.to_csv(f'{OUT_DIR}/table_expA.csv'); TB.to_csv(f'{OUT_DIR}/table_expB.csv'); TC.to_csv(f'{OUT_DIR}/table_novelty1.csv')

# %% [markdown]
# ## 9. Novelty 2 (preliminary): why does Europe→LatAm transfer fail?
# Uses the saved Exp B predictions of the Europe-trained BETO on the LatAm test set (5 seeds), compared with the LatAm-trained BETO.
# 1. **Hard errors:** tweets misclassified in *every* seed.
# 2. **Confidence:** are errors near the boundary (0.35–0.65) or confident (prob < 0.2 or > 0.8)?
# 3. **Unseen vocabulary:** share of a tweet's words never seen in the Europe training set — compared between hard errors and correct tweets (tests the hypothesis that region-specific words drive errors).
# SHAP and t-SNE are planned for the final report.

# %% [cell 22]
def load_preds(prefix, test, seeds):
    ps = [pd.read_csv(f'{PRED_DIR}/{prefix}_s{s}__{test}.csv').set_index('uid') for s in seeds]
    out = ps[0][['label']].copy()
    P = np.stack([p.loc[out.index, 'prob'].values for p in ps], 1)
    out['mean_prob'] = P.mean(1)
    out['n_wrong'] = ((P >= .5).astype(int) != out.label.values[:, None]).sum(1)
    return out

eu2la = load_preds('B_BETO_eu', 'latam', SEEDS)
la2la = load_preds('B_BETO_la', 'latam', SEEDS)
text = df.set_index('uid').loc[eu2la.index, 'clean']

def tokens(t): return set(re.findall(r'[a-záéíóúñü]+', t.lower())) - {'url', 'user'}
eu_vocab = set().union(*SPLITS['eu_train'].clean.map(tokens))
eu2la['unseen_frac'] = [len(tokens(t) - eu_vocab) / max(1, len(tokens(t))) for t in text]

def bucket(r):
    if r.n_wrong == len(SEEDS): return 'hard error (all seeds wrong)'
    if r.n_wrong == 0: return 'always correct'
    return 'unstable'
eu2la['group'] = eu2la.apply(bucket, axis=1)
eu2la['type'] = np.where(eu2la.label == 1, 'FN (missed hate)', 'FP (false alarm)')
eu2la['conf'] = pd.cut(eu2la.mean_prob, [-.01, .2, .35, .65, .8, 1.01],
                       labels=['confident 0', 'lean 0', 'near boundary', 'lean 1', 'confident 1'])

hard = eu2la[eu2la.group.str.startswith('hard')]
print(f"LatAm test tweets: {len(eu2la)} | hard errors (Europe-trained): {len(hard)} "
      f"| hard errors of LatAm-trained model: {(la2la.n_wrong == len(SEEDS)).sum()}")
display(pd.crosstab(hard.type, hard.conf))
display(eu2la.groupby('group').unseen_frac.agg(['mean', 'count']).round(3))
display(eu2la.groupby(['group', 'label']).unseen_frac.mean().unstack().round(3))

# Words most over-represented among hard false negatives (missed hateful tweets)
fn_text = text.loc[hard[hard.label == 1].index]
from collections import Counter
cnt = Counter(w for t in fn_text for w in tokens(t))
unseen_top = [(w, c) for w, c in cnt.most_common(200) if w not in eu_vocab][:20]
print('Frequent words in missed hateful LatAm tweets that never occur in Europe training data:')
print(unseen_top)

eu2la.join(text).sort_values('mean_prob').to_csv(f'{OUT_DIR}/novelty2_latam_test_analysis.csv')

# %% [markdown]
# ## 10. Run log
# Quick check of everything finished so far (useful after a disconnect).

# %% [cell 24]
R = pd.read_csv(RESULTS_CSV)
R.groupby('exp').run_id.nunique()
