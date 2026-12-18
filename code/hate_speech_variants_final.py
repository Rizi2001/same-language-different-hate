# Code exported from notebook/hate_speech_variants_final.ipynb (run the notebook in Colab; shell lines starting with ! are commented out)

# %% [markdown]
# # Same Language, Different Hate — Final Experiments (CS5316)
# 
# Reproduction of Castillo-López, Riabi & Seddah (VarDial 2023) on **HaSCoSVa-2022** (xenophobia), and the two extensions from our proposal.
# 
# **Group:** Muhammad Daud (25280105), Rizwan Karim (25280048), Sarmad (25280037), Zahra Aslam (25280093)
# 
# | RQ | Question | Hypothesis |
# |---|---|---|
# | RQ1 (reproduction) | Does BETO beat mBERT, and does performance drop across Spanish variants? | Yes to both, as in the paper (Tables 2–3) |
# | RQ2 (novelty 1) | How many Latin American tweets must be added to European training data to close the gap? | 150–250 tweets close most of it, and extra European tweets do not |
# | RQ3 (novelty 2) | Why do cross-variant models misclassify tweets? | Errors are confident misses driven by region-specific slurs |
# 
# | Section | Content | Changes since the intermediate report |
# |---|---|---|
# | 1–3 | Setup, preprocessing, splits | Spanish-aware hashtag segmenter (the English one split *SueñoAmericano* into *sue o americano*) |
# | 4 | Training / evaluation engine | dev-tuned threshold, per-class scores, training time, TF-IDF baseline, model saving |
# | 5 | **Exp A** — mBERT vs BETO vs TF-IDF on the full corpus (paper Table 2) | TF-IDF baseline, segmenter ablation |
# | 5b | **Exp M** — mBERT vs BETO on misogyny, MisoCorpus-2020 (paper Table 2, women column) | new |
# | 6 | **Exp B** — Europe ↔ LatAm zero-shot transfer (paper Table 3) | TF-IDF baseline, segmenter ablation |
# | 7 | **Exp D** — why the Europe in-variant score does not reproduce | new, incl. class-weighted loss and duplicate check |
# | 8 | **Exp C (Novelty 1)** — source + *k* target tweets, with same-variant control | k = 150, 200; 5 seeds; LatAm → Europe direction |
# | 9 | Result tables, bootstrap CIs, significance tests, plots, LaTeX | pooled target-vs-control test, trend test |
# | 10 | **Novelty 2** — paper Tables 4–5, hard errors, *veneco* split, SHAP, t-SNE, error categories | SHAP, t-SNE neighbourhoods, manual categories |
# | 10b | Alternate dataset: Multilingual HateCheck (Spanish), zero-shot | new |
# | 11 | Findings, hypothesis verdicts, limitations, run log | |
# 
# **v2 changes (after the first full run):** (1) mBERT is also run with the paper's English hashtag segmenter, so the BETO vs mBERT margin can be reported under the paper's own preprocessing; (2) the per-k test in Novelty 1 is now a paired t-test over matched seeds (it was an unpaired Welch test); (3) the keyword table also reports the share of hateful tweets that contain each keyword; (4) Exp D also checks near-duplicates shared between training and test sets; (5) HateCheck accuracy by target group is saved to a CSV.
# Runs already in `results.csv` are skipped, so with the earlier outputs in Drive only the 5 new mBERT runs are trained (~7 min); everything else is analysis on saved predictions and models.
# 
# **Before running:** `Runtime → Change runtime type → T4 GPU`, then `Runtime → Run all` (about 1 h 45 min on a T4, of which ~30 min is Exp M).
# Every finished run is written to Google Drive immediately; after a disconnect just run all cells again and finished runs are skipped.

# %% [markdown]
# ## 1. Setup

# %% [cell 2]
# !pip -q install wordsegment wordfreq shap
# !python -m spacy download es_core_news_sm -q

import os, re, gc, time, random, warnings
from collections import Counter
import numpy as np, pandas as pd, torch
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, precision_recall_fscore_support
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from transformers import logging as transformers_logging

transformers_logging.set_verbosity_error()
transformers_logging.disable_progress_bar()
warnings.filterwarnings('ignore', category=FutureWarning)
pd.set_option('display.width', 160)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
USE_MIXED_PRECISION = DEVICE.type == 'cuda'
print(torch.cuda.get_device_name(0) if USE_MIXED_PRECISION else 'No GPU found. Runtime -> Change runtime type -> T4 GPU')

SERIES_COLORS = ['#257de0', '#f47230', '#00b894', '#f2a600']
DISPLAY_NAME = {'europe': 'Europe', 'latam': 'LatAm'}
plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                     'grid.alpha': 0.25, 'axes.edgecolor': '#666666', 'font.size': 10})

# %% [cell 3]
from google.colab import drive
drive.mount('/content/drive')

PROJECT_DIR = '/content/drive/MyDrive/hate_speech_project'
DATA_PATH = f'{PROJECT_DIR}/hascosva_2022_anonymized.tsv'
OUTPUT_DIR = f'{PROJECT_DIR}/outputs_final'          # intermediate-report runs stay untouched in outputs/
PREDICTION_DIR = f'{OUTPUT_DIR}/predictions'
SAVED_MODEL_DIR = f'{OUTPUT_DIR}/saved_models'
FIGURE_DIR = f'{OUTPUT_DIR}/figures'
RESULTS_CSV = f'{OUTPUT_DIR}/results.csv'
MISOCORPUS_PATH = f'{PROJECT_DIR}/misocorpus-spanish-2020.csv'   # optional, for the misogyny version of Exp A
for folder in [PREDICTION_DIR, SAVED_MODEL_DIR, FIGURE_DIR]:
    os.makedirs(folder, exist_ok=True)

if not os.path.exists(DATA_PATH):
    from google.colab import files
    print('Upload hascosva_2022_anonymized.tsv')
    uploaded_files = files.upload()
    with open(DATA_PATH, 'wb') as data_file:
        data_file.write(next(iter(uploaded_files.values())))
print('Data:', DATA_PATH)

# %% [cell 4]
# ---- Experiment configuration (follows the paper unless noted) ----
MODELS = {
    'mBERT': 'bert-base-multilingual-cased',
    'BETO':  'dccuchile/bert-base-spanish-wwm-cased',
}
SEEDS               = [1, 2, 3, 4, 5]     # paper: 5 seeds
K_VALUES            = [50, 100, 150, 200, 250]
RESPLIT_SEEDS       = [7, 2023]           # extra train/test splits for the Europe diagnostic (Exp D)
RESPLIT_MODEL_SEEDS = [1, 2, 3]
EPOCHS              = 5                   # paper: best of 5 epochs by dev macro-F1
MAX_LEN             = 128                 # not given in paper
BATCH_SIZE          = 32                  # not given in paper
INFERENCE_BATCH_SIZE = 128
LR                  = 2e-5                # not given in paper (standard BERT value)
WARMUP_RATIO        = 0.1
WEIGHT_DECAY        = 0.01
SPLIT_SEED          = 42                  # main split, identical to the intermediate report
MAIN_SEGMENTER      = 'spanish'           # 'english' = wordsegment, as in the paper
INTERPRETATION_SEED = 1                   # models of this seed are saved for SHAP / t-SNE
SHAP_MAX_EVALS      = 300

# %% [markdown]
# ## 2. Data and preprocessing
# As in the paper: URLs → `url`, mentions → `@user`, hashtags segmented into words.
# 
# The paper uses `wordsegment`, which is trained on English and drops every character outside `a–z`, so Spanish hashtags come out broken (`#SueñoAmericano` → `sue o americano`, `#Cristianismo` → `cristian is mo`).
# Our segmenter first splits CamelCase hashtags on capital letters. Lower-case hashtags are split with a Viterbi search over Spanish word frequencies from `wordfreq`, the most frequent English words (some hashtags are in English) and word counts from the corpus itself, so that regional words such as *venecos* are not broken up.
# Both versions of the text are kept, and the English segmenter is used once more in an ablation (Sections 5–6).

# %% [cell 6]
from wordsegment import load as load_english_segmenter, segment as english_segment
from wordfreq import top_n_list, word_frequency
load_english_segmenter()

URL_PATTERN = re.compile(r'https?://\S+|www\.\S+')
MENTION_PATTERN = re.compile(r'@\w+')
HASHTAG_PATTERN = re.compile(r'#(\w+)')
CAMEL_CASE_PIECE = re.compile(r'[A-ZÁÉÍÓÚÑ]?[a-záéíóúüñ]+|[A-ZÁÉÍÓÚÑ]+(?![a-záéíóúüñ])|\d+')

word_cost = {}
for language, vocabulary_size in [('es', 200_000), ('en', 30_000)]:
    for word in top_n_list(language, vocabulary_size):
        if word.isalpha():
            word_cost[word] = min(word_cost.get(word, np.inf), -np.log(word_frequency(word, language)))
LONGEST_WORD = 20
COST_PER_PIECE = 2.0          # small penalty per piece so that common words are not split into letters


def spanish_segment(hashtag):
    if any(c.isupper() for c in hashtag[1:]) and any(c.islower() for c in hashtag):
        return CAMEL_CASE_PIECE.findall(hashtag)
    word = hashtag.lower()
    best_cost = [0.0] + [np.inf] * len(word)
    best_start = [0] * (len(word) + 1)
    for end in range(1, len(word) + 1):
        for start in range(max(0, end - LONGEST_WORD), end):
            piece = word[start:end]
            piece_cost = word_cost.get(piece, 20.0 + 3.0 * len(piece)) + COST_PER_PIECE
            if best_cost[start] + piece_cost < best_cost[end]:
                best_cost[end], best_start[end] = best_cost[start] + piece_cost, start
    pieces, end = [], len(word)
    while end > 0:
        pieces.append(word[best_start[end]:end])
        end = best_start[end]
    return pieces[::-1]


SEGMENTERS = {'english': english_segment, 'spanish': spanish_segment}
TEXT_COLUMNS = {'english': 'text_english_segmenter', 'spanish': 'text_spanish_segmenter'}


def preprocess_tweet(raw_text, segmenter_name):
    segment = SEGMENTERS[segmenter_name]
    text = str(raw_text).replace('\\n', ' ').replace('\n', ' ')
    text = URL_PATTERN.sub('url', text)
    text = MENTION_PATTERN.sub('@user', text)
    text = HASHTAG_PATTERN.sub(lambda match: ' '.join(segment(match.group(1))) or match.group(1), text)
    return re.sub(r'\s+', ' ', text).strip()


raw_tweets = pd.read_csv(DATA_PATH, sep='\t')
print('Raw:', raw_tweets.shape)
print(pd.crosstab(raw_tweets.variation, raw_tweets.label, margins=True))

# words written out in the tweets themselves (e.g. veneco, sudaca) are rare in wordfreq, so the corpus counts are added
corpus_word_counts = Counter(word for tweet in raw_tweets.text
                             for word in re.findall(r'[a-záéíóúüñ]{3,}', HASHTAG_PATTERN.sub(' ', str(tweet)).lower()))
corpus_word_total = sum(corpus_word_counts.values())
for word, count in corpus_word_counts.items():
    if count >= 2:
        word_cost[word] = min(word_cost.get(word, np.inf), -np.log(count / corpus_word_total))

df = raw_tweets.drop_duplicates(subset=['text']).reset_index(drop=True)   # 6 exact duplicates, so no tweet is in train and test
for segmenter_name, column in TEXT_COLUMNS.items():
    df[column] = df['text'].map(lambda t: preprocess_tweet(t, segmenter_name))
df['clean'] = df[TEXT_COLUMNS[MAIN_SEGMENTER]]
df['uid'] = np.arange(len(df))
print(f'After removing duplicates: {len(df)} tweets')

all_hashtags = Counter(h for t in df.text for h in HASHTAG_PATTERN.findall(str(t)))
hashtag_examples = pd.DataFrame([(h, ' '.join(english_segment(h)), ' '.join(spanish_segment(h)))
                                 for h, _ in all_hashtags.most_common(15)],
                                columns=['hashtag', 'english segmenter', 'spanish segmenter'])
print(f'{len(all_hashtags)} distinct hashtags in {df.text.str.contains("#").sum()} tweets')
hashtag_examples

# %% [markdown]
# ## 3. Splits
# Per variant: stratified 70/30 train/test, then 20% of train as dev (paper Sec. 4).
# For the transfer experiments Europe is undersampled to LatAm's size (**840 / 210 / 450** in paper Table 7).
# The Europe training tweets left out by undersampling form the **control pool** of Novelty 1.
# `build_splits` takes the split seed as an argument so that Exp D can re-split the data.

# %% [cell 8]
def stratified_split(variant_tweets, split_seed):
    train_and_dev, test = train_test_split(variant_tweets, test_size=0.30, stratify=variant_tweets.label, random_state=split_seed)
    train, dev = train_test_split(train_and_dev, test_size=0.20, stratify=train_and_dev.label, random_state=split_seed)
    return train, dev, test


def undersample(tweets, target_size, split_seed):
    if len(tweets) <= target_size:
        return tweets
    kept, _ = train_test_split(tweets, train_size=target_size, stratify=tweets.label, random_state=split_seed)
    return kept


def build_splits(split_seed):
    europe_train_full, europe_dev_full, europe_test_full = stratified_split(df[df.variation == 'europe'], split_seed)
    latam_train, latam_dev, latam_test = stratified_split(df[df.variation == 'latam'], split_seed)
    europe_train = undersample(europe_train_full, len(latam_train), split_seed)
    return {
        'all_train': pd.concat([europe_train_full, latam_train]),
        'all_dev':   pd.concat([europe_dev_full, latam_dev]),
        'all_test':  pd.concat([europe_test_full, latam_test]),
        'eu_train_full': europe_train_full, 'eu_dev_full': europe_dev_full, 'eu_test_full': europe_test_full,
        'eu_train': europe_train,
        'eu_dev':   undersample(europe_dev_full, len(latam_dev), split_seed),
        'eu_test':  undersample(europe_test_full, len(latam_test), split_seed),
        'la_train': latam_train, 'la_dev': latam_dev, 'la_test': latam_test,
        'eu_control_pool': europe_train_full[~europe_train_full.uid.isin(europe_train.uid)],
    }


SPLITS = build_splits(SPLIT_SEED)
split_summary = pd.DataFrame({name: [len(part), int(part.label.sum()), f'{part.label.mean():.1%}'] for name, part in SPLITS.items()},
                             index=['n', 'hateful', '% hateful']).T
split_summary

# %% [markdown]
# ## 4. Training / evaluation engine
# `run_experiment` fine-tunes a transformer, keeps the epoch with the best dev macro-F1, and evaluates on every test set. It appends the scores to `results.csv` and saves per-tweet probabilities for dev and test.
# 
# Two things are logged besides the paper's macro-F1:
# * **per-class precision / recall / F1**, because the hateful class is only 14% of the data;
# * **dev-tuned macro-F1**: the decision threshold that maximises macro-F1 on dev is applied to test. A large gain over the default 0.5 threshold means the model ranks tweets well but is badly calibrated.
# 
# `run_tfidf_baseline` is a classical baseline (word 1–2-grams + character 2–5-grams, class-balanced logistic regression, C chosen on dev) that logs to the same file.
# Runs already in `results.csv` are skipped.

# %% [cell 10]
RESULT_COLUMNS = ['run_id', 'exp', 'model', 'source', 'condition', 'k', 'seed', 'split_seed', 'segmenter', 'test',
                  'n_train', 'best_epoch', 'dev_macro_f1', 'macro_f1', 'micro_f1', 'hate_f1', 'hate_precision',
                  'hate_recall', 'non_hate_f1', 'dev_threshold', 'dev_tuned_macro_f1', 'train_seconds']
THRESHOLD_GRID = np.round(np.arange(0.05, 0.96, 0.01), 2)


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def finished_run_ids():
    if not os.path.exists(RESULTS_CSV):
        return set()
    return set(pd.read_csv(RESULTS_CSV).run_id)


tokenizer_cache = {}
def get_tokenizer(model_name):
    if model_name not in tokenizer_cache:
        tokenizer_cache[model_name] = AutoTokenizer.from_pretrained(model_name)
    return tokenizer_cache[model_name]


def encode(tokenizer, texts):
    return tokenizer(texts, truncation=True, max_length=MAX_LEN, padding=True, return_tensors='pt').to(DEVICE)


@torch.no_grad()
def predict_hate_probability(model, tokenizer, texts):
    texts = [str(t) for t in texts]
    model.eval()
    length_order = np.argsort([len(t) for t in texts])      # similar lengths per batch = less padding
    probabilities = np.empty(len(texts), dtype=np.float32)
    for start in range(0, len(texts), INFERENCE_BATCH_SIZE):
        batch_index = length_order[start:start + INFERENCE_BATCH_SIZE]
        with torch.autocast(DEVICE.type, dtype=torch.float16, enabled=USE_MIXED_PRECISION):
            logits = model(**encode(tokenizer, [texts[i] for i in batch_index])).logits
        probabilities[batch_index] = torch.softmax(logits.float(), -1)[:, 1].cpu().numpy()
    return probabilities


def load_saved_model(run_id):
    path = f'{SAVED_MODEL_DIR}/{run_id}'
    model = AutoModelForSequenceClassification.from_pretrained(path).float().to(DEVICE).eval()
    return model, AutoTokenizer.from_pretrained(path)


def classification_scores(labels, probabilities, threshold=0.5):
    predictions = (probabilities >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, predictions, labels=[0, 1], zero_division=0)
    return dict(macro_f1=100 * f1.mean(), micro_f1=100 * f1_score(labels, predictions, average='micro'),
                hate_f1=100 * f1[1], hate_precision=100 * precision[1], hate_recall=100 * recall[1],
                non_hate_f1=100 * f1[0])


def best_dev_threshold(dev_labels, dev_probabilities):
    dev_scores = [classification_scores(dev_labels, dev_probabilities, t)['macro_f1'] for t in THRESHOLD_GRID]
    return float(THRESHOLD_GRID[int(np.argmax(dev_scores))])


def save_predictions(run_id, split_name, tweets, probabilities):
    pd.DataFrame({'uid': tweets.uid.values, 'label': tweets.label.values, 'prob': probabilities}) \
      .to_csv(f'{PREDICTION_DIR}/{run_id}__{split_name}.csv', index=False)


def log_run(run_id, model_name, seed, train_df, dev_df, dev_probabilities, test_sets, test_probabilities,
            best_epoch, train_seconds, meta):
    save_predictions(run_id, 'dev', dev_df, dev_probabilities)
    dev_threshold = best_dev_threshold(dev_df.label.values, dev_probabilities)
    rows = []
    for test_name, test_df in test_sets.items():
        probabilities = test_probabilities[test_name]
        save_predictions(run_id, test_name, test_df, probabilities)
        rows.append(dict(run_id=run_id, model=model_name, seed=seed, test=test_name, n_train=len(train_df),
                         best_epoch=best_epoch, train_seconds=round(train_seconds, 1), dev_threshold=dev_threshold,
                         dev_macro_f1=classification_scores(dev_df.label.values, dev_probabilities)['macro_f1'],
                         dev_tuned_macro_f1=classification_scores(test_df.label.values, probabilities, dev_threshold)['macro_f1'],
                         **meta, **classification_scores(test_df.label.values, probabilities)))
    run_rows = pd.DataFrame(rows).reindex(columns=RESULT_COLUMNS)
    run_rows.to_csv(RESULTS_CSV, mode='a', header=not os.path.exists(RESULTS_CSV), index=False)
    print(f'{run_id}: ' + ', '.join(f"{r['test']}={r['macro_f1']:.1f}" for r in rows)
          + (f'  (best ep {best_epoch}, {train_seconds:.0f}s)' if best_epoch else ''))


def run_experiment(run_id, model_key, train_df, dev_df, test_sets, seed, meta=None,
                   segmenter=MAIN_SEGMENTER, split_seed=SPLIT_SEED, save_model=False, class_weighted=False):
    if run_id in finished_run_ids():
        print(f'skip {run_id} (done)'); return
    start_time = time.time(); set_seed(seed)
    text_column = TEXT_COLUMNS[segmenter]
    model_name = MODELS[model_key]; tokenizer = get_tokenizer(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2).to(DEVICE)
    train_texts, train_labels = train_df[text_column].tolist(), train_df.label.tolist()
    dev_texts = dev_df[text_column].tolist()

    total_steps = EPOCHS * int(np.ceil(len(train_texts) / BATCH_SIZE))
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(WARMUP_RATIO * total_steps), total_steps)
    scaler = torch.amp.GradScaler(DEVICE.type, enabled=USE_MIXED_PRECISION)
    class_weights = None
    if class_weighted:
        class_counts = np.bincount(train_labels, minlength=2)
        class_weights = torch.tensor(len(train_labels) / (2 * class_counts), dtype=torch.float, device=DEVICE)
    loss_function = torch.nn.CrossEntropyLoss(weight=class_weights)
    best_dev_f1, best_state, best_epoch = -1, None, None

    for epoch in range(1, EPOCHS + 1):
        model.train()
        order = np.random.RandomState(seed * 100 + epoch).permutation(len(train_texts))
        for start in range(0, len(order), BATCH_SIZE):
            batch_index = order[start:start + BATCH_SIZE]
            batch_labels = torch.tensor([train_labels[i] for i in batch_index], device=DEVICE)
            optimizer.zero_grad()
            with torch.autocast(DEVICE.type, dtype=torch.float16, enabled=USE_MIXED_PRECISION):
                logits = model(**encode(tokenizer, [train_texts[i] for i in batch_index])).logits
            loss = loss_function(logits.float(), batch_labels)
            scaler.scale(loss).backward(); scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer); scaler.update(); scheduler.step()
        dev_f1 = classification_scores(dev_df.label.values, predict_hate_probability(model, tokenizer, dev_texts))['macro_f1']
        if dev_f1 > best_dev_f1:
            best_dev_f1, best_epoch = dev_f1, epoch
            best_state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}

    model.load_state_dict(best_state)
    train_seconds = time.time() - start_time
    dev_probabilities = predict_hate_probability(model, tokenizer, dev_texts)
    test_probabilities = {name: predict_hate_probability(model, tokenizer, test_df[text_column].tolist())
                          for name, test_df in test_sets.items()}
    if save_model:
        model.half().save_pretrained(f'{SAVED_MODEL_DIR}/{run_id}')
        tokenizer.save_pretrained(f'{SAVED_MODEL_DIR}/{run_id}')
    log_run(run_id, model_key, seed, train_df, dev_df, dev_probabilities, test_sets, test_probabilities, best_epoch,
            train_seconds, dict(segmenter=segmenter, split_seed=split_seed, **(meta or {})))
    del model, optimizer, best_state; gc.collect(); torch.cuda.empty_cache()

# %% [cell 11]
from sklearn.pipeline import make_pipeline, make_union
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

TFIDF_C_GRID = [0.3, 1, 3, 10]


def build_tfidf_classifier(regularization_strength):
    features = make_union(
        TfidfVectorizer(analyzer='word', ngram_range=(1, 2), min_df=2, sublinear_tf=True, lowercase=True),
        TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), min_df=2, sublinear_tf=True, lowercase=True))
    classifier = LogisticRegression(C=regularization_strength, class_weight='balanced', max_iter=3000)
    return make_pipeline(features, classifier)


def run_tfidf_baseline(run_id, train_df, dev_df, test_sets, seed=0, meta=None,
                       segmenter=MAIN_SEGMENTER, split_seed=SPLIT_SEED):
    if run_id in finished_run_ids():
        print(f'skip {run_id} (done)'); return
    start_time = time.time()
    text_column = TEXT_COLUMNS[segmenter]
    best_dev_f1, best_classifier = -1, None
    for regularization_strength in TFIDF_C_GRID:
        classifier = build_tfidf_classifier(regularization_strength).fit(train_df[text_column], train_df.label)
        dev_f1 = classification_scores(dev_df.label.values, classifier.predict_proba(dev_df[text_column])[:, 1])['macro_f1']
        if dev_f1 > best_dev_f1:
            best_dev_f1, best_classifier = dev_f1, classifier
    dev_probabilities = best_classifier.predict_proba(dev_df[text_column])[:, 1]
    test_probabilities = {name: best_classifier.predict_proba(test_df[text_column])[:, 1] for name, test_df in test_sets.items()}
    log_run(run_id, 'TF-IDF', seed, train_df, dev_df, dev_probabilities, test_sets, test_probabilities, None,
            time.time() - start_time, dict(segmenter=segmenter, split_seed=split_seed, **(meta or {})))

# %% [markdown]
# ## 5. Exp A — mBERT vs BETO on the full corpus (paper Table 2)
# 10 transformer runs (~1–2 min each on a T4), a TF-IDF baseline, and 5 BETO runs with the English hashtag segmenter (ablation).

# %% [cell 13]
full_corpus_test_sets = {'all': SPLITS['all_test'], 'europe': SPLITS['eu_test_full'], 'latam': SPLITS['la_test']}

for model_key in ['mBERT', 'BETO']:
    for seed in SEEDS:
        run_experiment(f'A_{model_key}_s{seed}', model_key, SPLITS['all_train'], SPLITS['all_dev'],
                       full_corpus_test_sets, seed, meta=dict(exp='A', source='all'))

# Paper preprocessing (English wordsegment) for both models, so RQ1 can also be reported under the paper's own setup.
# The BETO runs already exist from the first full run and are skipped; only the 5 mBERT runs are new (v2).
for model_key in ['mBERT', 'BETO']:
    for seed in SEEDS:
        run_experiment(f'A_{model_key}_englishseg_s{seed}', model_key, SPLITS['all_train'], SPLITS['all_dev'],
                       full_corpus_test_sets, seed, meta=dict(exp='A', source='all'), segmenter='english')

run_tfidf_baseline('A_TFIDF', SPLITS['all_train'], SPLITS['all_dev'], full_corpus_test_sets, meta=dict(exp='A', source='all'))

# %% [markdown]
# ## 5b. Exp M — mBERT vs BETO on misogyny (paper Table 2, women column)
# The paper's misogyny column combines MisoCorpus-2020, DetMis and AMI IberEval 2018. DetMis is not public, and the AMI data is still pending, so this run uses **MisoCorpus-2020 only**: 8,390 tweets, 44% misogynous. The paper had 7,575 tweets, because many could no longer be downloaded.
# So the absolute scores are not directly comparable to the paper. The question we can answer is whether BETO's advantage over mBERT also holds for misogyny.
# The file has no Europe / LatAm label, so the misogyny half of Table 3 cannot be run with it.
# Same protocol as Exp A: our own stratified 70/30 split with 20% of train as dev (the file's `__split` column is ignored), and the same preprocessing.
# The section is skipped if the file is not in Drive.

# %% [cell 15]
MISOGYNY_LABELS = {'misogyny': 1, 'non-misogyny': 0}
misogyny_available = os.path.exists(MISOCORPUS_PATH)

if misogyny_available:
    misogyny_raw = pd.read_csv(MISOCORPUS_PATH)
    misogyny_df = misogyny_raw.rename(columns={'tweet': 'text'}).drop_duplicates(subset=['text']).reset_index(drop=True)
    misogyny_df['label'] = misogyny_df.label.map(MISOGYNY_LABELS).astype(int)
    for segmenter_name, column in TEXT_COLUMNS.items():
        misogyny_df[column] = misogyny_df['text'].map(lambda t: preprocess_tweet(t, segmenter_name))
    misogyny_df['clean'] = misogyny_df[TEXT_COLUMNS[MAIN_SEGMENTER]]
    misogyny_df['uid'] = np.arange(len(misogyny_df))
    misogyny_train, misogyny_dev, misogyny_test = stratified_split(misogyny_df, SPLIT_SEED)
    print(f'MisoCorpus: {len(misogyny_raw)} tweets, {len(misogyny_df)} after removing exact duplicates, '
          f'{misogyny_df.label.mean():.1%} misogynous | train/dev/test = {len(misogyny_train)}/{len(misogyny_dev)}/{len(misogyny_test)}')

    for model_key in ['mBERT', 'BETO']:
        for seed in SEEDS:
            run_experiment(f'M_{model_key}_s{seed}', model_key, misogyny_train, misogyny_dev,
                           {'misogyny': misogyny_test}, seed, meta=dict(exp='M', source='misocorpus'))
    run_tfidf_baseline('M_TFIDF', misogyny_train, misogyny_dev, {'misogyny': misogyny_test},
                       meta=dict(exp='M', source='misocorpus'))
else:
    print(f'{MISOCORPUS_PATH} not found, skipping Exp M')

# %% [markdown]
# ## 6. Exp B — zero-shot transfer between variants (paper Table 3)
# Each model is trained on one variant (dev = same variant) and tested on **both** variants.
# The seed-1 BETO models are saved for the SHAP and t-SNE analysis in Section 10.

# %% [cell 17]
VARIANT_NAME = {'eu': 'europe', 'la': 'latam'}
variant_test_sets = {'europe': SPLITS['eu_test'], 'latam': SPLITS['la_test']}

for source in ['eu', 'la']:
    for seed in SEEDS:
        run_experiment(f'B_BETO_{source}_s{seed}', 'BETO', SPLITS[f'{source}_train'], SPLITS[f'{source}_dev'],
                       variant_test_sets, seed, meta=dict(exp='B', source=VARIANT_NAME[source]),
                       save_model=(seed == INTERPRETATION_SEED))
        run_experiment(f'B_BETO_englishseg_{source}_s{seed}', 'BETO', SPLITS[f'{source}_train'], SPLITS[f'{source}_dev'],
                       variant_test_sets, seed, meta=dict(exp='B', source=VARIANT_NAME[source]), segmenter='english')
    run_tfidf_baseline(f'B_TFIDF_{source}', SPLITS[f'{source}_train'], SPLITS[f'{source}_dev'], variant_test_sets,
                       meta=dict(exp='B', source=VARIANT_NAME[source]))

# %% [markdown]
# ## 7. Exp D — why does Europe → Europe not reproduce?
# In the intermediate report our Europe in-variant score was ~12 points below the paper's (57.5 vs 69.6), while LatAm → LatAm matched.
# We test four explanations:
# 
# 1. **Unlucky split**: re-run Exp B on two other random splits (`RESPLIT_SEEDS`).
# 2. **Too little hateful training data**: after undersampling, Europe train has only ~108 hateful tweets. We train on the full Europe split (~1,400 tweets) instead, and separately keep the 837 tweets but weight the loss by inverse class frequency (the TF-IDF baseline already uses balanced class weights).
# 3. **Calibration, not ranking**: compare macro-F1 at threshold 0.5 with the dev-tuned threshold (logged for every run).
# 4. **Annotation consistency**: all annotators were Latin American (paper Sec. 8). We check how often the same keyword is labelled hateful in each variant, and look for near-duplicate tweets with conflicting labels.
# 5. **Duplicates in the test sets**: exact duplicates were removed, but retweet-like copies that differ only in mentions or links remain. Re-splitting would invalidate all runs, so we re-score the saved predictions with these copies dropped.

# %% [cell 19]
for seed in SEEDS:
    run_experiment(f'D_BETO_eufull_s{seed}', 'BETO', SPLITS['eu_train_full'], SPLITS['eu_dev_full'],
                   {'europe_full': SPLITS['eu_test_full'], 'europe': SPLITS['eu_test'], 'latam': SPLITS['la_test']},
                   seed, meta=dict(exp='D', source='europe', condition='full_size'))
    run_experiment(f'D_BETO_eu_weighted_s{seed}', 'BETO', SPLITS['eu_train'], SPLITS['eu_dev'], variant_test_sets,
                   seed, meta=dict(exp='D', source='europe', condition='class_weighted'), class_weighted=True)

for split_seed in RESPLIT_SEEDS:
    alternative_splits = build_splits(split_seed)
    for source in ['eu', 'la']:
        for seed in RESPLIT_MODEL_SEEDS:
            run_experiment(f'D_BETO_{source}_split{split_seed}_s{seed}', 'BETO',
                           alternative_splits[f'{source}_train'], alternative_splits[f'{source}_dev'],
                           {'europe': alternative_splits['eu_test'], 'latam': alternative_splits['la_test']}, seed,
                           meta=dict(exp='D', source=VARIANT_NAME[source], condition=f'split{split_seed}'),
                           split_seed=split_seed)

# %% [cell 20]
WATCHED_KEYWORDS = ['inmigrantes', 'inmigrante', 'ilegales', 'invasión', 'moros', 'moro', 'menas', 'mena', 'sudacas',
                    'negros', 'refugiados', 'venezolanos', 'venezolano', 'venecos', 'veneco', 'veneca', 'chamos']


def word_set(text):
    return set(re.findall(r'[a-záéíóúñü]+', text.lower())) - {'url', 'user'}


tweet_words = df.clean.map(word_set)
keyword_rows = []
for keyword in WATCHED_KEYWORDS:
    has_keyword = tweet_words.map(lambda words: keyword in words)
    for variant in ['europe', 'latam']:
        selected = df[has_keyword & (df.variation == variant)]
        if len(selected) >= 5:
            hateful_in_variant = int(((df.variation == variant) & (df.label == 1)).sum())
            keyword_rows.append(dict(keyword=keyword, variant=variant, tweets=len(selected),
                                     percent_hateful=round(100 * selected.label.mean(), 1),
                                     percent_of_hateful_tweets=round(100 * selected.label.sum() / hateful_in_variant, 1)))
keyword_label_table = pd.DataFrame(keyword_rows).pivot(index='keyword', columns='variant', values=['tweets', 'percent_hateful', 'percent_of_hateful_tweets'])
print('percent_hateful = share of tweets WITH the keyword that are labelled xenophobic;')
print('percent_of_hateful_tweets = share of all xenophobic tweets of that variant that contain the keyword (keywords with >= 5 tweets):')
display(keyword_label_table)

df['normalised_text'] = df.clean.str.lower().str.replace(r'@user|url|[^a-záéíóúñü ]', ' ', regex=True) \
                                .str.split().str.join(' ')
near_duplicate_groups = df[df.normalised_text.str.len() > 20].groupby('normalised_text') \
                          .agg(n=('uid', 'size'), labels=('label', 'nunique'), variant=('variation', 'first'))
near_duplicate_groups = near_duplicate_groups[near_duplicate_groups.n > 1]
print(f'Near-duplicate groups: {len(near_duplicate_groups)}, of which with conflicting labels: '
      f'{(near_duplicate_groups.labels > 1).sum()}')
print(near_duplicate_groups[near_duplicate_groups.labels > 1].variant.value_counts().to_string())
keyword_label_table.to_csv(f'{OUTPUT_DIR}/table_keyword_labels.csv')

# %% [markdown]
# ## 8. Exp C — Novelty 1: bridging the variant gap
# **Europe → LatAm:** train on Europe (837) **+ k LatAm** tweets from the LatAm *training* split (never test).
# **Control:** Europe + k *extra Europe* tweets from the unused Europe pool. This separates "LatAm data helps" from "more data helps".
# **LatAm → Europe:** LatAm (837) + k Europe tweets from the Europe training split. No control here, because every LatAm training tweet is already used.
# 
# The dev set always comes from the source variant, so model selection never sees the target variant. The k tweets are re-drawn for every seed (stratified by label). k = 0 is Exp B.
# BETO: 5 k × 5 seeds × 3 settings = 75 runs (~25 s each). The TF-IDF baseline gets the same treatment to see whether a purely lexical model also profits.

# %% [cell 22]
def draw_stratified_sample(pool, k, seed):
    if k >= len(pool):
        return pool
    sample, _ = train_test_split(pool, train_size=k, stratify=pool.label, random_state=seed)
    return sample


NOVELTY_SETTINGS = [
    # (direction, source split, condition, pool the k tweets come from)
    ('eu2la', 'eu', 'target',  SPLITS['la_train']),
    ('eu2la', 'eu', 'control', SPLITS['eu_control_pool']),
    ('la2eu', 'la', 'target',  SPLITS['eu_train_full']),
]

for direction, source, condition, pool in NOVELTY_SETTINGS:
    for k in K_VALUES:
        for seed in SEEDS:
            training_tweets = pd.concat([SPLITS[f'{source}_train'], draw_stratified_sample(pool, k, seed=1000 + seed)])
            meta = dict(exp='C', source=VARIANT_NAME[source], condition=condition, k=k)
            run_experiment(f'C_BETO_{direction}_{condition}_k{k}_s{seed}', 'BETO', training_tweets, SPLITS[f'{source}_dev'],
                           variant_test_sets, seed, meta=meta,
                           save_model=(direction == 'eu2la' and condition == 'target' and k == max(K_VALUES)
                                       and seed == INTERPRETATION_SEED))
            run_tfidf_baseline(f'C_TFIDF_{direction}_{condition}_k{k}_s{seed}', training_tweets, SPLITS[f'{source}_dev'],
                               variant_test_sets, seed, meta=meta)

# %% [markdown]
# ## 9. Results
# Macro-F1 is the mean over seeds; `ci_lo` / `ci_hi` are 95% bootstrap intervals over test tweets (1,000 resamples), averaged over seeds.

# %% [cell 24]
results = pd.read_csv(RESULTS_CSV)
results['k'] = results.k.fillna(0).astype(int)
main_results = results[results.segmenter == MAIN_SEGMENTER]


def bootstrap_macro_f1_interval(labels, predictions, resamples=1000, seed=0):
    resample_index = np.random.default_rng(seed).integers(0, len(labels), (resamples, len(labels)))
    true, predicted = labels[resample_index], predictions[resample_index]
    per_class_f1 = []
    for class_label in [0, 1]:
        true_positive = ((predicted == class_label) & (true == class_label)).sum(1)
        false_positive = ((predicted == class_label) & (true != class_label)).sum(1)
        false_negative = ((predicted != class_label) & (true == class_label)).sum(1)
        per_class_f1.append(2 * true_positive / np.maximum(2 * true_positive + false_positive + false_negative, 1))
    return np.percentile(100 * np.mean(per_class_f1, 0), [2.5, 97.5])


def run_confidence_interval(run_id, test_name):
    predictions = pd.read_csv(f'{PREDICTION_DIR}/{run_id}__{test_name}.csv')
    return bootstrap_macro_f1_interval(predictions.label.values, (predictions.prob.values >= 0.5).astype(int))


def summarize(result_rows, group_columns, with_ci=True):
    summary = result_rows.groupby(group_columns).agg(
        macro_f1=('macro_f1', 'mean'), std=('macro_f1', 'std'), micro_f1=('micro_f1', 'mean'),
        hate_precision=('hate_precision', 'mean'), hate_recall=('hate_recall', 'mean'), hate_f1=('hate_f1', 'mean'),
        tuned_macro_f1=('dev_tuned_macro_f1', 'mean'), runs=('macro_f1', 'size'))
    if with_ci:
        intervals = np.array([run_confidence_interval(r.run_id, r.test) for r in result_rows.itertuples()])
        with_intervals = result_rows.assign(ci_lo=intervals[:, 0], ci_hi=intervals[:, 1])
        summary[['ci_lo', 'ci_hi']] = with_intervals.groupby(group_columns)[['ci_lo', 'ci_hi']].mean()
    return summary.round(1)


PAPER_TABLE_2 = {('mBERT', 'all'): 69.6, ('BETO', 'all'): 73.1}
PAPER_TABLE_3 = {('europe', 'europe'): 69.6, ('europe', 'latam'): 64.9, ('latam', 'europe'): 62.8, ('latam', 'latam'): 73.3}

print('=== Exp A (paper Table 2): macro-F1 on the full test set and per variant ===')
table_exp_a = summarize(main_results[main_results.exp == 'A'], ['model', 'test'])
table_exp_a['paper'] = [PAPER_TABLE_2.get(index, np.nan) for index in table_exp_a.index]
display(table_exp_a)

beto_all = main_results.query("exp == 'A' and model == 'BETO' and test == 'all'").set_index('seed').macro_f1
mbert_all = main_results.query("exp == 'A' and model == 'mBERT' and test == 'all'").set_index('seed').macro_f1
paired_test = stats.ttest_rel(beto_all.loc[SEEDS], mbert_all.loc[SEEDS])
print(f'BETO - mBERT = {beto_all.mean() - mbert_all.mean():+.1f} macro-F1, paired t-test over seeds p = {paired_test.pvalue:.4f}; '
      f'BETO worst seed {beto_all.min():.1f} vs mBERT best seed {mbert_all.max():.1f}')

print('\n=== Exp B (paper Table 3): rows = source, test = target ===')
table_exp_b = summarize(main_results[main_results.exp == 'B'], ['model', 'source', 'test'])
table_exp_b['paper'] = [PAPER_TABLE_3.get(index[1:]) if index[0] == 'BETO' else np.nan for index in table_exp_b.index]
display(table_exp_b)

beto_transfer = table_exp_b.loc['BETO', 'macro_f1']
for target, other_source in [('latam', 'europe'), ('europe', 'latam')]:
    print(f'Gap on {target} test: in-variant {beto_transfer[(target, target)]:.1f} vs '
          f'{other_source}-trained {beto_transfer[(other_source, target)]:.1f} '
          f'-> {beto_transfer[(target, target)] - beto_transfer[(other_source, target)]:+.1f} points')

# %% [cell 25]
PAPER_TABLE_2_WOMEN = {'mBERT': 74.4, 'BETO': 84.9}
if (main_results.exp == 'M').any():
    print('=== Exp M (paper Table 2, women column): macro-F1 on MisoCorpus-2020 ===')
    table_misogyny = summarize(main_results[main_results.exp == 'M'], ['model', 'test'])
    table_misogyny['paper'] = [PAPER_TABLE_2_WOMEN.get(model_name, np.nan) for model_name, _ in table_misogyny.index]
    display(table_misogyny)
    beto_misogyny = main_results.query("exp == 'M' and model == 'BETO'").set_index('seed').macro_f1
    mbert_misogyny = main_results.query("exp == 'M' and model == 'mBERT'").set_index('seed').macro_f1
    misogyny_paired_test = stats.ttest_rel(beto_misogyny.loc[SEEDS], mbert_misogyny.loc[SEEDS])
    print(f'BETO - mBERT = {beto_misogyny.mean() - mbert_misogyny.mean():+.1f} macro-F1 (paper +10.5), '
          f'paired t-test p = {misogyny_paired_test.pvalue:.4f}; std over seeds BETO {beto_misogyny.std():.1f} '
          f'vs mBERT {mbert_misogyny.std():.1f} (paper 0.3 vs 7.0)')
    print('Paper scores use MisoCorpus + DetMis + AMI IberEval combined, so they are a reference, not a target.')

# %% [cell 26]
print('=== Available runs in results.csv ===')
print(results[['exp', 'model', 'segmenter', 'test']].drop_duplicates())

print('\n=== Ablation: English (paper) vs Spanish hashtag segmenter ===')
segmenter_rows = results[results.model.isin(['BETO', 'mBERT']) & results.exp.isin(['A', 'B'])]
if len(segmenter_rows) > 0:
    segmenter_table = segmenter_rows.groupby(['exp', 'model', 'source', 'test', 'segmenter']).macro_f1.agg(['mean', 'std']).round(1).unstack('segmenter')
    if ('mean', 'spanish') in segmenter_table.columns and ('mean', 'english') in segmenter_table.columns:
        segmenter_table[('difference', 'spanish - english')] = (segmenter_table[('mean', 'spanish')] - segmenter_table[('mean', 'english')]).round(1)
    display(segmenter_table)
    segmenter_table.to_csv(f'{OUTPUT_DIR}/table_segmenter_ablation.csv')
else:
    print('No matching rows found for segmenter ablation.')

print('\n=== RQ1 under each segmenter: BETO vs mBERT on the full test set (paired over seeds) ===')
margin_rows = []
for segmenter_val in results.segmenter.dropna().unique():
    rows = results.query("exp == 'A' and test == 'all' and segmenter == @segmenter_val")
    beto = rows[rows.model == 'BETO'].set_index('seed').macro_f1
    mbert = rows[rows.model == 'mBERT'].set_index('seed').macro_f1
    if len(beto) > 0 and len(mbert) > 0:
        common_seeds = beto.index.intersection(mbert.index)
        if len(common_seeds) >= 2:
            test_res = stats.ttest_rel(beto.loc[common_seeds], mbert.loc[common_seeds])
            p_val = test_res.pvalue
        else:
            p_val = np.nan
        margin_rows.append(dict(segmenter=segmenter_val, BETO=beto.mean(), BETO_std=beto.std(), mBERT=mbert.mean(), mBERT_std=mbert.std(),
                                margin=beto.mean() - mbert.mean(), BETO_wins=int((beto.loc[common_seeds] > mbert.loc[common_seeds]).sum()),
                                paired_p=p_val))
if margin_rows:
    margin_table = pd.DataFrame(margin_rows).set_index('segmenter').round(3)
    display(margin_table)
    margin_table.to_csv(f'{OUTPUT_DIR}/table_rq1_margin_by_segmenter.csv')
else:
    print('No matching rows found for RQ1 margin comparison.')

# %% [markdown]
# **Segmenter and RQ1.** With the paper's English segmenter, BETO beats mBERT on the full corpus by **5.1 points** (74.4 vs 69.3, all 5 paired seeds, p = 0.005), which reproduces the paper's direction and is larger than its +3.5. With our Spanish segmenter the margin is 2.4 points (73.2 vs 70.8, p = 0.035): BETO loses 1.2 points and mBERT gains 1.5. So the smaller margin comes from our preprocessing change, not from the reproduction.
# We keep the Spanish segmenter as the main setting for all later experiments because it is linguistically correct (it keeps *ñ* and accents and splits *refugiados*, *migrantes*, *DíaDelRefugiado* properly), but it does not improve the scores. Hashtags appear in only 670 tweets, so we report it as a negative result.

# %% [cell 28]
print('=== Exp D: Europe in-variant diagnostics (BETO) ===')
split_rows = main_results[(main_results.model == 'BETO') &
                          (((main_results.exp == 'B')) | ((main_results.exp == 'D') & main_results.condition.str.startswith('split', na=False))) &
                          (main_results.seed.isin(RESPLIT_MODEL_SEEDS))]
resplit_table = split_rows.groupby(['split_seed', 'source', 'test']).macro_f1.mean().round(1).unstack(['source', 'test'])
print('1) Macro-F1 per data split (seeds 1-3); columns = (source, target):')
display(resplit_table)

print('2) More hateful training data, or the same data with a class-weighted loss:')
training_variant_rows = pd.concat([main_results.query("exp == 'B' and source == 'europe' and model == 'BETO'"),
                                   main_results.query("exp == 'D' and condition in ['full_size', 'class_weighted']")])
training_variant_rows = training_variant_rows.assign(training=training_variant_rows.condition.map(
    {'full_size': 'full (~1400)', 'class_weighted': 'undersampled, class-weighted'}).fillna('undersampled (837)'))
display(summarize(training_variant_rows, ['training', 'test'], with_ci=False)[
    ['macro_f1', 'std', 'hate_precision', 'hate_recall', 'tuned_macro_f1', 'runs']])

print('3) Threshold 0.5 vs dev-tuned threshold, per-class view (Exp B, BETO):')
calibration_table = summarize(main_results.query("exp == 'B' and model == 'BETO'"), ['source', 'test'], with_ci=False)
calibration_table['tuning_gain'] = (calibration_table.tuned_macro_f1 - calibration_table.macro_f1).round(1)
display(calibration_table[['macro_f1', 'tuned_macro_f1', 'tuning_gain', 'hate_precision', 'hate_recall', 'hate_f1']])
dev_thresholds = main_results.query("exp == 'B' and model == 'BETO'").groupby('source').dev_threshold.agg(['min', 'max'])
print('Dev-tuned thresholds per training variant:'); display(dev_thresholds)
print(f"Hateful tweets in the test sets: Europe {SPLITS['eu_test'].label.sum()}, LatAm {SPLITS['la_test'].label.sum()}")

print('5) Exp B re-scored without near-duplicate copies in the test sets:')
normalised_text_by_uid = df.set_index('uid').normalised_text
duplicate_rows = []
for test_name, split_name in [('europe', 'eu_test'), ('latam', 'la_test')]:
    test_uids = SPLITS[split_name].uid.values
    test_texts = normalised_text_by_uid.loc[test_uids]
    is_copy = test_texts.duplicated().values & (test_texts.str.len().values > 20)
    kept_uids = set(test_uids[~is_copy])
    for run in main_results.query("exp == 'B' and model == 'BETO' and test == @test_name").itertuples():
        predictions = pd.read_csv(f'{PREDICTION_DIR}/{run.run_id}__{test_name}.csv')
        predictions = predictions[predictions.uid.isin(kept_uids)]
        duplicate_rows.append(dict(source=run.source, test=test_name, copies_removed=int(is_copy.sum()),
                                   macro_f1_all=run.macro_f1,
                                   macro_f1_without_copies=classification_scores(predictions.label.values, predictions.prob.values)['macro_f1']))
duplicate_table = pd.DataFrame(duplicate_rows).groupby(['source', 'test']).mean().round(1)
display(duplicate_table)
print('6) Exp B re-scored without test tweets that have a near-duplicate copy in the training set:')
leak_rows = []
for source_code, source in VARIANT_NAME.items():
    train_texts = set(normalised_text_by_uid.loc[SPLITS[f'{source_code}_train'].uid.values])
    for test_name, split_name in [('europe', 'eu_test'), ('latam', 'la_test')]:
        test_uids = SPLITS[split_name].uid.values
        test_texts = normalised_text_by_uid.loc[test_uids]
        has_copy_in_train = (test_texts.isin(train_texts) & (test_texts.str.len() > 20)).values
        kept_uids = set(test_uids[~has_copy_in_train])
        for run in main_results.query("exp == 'B' and model == 'BETO' and source == @source and test == @test_name").itertuples():
            predictions = pd.read_csv(f'{PREDICTION_DIR}/{run.run_id}__{test_name}.csv')
            predictions = predictions[predictions.uid.isin(kept_uids)]
            leak_rows.append(dict(source=source, test=test_name, test_tweets_with_copy_in_train=int(has_copy_in_train.sum()),
                                  macro_f1_all=run.macro_f1,
                                  macro_f1_without_leaked=classification_scores(predictions.label.values, predictions.prob.values)['macro_f1']))
leak_table = pd.DataFrame(leak_rows).groupby(['source', 'test']).mean().round(1)
display(leak_table)
leak_table.to_csv(f'{OUTPUT_DIR}/table_expD_train_test_near_duplicates.csv')

# %% [cell 29]
novelty_rows = main_results[main_results.exp == 'C']
DIRECTIONS = {'eu2la': dict(source='europe', target='latam'), 'la2eu': dict(source='latam', target='europe')}


def k_zero_rows(model_name, source):
    rows = main_results[(main_results.exp == 'B') & (main_results.model == model_name) & (main_results.source == source)]
    return rows.assign(k=0)


novelty_tables, gap_summaries = [], []
for direction, variants in DIRECTIONS.items():
    source, target = variants['source'], variants['target']
    in_variant_ceiling = main_results.query("exp == 'B' and model == 'BETO' and source == @target and test == @target").macro_f1.mean()
    beto_source_only = k_zero_rows('BETO', source).query('test == @target').macro_f1.mean()
    gap = in_variant_ceiling - beto_source_only
    gap_summaries.append(dict(direction=direction, source_only=round(beto_source_only, 1),
                              in_variant_ceiling=round(in_variant_ceiling, 1), gap=round(gap, 1)))
    for model_name in ['BETO', 'TF-IDF']:
        for condition in sorted(novelty_rows[novelty_rows.source == source].condition.dropna().unique()):
            curve_rows = pd.concat([k_zero_rows(model_name, source),
                                    novelty_rows[(novelty_rows.model == model_name) & (novelty_rows.source == source) &
                                                 (novelty_rows.condition == condition)]])
            curve = curve_rows.groupby(['test', 'k']).macro_f1.agg(['mean', 'std', 'size']).reset_index()
            curve = curve.assign(direction=direction, model=model_name, condition=condition, **{'gap_closed_%': np.nan})
            if model_name == 'BETO' and gap > 2:
                on_target = curve.test == target
                curve.loc[on_target, 'gap_closed_%'] = 100 * (curve.loc[on_target, 'mean'] - beto_source_only) / gap
            novelty_tables.append(curve)

table_novelty = pd.concat(novelty_tables).set_index(['direction', 'model', 'condition', 'test', 'k']).round(1)
print('=== Size of the variant gap (BETO) ===')
display(pd.DataFrame(gap_summaries))
print('Gap share is only computed when the gap is larger than 2 points; otherwise absolute macro-F1 is the meaningful number.')
print('\n=== Novelty 1: macro-F1 when k target-variant (or control) tweets are added ===')
display(table_novelty.loc[('eu2la', 'BETO')].unstack('condition'))
display(table_novelty.loc[('la2eu', 'BETO')])

# %% [cell 30]
import statsmodels.formula.api as smf

latam_test_rows = novelty_rows.query("model == 'BETO' and source == 'europe' and test == 'latam'")
target_scores = latam_test_rows.query('condition == "target"').set_index(['k', 'seed']).macro_f1.sort_index()
control_scores = latam_test_rows.query('condition == "control"').set_index(['k', 'seed']).macro_f1.sort_index()
pooled_t_test = stats.ttest_rel(target_scores, control_scores)
pooled_wilcoxon = stats.wilcoxon(target_scores, control_scores)
pooled_difference = (target_scores - control_scores).mean()
print('=== Europe -> LatAm, LatAm test: LatAm data vs the same amount of extra Europe data ===')
print(f'Pooled over all k and seeds ({len(target_scores)} matched runs): {pooled_difference:+.1f} macro-F1, '
      f'paired t-test p = {pooled_t_test.pvalue:.4f}, Wilcoxon p = {pooled_wilcoxon.pvalue:.4f}; '
      f'LatAm data wins {(target_scores > control_scores).sum()} of {len(target_scores)} pairs')

trend_rows = []
for condition, rows in latam_test_rows.groupby('condition'):
    spearman = stats.spearmanr(rows.k, rows.macro_f1)
    slope = np.polyfit(rows.k, rows.macro_f1, 1)[0]
    trend_rows.append(dict(condition=condition, f1_per_100_tweets=100 * slope, spearman_rho=spearman.statistic, p_value=spearman.pvalue))
trend_table = pd.DataFrame(trend_rows).set_index('condition').round(3)
print('Does macro-F1 keep rising with k?'); display(trend_table)
interaction_model = smf.ols('macro_f1 ~ C(condition, Treatment("control")) * k', data=latam_test_rows).fit()
interaction_term = [name for name in interaction_model.params.index if ':k' in name][0]
print(f'Difference in slopes (OLS interaction): {100 * interaction_model.params[interaction_term]:+.2f} F1 per 100 tweets, '
      f'p = {interaction_model.pvalues[interaction_term]:.4f}')

significance_rows = []
for k in K_VALUES:
    paired = stats.ttest_rel(target_scores.loc[k], control_scores.loc[k])   # same seed and same k = matched pair
    significance_rows.append(dict(k=k, target=target_scores.loc[k].mean(), control=control_scores.loc[k].mean(),
                                  difference=target_scores.loc[k].mean() - control_scores.loc[k].mean(), p_value=paired.pvalue,
                                  target_min=target_scores.loc[k].min(), control_max=control_scores.loc[k].max()))
significance_table = pd.DataFrame(significance_rows).round(3)
print('Per-k comparison, paired t-test over the 5 matched seeds (low power on its own):'); display(significance_table)

beto_gap_curve = table_novelty.loc[('eu2la', 'BETO', 'target', 'latam'), 'gap_closed_%']
for share in [50, 80]:
    reached = beto_gap_curve[beto_gap_curve >= share]
    print(f'Smallest k closing >= {share}% of the gap: {reached.index[0] if len(reached) else "not reached"}')

europe_test_side = table_novelty.loc[('eu2la', 'BETO')].xs('europe', level='test')['mean'].unstack('condition')
print('\nEurope test score while adding LatAm data (does the source variant suffer?):')
display(europe_test_side)

# %% [cell 31]
fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharey=True)
LINE_STYLES = [('BETO', 'target', 0, 'o-', 'BETO + k target-variant'),
               ('BETO', 'control', 1, 's--', 'BETO + k source-variant (control)'),
               ('TF-IDF', 'target', 2, '^:', 'TF-IDF + k target-variant')]
for row, (direction, variants) in enumerate(DIRECTIONS.items()):
    for column, test_variant in enumerate([variants['target'], variants['source']]):
        axis = axes[row, column]
        for model_name, condition, color_index, marker_style, label in LINE_STYLES:
            key = (direction, model_name, condition, test_variant)
            if key not in table_novelty.index.droplevel('k'):
                continue
            curve = table_novelty.loc[key]
            axis.errorbar(curve.index, curve['mean'], yerr=curve['std'].fillna(0), fmt=marker_style, capsize=3,
                          lw=2, ms=6, color=SERIES_COLORS[color_index], label=label)
        ceiling = main_results.query("exp == 'B' and model == 'BETO' and source == @test_variant and test == @test_variant").macro_f1.mean()
        axis.axhline(ceiling, color='#666666', ls=':', lw=1.5, label='BETO in-variant model')
        axis.set_title(f'{DISPLAY_NAME[variants["source"]]} + k → test on {DISPLAY_NAME[test_variant]}', fontsize=10)
        axis.set_xlabel('k (added training tweets)')
        axis.set_xticks([0] + K_VALUES)
    axes[row, 0].set_ylabel('Macro-F1')
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc='lower center', ncol=4, fontsize=8, frameon=False)
plt.tight_layout(rect=(0, 0.05, 1, 1))
plt.savefig(f'{FIGURE_DIR}/novelty1_f1_vs_k.pdf'); plt.savefig(f'{FIGURE_DIR}/novelty1_f1_vs_k.png', dpi=200)
plt.show()

# %% [cell 32]
print('=== Computational cost (mean training + evaluation seconds per run) ===')
cost_table = results.groupby(['exp', 'model']).agg(seconds_per_run=('train_seconds', 'mean'), runs=('run_id', 'nunique'),
                                                   n_train=('n_train', 'mean')).round(1)
cost_table['total_minutes'] = (cost_table.seconds_per_run * cost_table.runs / 60).round(1)
display(cost_table)
print(f'Total compute: {(cost_table.total_minutes.sum() / 60):.1f} GPU hours on {torch.cuda.get_device_name(0) if USE_MIXED_PRECISION else "CPU"}')

# %% [cell 33]
def format_share(value):
    return '--' if pd.isna(value) else f'{value:.0f}\\%'


def plus_minus(mean, std):
    return f'{mean:.1f} $\\pm$ {std:.1f}' if pd.notna(std) else f'{mean:.1f}'


latex_lines = ['% Exp A', '\\begin{tabular}{lccc}\\hline Model & Ours & 95\\% CI & Paper \\\\ \\hline']
for (model_name, _), row in table_exp_a.xs('all', level='test', drop_level=False).iterrows():
    latex_lines.append(f"{model_name} & {plus_minus(row.macro_f1, row['std'])} & [{row.ci_lo}, {row.ci_hi}] & "
                       f"{'--' if pd.isna(row.paper) else row.paper} \\\\")
if (main_results.exp == 'M').any():
    latex_lines += ['\\hline\\end{tabular}', '', '% Exp M (misogyny, MisoCorpus-2020)',
                    '\\begin{tabular}{lccc}\\hline Model & Ours & 95\\% CI & Paper \\\\ \\hline']
    for (model_name, _), row in table_misogyny.iterrows():
        latex_lines.append(f"{model_name} & {plus_minus(row.macro_f1, row['std'])} & [{row.ci_lo}, {row.ci_hi}] & "
                           f"{'--' if pd.isna(row.paper) else row.paper} \\\\")
latex_lines += ['\\hline\\end{tabular}', '', '% Exp B (BETO)',
                '\\begin{tabular}{lccc}\\hline Source $\\rightarrow$ Target & Ours & 95\\% CI & Paper \\\\ \\hline']
for (source, target), row in table_exp_b.loc['BETO'].iterrows():
    latex_lines.append(f"{DISPLAY_NAME[source]} $\\rightarrow$ {DISPLAY_NAME[target]} & {plus_minus(row.macro_f1, row['std'])} & "
                       f"[{row.ci_lo}, {row.ci_hi}] & {row.paper} \\\\")
latex_lines += ['\\hline\\end{tabular}', '', '% Novelty 1 (Europe + k, LatAm test)',
                '\\begin{tabular}{lccc}\\hline $k$ & + LatAm & + Europe (control) & Gap closed \\\\ \\hline']
for k in [0] + K_VALUES:
    target_row = table_novelty.loc[('eu2la', 'BETO', 'target', 'latam', k)]
    control_row = table_novelty.loc[('eu2la', 'BETO', 'control', 'latam', k)]
    latex_lines.append(f"{k} & {plus_minus(target_row['mean'], target_row['std'])} & "
                       f"{plus_minus(control_row['mean'], control_row['std'])} & "
                       f"{format_share(target_row['gap_closed_%'])} / {format_share(control_row['gap_closed_%'])} \\\\")
latex_lines.append('\\hline\\end{tabular}')
latex_tables = '\n'.join(latex_lines)
print(latex_tables)
with open(f'{OUTPUT_DIR}/tables.tex', 'w') as latex_file:
    latex_file.write(latex_tables)
if (main_results.exp == 'M').any():
    table_misogyny.to_csv(f'{OUTPUT_DIR}/table_expM_misogyny.csv')
table_exp_a.to_csv(f'{OUTPUT_DIR}/table_expA.csv'); table_exp_b.to_csv(f'{OUTPUT_DIR}/table_expB.csv')
table_novelty.to_csv(f'{OUTPUT_DIR}/table_novelty1.csv'); significance_table.to_csv(f'{OUTPUT_DIR}/table_novelty1_significance.csv')
segmenter_table.to_csv(f'{OUTPUT_DIR}/table_segmenter_ablation.csv'); cost_table.to_csv(f'{OUTPUT_DIR}/table_compute_cost.csv')

# %% [markdown]
# ## 10. Novelty 2: why does Europe → LatAm transfer fail?
# Everything below uses the saved BETO predictions (5 seeds) and the three saved seed-1 models:
# **Europe-trained** (Exp B), **LatAm-trained** (Exp B) and **Europe + 250 LatAm** (Exp C).
# 
# 1. Reproduction of the paper's error counts (Table 4) and vocabulary coverage (Table 5).
# 2. Hard errors (wrong in all 5 seeds), confidence of the errors, how many the +250 LatAm model fixes, and how many the LatAm-trained model also gets wrong (those are not caused by the variant mismatch).
# 3b. Tweets that contain *veneco* vs the rest: where the gain from LatAm data comes from, and what it costs in false alarms.
# 3. Unseen vocabulary in hard errors vs correctly classified tweets.
# 4. SHAP word attributions on all hard errors, Europe model vs Europe + 250 LatAm model.
# 5. t-SNE of the sentence representations, plus the share of hateful nearest neighbours in the full representation space.
# 6. Error categories: automatic first pass and our manual review.

# %% [cell 35]
def load_seed_predictions(run_prefix, test_name, seeds=SEEDS):
    per_seed = [pd.read_csv(f'{PREDICTION_DIR}/{run_prefix}_s{seed}__{test_name}.csv').set_index('uid') for seed in seeds]
    combined = per_seed[0][['label']].copy()
    probability_matrix = np.stack([p.loc[combined.index, 'prob'].values for p in per_seed], 1)
    combined['mean_prob'] = probability_matrix.mean(1)
    combined['n_wrong'] = ((probability_matrix >= 0.5).astype(int) != combined.label.values[:, None]).sum(1)
    combined['majority_prediction'] = ((probability_matrix >= 0.5).sum(1) > len(seeds) / 2).astype(int)
    return combined


print('=== Paper Table 4 (immigrants): errors of the majority vote over 5 seeds ===')
error_count_rows = []
for target in ['europe', 'latam']:
    errors_by_source = {}
    for source_code, source in VARIANT_NAME.items():
        predictions = load_seed_predictions(f'B_BETO_{source_code}', target)
        wrong = predictions[predictions.majority_prediction != predictions.label]
        errors_by_source[source] = wrong
        error_count_rows.append(dict(target=target, source=source, false_positives=int((wrong.label == 0).sum()),
                                     false_negatives=int((wrong.label == 1).sum())))
    common = errors_by_source['europe'].index.intersection(errors_by_source['latam'].index)
    common_labels = errors_by_source['europe'].loc[common, 'label']
    error_count_rows.append(dict(target=target, source='common', false_positives=int((common_labels == 0).sum()),
                                 false_negatives=int((common_labels == 1).sum())))
error_count_table = pd.DataFrame(error_count_rows)
error_count_table['false_negative_share_%'] = (100 * error_count_table.false_negatives /
                                               (error_count_table.false_positives + error_count_table.false_negatives)).round(1)
display(error_count_table.set_index(['target', 'source']))

# %% [cell 36]
import spacy
spanish_nlp = spacy.load('es_core_news_sm', disable=['parser', 'ner', 'lemmatizer'])


def nouns_and_adjectives(texts):
    terms = set()
    for document in spanish_nlp.pipe(texts, batch_size=256):
        terms.update(token.text.lower() for token in document
                     if token.pos_ in {'NOUN', 'ADJ'} and token.is_alpha and token.text.lower() not in {'url', 'user'})
    return terms


variant_terms = {name: nouns_and_adjectives(SPLITS[name].clean) for name in ['eu_train', 'la_train', 'eu_test', 'la_test']}
coverage_rows = []
for train_name, train_label in [('eu_train', 'Europe'), ('la_train', 'LatAm')]:
    row = {'train': train_label}
    for test_name, test_label in [('eu_test', 'Europe test'), ('la_test', 'LatAm test')]:
        included = len(variant_terms[test_name] & variant_terms[train_name]) / len(variant_terms[test_name])
        row[f'{test_label} included %'] = round(100 * included, 1)
        row[f'{test_label} excluded terms'] = len(variant_terms[test_name] - variant_terms[train_name])
    coverage_rows.append(row)
print('=== Paper Table 5 (immigrants): nouns/adjectives of each test set found in each training set ===')
print('Paper: Europe train covers 45.3% (Europe test) / 40.3% (LatAm test); LatAm train 36.4% / 48.1%')
display(pd.DataFrame(coverage_rows).set_index('train'))

# %% [cell 37]
europe_model_on_latam = load_seed_predictions('B_BETO_eu', 'latam')
latam_model_on_latam = load_seed_predictions('B_BETO_la', 'latam')
bridged_model_on_latam = load_seed_predictions(f'C_BETO_eu2la_target_k{max(K_VALUES)}', 'latam')
latam_test_text = df.set_index('uid').loc[europe_model_on_latam.index, 'clean']

europe_vocabulary = set().union(*SPLITS['eu_train'].clean.map(word_set))
analysis = europe_model_on_latam.copy()
analysis['unseen_share'] = [len(word_set(t) - europe_vocabulary) / max(1, len(word_set(t))) for t in latam_test_text]
analysis['group'] = np.select([analysis.n_wrong == len(SEEDS), analysis.n_wrong == 0], ['hard error', 'always correct'], 'unstable')
analysis['true_class'] = np.where(analysis.label == 1, 'hateful', 'not hateful')
analysis['error_type'] = np.where(analysis.majority_prediction == analysis.label, 'correct (majority vote)',
                                  np.where(analysis.label == 1, 'missed hate (FN)', 'false alarm (FP)'))
analysis['confidence'] = pd.cut(analysis.mean_prob, [-.01, .2, .35, .65, .8, 1.01],
                                labels=['confident 0', 'lean 0', 'near boundary', 'lean 1', 'confident 1'])
analysis['bridged_mean_prob'] = bridged_model_on_latam.loc[analysis.index, 'mean_prob']
analysis['fixed_by_bridged_model'] = bridged_model_on_latam.loc[analysis.index, 'majority_prediction'] == analysis.label

hard_errors = analysis[analysis.group == 'hard error']
print(f'LatAm test tweets: {len(analysis)} | hard errors of Europe-trained BETO: {len(hard_errors)} '
      f'| hard errors of LatAm-trained BETO: {(latam_model_on_latam.n_wrong == len(SEEDS)).sum()} '
      f'| of Europe+{max(K_VALUES)} LatAm BETO: {(bridged_model_on_latam.n_wrong == len(SEEDS)).sum()}')
display(pd.crosstab(hard_errors.error_type, hard_errors.confidence))
latam_model_also_wrong = latam_model_on_latam.loc[hard_errors.index]
print(f'Of these {len(hard_errors)}, the LatAm-trained model also gets {(latam_model_also_wrong.majority_prediction != hard_errors.label).sum()} '
      f'wrong by majority vote ({(latam_model_also_wrong.n_wrong == len(SEEDS)).sum()} in all seeds); '
      'these are hard for any model, not a variant effect')
print(f'Hard errors moved above 0.3 by the Europe + {max(K_VALUES)} LatAm model: {(hard_errors.bridged_mean_prob > 0.3).sum()}')
print(f'Hard errors fixed by the Europe + {max(K_VALUES)} LatAm model (majority vote): '
      f'{hard_errors.fixed_by_bridged_model.sum()} of {len(hard_errors)}')
display(hard_errors.groupby('error_type').fixed_by_bridged_model.agg(['sum', 'size']))

# %% [cell 38]
hateful_latam = analysis[analysis.label == 1]
fig, axis = plt.subplots(figsize=(7, 3.6))
bins = np.linspace(0, 1, 21)
for color_index, (label, probabilities) in enumerate([
        ('Europe-trained', europe_model_on_latam.loc[hateful_latam.index, 'mean_prob']),
        (f'Europe + {max(K_VALUES)} LatAm', bridged_model_on_latam.loc[hateful_latam.index, 'mean_prob']),
        ('LatAm-trained', latam_model_on_latam.loc[hateful_latam.index, 'mean_prob'])]):
    axis.hist(probabilities, bins=bins, histtype='step', lw=2, color=SERIES_COLORS[color_index], label=label)
axis.axvline(0.5, color='#666666', ls=':', lw=1.5)
axis.set_xlabel('Mean predicted probability of "xenophobic" (5 seeds)')
axis.set_ylabel('Hateful LatAm test tweets')
axis.set_title('Where do the hateful LatAm tweets fall?', fontsize=10)
axis.legend(fontsize=8, frameon=False)
plt.tight_layout(); plt.savefig(f'{FIGURE_DIR}/novelty2_probability_histogram.pdf'); plt.show()

print('=== Unseen-vocabulary share (words never seen in Europe training) ===')
display(analysis.groupby(['group', 'label']).unseen_share.agg(['mean', 'count']).round(3))
missed_hate = analysis.query("group == 'hard error' and label == 1").unseen_share
caught_hate = analysis.query("group == 'always correct' and label == 1").unseen_share
if len(missed_hate) and len(caught_hate):
    mann_whitney = stats.mannwhitneyu(missed_hate, caught_hate, alternative='greater')
    print(f'Hateful hard errors {missed_hate.mean():.3f} vs correctly caught hateful {caught_hate.mean():.3f}; '
          f'one-sided Mann-Whitney p = {mann_whitney.pvalue:.3f}')

missed_hate_words = Counter(w for t in latam_test_text.loc[missed_hate.index] for w in word_set(t))
unseen_frequent_words = [(w, c) for w, c in missed_hate_words.most_common(300) if w not in europe_vocabulary][:20]
print('Most frequent words in missed hateful LatAm tweets that never occur in Europe training data:')
print(unseen_frequent_words)

# %% [cell 39]
VENECO_PATTERN = r'\bvene[ck][oa]s?\b'
analysis['mentions_veneco'] = latam_test_text.loc[analysis.index].str.lower().str.contains(VENECO_PATTERN)
predictions_by_model = {'Europe-trained': europe_model_on_latam,
                        f'Europe + {max(K_VALUES)} LatAm': bridged_model_on_latam,
                        'LatAm-trained': latam_model_on_latam}
veneco_rows = []
for mentions_veneco, tweet_group in analysis.groupby('mentions_veneco'):
    is_hateful = tweet_group.label == 1
    for model_label, predictions in predictions_by_model.items():
        predicted_hateful = predictions.loc[tweet_group.index, 'majority_prediction']
        veneco_rows.append(dict(tweets='mention veneco' if mentions_veneco else 'no veneco', model=model_label,
                                hateful=int(is_hateful.sum()), not_hateful=int((~is_hateful).sum()),
                                recall_percent=100 * predicted_hateful[is_hateful].mean(),
                                false_alarm_percent=100 * predicted_hateful[~is_hateful].mean()))
veneco_table = pd.DataFrame(veneco_rows).set_index(['tweets', 'model']).round(1)
print('=== LatAm test split by whether the tweet contains "veneco" (majority vote over 5 seeds) ===')
display(veneco_table)
veneco_table.to_csv(f'{OUTPUT_DIR}/table_novelty2_veneco_split.csv')

# %% [markdown]
# ### SHAP word attributions
# SHAP (partition explainer with BETO's tokenizer as masker) explains the **logit of the xenophobic class**. Sub-word pieces are summed back into words.
# We explain every hard error with the seed-1 Europe-trained model and the seed-1 Europe + 250 LatAm model. Comparing the two shows which words the added LatAm data taught the model to use.

# %% [cell 41]
import shap


def hate_logit_function(model, tokenizer):
    def hate_logit(texts):
        probabilities = np.clip(predict_hate_probability(model, tokenizer, list(texts)).astype(np.float64), 1e-6, 1 - 1e-6)
        return np.log(probabilities / (1 - probabilities))
    return hate_logit


def explain_with_shap(model, tokenizer, texts):
    explainer = shap.Explainer(hate_logit_function(model, tokenizer), shap.maskers.Text(tokenizer))
    return explainer(list(texts), max_evals=SHAP_MAX_EVALS, batch_size=64, silent=True)


def word_attributions(explanation, tweet_ids):
    rows = []
    for tweet_id, tokens, values in zip(tweet_ids, explanation.data, explanation.values):
        current_word, current_value = '', 0.0
        for position, (token, value) in enumerate(zip(tokens, values)):
            current_word += token; current_value += value
            if token.endswith(' ') or position == len(tokens) - 1:
                word = re.sub(r'[^a-záéíóúñü@]', '', current_word.lower())
                if word:
                    rows.append(dict(uid=tweet_id, word=word, shap_value=current_value))
                current_word, current_value = '', 0.0
    return pd.DataFrame(rows)


INTERPRETED_MODELS = {
    'Europe-trained': f'B_BETO_eu_s{INTERPRETATION_SEED}',
    f'Europe + {max(K_VALUES)} LatAm': f'C_BETO_eu2la_target_k{max(K_VALUES)}_s{INTERPRETATION_SEED}',
}
SHORT_MODEL_NAMES = dict(zip(INTERPRETED_MODELS, ['europe_trained', 'europe_plus_latam']))
hard_error_texts = latam_test_text.loc[hard_errors.index]
shap_explanations, shap_word_tables = {}, {}
for model_label, run_id in INTERPRETED_MODELS.items():
    model, tokenizer = load_saved_model(run_id)
    start_time = time.time()
    shap_explanations[model_label] = explain_with_shap(model, tokenizer, hard_error_texts.tolist())
    shap_word_tables[model_label] = word_attributions(shap_explanations[model_label], hard_error_texts.index)
    print(f'SHAP for {model_label}: {len(hard_error_texts)} tweets in {time.time() - start_time:.0f}s')
    del model; gc.collect(); torch.cuda.empty_cache()

# %% [cell 42]
europe_word_shap = shap_word_tables['Europe-trained']
missed_hate_ids = hard_errors[hard_errors.label == 1].index
word_summary = europe_word_shap[europe_word_shap.uid.isin(missed_hate_ids)].groupby('word').shap_value \
               .agg(['mean', 'sum', 'count'])
word_summary = word_summary[word_summary['count'] >= 3]
print('Europe-trained model, missed hateful tweets: words that push hardest towards "not xenophobic" (count >= 3)')
display(word_summary.sort_values('sum').head(12).round(3))
print('... and words that push towards "xenophobic" without being enough to flip the decision')
display(word_summary.sort_values('sum', ascending=False).head(8).round(3))

REGIONAL_TERMS = {'veneco', 'venecos', 'veneca', 'venecas', 'veneko', 'venekos'}   # chamo/chama is everyday slang, not a slur
regional_comparison = []
for model_label, word_table in shap_word_tables.items():
    regional = word_table[word_table.word.isin(REGIONAL_TERMS) & word_table.uid.isin(missed_hate_ids)]
    other = word_table[~word_table.word.isin(REGIONAL_TERMS) & word_table.uid.isin(missed_hate_ids)]
    regional_comparison.append(dict(model=model_label, regional_term_occurrences=len(regional),
                                    mean_shap_regional_terms=regional.shap_value.mean(),
                                    mean_shap_other_words=other.shap_value.mean(),
                                    share_regional_terms_pushing_to_hate=(regional.shap_value > 0).mean()))
print('Attribution of "veneco" and its variants in the missed hateful tweets, before and after adding LatAm data:')
display(pd.DataFrame(regional_comparison).set_index('model').round(3))

paired_word_shap = pd.merge(*[t.groupby('word').shap_value.mean().rename(label) for label, t in shap_word_tables.items()],
                            left_index=True, right_index=True)
paired_word_shap['change'] = paired_word_shap.iloc[:, 1] - paired_word_shap.iloc[:, 0]
print('Words whose attribution towards "xenophobic" grew most after adding LatAm data:')
display(paired_word_shap.sort_values('change', ascending=False).head(10).round(3))

example_ids = hard_errors[hard_errors.label == 1].sort_values('bridged_mean_prob', ascending=False).index[:3]
for model_label, explanation in shap_explanations.items():
    for example_id in example_ids:
        position = list(hard_error_texts.index).index(example_id)
        html = shap.plots.text(explanation[position], display=False)
        file_name = f'{FIGURE_DIR}/shap_{SHORT_MODEL_NAMES[model_label]}_tweet{example_id}.html'
        with open(file_name, 'w') as html_file:
            html_file.write(html)
print('SHAP text plots for 3 example tweets saved to', FIGURE_DIR)

# %% [markdown]
# ### t-SNE of the sentence representations
# Pooled `[CLS]` representations (the classifier's input) of the Europe and LatAm test tweets, for the Europe-trained and the LatAm-trained model. Hard errors are circled.
# If the missed hateful LatAm tweets sit inside the non-hateful cluster, the Europe model does not separate them at all, which agrees with the confident errors above.

# %% [cell 44]
from sklearn.manifold import TSNE


@torch.no_grad()
def sentence_representations(model, tokenizer, texts):
    model.eval(); outputs = []
    for start in range(0, len(texts), INFERENCE_BATCH_SIZE):
        encoded = encode(tokenizer, texts[start:start + INFERENCE_BATCH_SIZE])
        outputs.append(model.base_model(**encoded).pooler_output.float().cpu().numpy())
    return np.concatenate(outputs)


tsne_tweets = pd.concat([SPLITS['la_test'], SPLITS['eu_test']])
tsne_tweets = tsne_tweets.assign(is_hard_error=tsne_tweets.uid.isin(hard_errors.index))
tweet_representations = {}
fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
for axis, (model_label, run_id) in zip(axes, [('Europe-trained', f'B_BETO_eu_s{INTERPRETATION_SEED}'),
                                              ('LatAm-trained', f'B_BETO_la_s{INTERPRETATION_SEED}')]):
    model, tokenizer = load_saved_model(run_id)
    tweet_representations[model_label] = sentence_representations(model, tokenizer, tsne_tweets.clean.tolist())
    coordinates = TSNE(n_components=2, perplexity=30, init='pca', random_state=0).fit_transform(tweet_representations[model_label])
    del model; gc.collect(); torch.cuda.empty_cache()
    for variant, marker in [('europe', '^'), ('latam', 'o')]:
        for label, color_index, label_name in [(0, 0, 'not xenophobic'), (1, 1, 'xenophobic')]:
            mask = ((tsne_tweets.variation == variant) & (tsne_tweets.label == label)).values
            axis.scatter(coordinates[mask, 0], coordinates[mask, 1], s=14 if label else 8, marker=marker,
                         color=SERIES_COLORS[color_index], alpha=0.9 if label else 0.35, linewidths=0,
                         label=f'{DISPLAY_NAME[variant]}, {label_name}')
    hard_mask = tsne_tweets.is_hard_error.values
    axis.scatter(coordinates[hard_mask, 0], coordinates[hard_mask, 1], s=70, facecolors='none', edgecolors='#191919',
                 linewidths=1.2, label='hard error of Europe model (LatAm test)')
    axis.set_title(f'{model_label} BETO', fontsize=10); axis.set_xticks([]); axis.set_yticks([]); axis.grid(False)
    axis.spines[['left', 'bottom']].set_visible(False)
axes[0].legend(fontsize=7, frameon=False, loc='best')
plt.tight_layout(); plt.savefig(f'{FIGURE_DIR}/novelty2_tsne.pdf'); plt.savefig(f'{FIGURE_DIR}/novelty2_tsne.png', dpi=200)
plt.show()

from sklearn.neighbors import NearestNeighbors
NEIGHBOURS = 10
tweet_groups = {
    'missed hate (hard FN)': tsne_tweets.uid.isin(hard_errors[hard_errors.label == 1].index).values,
    'hateful LatAm, always caught': tsne_tweets.uid.isin(analysis.query("group == 'always correct' and label == 1").index).values,
    'hateful Europe test': ((tsne_tweets.variation == 'europe') & (tsne_tweets.label == 1)).values,
    'non-hateful LatAm': ((tsne_tweets.variation == 'latam') & (tsne_tweets.label == 0)).values,
}
neighbour_rows = []
for model_label, representations in tweet_representations.items():
    _, neighbour_index = NearestNeighbors(n_neighbors=NEIGHBOURS + 1, metric='cosine').fit(representations).kneighbors(representations)
    hateful_neighbour_share = tsne_tweets.label.values[neighbour_index[:, 1:]].mean(1)
    for group_name, mask in tweet_groups.items():
        neighbour_rows.append(dict(model=model_label, group=group_name, tweets=int(mask.sum()),
                                   hateful_neighbours_percent=100 * hateful_neighbour_share[mask].mean()))
neighbour_table = pd.DataFrame(neighbour_rows).pivot(index='group', columns='model', values='hateful_neighbours_percent').round(1)
print(f'Share of hateful tweets among the {NEIGHBOURS} nearest neighbours (cosine, full representation space):')
display(neighbour_table)

# %% [markdown]
# ### Error categories
# A first, rule-based pass over all hard errors. The categories come from what we saw in the SHAP output and the tweets themselves:
# 
# * **regional slur unseen in Europe training**: contains *veneco* or a variant, which never occurs in the Europe training set (*chamo* is not counted: only 9% of LatAm test tweets with it are hateful);
# * **known derogatory term, still missed**: contains a general derogatory term that the Europe model has seen;
# * **implicit / contextual hate**: no derogatory term at all; hate expressed through stereotypes, irony or calls to action;
# * **false alarm on nationality mention**: a non-hateful tweet that mentions a nationality or immigration word;
# * **other false alarm**.
# 
# We then read all hard errors ourselves and assigned a manual category, including *possible label error*. The reviewed file `novelty2_hard_errors_reviewed.csv` (in the output folder) is loaded below and compared with the automatic pass.

# %% [cell 46]
GENERAL_DEROGATORY_TERMS = {'sudaca', 'sudacas', 'moro', 'moros', 'moraco', 'moracos', 'panchito', 'panchitos', 'negrata',
                            'negratas', 'mena', 'menas', 'rata', 'ratas', 'plaga', 'basura', 'escoria', 'invasores',
                            'invasión', 'delincuentes', 'parásitos', 'lacra', 'ilegales', 'malditos', 'lárguense', 'fuera',
                            'niche', 'niches'}
NATIONALITY_TERMS = {'venezolano', 'venezolanos', 'venezolana', 'venezolanas', 'inmigrante', 'inmigrantes', 'migrante',
                     'migrantes', 'extranjero', 'extranjeros', 'colombianos', 'ecuatorianos', 'peruanos', 'refugiados',
                     'chamo', 'chamos'}


def error_category(tweet_id, label):
    words = word_set(latam_test_text.loc[tweet_id])
    if label == 1:
        if words & REGIONAL_TERMS - europe_vocabulary:
            return 'regional slur unseen in Europe training'
        if words & (GENERAL_DEROGATORY_TERMS | REGIONAL_TERMS):
            return 'known derogatory term, still missed'
        return 'implicit / contextual hate'
    if words & (NATIONALITY_TERMS | REGIONAL_TERMS):
        return 'false alarm on nationality mention'
    return 'other false alarm'


hard_errors = hard_errors.assign(category=[error_category(i, l) for i, l in zip(hard_errors.index, hard_errors.label)])
category_table = hard_errors.groupby('category').agg(tweets=('label', 'size'), mean_prob=('mean_prob', 'mean'),
                                                     fixed_by_bridged_model=('fixed_by_bridged_model', 'sum'))
display(category_table.sort_values('tweets', ascending=False).round(3))

error_review_sheet = hard_errors.join(latam_test_text.rename('text'))[
    ['label', 'mean_prob', 'bridged_mean_prob', 'fixed_by_bridged_model', 'unseen_share', 'category', 'text']]
error_review_sheet = error_review_sheet.assign(manual_category='').sort_values(['category', 'mean_prob'])
error_review_sheet.to_csv(f'{OUTPUT_DIR}/novelty2_hard_errors_for_review.csv')
analysis.join(latam_test_text.rename('text')).sort_values('mean_prob').to_csv(f'{OUTPUT_DIR}/novelty2_latam_test_analysis.csv')

with pd.option_context('display.max_colwidth', 120):
    display(error_review_sheet.groupby('category').head(4)[['label', 'mean_prob', 'bridged_mean_prob', 'category', 'text']])

# %% [cell 47]
REVIEWED_ERRORS_PATH = f'{OUTPUT_DIR}/novelty2_hard_errors_reviewed.csv'
if os.path.exists(REVIEWED_ERRORS_PATH):
    reviewed_errors = pd.read_csv(REVIEWED_ERRORS_PATH).set_index('uid')
    reviewed_errors = reviewed_errors[reviewed_errors.manual_category.notna() & reviewed_errors.index.isin(hard_errors.index)]
    reviewed_errors['fixed_by_bridged_model'] = hard_errors.loc[reviewed_errors.index, 'fixed_by_bridged_model']
    print(f'=== Manual review of {len(reviewed_errors)} hard errors ===')
    manual_table = reviewed_errors.groupby('manual_category').agg(tweets=('label', 'size'), missed_hate=('label', 'sum'),
                                                                   fixed_by_bridged_model=('fixed_by_bridged_model', 'sum'))
    display(manual_table.sort_values('tweets', ascending=False))
    print('Manual vs automatic category:')
    display(pd.crosstab(reviewed_errors.manual_category, hard_errors.loc[reviewed_errors.index, 'category']))
    manual_table.to_csv(f'{OUTPUT_DIR}/table_novelty2_manual_categories.csv')
else:
    print(f'{REVIEWED_ERRORS_PATH} not found: fill manual_category in novelty2_hard_errors_for_review.csv and save it under that name')

# %% [markdown]
# ## 10b. Alternate dataset: Multilingual HateCheck (Spanish)
# The course brief asks for results on a dataset the paper did not use. We test our saved seed-1 models, without any further training, on the Spanish part of Multilingual HateCheck (Röttger et al., 2022). It has 3,745 short test cases, each labelled hateful or non-hateful and grouped by functionality (direct slurs, threats, negation, counter-speech and so on) and by one of seven target groups. Immigrants are not one of the groups, so this tests general Spanish hate speech rather than xenophobia.
# The data is public (CC BY 4.0). It has no Europe/LatAm label, so it tells us how well each training variant carries over to new data rather than to the other variant. The TF-IDF models are retrained on the same training splits.

# %% [cell 49]
HATECHECK_URL = 'https://huggingface.co/datasets/Paul/hatecheck-spanish/resolve/main/test.csv'
hatecheck = pd.read_csv(HATECHECK_URL)
hatecheck['label'] = (hatecheck.label_gold == 'hateful').astype(int)
hatecheck['clean'] = hatecheck.test_case.map(lambda t: preprocess_tweet(t, MAIN_SEGMENTER))
print(f'HateCheck Spanish: {len(hatecheck)} test cases, {hatecheck.label.mean():.1%} hateful, '
      f'{hatecheck.target_ident.nunique()} target groups')

hatecheck_probabilities = {}
for model_label, run_id in [('BETO, Europe-trained', f'B_BETO_eu_s{INTERPRETATION_SEED}'),
                            ('BETO, LatAm-trained', f'B_BETO_la_s{INTERPRETATION_SEED}'),
                            (f'BETO, Europe + {max(K_VALUES)} LatAm', f'C_BETO_eu2la_target_k{max(K_VALUES)}_s{INTERPRETATION_SEED}')]:
    model, tokenizer = load_saved_model(run_id)
    hatecheck_probabilities[model_label] = predict_hate_probability(model, tokenizer, hatecheck.clean.tolist())
    del model; gc.collect(); torch.cuda.empty_cache()
for source in ['eu', 'la']:
    best_dev_f1, best_classifier = -1, None
    for regularization_strength in TFIDF_C_GRID:
        classifier = build_tfidf_classifier(regularization_strength).fit(SPLITS[f'{source}_train'].clean, SPLITS[f'{source}_train'].label)
        dev_f1 = classification_scores(SPLITS[f'{source}_dev'].label.values, classifier.predict_proba(SPLITS[f'{source}_dev'].clean)[:, 1])['macro_f1']
        if dev_f1 > best_dev_f1:
            best_dev_f1, best_classifier = dev_f1, classifier
    hatecheck_probabilities[f'TF-IDF, {VARIANT_NAME[source].replace("europe", "Europe").replace("latam", "LatAm")}-trained'] = \
        best_classifier.predict_proba(hatecheck.clean)[:, 1]

hatecheck_rows = []
for model_label, probabilities in hatecheck_probabilities.items():
    scores = classification_scores(hatecheck.label.values, probabilities)
    predicted_hateful = probabilities >= 0.5
    hatecheck_rows.append(dict(model=model_label, macro_f1=scores['macro_f1'], hate_recall=scores['hate_recall'],
                               false_alarm_percent=100 * predicted_hateful[hatecheck.label.values == 0].mean()))
hatecheck_table = pd.DataFrame(hatecheck_rows).set_index('model').round(1)
print('=== Zero-shot results on HateCheck Spanish (seed-1 models, threshold 0.5) ===')
display(hatecheck_table)

hatecheck_accuracy = pd.DataFrame({model_label: (probabilities >= 0.5) == hatecheck.label.values
                                   for model_label, probabilities in hatecheck_probabilities.items()})
hatecheck_accuracy['target_ident'] = hatecheck.target_ident.fillna('no target').values
print('Accuracy (%) by target group:')
hatecheck_by_target = (100 * hatecheck_accuracy.groupby('target_ident').mean()).round(1)
display(hatecheck_by_target)
hatecheck_by_target.to_csv(f'{OUTPUT_DIR}/table_alternate_hatecheck_by_target.csv')
hatecheck_table.to_csv(f'{OUTPUT_DIR}/table_alternate_hatecheck.csv')

# %% [markdown]
# ## 11. Findings

# %% [cell 51]
latam_curve = table_novelty.loc[('eu2la', 'BETO', 'target', 'latam')]
control_curve = table_novelty.loc[('eu2la', 'BETO', 'control', 'latam')]
veneco_gain = veneco_table.loc[('mention veneco', f'Europe + {max(K_VALUES)} LatAm')] - veneco_table.loc[('mention veneco', 'Europe-trained')]
other_gain = veneco_table.loc[('no veneco', f'Europe + {max(K_VALUES)} LatAm')] - veneco_table.loc[('no veneco', 'Europe-trained')]

print('RQ1  BETO vs mBERT, full corpus: '
      f"{table_exp_a.loc[('BETO', 'all'), 'macro_f1']} vs {table_exp_a.loc[('mBERT', 'all'), 'macro_f1']} "
      f"(paper 73.1 vs 69.6), BETO better on {(beto_all.loc[SEEDS] > mbert_all.loc[SEEDS]).sum()}/{len(SEEDS)} paired seeds, p = {paired_test.pvalue:.3f}")
for segmenter, row in margin_table.iterrows():
    print(f"     {segmenter} segmenter: BETO {row.BETO:.1f} vs mBERT {row.mBERT:.1f} ({row.margin:+.1f}, p = {row.paired_p:.3f})")
if (main_results.exp == 'M').any():
    print(f"     Misogyny (MisoCorpus only): BETO {table_misogyny.loc[('BETO', 'misogyny'), 'macro_f1']} vs "
          f"mBERT {table_misogyny.loc[('mBERT', 'misogyny'), 'macro_f1']}, p = {misogyny_paired_test.pvalue:.4f}")
print(f"     Variant drop: Europe -> LatAm {beto_transfer[('latam', 'latam')] - beto_transfer[('europe', 'latam')]:.1f} points (paper 8.4), "
      f"LatAm -> Europe {beto_transfer[('europe', 'europe')] - beto_transfer[('latam', 'europe')]:.1f} points (paper 6.8)")
print('     Per-k paired p-values: ' + ', '.join(f'k={int(r.k)}: {r.p_value:.3f}' for r in significance_table.itertuples()))
print('RQ2  Europe + k LatAm on the LatAm test set (control = same k extra Europe tweets):')
for k in [0] + K_VALUES:
    print(f"       k={k:>3}: {latam_curve.loc[k, 'mean']:.1f}   control {control_curve.loc[k, 'mean']:.1f}")
print(f'     Pooled: {pooled_difference:+.1f} F1, p = {pooled_t_test.pvalue:.4f}; trend with k: '
      f"LatAm rho = {trend_table.loc['target', 'spearman_rho']:.2f} (p = {trend_table.loc['target', 'p_value']:.3f}), "
      f"control rho = {trend_table.loc['control', 'spearman_rho']:.2f} (p = {trend_table.loc['control', 'p_value']:.3f})")
print(f'RQ3  {len(hard_errors)} hard errors, {(hard_errors.label == 1).mean():.0%} missed hate, '
      f'{(hard_errors.mean_prob < 0.2).mean():.0%} with mean probability < 0.2')
print(f"     Tweets with veneco: recall {veneco_gain.recall_percent:+.1f} points, false alarms {veneco_gain.false_alarm_percent:+.1f} points; "
      f"other tweets: recall {other_gain.recall_percent:+.1f}, false alarms {other_gain.false_alarm_percent:+.1f}")
print('     Mean SHAP of veneco in missed hateful tweets: ' +
      ', '.join(f'{m}: {v:+.3f}' for m, v in pd.DataFrame(regional_comparison).set_index('model').mean_shap_regional_terms.items()))

# %% [markdown]
# ### Hypothesis verdicts
# 
# **RQ1: supported.** With the paper's preprocessing (English segmenter), BETO beats mBERT by 5.1 points (74.4 vs 69.3, 5/5 paired seeds, p = 0.005; paper +3.5). With our Spanish segmenter the margin shrinks to 2.4 points (73.2 vs 70.8, p = 0.035), because of the segmenter, not the models. With either segmenter BETO's advantage comes mainly from the European tweets.
# On misogyny the direction holds (91.6 vs 88.8, p < 0.001) but the size does not (+2.8 vs +10.5), and mBERT is stable across seeds (std 0.6, paper 7.0). Our misogyny data is MisoCorpus only, so this is a partial check.
# The Europe-trained model scores 9.0 points below the LatAm-trained model on LatAm tweets (63.9 vs 72.9; paper 8.4), and the gap holds on all three data splits (9.2 / 21.9 / 13.2 points, split seeds 42 / 7 / 2023, model seeds 1–3). LatAm → Europe shows only a 2.7-point gap, because the European in-variant score is itself low.
# 
# **Why Europe → Europe does not reproduce (Exp D).** It stays between 58 and 65 on three different splits, so it is not split luck.
# After undersampling there are only 108 hateful training tweets, and the models are under-confident: every seed picks a dev threshold of 0.12–0.16, and hateful recall at 0.5 is 17%. The European test set has only 58 hateful tweets, so one or two tweets move macro-F1 by about a point.
# Each fix recovers part of the gap: a class-weighted loss on the same 837 tweets gives 63.7 (recall 40%), and the full European training split gives 64.4 on the same test set and 70.3 on the full European test set, against 69.6 in the paper. Near-duplicate copies, within the test sets or shared between training and test sets (9 European and 6 LatAm test tweets), change the scores by at most 0.1.
# 
# **RQ2: supported.** Adding LatAm tweets beats adding the same number of extra European tweets: +3.4 F1 pooled over all k (25 matched runs, paired t-test p = 0.0004, Wilcoxon p = 0.0004; LatAm data wins 20 of 25 pairs).
# Only the LatAm curve keeps rising with k (Spearman 0.54, p = 0.006); the control is flat after the first 50 tweets (0.01, p = 0.96), and the slopes differ by 2.6 F1 per 100 tweets (p = 0.028). About 100 LatAm tweets close half of the gap and 200 close 89% of it. Per k, the paired difference is only significant at k = 200 (p = 0.005; k = 150: p = 0.068), and k = 250 is pulled down by one seed whose model was selected after epoch 2 on European dev data.
# The European test score does not get worse while LatAm data is added (58.3 → 59.8–64.2).
# 
# **RQ3: partly supported.** The Europe model misses LatAm hate with high confidence: 41 of its 47 hard errors are missed hate, and 37 of those have a mean probability below 0.2. In representation space these tweets sit among non-hateful ones (18% hateful neighbours, against 52% for the hateful LatAm tweets it does catch and 10% for non-hateful tweets).
# Our manual review puts 21 of the 47 under the regional slur *veneco*, which never appears in European training data. After adding 250 LatAm tweets, SHAP for *veneco* moves from -0.04 to +1.86, and recall on hateful *veneco* tweets rises from 32% to 53%, against 23% to 29% on the other hateful tweets.
# The same word drives false alarms: on the 27 non-hateful *veneco* tweets the false-alarm rate triples (7% to 22%), and the LatAm-trained model itself flags 41% of them. So the shortcut is not created by our intervention; it is already in the LatAm data.
# The hypothesis is only partly right because many hard errors are not a variant problem: the LatAm-trained model also gets 28 of the 47 wrong (19 in every seed), 6 look like label errors, and 7 are implicit stereotypes without any slur. Unseen vocabulary alone does not separate missed from caught hate (p = 0.26).
# 
# **TF-IDF.** The class-balanced TF-IDF baseline ties BETO on the full corpus (73.4) and beats it on Europe → Europe (64.5 vs 58.3), close to the class-weighted BETO run; BETO is trained without class weights, so the two are not compared on equal terms for the minority class. TF-IDF also gains more from added LatAm tweets (57.7 → 73.1) and collapses harder from LatAm to Europe (47.6).
# We read this as support for the word-level explanation: much of the variant gap is about which slurs and regional words the model has seen.
# 
# **Alternate dataset (HateCheck Spanish).** All models score low (best macro-F1 48.4), but the ranking agrees with the main results: the LatAm-trained model is best, adding 250 LatAm tweets raises the Europe model from 40.8 to 46.6, and BETO beats TF-IDF by 4–19 points.
# 
# **What we learned that the paper did not show.** The paper reports the drop between variants. We show that a few hundred target-variant tweets recover most of it while extra source-variant data does not, that the recovery works mainly through one regional slur, and that the same slur already causes over-flagging in models trained on the target variant.
# 
# ### Limitations
# * **Misogyny**: only MisoCorpus-2020 (8,383 tweets) without its variant labels, so no misogyny transfer experiment; AMI IberEval 2018 was still pending and DetMis is not public.
# * **Small test sets**: 58 hateful tweets in the European test set and 69 in the LatAm one; bootstrap intervals are about ±6 points, and per-k tests have low power.
# * **Annotation**: all annotators were Latin American (paper Sec. 8). The keyword table and our manual review both suggest the labels are not equally consistent across variants.
# * **SHAP, t-SNE and HateCheck** use one seed per model; attributions can change between seeds.
# * **The *veneco* shortcut**: part of the gain from LatAm data is a keyword effect, visible as extra false alarms.
# * **TF-IDF vs BETO**: the TF-IDF baseline uses class-balanced weights and BETO does not.
# * **Model selection** uses source-variant dev data only, which cannot reward what the model learns from the added target tweets (seed 3 at k = 250).
# * **Reproducibility**: this notebook is a complete re-run. Runs with the English segmenter reproduced our earlier run exactly; several Spanish-segmenter runs moved by up to about 1 point, most likely because the hashtag splitter depends on the installed `wordfreq` word lists. All conclusions are unchanged.

# %% [markdown]
# ## 12. Run log

# %% [cell 54]
results = pd.read_csv(RESULTS_CSV)
results.groupby(['exp', 'model']).run_id.nunique().unstack(fill_value=0)
