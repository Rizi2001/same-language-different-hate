# Same Language, Different Hate

Course project for CS5316 Natural Language Processing at LUMS (Fall 2026).

We reproduce the paper *Analyzing Zero-Shot Transfer Scenarios across Spanish Variants for Hate Speech Detection* (Castillo-López, Riabi and Seddah, VarDial 2023) and add two experiments of our own.

**Team:** Muhammad Daud (25280105), Rizwan Karim (25280048), Sarmad (25280037), Zahra Aslam (25280093)

## What the project is about

Spanish is spoken in many countries, and each region has its own slurs. A model trained on tweets from Spain can miss hate written in Latin American Spanish. For example, *veneco* is a common slur for Venezuelans in Colombia, Peru and Ecuador, but it does not appear at all in the European part of the data.

We work on the HaSCoSVa-2022 dataset (xenophobia tweets labelled as European or Latin American) and try to answer three questions:

1. **RQ1 (reproduction):** Does BETO beat mBERT, and does performance drop when the test tweets come from the other variant?
2. **RQ2 (Novelty 1):** How many Latin American tweets do we need to add to European training data to close the gap? Is it the new variant that helps, or just more data?
3. **RQ3 (Novelty 2):** Why does the European model fail on Latin American tweets?

## Main results

| | Ours | Paper |
|---|---|---|
| BETO vs mBERT, full corpus, paper's hashtag splitter (macro-F1) | 74.4 vs 69.3 (+5.1) | 73.1 vs 69.6 (+3.5) |
| BETO vs mBERT, full corpus, our Spanish splitter | 73.2 vs 70.8 (+2.4) | – |
| Gap on LatAm tweets: Europe-trained vs LatAm-trained BETO | 11.3 points (paper's splitter), 9.0 (ours) | 8.4 points |

- **RQ1:** BETO beats mBERT on all 5 seeds. With the paper's preprocessing the margin is 5.1 points; our Spanish hashtag splitter narrows it to 2.4 and does not improve the scores, so we report it as a negative result. The gap between variants is real and holds on three different random splits.
- **RQ2:** Adding 200 Latin American tweets closes 89% of the gap. Adding the same number of extra European tweets does not help after the first 50. Pooled over all 25 matched runs, the difference is +3.4 F1 (paired t-test p = 0.0004).
- **RQ3:** Most errors are confident misses. The biggest group contains the word *veneco*. Adding Latin American data teaches the model this word, so recall on these tweets goes from 32% to 53%, but false alarms on harmless tweets with the same word triple (7% to 22%).
- Our European in-variant score (58.3) is lower than the paper's (69.6). We traced this to too few hateful training tweets. With the full European training split we get 70.3 on the full European test set.
- On Multilingual HateCheck (Spanish), all models score low, but LatAm data still helps (40.8 to 46.6) and BETO beats TF-IDF.

## Repository layout

```
notebook/   the final Colab notebook, with outputs (and the intermediate-report notebook)
results/    results.csv (every run) and the summary tables
figures/    plots of the main results and SHAP examples
report/     final report (PDF and LaTeX source), intermediate report and proposal
```

## Running the notebook

The notebook was written for Google Colab with a T4 GPU.

1. Open `notebook/hate_speech_variants_final.ipynb` in Colab and set the runtime to T4 GPU.
2. In your Google Drive, make a folder `MyDrive/hate_speech_project/` and put the data files in it:
   - `hascosva_2022_anonymized.tsv`
   - `misocorpus-spanish-2020.csv` (optional, only needed for the misogyny experiment)
3. Optional: to reproduce the manual error categories, copy `results/novelty2_hard_errors_reviewed.csv` into `MyDrive/hate_speech_project/outputs_final/`.
4. Run all cells. A full run takes about 1 h 50 min. Every finished run is saved to Drive, so if Colab disconnects you can run all cells again and finished runs are skipped.

All results are written to `MyDrive/hate_speech_project/outputs_final/`.

## Data

We do not include the datasets in this repository, because they were shared with us for academic use only.

- **HaSCoSVa-2022** is available from the authors of the paper: https://gitlab.inria.fr/counter/HaSCoSVa
- **MisoCorpus-2020** can be requested from its authors (García-Díaz et al., 2021).

## Setup details

- Models: `bert-base-multilingual-cased` (mBERT) and `dccuchile/bert-base-spanish-wwm-cased` (BETO)
- 5 epochs, best epoch picked on dev macro-F1, learning rate 2e-5, batch size 32, max length 128
- 5 seeds for every setting, 95% bootstrap intervals over test tweets
- TF-IDF + logistic regression as an extra baseline
- Total compute: about 1.7 GPU hours on a T4

## References

- G. Castillo-López, A. Riabi and D. Seddah. Analyzing zero-shot transfer scenarios across Spanish variants for hate speech detection. VarDial 2023.
- J. Cañete et al. Spanish pre-trained BERT model and evaluation data. PML4DC Workshop at ICLR 2020.
- J. Devlin et al. BERT: Pre-training of deep bidirectional transformers for language understanding. NAACL 2019.
- S. M. Lundberg and S.-I. Lee. A unified approach to interpreting model predictions. NeurIPS 2017.
- J. A. García-Díaz et al. Detecting misogyny in Spanish tweets. Future Generation Computer Systems, 2021.
