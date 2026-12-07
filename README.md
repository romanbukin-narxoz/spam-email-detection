# Spam Email Detection: A Controlled Comparison

Roman Bukin · Research Methods final exam

This study compares Multinomial Naive Bayes, Logistic Regression and Random Forest using training-only TF–IDF, three training fractions and the same 323 held-out emails. The full training pool contains 1,289 emails.

## Reproduce the paper

Use Python 3.12 (the original experiment used 3.12.10). From the repository root, install the dependencies in a virtual environment:

```sh
python -m venv .venv
```

Activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in Bash, then run:

```sh
python -m pip install -r requirements.txt
python reproduce.py
```

The last command reproduces the article's numerical results and experimental figures from the archived runs, including the original timings. It writes the aggregate table to `data/processed/metrics_summary.csv` and plots to `reports/figures/` (`fig3_quality.pdf` is Fig. 2 in the IEEE paper). It excludes the nine recorded warm-up runs and checks the results against the original aggregates.

To download and prepare the corpus, retrain all models and regenerate the plots from the new run:

```sh
python reproduce.py --train
```

With offline copies of both archives, add `--archives-dir PATH`. The retraining mode checks the prepared CSV checksum, train/test IDs, per-email predictions and quality metrics. Fresh timings depend on the machine, so timings shown in the article are from the archived run.

## Data, code and archived results

- [Apache SpamAssassin Public Corpus](https://spamassassin.apache.org/old/publiccorpus/): `20030228_easy_ham.tar.bz2` and `20030228_spam.tar.bz2`. The [preparation script](src/prepare_dataset.py) checks both archive hashes and reconstructs the fixed 1,612-email study subset from the archived corpus IDs. It decodes MIME, uses plain text where available, strips HTML from fallback bodies, combines subject and body, and normalizes Unicode and whitespace. This reconstructs the original subset; it does not sample a new one. The generated dataset stays local.
- [Experiment configuration](configs/research.json) · [Model pipeline](src/benchmark.py).
- [Raw run log](reference/test_run.jsonl) (9 warm-ups, 45 measured runs) · [Per-email test predictions](reference/predictions.csv) · [Run manifest](reference/run_manifest.json) · [Archived metrics](reference/metrics_summary.csv).

| Model | Spam F1, full training | FPR | Error rate | Mean fit time |
| --- | ---: | ---: | ---: | ---: |
| Multinomial Naive Bayes | 0.813 | 0.0000 | 0.0712 | 787.7 ms |
| Logistic Regression | 0.870 | 0.0040 | 0.0526 | 783.4 ms |
| Random Forest | 0.896 | 0.0016 | 0.0427 | 1225.3 ms |

These results describe one fixed test set. The bootstrap intervals measure variation across five runs on that set; they do not establish performance on new mail.
