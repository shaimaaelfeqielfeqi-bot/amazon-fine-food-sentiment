# Amazon Fine Food Reviews: sentiment with three models on one split

> **This is a team project.** The sentiment comparison was a four-person course project for the faculty Natural Language Processing course: **Hana Radwan**, **Sara**, **Haneen**, and **Shimaa Elsayed**. The repository was created and is maintained under my account so the work is visible on my profile.
>
> **My part (Shimaa Elsayed):** the data pipeline, the train/validation/test split and the preprocessing, and the evaluation script, which was frozen before any model was trained. I also built and ran the TF-IDF + logistic-regression baseline. The DistilBERT and DeBERTa notebooks are my teammates' work.

Three models are trained on the same reviews and the same split and compared on
one metric: TF-IDF with logistic regression as the baseline, DistilBERT, and
DeBERTa-v3-base. The task is to turn a review into sentiment. The number the
project decides on is macro F1, not accuracy.

The data is Amazon Fine Food Reviews: 568,454 reviews, each with a 1-5 star
rating, and most of them are 5 stars. A model that always answers 5 stars gets
a high accuracy and has learned nothing, so accuracy is reported for context
only. Macro F1 weighs every class the same and drops hard for that model.

## Data

Source: Amazon Fine Food Reviews (Stanford SNAP; the same file is on Kaggle as
\`reviews.csv\`). It is not committed; download it into \`data/raw/\`.

The team copy is in a shared Google Drive folder called \`NLP-Project\`: twelve
files, \`reviews_part01.csv\` to \`reviews_part12.csv\`, 568,454 rows in total,
split on whole rows. In Colab:

\`\`\`python
from google.colab import drive
drive.mount('/content/drive')

import glob
import pandas as pd

folder = '/content/drive/MyDrive/NLP-Project'
files = sorted(glob.glob(f'{folder}/reviews_part*.csv'))
df = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
assert df.shape[0] == 568454, df.shape

\`\`\`

Before anything else the exact duplicate review texts are removed and the star
distribution is reported as counts. Then one stratified 80/10/10 split with
seed 42 is written to \`data/splits/split.csv\`, with the columns \`row_id\`,
\`split\`, \`label_5\`, \`label_3\`, \`label_binary\`.

\`split.csv\` is the only source of the split. Every model reads it, nobody
rebuilds it, and numbers from a model trained on a different split are not
comparable and are not reported.

## Label views

All three views come from one model and one prediction pass:

* **5-class**: the stars, 1 to 5.
* **3-class**: 1-2 negative, 3 neutral, 4-5 positive.
* **binary**: 1-2 negative, 4-5 positive; 3-star reviews are dropped.

Models predict the five classes. The 3-class and binary numbers are read off
the same probabilities (negative = p1 + p2, neutral = p3, positive = p4 + p5),
so there is no extra training and no second model per view.

## How we score

\`src/eval.py\` is written and locked before training. Each saved result JSON
contains macro F1 (the decision metric), per-class F1, a confusion matrix, a
95% bootstrap CI over 1000 samples, and accuracy. \`src/compare.py\` formats the
three stored result JSONs into the table below. It does not retrain models,
recalculate scores, or run pairwise significance tests. Accuracy is context
only.

The gate is locked because a metric script edited after the results are in
makes the numbers incomparable. Locked means nobody edits it afterwards. If a
change is unavoidable it is made for every model and it goes in the report.

## Pipeline

| # | Step | Produces | Status |
| --- | --- | --- | --- |
| 1 | Load the twelve part files from the Drive folder, remove exact duplicates, report the star distribution, build the split | \`split.csv\` | done |
| 2 | Shared cleaning used by every model | \`src/preprocess.py\` (locked) | done |
| 3 | Evaluation gate | \`src/eval.py\` (locked) | done |
| 4 | TF-IDF + logistic regression, \`C\` tuned on validation, one pass on test | \`results/results_tfidf.json\`, \`results/tuning_tfidf.csv\`, \`preds_tfidf.npz\` | done |
| 5 | Baseline figures, confusion matrices for the three views, 60 error examples under a fixed taxonomy | \`error_taxonomy.md\`, \`errors_60.csv\`, figures | done |
| 6 | DistilBERT fine-tune and evaluation, error analysis | \`notebooks/02_distilbert.ipynb\`, \`reports/distilbert/results_distilbert.json\`, \`reports/distilbert/errors_distilbert.csv\`, \`reports/distilbert/token_length_report.txt\` | saved 128-token run; weighted loss |
| 7 | DeBERTa-v3 fine-tune and evaluation, error analysis | \`notebooks/03_deberta.ipynb\`, \`reports/debetra/results_deberta.json\`, \`reports/debetra/errors_deberta.csv\`, \`reports/debetra/token_length_report.txt\` | saved 128-token run from Haneen; plain cross-entropy |
| 8 | Summary table from the stored result JSONs | \`src/compare.py\`, README table below | current; generated from the three stored result JSONs |
| 9 | Report and slides | report (12-16 pages), deck (10-12 slides) | not started |

Every result file has the same fields, because every one of them comes out of
the same \`eval.py\`.

## Roles and hours

Four people, 26 hours each.

| Step | Work | Owner | Hours |
| --- | --- | --- | --- |
| 1 | Data and split, \`preprocess.py\`, the locked \`eval.py\`, the TF-IDF baseline, its figures and the 60 error examples | Shaimaa | 26 |
| 2 | DistilBERT fine-tune on Colab, evaluation, error analysis | member 3 / Hana | 26 |
| 3 | DeBERTa-v3 fine-tune on Kaggle, evaluation, error analysis, then the report assembly and the limitations section | member 4 | 26 |
| 4 | The three views for every model, the comparison table by code, the methodology section, the deck | Hana | 26 |

The two member names are placeholders until the team list is confirmed.

## How the work runs

Step 1, then steps 2 and 3 at the same time, then step 4. Steps 2 and 3 run on
two separate GPU accounts (Colab for DistilBERT, Kaggle for DeBERTa-v3), so
neither waits for the other. The settings are fixed in \`config.yaml\` and
printed by both runs.

Ceilings: 1.5 GPU hours for DistilBERT and 3.5 for DeBERTa-v3, with a timing check on the first 200 steps. The saved DistilBERT run used \`max_length\` 128 with weighted cross-entropy. Haneen's saved DeBERTa run used \`max_length\` 128 with plain cross-entropy. Both transformer runs use the same token length, but their loss functions differ. The table records these runs and makes no claim that one architecture is better.

GPU budget for the project is 15 hours, against an estimate of 5-6 hours and
3-4 hours of wall clock with the two runs in parallel.

The rules that decide whether the numbers mean anything:

* Everything learned from data is fit on \`train\` only, including the TF-IDF
vocabulary and its idf.
* \`C\` is tuned on validation, never on test.
* Each model sees test once.
* Exact duplicates are removed before the split, not after.
* \`row_id\` is the position of a review in the frame after the exact duplicate
texts were removed, not the review's \`Id\`. Every model rebuilds that frame the
same way and checks that the stars it reads match \`label_5\` in \`split.csv\`
before it trains.
* The DistilBERT run weights cross-entropy by inverse training class
frequency. TF-IDF logistic regression uses \`class_weight='balanced'\`.
* Haneen's stored DeBERTa run used plain cross-entropy at 128 tokens, matching
the current repo notebook and config.
* The comparison table shows each saved run's recipe. It records different
settings and makes no claim that one architecture is better.

## Saved comparison

Run \`python src/compare.py\` from the repository root to print this table from
the three tracked result JSONs. The script uses only saved scores and does not
need a GPU, training data, checkpoints, or prediction arrays.

| Model | Stored recipe / repo state | Five-class macro F1 (95% CI) | Three-class macro F1 (95% CI) | Binary macro F1 (95% CI) |
| --- | --- | ---: | ---: | ---: |
| TF-IDF + Logistic Regression | max_length=N/A; class_weight=balanced | 0.5241 (0.5176-0.5304) | 0.6896 (0.6832-0.6962) | 0.8957 (0.8912-0.8997) |
| DistilBERT | max_length=128; weighted cross-entropy | 0.5635 (0.557-0.5702) | 0.7306 (0.7243-0.7374) | 0.9107 (0.9065-0.9145) |
| DeBERTa-v3-base | stored run max_length=128; plain cross-entropy | 0.6049 (0.5975-0.612) | 0.7673 (0.7609-0.7742) | 0.9527 (0.9496-0.9558) |

**Note:** Both transformer runs use max_length 128; DeBERTa's stored results are from Haneen's run.

These are the stored scores on the shared test split. DistilBERT and DeBERTa use the same token length but different loss functions. This table records the runs; it is not a controlled architecture comparison and does not say that one architecture is better.

## Repo layout

\`\`\`
config.yaml the settled numbers, read by every step
docs/ the project map
data/raw/ downloaded data (not committed)
data/splits/ split.csv (not committed; rebuilt from seed 42)
notebooks/
 01_data_and_baseline.ipynb Step 1 data prep and TF-IDF baseline
 02_distilbert.ipynb DistilBERT fine-tuning, evaluation, and error analysis
 03_deberta.ipynb DeBERTa-v3 fine-tuning and evaluation
reports/
 distilbert/ saved DistilBERT scores, errors, token report
 debetra/ saved DeBERTa scores, errors, token report
src/ preprocess.py, eval.py, compare.py
results/ TF-IDF scores and tuning results
outputs/ local generated outputs and figures

\`\`\`

Note on large artifacts: model checkpoints (\`*.pt\`, \`*.pth\`), zip archives
(\`*.zip\`), and raw prediction arrays (\`*.npz\`) are excluded from Git via
\`.gitignore\`. The saved result JSONs and error CSVs needed for this score table
are tracked under \`results/\` and \`reports/\`. The table does not run McNemar or
need raw prediction arrays.

## Status

Step 1 is done, and its whole run is in \`notebooks/01_data_and_baseline.ipynb\`.

* The data loads from the shared Drive folder: twelve part files, 568,454 rows.
Removing the exact duplicate reviews took out 174,875 rows and left 393,579.
* One stratified 80/10/10 split with seed 42: 314,863 train, 39,358 validation,
39,358 test. \`split.csv\` is written, and it is not in the repo because it is
rebuilt from the seed.
* The shared \`preprocess.py\` and the locked \`eval.py\` are in \`src/\`.
* The TF-IDF baseline is done and measured through the locked gate. Five
classes: macro F1 0.524, 95% CI 0.518 to 0.530, accuracy 0.679. Three
classes: 0.690. Binary: 0.896, accuracy 0.941. The weakest class is 2 stars
at F1 0.316.
* Tuning picked ngram (1,2), min_df 5 and C 1. The trials are in
\`results/tuning_tfidf.csv\`.
* 44.9% of the test errors are 4 stars read as 5 or the reverse.
* **The transformer loader was pairing every label with a different review.**
\`split.csv\` numbers each review by its position in the frame after
the exact duplicates were removed. The loader in \`notebooks/02_distilbert.ipynb\`
read the twelve part files and renamed the review \`Id\` column to \`row_id\`
before merging, and \`Id\` is not that position. A label therefore sat against
another review's text: measured on the real files, 44.14% of the pairs agreed,
which is what two independent draws give for this class distribution, against
100.00% when the frame is rebuilt the way step 1 builds it. The notebook now
rebuilds that frame, joins on it, and stops if the stars do not match \`label_5\`
for every row. Any other model that reads \`split.csv\` has to do the same.
* The earlier DistilBERT numbers (five-class macro F1 0.1557, accuracy 0.6370,
every prediction 5 stars) came from that pairing, not from the model. Those
files remain in history at \`4743676a\`; the current corrected results are in
\`reports/distilbert/\`.
* The corrected DistilBERT result file records the 128-token weighted-loss
run. Haneen's DeBERTa result file records her completed 128-token plain-loss
run. The repo DeBERTa notebook and config are also set to 128.
* Run \`python src/compare.py\` from a clean clone to print the saved-score table.

Still open: the report and deck. The project map is in
\`docs/nlp_project_map.pdf\`.
