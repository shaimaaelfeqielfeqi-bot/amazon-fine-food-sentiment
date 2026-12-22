Build scripts for the comparison step.

build_comparison.py  reads the three result files and writes comparison.json.
make_figures.py      reads comparison.json and errors_60.csv and writes the five figures.

Both were run against these inputs, which are not included here:

  results_tfidf.json       team Drive, NLP-Project folder
  results_distilbert.json  team Drive, NLP-Project folder
  results_deberta.json     repo, reports/debetra/
  preds_tfidf.npz          team Drive, NLP-Project folder
  preds_distilbert.npz     team Drive, NLP-Project folder
  split.csv                team Drive, NLP-Project folder
  errors_60.csv            team Drive, NLP-Project folder
  src/eval.py              repo, imported as the locked gate

Edit the REPO, DRIVE, RUN and OUT paths at the top of each script to point at those files.
To add DeBERTa to the significance tests, put preds_deberta.npz next to split.csv and set
PREDS['deberta'] in build_comparison.py; the McNemar rows fill in on the next run.

Nothing in these scripts writes to a result file, config.yaml, src/eval.py or src/preprocess.py.
