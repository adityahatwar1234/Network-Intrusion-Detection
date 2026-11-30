# ML-Based Intrusion Detection System (NSL-KDD-style)

Detects malicious network traffic using both **supervised** models (for
known attack types) and an **unsupervised autoencoder** (for unknown /
zero-day attacks).

## Or use the web dashboard

If you'd rather click through a proper dashboard than read a terminal:

```bash
pip install -r requirements.txt
streamlit run app.py
```

This opens a browser tab with four sections — tables, metric cards, and
text only (no charts), kept intentionally simple:

- **🔎 Live Prediction** — classify a single connection: either pull a random
  sample from the test set, or enter your own protocol/service/flag/byte
  values. Shows a clear 🟢 Normal / 🔴 Attack verdict, attack type (DoS,
  Probe, R2L, U2R), and a confidence score.
- **📊 Attack Summary** — metric cards + a table of how many test-set
  connections fall into each attack category.
- **📈 Model Performance** — accuracy/precision/recall/F1 for all four
  models (with the best one highlighted) as a table, the zero-day detection
  comparison as a table, and confusion matrices as plain tables — plus a
  downloadable text report.
- **🖥 Real-Time Monitor** — simulates traffic streaming in one connection at
  a time: live Total/Normal/Attack counters and a table of the latest
  detections with timestamps and confidence.

Note on the "Live Prediction" / "Real-Time Monitor" fields: NSL-KDD describes
connections using protocol/service/flag and traffic statistics gathered over
2-second windows — it doesn't include literal source/destination port
numbers, so the dashboard shows what the dataset actually provides (protocol,
service, flag, byte counts, connection count) rather than fields that don't
exist in the data.

Everything in the dashboard is powered by the same `src/evaluate.py`
pipeline the CLI uses, plus a multiclass classifier
(`src/train_multiclass.py`) that predicts the specific attack *type*, not
just normal-vs-attack.

The CLI (`python run_project.py`) still generates confusion-matrix chart
images in `results/` as before — the chart-free simplification only applies
to the Streamlit dashboard.

## Just run it (command line)

```bash
pip install -r requirements.txt
python run_project.py
```

That's it. One command. It will:

1. Notice there's no dataset in `data/` and generate a **synthetic
   dataset** in the exact NSL-KDD format/schema automatically (see note
   below on why it's synthetic).
2. Preprocess it (encode categoricals, scale numerics).
3. Train Decision Tree, Random Forest, K-Means, and an autoencoder.
4. Evaluate all four and print two tables: overall accuracy/precision/
   recall/F1, and a **zero-day detection rate** — how well each model
   catches attack *types* that never appeared during training.
5. Save a full report + confusion matrix plots to `results/`.

## About the dataset: synthetic vs. real NSL-KDD

I don't have the ability to download the real NSL-KDD dataset into this
zip for you (no network access when building it, and it's not something
that should be fabricated and passed off as the real data). So this
project ships with `src/generate_synthetic_data.py`, which builds a
dataset with the **same column schema, attack taxonomy, and zero-day
structure** as real NSL-KDD (a set of attack labels — `rootkit`,
`httptunnel`, `worm` — appear only in the synthetic test set, never in
training, exactly like NSL-KDD's real held-out attack types). This lets
the whole pipeline run immediately with zero setup.

**To get real, research-grade results**, swap in the actual dataset:

1. Download `KDDTrain+.txt` and `KDDTest+.txt` from:
   - https://www.unb.ca/cic/datasets/nsl.html, or
   - search "NSL-KDD" on kaggle.com/datasets (same data, mirrored)
2. Put both files in `data/`, replacing anything already there.
3. Run `python run_project.py` again — it detects the real files and
   uses them instead of generating synthetic data.

No code changes needed either way — `constants.py` already defines the
same 43-column schema the real files use.

## Why this design (Decision Tree + Random Forest + K-Means + Autoencoder)

Supervised models learn to recognize attack *patterns* they were trained
on — high accuracy on known attacks, but they can't flag something
they've never seen. The **autoencoder** is trained only on normal
traffic and learns to reconstruct it well; traffic it reconstructs
poorly (high reconstruction error) gets flagged as anomalous — including
attack types absent from training. That's what gives this project a shot
at the "zero-day" part of the goal. K-Means is included as a simpler
unsupervised baseline (distance to nearest normal cluster centroid) to
compare against it.

## Project structure

```
ids_project/
├── run_project.py           # <- run this for CLI mode, does everything
├── app.py                    # <- run `streamlit run app.py` for the web dashboard
├── data/                     # dataset lives here (auto-generated or real)
├── models/                   # (unused by default; see note below)
├── results/                  # report.txt + confusion matrix PNGs land here
├── src/
│   ├── constants.py          # column names, attack-category mapping
│   ├── generate_synthetic_data.py  # builds the zero-setup demo dataset
│   ├── preprocess.py         # loads + encodes + scales the data
│   ├── train_classical.py    # Decision Tree, Random Forest, K-Means
│   ├── train_multiclass.py   # attack-TYPE classifier (dos/probe/r2l/u2r), for the dashboard
│   ├── train_autoencoder.py  # scikit-learn autoencoder (no TensorFlow needed)
│   └── evaluate.py           # metrics + zero-day simulation + plots
└── requirements.txt
```

`evaluate.py` (run via `run_project.py`) trains fresh copies of every
model in memory for the comparison — it doesn't persist them to
`models/`. If you want saved model files you can reuse later, run
`python src/train_classical.py` and `python src/train_autoencoder.py`
directly; those two scripts save to `models/` via joblib.

## Tuning notes

- **Autoencoder threshold** (95th percentile of normal reconstruction
  error, in `train_autoencoder.py`) — lower it to catch more anomalies
  at the cost of more false positives, raise it for the opposite
  tradeoff.
- **K-Means `n_clusters`** — currently 2; try higher if normal traffic
  has several distinct "shapes" that one cluster doesn't capture well.
- **Random Forest `n_estimators` / `max_depth`** — increase for accuracy
  at the cost of training time; watch for overfitting on `max_depth`.
- Want multiclass output (dos/probe/r2l/u2r) instead of just binary
  normal/attack? `preprocess.run()` already returns `y_train_cat` /
  `y_test_cat` — swap those in for the classical models.

## Extending this project

- Add **Isolation Forest** or **One-Class SVM** as more unsupervised
  baselines.
- Pull **feature importance** from the Random Forest to see which
  network features drive detections — good material for a report.
- Once you're using real NSL-KDD, try **CICIDS2017** or **UNSW-NB15**
  for more modern traffic patterns.
- Wrap the trained models in a Flask/FastAPI endpoint that scores live
  traffic — turns this from an offline experiment into an actual IDS.
