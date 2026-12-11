# text-detection-baselines

[![CI](https://github.com/JH-DSAI/text-detection-baselines/actions/workflows/ci.yml/badge.svg)](https://github.com/JH-DSAI/text-detection-baselines/actions/workflows/ci.yml)
<!-- [![Documentation Status](https://readthedocs.org/projects/text-detection-baselines/badge/?version=latest)](https://text-detection-baselines.readthedocs.io/en/latest/?badge=latest) -->
[![Security](https://github.com/JH-DSAI/text-detection-baselines/actions/workflows/security.yml/badge.svg)](https://github.com/JH-DSAI/text-detection-baselines/actions/workflows/security.yml)
<!-- [![DOI](https://zenodo.org/badge/DOI/REPLACE/ME.svg)](https://doi.org/REPLACE/ME) -->

Benchmarking suite for machine text detection.

## Quickstart (pixi)

1. Install pixi 0.75 or later from <https://pixi.sh/latest/>.
1. Clone this repository.
1. Run evaluation on default datasets and models (automatically installs dependencies in a virtual environment):

```bash
pixi run main
```

The first run resolves a ~800 MB Python environment, most of it PyTorch.

## Configuration

Settings are read from `TDB_*` environment variables, falling back to a `.env` file
in the working directory. [.env.example](.env.example) lists every variable: copy
it to `.env` and fill in what you need. A variable left blank counts as unset.

| variables | configure |
| --- | --- |
| `TDB_GEDE_PATH` | where the `gede` dataset is prepared and looked up; see [datasets/README.md](datasets/README.md) |
| `TDB_AZURE_BATCH_*` | the `azure-batch` model's endpoint; see [The `azure-batch` model](#the-azure-batch-model) |
| `TDB_SCORE_CACHE_PATH` | where the models that are expensive to run cache their scores; see [Score cache](#score-cache) |

## Datasets

Three datasets
are registered; see [datasets/README.md](datasets/README.md) for provenance,
licences, and citations.

| name | default | what it is |
| --- | --- | --- |
| `demo` | yes | 200 records of **synthetic** text bundled inside the package. Both classes are separated by deliberately planted surface statistics, so its numbers describe the pipeline, not detection quality. |
| `demo-one-question` | no | The 11 `demo` records that answer `demo`'s most common question, for a single-job `azure-batch` run. |
| `gede` | no | The GEDE corpus of student essays and LLM rewrites. **Licensed CC BY-NC-SA 4.0 and not bundled** — you obtain it from [upstream](https://github.com/lukasgehring/Assessing-LLM-Text-Detection-in-Educational-Contexts) and convert it locally. |

To use `gede`,
follow the acquisition steps in [datasets/README.md](datasets/README.md), then:

```bash
pixi run prepare-gede --source /path/to/database.db
pixi run main -- --dataset gede
```

Every `gede` figure quoted in the Metrics section below was measured on the full
published corpus. Three of its properties are load-bearing for reading those
figures — it is 93.27% machine, it has only 916 human samples, and eight of its nine
categories are single-label — and all three are documented in
[datasets/README.md](datasets/README.md).

To evaluate your own file:

```bash
pixi run main -- --register-file-dataset mydata=/path/to/mydata.jsonl
```

Note that every dataset needs at least one "real" label and one "fake" label.

## Models

Apart from `azure-batch`, every model registered in
[models/](text_detection_baselines/models/) is a **stub**. None of them are trained,
and none should be treated as a working detector — they exist to exercise the
evaluation pipeline end to end with realistic-looking outputs.

| name | what it does |
| --- | --- |
| `dummy-norm` | Linear layer over four surface features (char length, token count, punctuation count, type-token ratio) with **hard-coded, arbitrary weights**. Logit passed through a sigmoid, so scores lie in `[0, 1]`. |
| `dummy-raw` | Same arbitrary weights, raw logit reported as an unnormalized score. |
| `length` | Hand-written heuristic: longer texts with lower type-token ratio and less punctuation score as more machine-like. An actual (weak, unvalidated) hypothesis, unlike the `dummy-*` pair. |
| `smollm2` | Prompts a small local LLM. Not a default; opt in with `--model smollm2`. |
| `azure-batch` | The real HopDetect detector, via its Azure ML batch endpoint. Not a default; needs credentials and makes remote calls. |

The `dummy-*` weights were picked by hand and fit to nothing. Their metrics measure
the harness, not detection quality, and any apparent skill they show on a dataset is
an artifact of that dataset's length distribution.

Models are invoked **once per question**: one question together with the answers
written in response to it. This mirrors a real-world educational deployment, which
plausibly receives all submissions for an assignment at once and can use batch
statistics in prediction. Rows are grouped by their `--question-key` field, so a
dataset spanning many prompts produces one invocation per prompt. The stub models
ignore the question and score each answer on its own; `azure-batch` needs it, because
the pipeline builds a per-assignment support set from the prompt, and a dataset with
any answer that has no question is rejected before anything runs.

### Score cache

`smollm2` and `azure-batch` are slow or cost money to run, so each one saves its
scores to an on-disk cache as soon as it has them, and checks there before scoring
anything. A rerun only scores what no earlier run has, and a run that fails or is
interrupted partway picks up where it stopped. `smollm2` caches each answer's
probability. `azure-batch` caches each job's verdicts, so a rerun submits only the
jobs that have not finished before.

Each entry is keyed by everything that determines it: the model and its version,
the settings that change its output, and the input. For `smollm2` that is the
Hugging Face model and revision and the full prompt. The device is left out:
scores computed on a CPU and on a GPU differ by less than 1e-5 in testing, and that
does not change predictions. For `azure-batch` it is the workspace, endpoint,
deployment, data assets, and the question and answers as submitted. The cache holds the
model's raw result rather than the reported score,
prediction, and OOD flag. A change to how those are derived, `--ood-margin`
included, therefore still reads from the cache. Keys are stored only as hashes.

The cache cannot detect a change behind a name it keys on, such as a deployment
updated in place under the same name. If such a change occurs, run with
`--cache refresh`, which rescores everything and overwrites what is cached.
`--cache off` neither reads nor writes the cache.

The cache is a single SQLite file, by default
`${XDG_CACHE_HOME:-~/.cache}/text-detection-baselines/scores.sqlite3`. Set
`TDB_SCORE_CACHE_PATH` to keep it elsewhere, and delete the file to empty the cache.
At the end of a run, how many entries were read from it and written to it is logged.
Concurrent runs can share the file on a local disk. SQLite's file locking is
unreliable on network file systems such as NFS, where many clusters keep home
directories, so before running concurrently there, point `TDB_SCORE_CACHE_PATH` at a
local disk.

### The `azure-batch` model

The `azure-batch` model calls a HopDetect pipeline hosted on Azure ML.

It is configured via `TDB_AZURE_BATCH_*` variables, set in
the environment or in `.env` (see [Configuration](#configuration)).
Required variables: `TDB_AZURE_BATCH_STORAGE_ACCOUNT_URL`,
`TDB_AZURE_BATCH_STORAGE_CONTAINER`, `TDB_AZURE_BATCH_DATASTORE_NAME`,
`TDB_AZURE_BATCH_ML_SUBSCRIPTION_ID`, `TDB_AZURE_BATCH_ML_RESOURCE_GROUP`,
`TDB_AZURE_BATCH_ML_WORKSPACE_NAME`.
See [.env.example](.env.example) for optional variables and defaults.

Authentication is specified separately.  To run the evaluation harness locally,
do `az login` and the harness will use those credentials.
For a headless run, export a service principal as
`AZURE_TENANT_ID`, `AZURE_CLIENT_ID`, and `AZURE_CLIENT_SECRET`. Those must be
set in the environment, not in `.env`, which is read only for `TDB_*` settings.

Each question is its own batch job, and jobs run one after another, so start with
a single question. The bundled `demo-one-question` dataset holds the 11 `demo`
answers to one question, so this command evaluates them in one job:

```bash
pixi run -e azure main --dataset demo-one-question --exclude-dataset demo --model azure-batch
```

To [cache predictions](#score-cache), ensure `TDB_AZURE_BATCH_DEPLOYMENT_NAME` is set before running evaluation.

#### `azure-batch` model details

One `predict` call is one batch job: the answers are uploaded to blob storage, the
endpoint is invoked, the job is polled to completion, and the per-submission verdicts
are downloaded. Expect **minutes per invocation**, and a real cost per run.
The job's state is logged whenever it changes, and again at growing intervals while
it does not. Dropped connections while polling are retried until the job's timeout
(`TDB_AZURE_BATCH_TIMEOUT_SECONDS`, a few hours by default). A job that
times out, is interrupted with Ctrl-C, or can no longer be polled is cancelled rather
than left running; its name is logged in case the cancellation itself fails.
Either way, the answers uploaded for a job are deleted from blob storage once it is
over. A process killed before it can clean up leaves them under
`TDB_AZURE_BATCH_BLOB_PREFIX`, so a lifecycle rule on the container that deletes
blobs under that prefix after a few days is a sensible backstop.

Each job's verdicts are saved to the [score cache](#score-cache) as soon as the
job finishes, provided every submission has a usable one. Rerunning an evaluation
that failed at its tenth question therefore resubmits from the tenth question on.
Caching requires `TDB_AZURE_BATCH_DEPLOYMENT_NAME` to be set. The endpoint's default
deployment can change between runs, and verdicts cached under one deployment would
be reported as the other's. With the variable unset, every run submits every job,
and a warning says so.

The downloaded reports are discarded once their verdicts are read. To keep them for
debugging, set `TDB_AZURE_BATCH_REPORTS_DIR`: each job's reports are then saved in a
folder named for the job under it, and the path is logged. Each report is named for
its submission, which is numbered by its position among one question's answers in
dataset order (`000000.txt`, `000001.txt`, ...). A job read from the score cache
downloads nothing, so it adds no reports.

The whole configuration is read and validated at once, on the first call that
needs it. That includes a
`TDB_AZURE_BATCH_*` key in `.env` that matches no setting, which is usually a
typo. A misspelled variable exported in the shell cannot be detected this way
and is ignored.

HopDetect verdicts map onto the harness's outputs as follows. The endpoint's raw `score` is judged against `tau`, a *per-document* threshold, so raw scores are not comparable across submissions.  The reported score is
the margin `score - tau`, which is unbounded rather than in `[0, 1]`.

| harness output | HopDetect endpoint field |
| --- | --- |
| `predictions` | `is_flagged` (decision `Flag for review`) |
| `ood_flags` | decision `Inconclusive` — a submission the detector declined to assess |
| `scores` | `score - tau` |

## Metrics

Metrics are computed per (dataset, model) pair and again per `contribution_level`
category.

Scores follow one convention throughout: **higher means more likely
machine-generated**, and labels are `0` = human, `1` = machine.

### Detection metrics

Defined in [metrics/detection.py](text_detection_baselines/metrics/detection.py).
All three ranking metrics are computed on **non-OOD samples only** and return `null`
when that subset is empty or contains just one class. `fpr_at_tau`, `tpr_at_tau`, and
`calibration_gap` are likewise computed on non-OOD samples and return `null` when the
class forming their denominator has none — a single-label slice cannot support a
false positive rate or a true positive rate, so none is reported.

| Registry key | Table | Description |
| --- | --- | --- |
| `auroc` | AUROC | Area under the ROC curve. |
| `auroc_at_1pct` | AUROC@1% | Partial AUROC over the FPR ≤ 1% region — the regime a deployed detector actually operates in. See the note on its scaling below. |
| `average_precision` | AP | Average precision — the precision-recall summary. Sums over achievable operating points rather than interpolating between them, as trapezoidal PR-AUC would. |
| `fpr_at_tau` | FPR@tau | False positive rate at the learned threshold, among non-OOD human samples. `null` when the slice has none. |
| `tpr_at_tau` | TPR@tau | True positive rate at the learned threshold, among non-OOD machine samples. `null` when the slice has none. |
| `calibration_gap` | CalGap | `abs(fpr_at_tau - target_alpha)`, i.e. how far threshold learning missed its FPR budget. `null` whenever `fpr_at_tau` is. |
| `ood_percent` | OOD% | Percentage of samples flagged out-of-distribution. |

The threshold `tau` is learned per run as the `1 - target_alpha` quantile of
non-OOD human scores, and a sample is flagged machine when `score >= tau`
(inclusive). `--target-alpha` defaults to 0.05.

### Calibration metrics

Defined in [metrics/calibration.py](text_detection_baselines/metrics/calibration.py).
Both are registered with `requires_normalized_scores=True`, so they are computed
only for models whose scores lie in `[0, 1]` and are omitted entirely — not set to
`null` — for raw-score models. Both are computed on **non-OOD samples only**, like
the ranking metrics, and return `null` when every sample is flagged OOD. Unlike the
ranking metrics they do not require both classes to be present.

| Registry key | Table | Description |
| --- | --- | --- |
| `brier` | Brier | Mean squared error between score and binary label. |
| `ece` | ECE | Expected calibration error over 10 equal-width bins. |

### Selective prediction

`compute_abstention_curve` in
[metrics/selective.py](text_detection_baselines/metrics/selective.py) sweeps an
uncertainty threshold from tight to full coverage and reports coverage, accuracy,
AUROC, and partial AUROC on the retained samples at each point.

It returns parallel curves rather than a scalar, so it is **not** in the registry
and does not appear in the console tables or exports. Call it
directly:

```python
from text_detection_baselines.metrics import compute_abstention_curve

curve = compute_abstention_curve(
    scores=scores, labels=labels, variances=variances, tau=tau,
)
```

It needs a per-sample `variances` array that no detector in this package currently
exposes, so the caller must supply one.

### Implementation notes and discrepancies

Details that are easy to misread, and points where this implementation
deliberately diverges from the researchers' implementation:

* **`auroc_at_1pct` is not a raw partial area.** It is the McClish-standardized
  partial AUC that `sklearn.metrics.roc_auc_score(..., max_fpr=0.01)` returns: the
  raw area over FPR ≤ 0.01, rescaled so a random ranker scores 0.5 and a perfect
  ranker 1.0. The rescaling is **not clamped** — a ranker worse than chance in the
  low-FPR region scores below 0.5 (`dummy-raw` scores 0.4976 on `gede`).

* **Registered metrics exclude OOD-flagged samples; the abstention curve does not.**
  `auroc`, `auroc_at_1pct`, `average_precision`, `brier`, `ece`, `fpr_at_tau`,
  `tpr_at_tau`, and `calibration_gap` all restrict to `~ood_flags`, so they will not
  reproduce values computed over the whole population, and every column of a results
  row describes the same sample set. For the three threshold metrics this applies to
  the denominator as well as the numerator: an OOD sample is dropped rather than
  counted as an unflagged member of its class.
  `compute_abstention_curve` currently takes no `ood_flags` argument and so is a
  whole-population measure — its AUROC is not comparable to `auroc` from the same
  run.

  The reference implementation had no OOD notion at all. Its calibration numbers
  therefore correspond to the whole population: on `gede`, `length` reports Brier
  0.1126 / ECE 0.2300 over all samples against 0.1113 / 0.2309 over the 98.9% that
  are non-OOD.

* **`average_precision` is the only PR summary reported.** A trapezoidal PR-AUC
  was previously exported alongside it and has been removed: linear interpolation
  between adjacent PR points describes operating points that cannot be achieved,
  and scikit-learn documents that estimator as misleading. It disagreed with AP by
  up to 3.4 points on `dummy-norm`, whose degenerate scores leave sparse PR points
  for the trapezoid to inflate across. Earlier numbers reported under a `pr_auc`
  column are not comparable to `average_precision`.

  How far apart the two estimators land is governed by score granularity, not by the
  data. Measured at n=4000 with a fixed signal, quantizing the scores to a given
  number of distinct values:

  | distinct scores | trapezoidal PR-AUC | AP | difference |
  | --- | --- | --- | --- |
  | 2 | 0.788125 | 0.656056 | +0.132069 |
  | 5 | 0.798885 | 0.745213 | +0.053672 |
  | 25 | 0.797125 | 0.786356 | +0.010768 |
  | 100 | 0.795676 | 0.793066 | +0.002610 |
  | 4000 (continuous) | 0.794817 | 0.794931 | −0.000114 |

  On the continuous-score detectors the two agree to within 1e-4 (`length` differs
  by 2e-6 on `gede`, `dummy-raw` by 6.5e-5), which is why historical numbers from
  those models remain readable. The inflation is worst when a score vector collapses
  entirely: the trapezoid then returns `prevalence + (1 - prevalence)/2` exactly,
  which is how `dummy-norm`, whose float32 sigmoid then produced uniform 1.0 scores
  on `gede`, read 0.9664 against its true AP of 0.9327.

* **Average precision is floored by class prevalence.** `gede` is 93.27% machine,
  so every model scores AP above 0.93 regardless of ranking quality.
  `dummy-norm` has AUROC 0.49 — no ranking signal — and scores AP 0.9316,
  a tenth of a point from the prevalence. Read AP only
  against that floor, and never compare it across slices with different base rates.

* **ECE clips scores into `[0, 1]` before binning.** The reference implementation
  did not, which silently dropped out-of-range probabilities from the numerator
  while still counting them in the denominator.

* **Threshold comparisons are inclusive (`score >= tau`) everywhere.** This matches
  the detectors' own prediction rule (`preds = scores >= 0.0` for raw scores,
  `>= 0.5` for normalized) and keeps the abstention curve's full-coverage point
  consistent with `fpr_at_tau` / `tpr_at_tau`. Because `tau` is an empirical
  quantile, the convention is decidable rather than measure-zero: at
  `target_alpha = 1.0` only the inclusive form yields FPR = 1.0 as intended, while
  at `target_alpha = 0` it flags at least one human and so yields FPR > 0.

* **Exported values carry full precision; only the console rounds.** The
  CSV/JSON/YAML exports hold the unrounded metric, so they remain usable for
  paired significance testing between two close models.

* **Non-finite metric values are exported as `null`.** `normalize_metric_value`
  maps NaN and ±inf to `None` on the way out of `run_all_metrics`, because none of
  the three has a JSON representation. A metric that goes non-finite is therefore
  indistinguishable in the exports from one that returned `null` deliberately; no
  metric currently does, but a new one should return `null` explicitly rather than
  rely on this.

* **Per-category ranking metrics are `null` on `gede`.** Every
  `contribution_level` category in that dataset contains exactly one label, so all
  three ranking metrics are undefined for every category row.

## Common commands

```bash
# lint/format
pixi run -e dev lint
pixi run -e dev format

# tests + coverage outputs
pixi run -e dev test

# docs
pixi run -e docs build-docs

# distribution artifacts (wheel + sdist)
pixi run -e dist build-dist
```

## Docker

Build:

```bash
docker build -t text-detection-baselines .
```

Run:

```bash
docker run --rm text-detection-baselines
```

## Git hook (optional)

Install the pre-push hook to run style checks before pushing:

```bash
cp ./githooks/pre-push .git/hooks/pre-push
chmod +x .git/hooks/pre-push
```

## Notes

* CI, security, docs, and distribution workflows use pixi tasks.
* Read the Docs installs documentation dependencies from project extras.
