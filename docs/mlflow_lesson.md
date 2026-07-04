# MLflow Lesson — Experiment Tracking in classically_punk

This is a hands-on lesson. The working example is `scripts/run_experiments.py` in this
repo, which now has a real MLflow integration. The homework at the end has you add
MLflow to `my_paypal` yourself.

Everything here was run and verified with **MLflow 3.8.1** in this project's `.venv`.

---

## 1. The problem MLflow solves (you already solved it by hand)

Open `scripts/run_experiments.py` and look at what it writes at the end of every run:

| File you write by hand | What it records |
|---|---|
| `outputs/runs/<timestamp>_<gitsha>/` | one directory per run, named so runs sort and trace to code |
| `config.json` | the settings that produced the run (seed, splits, models) |
| `val_scores.json`, `test_metrics.json`, `cv_report.json` | the numbers that came out |
| `*_confusion_matrix.csv`, `thresholds.json` | supporting files |
| `model_calibrated.joblib` | the trained model itself |

**That is a hand-rolled experiment tracker.** It works, but it can't answer questions like
"across my last 20 runs, which seed/model combo had the best test macro-F1?" without you
writing a script to crawl JSON files. There's no UI, no comparison view, no standard way
to reload a model with its preprocessing intact.

MLflow gives each of those files a first-class name and a queryable store:

| Your hand-rolled version | MLflow concept |
|---|---|
| run directory `<timestamp>_<gitsha>` | **run** (with a `run_name` and tags) |
| a folder of related runs | **experiment** (ours is named `classically_punk`) |
| `config.json` | **params** — the knobs you set going *in* |
| metrics JSONs | **metrics** — numbers that came *out* (can be a series over `step`) |
| CSVs, thresholds, reports | **artifacts** — any file, stored alongside the run |
| `model_calibrated.joblib` | **model** — logged with a "flavor" (`mlflow.sklearn`) so it reloads anywhere |
| git sha embedded in dir name | **tags** — searchable metadata |

The mental model: **git log for experiments.** Git answers "what did the code look like?"
MLflow answers "what did I train, with what settings, and how did it score?"

Rule of thumb for params vs metrics vs tags:
- **param** = you chose it, it's fixed for the run (`cv_folds=3`, `seed=42`)
- **metric** = the run produced it, it's numeric (`val_macro_f1=0.755`)
- **tag** = context you'll filter by later (`git_sha`, `model=gboost`)

## 2. Where MLflow puts things

With no configuration, MLflow 3.x running locally creates two things in your working
directory:

- **`mlflow.db`** — a SQLite database holding params, metrics, tags, run metadata
  (the *backend store*)
- **`mlruns/`** — a folder tree holding artifacts and logged models
  (the *artifact store*)

Both are in `.gitignore` — tracking data is local state, not source. In a team setting
you'd instead set `MLFLOW_TRACKING_URI=http://tracking-server:5000` and every concept
below works identically against a shared server. That env var is the *only* thing that
changes — this is the main selling point over hand-rolled JSON.

## 3. Walkthrough: the integration in `run_experiments.py`

Run it, then we'll walk through what each piece did:

```bash
cd classically_punk
PYTHONPATH=src .venv/bin/python scripts/run_experiments.py \
  --features data_samples/gtzan_features.csv \
  --models logreg,gboost --cv-folds 3 --mlflow
```

All the MLflow code lives in one function, `_log_to_mlflow()`, called at the end of
`main()`. Key lines, in order:

### 3a. Experiment and run

```python
mlflow.set_experiment("classically_punk")
with mlflow.start_run(run_name=run_dir.name):
```

`set_experiment` creates the experiment on first use, reuses it after. The run reuses
your existing `<timestamp>_<gitsha>` naming, so MLflow runs and `outputs/runs/` dirs
correspond one-to-one. The `with` block matters: the run is marked FINISHED on clean
exit and FAILED if an exception escapes — you get run status for free.

### 3b. Tags and params on the parent run

```python
mlflow.set_tags({"git_sha": _git_sha(), "run_dir": str(run_dir)})
mlflow.log_params({"seed": args.seed, "cv_folds": args.cv_folds, ...})
```

Params are logged **once and are immutable** — logging a different value for the same
param in the same run is an error. That's intentional: a param is a fact about the run.

### 3c. Nested runs — one child per candidate model

This is the pattern that makes a model bake-off readable:

```python
for name, report in cv_reports.items():
    with mlflow.start_run(run_name=name, nested=True):
        mlflow.set_tag("model", name)
        mlflow.log_params(best_params)              # what GridSearchCV picked
        for fold, (acc, f1) in enumerate(...):
            mlflow.log_metric("cv_macro_f1", f1, step=fold)   # a metric SERIES
        mlflow.log_metrics({"cv_macro_f1_mean": ..., "val_macro_f1": ...})
```

Two ideas here:

1. **Nested runs.** The parent run is the *selection process* ("compare logreg vs gboost,
   pick a winner, calibrate it"). Each child is *one candidate*. In the UI, children fold
   under the parent. Without nesting, a 4-model bake-off is 4 unrelated rows and you lose
   "these were competing in the same experiment run."
2. **`step=`.** Calling `log_metric` repeatedly with a step number makes a series —
   here, per-CV-fold scores, so you can see fold variance as a chart. In your atari
   project this is exactly what TensorBoard does with per-frame reward; same concept.

### 3d. The winner, artifacts, and the model — on the parent

```python
mlflow.log_metrics({"test_macro_f1": ..., "calibration_log_loss_isotonic": ..., ...})
mlflow.log_artifacts(str(run_dir))       # your entire hand-rolled output dir
mlflow.sklearn.log_model(calibrated, name="model", input_example=split.X_val.iloc[:5])
```

`log_artifacts(run_dir)` is the bridge: everything the script already wrote (confusion
matrices, thresholds, the joblib) gets attached to the run, so nothing about the old
workflow is lost.

`log_model` is more than saving a pickle. The `input_example` lets MLflow infer a
**signature** (input column names/types and output shape), which is stored with the
model. Anyone — including you in six months — can then do:

```python
model = mlflow.sklearn.load_model(f"runs:/{run_id}/model")
```

and get the *calibrated pipeline with its scaler*, plus a record of exactly what input
schema it expects. `joblib.load` gives you none of that context.

> MLflow 3.x note: the parameter is `name="model"`. Older tutorials say
> `artifact_path="model"` — that's the deprecated 2.x spelling.

### 3e. Tracking must never kill training

The call site in `main()` wraps everything in `try/except` and prints
`MLflow logging skipped: ...` on failure. A 40-minute training run should never die
because a tracking server was unreachable. Keep this habit.

## 4. The UI

```bash
cd classically_punk
.venv/bin/mlflow ui        # then open http://127.0.0.1:5000
```

Things to actually do in there (5 minutes, do them now):

1. Click the **classically_punk** experiment. Expand the parent run's **+** to see the
   nested `logreg` / `gboost` children.
2. Check the boxes next to two runs → **Compare**. This is the whole payoff: params
   side by side, metrics side by side, scatter/contour plots of param vs metric.
3. Open a child run → **Metrics** → click `cv_macro_f1`. That's your per-fold series.
4. Open the parent run → **Artifacts**. Your whole `outputs/runs/...` dir is there,
   plus the `model/` folder with its inferred signature — click it and look at the
   schema MLflow stored.

## 5. Querying runs from code

The UI is for browsing; `search_runs` is for analysis. It returns a pandas DataFrame:

```python
import mlflow
runs = mlflow.search_runs(
    experiment_names=["classically_punk"],
    filter_string="metrics.test_macro_f1 > 0.6",
    order_by=["metrics.test_macro_f1 DESC"],
)
print(runs[["run_id", "params.best_model", "metrics.test_macro_f1"]])
```

This replaces "write a script to crawl `outputs/runs/*/test_metrics.json`" forever.

## 6. One level up: the Model Registry (know it exists)

Tracking answers "what did I train?" The **registry** answers "which one is production?"
You promote a logged model to a named, versioned entry:

```python
mlflow.register_model(f"runs:/{run_id}/model", "genre-classifier")
```

then reference it as `models:/genre-classifier@champion` (aliases like `@champion`
replaced the old staging/production stages in MLflow 3.x). Your `LATEST.txt` file is
the hand-rolled version of this. For a solo project the registry is optional; in
interviews, knowing the tracking-vs-registry distinction is the signal.

## 7. Gotchas worth remembering

- **Params are strings** under the hood, and immutable per run. Log numbers as metrics.
- **Metrics are for scalars.** Big things (per-sample predictions, plots) are artifacts.
- **MLflow 3.x vs 2.x:** `log_model(name=...)` vs `artifact_path=...`; registry aliases
  vs stages; local SQLite `mlflow.db` by default. Most blog posts predate this.
- **Env var recording:** when logging a model, MLflow 3.x records the *names* of env
  vars referenced during inference (you saw a warning listing `ANTHROPIC_API_KEY` — the
  name only, never the value). Set `MLFLOW_RECORD_ENV_VARS_IN_MODEL_LOGGING=false` to
  silence it.
- **`mlruns/` + `mlflow.db` stay out of git** (already in `.gitignore` here). DVC
  versions data; git versions code; MLflow tracks runs. Three tools, three jobs — that
  division of labor is a good interview line, and this repo demonstrates all three.

## 8. Interview framing (30 seconds)

> "My experiment script compares four model families with grid search, calibration, and
> threshold tuning. Every run logs to MLflow: a parent run for the selection process with
> nested child runs per candidate, per-fold CV metrics as series, the full artifact set,
> and the calibrated sklearn pipeline logged with a signature so it reloads cleanly. Runs
> are tagged with the git SHA, so any number in the UI traces back to the exact code."

If asked "MLflow or W&B?": same core concepts (runs/params/metrics/artifacts); MLflow is
open-source and self-hostable with a model registry built in; W&B is more polished for
deep-learning dashboards. Knowing one means you know both.

---

## 9. Homework: add MLflow to my_paypal

`my_paypal/scripts/train.py` trains three models (logreg, XGBoost, LightGBM) from a YAML
config, evaluates AUPRC on the validation split, and dumps joblibs plus a metrics JSON.
Sound familiar? It's another hand-rolled tracker. Your job:

**Setup**
1. Add `mlflow>=3.0` to `my_paypal/requirements.txt` and install it.
2. Add `mlruns/` and `mlflow.db` to `my_paypal/.gitignore`.

**Design decision (make it before coding):** this script has no model *selection* — it
just trains three models. So skip nested runs; log **one flat run per model** into an
experiment named `my_paypal`. Tag each run with which dataset it came from (`credit` vs
`ato` — derive it from the config filename or `model_prefix`), so the UI can filter
`tags.dataset = 'ato'`.

**In the training loop**, for each model log:
- params: that model's section of `cfg["modeling"]`, plus `seed`, `pos_weight`, and
  `len(features)`
- metric: `val_auprc`
- the model itself — `mlflow.sklearn.log_model` works for all three since XGBClassifier
  and LGBMClassifier speak the sklearn API (dedicated `mlflow.xgboost` /
  `mlflow.lightgbm` flavors exist; sklearn flavor is fine here)
- keep the joblib dump — MLflow is additive, don't break the existing pipeline

Skeleton (fill in the TODOs):

```python
import mlflow

mlflow.set_experiment("my_paypal")
dataset = "ato" if "ato" in str(args.config) else "credit"

for name, model in models.items():
    with mlflow.start_run(run_name=f"{dataset}_{name}"):
        mlflow.set_tags({"dataset": dataset, "model": name})
        # TODO: log params for this model from cfg["modeling"][...]
        #       (careful: the cfg key for logreg is "logistic", not "log_reg")
        # TODO: fit, compute auprc (this code already exists — move it in here)
        # TODO: mlflow.log_metric(...)
        # TODO: mlflow.sklearn.log_model(model, name="model",
        #                                input_example=X_val.iloc[:5])
```

**You're done when:**
- [ ] `python scripts/train.py --config config.yaml` produces 3 runs in the UI
- [ ] `--config config_ato.yaml` produces 3 more, filterable by `tags.dataset = 'ato'`
- [ ] `mlflow.search_runs(experiment_names=["my_paypal"], order_by=["metrics.val_auprc DESC"])`
      ranks all 6
- [ ] you can `mlflow.sklearn.load_model("runs:/<id>/model")` and call `predict_proba`
- [ ] training still succeeds if MLflow logging fails (wrap it — see §3e)

**Stretch:** log a precision-recall curve plot as an artifact
(`mlflow.log_figure(fig, "pr_curve.png")`), and compare the credit vs ato XGBoost runs
in the UI.
