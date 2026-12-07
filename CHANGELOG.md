# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html) (before 1.0, a minor version may break the API).

## [Unreleased]

### Added

- **Nonlinear and shape features**, from heart-rate, EEG and vibration analysis but written for any signal, as six
  extractor families with one preset each:
  - `waveform`: crest, impulse, shape and clearance factors, L-moments and Teager-Kaiser energy;
  - `poincare`: Poincaré plots at several lags (SD1, SD2, their ratio, and Guzik's and Porta's indices);
  - `entropy`: sample, approximate, fuzzy, multiscale, dispersion and SVD entropy, and statistical complexity;
  - `fluctuation`: DFA α1 and α2, and the Hurst exponent;
  - `symbolic`: Porta's symbolic patterns, Lempel-Ziv complexity and fragmentation;
  - `recurrence`: recurrence quantification at a fixed recurrence rate.

  A `nonlinear` preset combines them with `complexity`. Notebook 13 shows what they see and what they add to
  `hand_crafted`.
- `complexity.ordinal_distribution`: the shares of the ordinal patterns behind permutation entropy.
- `viz.plot_parallel`: parallel coordinates of the features that best separate the classes (each class's median and
  middle half, on every feature's rank scale), and `viz.separating_features`, which chooses them by ANOVA F without
  near-copies. Notebook 14 draws one for every feature set of a dataset.
- **Your own networks and training** in `TorchClassifier`: `network=` is a built-in name, an `nn.Module` class, a
  function returning one, or an import path (with `network_params`); `module=` any `LightningModule` class, such
  as a subclass of `HARClassifierModule` overriding `loss` or `training_step` (with `module_params`); and
  `trainer_params` for Lightning's `Trainer` (callbacks may be given as classes). Fitted classifiers keep
  `history_`, `best_epoch_` and `epochs_trained_`. `fit_module` is the base trainer behind it: any
  `LightningModule` on a `HARDataModule` or `DataLoader`, with early stopping and the best weights kept in memory.
  Notebook 16 goes through it.
- **Functions and classes as parameters** of a `Component`: written as `{"ref": "pkg.module:Name"}` and imported
  back when built, with the source code in cache keys (for a class whose source Python cannot find, such as one
  defined in a notebook, the code of its methods). Lambdas and definitions inside functions are refused with an
  explanation.
- `Apply` takes a function, a class (built with `init_params`, then called, or its `method` called, with `params`)
  or a `functools.partial`, given as itself or as an import path; it is stored as the path.
- **A universal background model**: `UBMFeatures` fits a Gaussian mixture (`covariance_type` diagonal, full, tied
  or spherical) without labels to a feature set's view of windows, best on a pool, and gives each window its
  Baum-Welch statistics, its MAP-adapted supervector, its posteriors or its per-component log-likelihoods (one or
  several `output`s). It is fitted on a random sample of `max_frames` windows (`None`: all), spread evenly over
  groups with `fit(X, groups=...)`. `UBMFeatures.specialise` adapts the UBM to a narrower population (one body site,
  say) by MAP-EM without labels (`n_iter` steps, one by default). `MAPClassifier` registers every class to it the
  same way (means and weights) and scores windows by the expected log-likelihood ratio. Notebook 15 builds a UBM
  from the accelerometers of every body site in every dataset, chooses it on a fixed split, adapts it to each site
  and evaluates its uses.
- **Tapers**: `har_datasets.transforms.taper` and `taper_weights` (Hann, Hamming, Blackman, Tukey, ... with the
  windows' power kept), the `Taper` pipeline step, and a `taper` argument for `CepstralFeatures` (as
  `SpectralFeatures` has; both accept `(name, parameter)` windows such as `("tukey", 0.25)`).

### Changed

- **Breaking**: `TorchClassifier` and `HARClassifierModule` take `network` and `network_params` instead of `arch`
  and `width` (`TorchClassifier(arch="resnet", width=32)` is now `TorchClassifier("resnet",
  network_params={"width": 32})`); `HARClassifierModule.loss_fn` is replaced by the overridable `loss` method.
  Training metrics are logged as epoch means.
- `ConvAutoencoderFeatures` trains through `fit_module` and accepts `trainer_params`.

## [0.2.0] - 2026-12-06

Version 0.2.0 is a rewrite. The lazy computation graph of the earlier library is replaced by an eager, immutable
data model, declarative preprocessing and plain scikit-learn and Lightning tooling. It is a new API: code written
for earlier versions does not run unchanged.

### Added

- **Datasets.** A catalogue of 20 public datasets (`uci_har`, `pamap2`, `usc_had`, `mhealth`, `dsads`,
  `wisdm19`, `realdisp`, `harth`, `har70plus`, `daphnet_fog`, `ku_har`, `mex`, `ntnu_har_children`,
  `vtt_coniot`, `gotov`, `hang_time_har`, `hhar`, `hhar_watch`, `opportunity` and `sphere_challenge`). Every download is pinned by sha256 and converted once to one data model: sessions,
  channels named `<placement>.<modality>.<axis>` in SI units, and a shared activity vocabulary with coarse groups.
  `hd.load`, `hd.list_datasets`, `hd.get_info`, and generated docs in `docs/datasets.md`.
- **Flows.** Preprocessing as data: pydantic steps for selection, sessions and labels, cleaning, resampling and
  filtering, normalisation, derived signals, device orientation, branches (`Union`) and your own functions
  (`Apply`); named flows (`get_flow`); `Window` and multi-scale `Ticker` windows; `flow.trace`. Flows, windows,
  features and fitted models are cached by content. Steps of your own join flow JSON with `@register_step`.
- **Features.** scikit-learn extractors (statistical, temporal, norms, peaks, spectral, filter banks and cepstra,
  wavelets, EMD, autoregressive, complexity, correlation, ECDF, raw), presets and `FeatureSet`. Learned features
  (`SparseCodingFeatures`, `ConvAutoencoderFeatures`) are fitted per fold with `hd.fit_features`, optionally
  pre-trained on other data. Features are computed in parallel batches, and kept in memory between evaluations of
  the same windows (`hd.features.feature_memory`).
- **Evaluation.** `hd.fit_evaluate` with subject-wise strategies (`loso`, `kfold-<k>`, `predefined`, `holdout`,
  `lodo`), fixed `hd.Folds` and nested tuning. Every evaluation keeps a typed report (window, calibration and
  segment metrics per fold, pooled and across folds, with provenance) in `results.json`, and every prediction in
  `predictions.parquet`. `hd.fit` and `Fitted.predict` / `Fitted.evaluate` for deployment,
  `hd.fit_evaluate_transfer` across datasets, and `hd.compare` for statistical comparisons (Friedman, Wilcoxon or
  t-tests with Holm correction, bootstrap intervals, effect sizes, critical-difference diagrams).
- **Models.** Any scikit-learn classifier; models as data (`Component`) and labelled baselines; subject-wise
  hyper-parameter search; deep models (FCN, ResNet, DeepConvLSTM) behind a scikit-learn adapter with the `torch`
  extra; sequence models (`TwoStageClassifier`, a two-stage CRF with an HMM baseline, and `LinearChainCRF`).
- **Pooling.** `Pool` brings many datasets into one space (sites, sensors, sampling rate and labels, via
  `hd.harmonise`) for pre-training and leave-one-dataset-out evaluation.
- **Device orientation.** `rotate`, `align` and `gyro_agreement`, and the `Rotate`, `RandomRotation` and `Align`
  steps.
- **Several tasks per recording**, such as the room next to the activity or Opportunity's gestures, high-level
  activities and arm actions: `ds.task()`, `windows.task()`, the `Task` step, `Relabel(task=..., unlabelled=...)`
  (a null class for the time between gestures) and `hd.fit_evaluate_tasks`.
- **Custom modalities and sites**: `hd.register_modality` and `hd.register_site`, with vector, scalar and binary
  kinds.
- **Plots**: `har_datasets.viz` (the `viz` extra), in one style where a class keeps its colour from plot to plot.
- **Notebooks** 01 to 12, written as plain Python sources in `notebooks/src` (`make notebooks` builds and runs
  them), and `make test-notebooks` to run them all.
- **Command line**: `har datasets`, `har info`, `har prepare` (with `--keep-going`), `har checksums`,
  `har urls` (whether every download link still answers, without downloading) and `har clean`, which shows or
  frees the space taken by the cache, downloads, prepared datasets and results (`--dry-run` first). Makefile
  targets `clean-cache`, `clean-raw` and `clean-all`.
- **Benchmark**: `har bench run`, `har bench report` and `har bench list`, and the `har_datasets.benchmark`
  package behind them (suites of datasets, flows, models and strategies; Markdown tables). The `linear` suite runs
  linear models on accelerometer and gyroscope flows of every dataset.
- **Examples**: runnable scripts in `examples/` (`uv run python examples/quickstart.py`), each tested on
  synthetic data (`make test-examples`).
- **Documentation site**: `make site` builds the guides and an API reference with MkDocs Material; a Pages
  workflow publishes it when the repository variable `PUBLISH_DOCS` is `true`.
- **Continuous integration** on Linux (Python 3.12, 3.13 and 3.14) and macOS, with the lowest supported versions
  of the dependencies, a coverage floor (`make coverage`), the docs site, the built wheel without extras, and a
  weekly check of the download links.
- **Packaging**: type information for users' type checkers (`py.typed`), `CITATION.cff`, and a release workflow
  that builds, tests and publishes tagged versions.

### Changed

These change numbers or files produced by development versions of 0.2.0:

- Macro and weighted averages run over the classes in the true or the predicted labels of each fold, as in
  scikit-learn, so `f1_macro` and similar can be lower than before. Reports are now schema version 3; files of
  versions 1 and 2 still load, and a newer version is refused with a clear message.
- Cache keys include the package version, so caches written by earlier versions are recomputed once.
- Arrays held by sessions and windows are read-only, and cached feature matrices are float32.
- Reports record the windows' full class list (`all_classes`), so plots keep each class's colour.
- `align(..., samples=...)` selects the reference's samples only, and the `Align` step no longer takes
  `samples`.
- A selector name that is not in the vocabulary (a typo) raises `ValueError`; a known name that matches nothing
  in a dataset gives a warning.
- Benchmark ids no longer depend on `n_jobs`, so results saved under an older id are recomputed once.
  `summary.csv` now lists every experiment saved for a suite, including after `--rerun` of some of them.
- `scripts/prepare_datasets.py` and `scripts/checksums.py` are replaced by `har prepare --keep-going` and
  `har checksums`.
- The benchmark moved from `python -m benchmark` (a top-level package the wheel did not install) to
  `har_datasets.benchmark` and `har bench`; ids of saved results do not change. `scripts/basic_baselines.py` is
  replaced by the `linear` suite, and its results are not read by `har bench` (run the suite again).
  `kfold-<k>` on a dataset with fewer than k subjects runs as `loso` (reported as `kfold-5 (as loso)`), and
  `summary.csv` gains the columns `flow`, `evaluated_as`, `n_subjects`, `n_classes`, `n_windows` and
  `fit_seconds`.
- The demos in `src/demo` are now scripts in `examples/`.
- Label strips and timelines draw one shape per class instead of one per run, so a timeline of 10,800 windows takes
  0.3 s instead of 8 s. `plot_session` and `plot_signals` draw at most `points` samples per channel (4,000 by
  default; `None` for all), keeping the minimum and maximum of each stretch so that peaks stay visible.
- The minimum versions are scikit-learn 1.6, pydantic 2.11 and SciPy 1.15 (earlier SciPy gives other exact
  Wilcoxon p-values).
- On Linux, the locked development environment installs PyTorch from its CPU-only index.
- Feature extractors that measure time or frequency take `fs` as a required keyword. Spectral features double
  the one-sided spectrum and keep every bin in a band, so their values change; filter-bank bands start at
  2 / window duration; `comprehensive` and `hand_crafted` drop repeated columns.
- Steps check their parameters when made and their names when run (see above); `Bandpass` needs a cut-off;
  `Relabel` without a mapping maps activities to coarse groups and leaves other tasks as they are.
- Transforms that combine samples over time refuse NaN (use `Interpolate` first). With `label="mode"`, a tie
  goes to the centre sample's label.
- A prepared dataset is rebuilt when its builder's semantic information changes; `build` refuses data that
  disagree with the dataset's information (`strict=False` to accept). Builders of `wisdm19`, `daphnet_fog`
  and `sphere_challenge` are at version 2.
- Labels in reports come from the model's `predict()`; top-k accuracy shares credit among tied classes.
- `ParamGrid` moved to `har_datasets.models.tuning`; new `SubjectKFold` for searches.
- `opportunity_gestures` is now a task of `opportunity` (version 2): `hd.load("opportunity").task("gestures")`.
  `opportunity` also has the tasks `high_level`, `left_arm_action`, `left_arm_object`, `right_arm_action` and
  `right_arm_object`.
- `import har_datasets` is lazy (about 40 ms instead of 1.2 s): subpackages load on first use.
- `Ticker(align=)` and `make_multiscale_windows(align=)` are now `anchor=` (it named the rotation step too);
  Ticker cache keys change.
- `ConvAutoencoderFeatures` moved from `har_datasets.models.deep` to `har_datasets.features` (torch loads when it
  is fitted); `har_datasets.features.presets` merged into `har_datasets.features.spec`; cache keys and version
  information moved to `har_datasets.core.fingerprint`, and the activity table to `har_datasets.core.activities`.
- `EMDFeatures` uses every core by default.
- `fit_evaluate` runs folds in parallel by default (random-forest LOSO on `uci_har` 7 to 10 times faster), and
  computes the stateless start of a feature pipeline once (about 10 times faster with a grid). `compute_report`
  is 3 to 7 times faster with identical numbers; `FoldFeatures` no longer keeps every fold's matrix in memory; the
  CRF trains 3 to 5 times faster; `TorchClassifier` predicts in batches on the device it trained on. Some cached
  models are refitted once.
- `har_datasets.evaluation.compare` (the module) is now `har_datasets.evaluation.comparison`; `hd.compare` is
  unchanged. `evaluation.runner` is split into `result`, `inputs`, `provenance`, `deploy` and `runner`, and
  `models.sequence` is a package.
- `align` solves for rotations with Newton's method on all groups at once: about 70 times faster on `hhar`, with
  the same rotations to within 0.002° (a few groups find a better optimum).
- Filter-bank and peak features are 3 to 5 times faster, and multi-scale windowing needs less than half the
  memory. Several large datasets build two to three times faster (`hhar`, `harth`, `har70plus`,
  `ntnu_har_children`); nested archives are removed after extraction, which halves `raw/` for some datasets.

### Fixed

- Fitted models cached for custom splits were keyed on the training subjects only, so another split with the same
  subjects could reuse a model trained on its test windows; keys now cover the training windows.
- `fit_evaluate` and `fit_features` no longer treat unlabelled windows as a class.
- Orientation alignment no longer reads the labels of the data it aligns.
- The HMM smoother has an initial-state prior; forward-backward works in log space for extreme scores.
- Binary channels stay 0 or 1 in multi-scale views at their own rate and when gaps are filled; `into=` on a
  named binary modality filters the copy.
- Cache, dataset and model writes are atomic and safe across processes; damaged cache entries are recomputed.
- Equivalent flows share cache keys; non-finite parameters survive JSON; `Pool` with a custom loader no longer
  shares the default loader's cache; `Union` checks its branches line up; splits survive saving windows.
- Registered modalities and sites travel with datasets and windows to worker processes and later sessions.
- Two processes preparing the same dataset no longer corrupt it; a changed archive is extracted again.
- `wisdm19` phone streams are low-pass filtered before resampling (no aliasing); `daphnet_fog` sessions with a
  sensor that is never valid no longer crash the build; SPHERE annotations count every interval and PIR
  intervals end where they should.
- Sequence models work with per-fold features; `TwoStageClassifier` with `subject_search` and searches with
  few training subjects no longer crash; `fit_evaluate_tasks` accepts a precomputed feature matrix.
- `compare` results where every method ties can be saved and loaded; report JSON keeps strings intact.
- Deep models no longer reseed the global random generators or print Lightning messages.
- `hd.enable_logging` no longer silences other loguru messages (your application's, the scripts' and the
  benchmark's), so `make docs-check` says why it fails.
- `viz.plot_comparison` shows metrics that are not in [0, 1], such as log loss, in full.
- `viz.plot_labels` on its own figure keeps its time axis and legend.

[Unreleased]: https://github.com/njtwomey/har_datasets/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/njtwomey/har_datasets/releases/tag/v0.2.0
