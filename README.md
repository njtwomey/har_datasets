# har-datasets

Standardised wearable human activity recognition (HAR) datasets with declarative preprocessing,
scikit-learn feature extraction, PyTorch Lightning models and subject-wise benchmarking.

* **One data model for every dataset.** Continuous sessions with channels named
  `<placement>.<modality>.<axis>` (e.g. `wrist_dominant.acc.x`), SI units (m/s², rad/s, µT, ...), and a
  canonical activity vocabulary with coarse groups for cross-dataset work.
* **Reproducible downloads.** Every remote file is pinned by sha256 and processed data is versioned.
* **Declarative flows.** Preprocessing is plain pydantic data: serialisable, diffable, hashable and cached.
* **Standard tooling downstream.** Windows are `(n, channels, time)` arrays. Features are scikit-learn
  transformers, deep models are Lightning modules with a scikit-learn adapter, and evaluation is
  subject-wise by default.

## Install

Each release is a tag `vX.Y.Z` on GitHub, so a project can depend on a fixed version (here 0.2.0):

```bash
uv add "har-datasets @ git+https://github.com/njtwomey/har_datasets@v0.2.0"        # in a uv project
uv add "har-datasets[viz] @ git+https://github.com/njtwomey/har_datasets@v0.2.0"   # with an extra
pip install "har-datasets[viz,torch] @ git+https://github.com/njtwomey/har_datasets@v0.2.0"
```

The extras are `viz` (matplotlib, for `har_datasets.viz`) and `torch` (PyTorch and Lightning, for the deep
models). The core needs neither. Each GitHub release also has the wheel and sdist attached.

To work on the library itself, clone it and let uv create the environment:

```bash
uv sync                 # core
uv sync --extra viz     # + matplotlib for har_datasets.viz
uv sync --all-extras    # + torch / lightning for the deep models, and viz
```

## Quick start

```python
import har_datasets as hd
from sklearn.linear_model import SGDClassifier
from har_datasets.flows import Flow, Resample, Select, Window

hd.enable_logging("INFO")
ds = hd.load("pamap2")            # downloads, verifies, converts and caches on first use
print(ds)                         # HARDataset('pamap2', fs=100Hz, subjects=9, sessions=14, channels=31, ...)

flow = Flow(
    steps=[Select(sites=["wrist"], modalities=["acc", "gyro"]), Resample(fs=50)],
    window=Window(size=2.56, step=1.28),
)
windows = flow(ds)                # Windows: X (n, channels, time), y, subjects

result = hd.fit_evaluate(
    windows,
    model=SGDClassifier(loss="log_loss"),            # any scikit-learn classifier instance
    features="hand_crafted",                         # preset name, extractor, or precomputed matrix
    strategy="loso",                                 # leave-one-subject-out
    grid_search={"alpha": [1e-5, 1e-4, 1e-3], "penalty": ["l2", "elasticnet"]},  # tuned per fold, by subject
)
print(result.summary())                    # every metric: mean / std / min / max / median over folds, and pooled
result.save(hd.results_dir("pamap2_sgd"))  # .data_caches/results/pamap2_sgd/{results.json, predictions.parquet}
```

## Datasets

<!-- datasets:begin -->
| Dataset | Year | Subjects | Rate (Hz) | Placements | Modalities | Activities | Other tasks |
| --- | --- | ---: | ---: | --- | --- | ---: | --- |
| [`daphnet_fog`](docs/datasets.md#daphnet_fog) | 2010 | 10 | 64 | ankle, lower_back, thigh | acc | 2 | - |
| [`dsads`](docs/datasets.md#dsads) | 2010 | 8 | 25 | chest, knee_left, knee_right, wrist_left, wrist_right | acc, gyro, mag | 19 | - |
| [`gotov`](docs/datasets.md#gotov) | 2020 | 28 | 25.6 | ankle_right, chest_left, chest_right, wrist_right | acc | 16 | - |
| [`hang_time_har`](docs/datasets.md#hang_time_har) | 2023 | 24 | 50 | wrist_dominant | acc | 10 | - |
| [`har70plus`](docs/datasets.md#har70plus) | 2023 | 18 | 50 | lower_back, thigh_right | acc | 7 | - |
| [`harth`](docs/datasets.md#harth) | 2021 | 22 | 50 | lower_back, thigh_right | acc | 12 | - |
| [`hhar`](docs/datasets.md#hhar) | 2015 | 9 | 50 | waist | acc, gyro | 6 | - |
| [`hhar_watch`](docs/datasets.md#hhar_watch) | 2015 | 9 | 50 | wrist | acc, gyro | 6 | - |
| [`ku_har`](docs/datasets.md#ku_har) | 2021 | 89 | 100 | waist | acc_body, gyro | 18 | - |
| [`mex`](docs/datasets.md#mex) | 2019 | 30 | 100 | thigh, wrist | acc | 7 | - |
| [`mhealth`](docs/datasets.md#mhealth) | 2014 | 10 | 50 | ankle_left, chest, wrist_right | acc, ecg, gyro, mag | 12 | - |
| [`ntnu_har_children`](docs/datasets.md#ntnu_har_children) | 2024 | 78 | 50 | lower_back, thigh | acc | 13 | - |
| [`opportunity`](docs/datasets.md#opportunity) | 2010 | 4 | 30 | ankle_left, ankle_right, forearm_left, forearm_right, hip, knee_right, upper_arm_left, upper_arm_right, upper_back, wrist_left | acc, gyro, mag | 4 | gestures (17), high_level (5), left_arm_action (11), left_arm_object (23), right_arm_action (13), right_arm_object (23) |
| [`pamap2`](docs/datasets.md#pamap2) | 2012 | 9 | 100 | ankle_dominant, chest, wrist_dominant | acc, gyro, hr, mag, temp | 18 | - |
| [`realdisp`](docs/datasets.md#realdisp) | 2012 | 17 | 50 | forearm_left, forearm_right, shin_left, shin_right, thigh_left, thigh_right, upper_arm_left, upper_arm_right, upper_back | acc, gyro, mag | 33 | - |
| [`sphere_challenge`](docs/datasets.md#sphere_challenge) | 2016 | 10 | 20 | bath, bed1, bed2, hall, kitchen, kitchen_ap, living, lounge_ap, stairs, study, study_ap, toilet, upstairs_ap, wrist_dominant | acc, pir, rssi, video_2d, video_3d, video_in_view | 20 | location (9) |
| [`uci_har`](docs/datasets.md#uci_har) | 2016 | 30 | 50 | waist | acc, gyro | 12 | - |
| [`usc_had`](docs/datasets.md#usc_had) | 2012 | 14 | 100 | hip_right | acc, gyro | 12 | - |
| [`vtt_coniot`](docs/datasets.md#vtt_coniot) | 2022 | 13 | 100 | hip, upper_arm_nondominant, upper_back_nondominant | acc, gyro, mag | 16 | - |
| [`wisdm19`](docs/datasets.md#wisdm19) | 2019 | 51 | 20 | pocket, wrist_dominant | acc, gyro | 18 | - |
<!-- datasets:end -->

See [docs/datasets.md](docs/datasets.md) for per-dataset details (placements, units, label mappings and data
quality notes) and [docs/dataset_survey.md](docs/dataset_survey.md) for a survey of other public datasets.

**Downloads and preparation.** Every download is checked against its pinned sha256; a failed download is retried
and tried from the file's mirrors. Copying a file with that hash into `<data home>/catalogue/raw/<name>/` lets
`har prepare` work offline. Preparing is safe from several processes at once: one converts, the others wait and
load its result. A prepared copy is rebuilt when the builder's version or the dataset's rate, channels, labels,
tasks, files or splits change; its descriptive information is always current.

## How a data flow composes

The old library built a lazy graph of nodes. This one is a straight line of values:

```
load(name) ─► HARDataset ─► Step ─► Step ─► ... ─► Window ─► Windows ─► features / model ─► fit_evaluate
              (sessions)    (each HARDataset -> HARDataset)  (X, y, subjects)  (sklearn / Lightning)
```

**Steps** live in `har_datasets.flows`. Each is a frozen pydantic model wrapping a plain function from
`har_datasets.transforms`:

| purpose | steps |
|---|---|
| channels | `Select`, `Exclude`, `Rename`, `Union` (branches whose channels are concatenated) |
| sessions and labels | `Filter` (subjects, metadata, minimum duration), `Relabel`, `Trim`, `DropUnlabelled`, `Task` (which label track is the target, see below) |
| cleaning | `Interpolate`, `Clip`, `MedianFilter` |
| resampling and filtering | `Resample`, `Lowpass`, `Highpass`, `Bandpass`, `Detrend` |
| scaling | `Normalise` (z-score / robust / min-max, per session or per subject) |
| derived signals | `SeparateGravity`, `AddMagnitude`, `AddJerk`, `VerticalHorizontal` (gravity-aligned), `AddTilt` |
| orientation | `Rotate`, `RandomRotation`, `Align` (every sensor of a device turned together; see below) |
| anything else | `Apply(function=fn, params={...})`: any importable function `fn(ds, **params)`, or a class (`Apply(function=MyStep, init_params={...})` calls `MyStep(**init_params)(ds, **params)`), given as itself or as `"my_pkg.module:fn"` |

**Channel names.** Every channel is `<placement>.<modality>.<axis>` (`wrist_right.acc.x`). Steps either keep the
names and change the values (resampling, filters, `Normalise`, `Clip`), keep or drop channels, add axes
(`AddMagnitude` → `wrist.acc.norm`, `AddJerk` → `wrist.acc.dx`), or add modalities (`SeparateGravity` →
`acc_body` + `acc_grav`, `AddTilt` → `tilt.pitch`); each step's docstring says which under *Channels*. The
in-place steps take `into` to keep their input and write the output to new channels, e.g.
`Lowpass(cutoff=1, modalities=["acc"], into="acc_lp")` or `into="{modality}_lp"` (a known modality followed by
`_<suffix>`), and `SeparateGravity` takes `body=` and `gravity=`. `flow.trace(ds)` lists what every step of a
flow added and removed. `notebooks/02a_channel_names.ipynb` walks through all of it.

**Custom modalities and sites.** The built-in modalities (`acc`, `gyro`, `ecg`, ...) and sites cover worn
sensors. A dataset with other sensors registers its own where it is defined, without editing the vocabulary:
`hd.register_modality("door", "1", kind="binary", description="door contact sensor: 1 while open")`,
`hd.register_site("garage", description="room: garage")`. The kind (`vector`, `scalar` or `binary`) tells
steps how to treat a modality: filters, `Normalise` and `Clip` skip binary channels unless their modality is
named, and `Resample` keeps them 0 or 1. Registered names then work like built-in ones in `Select`, `Exclude`,
`into=` and the plots. `sphere_challenge` registers RSSI, PIR and video features this way, and
`notebooks/11_custom_modalities.ipynb` adds a modality, a transform and a feature extractor of its own.

**Device orientation.** Wearing a device differently turns all its sensors by one rotation, so
`har_datasets.transforms.orientation.rotate` (and the `Rotate` step) turns every vector of a placement together:
accelerometer, gyroscope, magnetometer and what is derived from them. Mirrors are refused, and
`gyro_agreement(ds, placement)` checks that a dataset's sensors share a frame. `align(target, reference, by=...)`
estimates a rotation per session, subject or dataset, into another dataset's frame or the one the target's groups
share, from moments of the accelerometer and gyroscope; it returns an `Alignment` that `.apply`s to datasets or
windows (pools included). `RandomRotation` and `Align` do the same inside a flow. Proof of concept in
`notebooks/10_alignment.ipynb`: random rotations of `uci_har` are largely undone, and a model trained on `uci_har`
goes from 0.08 to 0.63 macro F1 on `hhar` once `hhar` is aligned to it.

**Standard flows** are available by name: `get_flow("standard")` (acc + gyro, 50 Hz, 2.56 s / 50%),
`acc_only`, `body_gravity`, `orientation_invariant`, `coarse` (coarse labels for cross-dataset work), `multiscale` (a 1 s ticker with
1 s / 5 s / 20 s windows, see below) and `free_living` (30 Hz, 10 s windows). Use one as-is or adapt it with
`flow.model_copy(update=...)`.

The same pipeline can be written three equivalent ways:

```python
# 1. methods / functions: quick exploration
w = ds.select(sites=["wrist"]).resample(50).window(2.56, 1.28)

# 2. a Flow: the recommended form; it is data (JSON round-trips) and is cacheable
flow = Flow(steps=[Select(sites=["wrist"]), Resample(fs=50)], window=Window(size=2.56, step=1.28))
w = flow(ds)
Flow.model_validate_json(flow.model_dump_json()) == flow   # True

# 3. from a config file
flow = Flow.model_validate_json(open("flow.json").read())
```

**Steps check what they are given.** A name the vocabulary does not know (`Select(modalities=["gyroo"])`)
raises `ValueError`; a known name the dataset lacks is ignored with a warning, so standard flows run on datasets
with fewer sensors. Parameters are checked when a step is made, cut-offs against the sampling rate when it runs.
Datasets and windows are immutable, arrays included: `np.array(w.X)` gives a writable copy. Transforms that
combine samples over time (filters, `Resample`, `Normalise`, `SeparateGravity`, `AddJerk`,
`VerticalHorizontal`, `AddTilt`) refuse NaN, so put `Interpolate` first: it fills short gaps (binary channels
from the nearest sample), splits sessions at long ones and warns when it drops a session.

**Your own steps.** Steps live in `har_datasets.flows.steps`, one module per family. To use a step of your own in
flow JSON, subclass `Step`, give it a `kind: Literal["my_kind"] = "my_kind"` field and decorate it with
`@register_step`; an unknown kind is refused with the list of registered ones. `Apply` wraps a plain function
or class instead. Give it the function or class itself (or a `functools.partial` of one): it is stored as its
import path, so the flow still writes to JSON and loads back, and its cache key includes the source code. A
lambda, or a function defined inside another, has no import path and is refused with a message saying so; define it
at the top level of a module or notebook.

**Branching** (the flow-level analogue of a feature union) is a `Union` step. Each branch runs on the same
input and their channels are concatenated:

```python
Flow(steps=[
    Resample(fs=50),
    Union(branches=[
        [Select(modalities=["gyro"])],
        [Select(modalities=["acc"]), SeparateGravity()],      # acc_body + acc_grav
    ]),
    AddMagnitude(modalities=["acc_body", "gyro"]),
])
```

**After windowing everything is scikit-learn.** Feature extractors compose with `Pipeline` and
`FeatureUnion`, so no bespoke composition layer is needed. `FeatureSet` is only a serialisable description of a
union, so feature configurations can live in experiment configs:

```python
from sklearn.pipeline import FeatureUnion, make_pipeline
from har_datasets.features import Extractor, FeatureSet, SpectralFeatures, StatisticalFeatures, WaveletFeatures

model = make_pipeline(
    FeatureUnion([("stats", StatisticalFeatures()), ("spec", SpectralFeatures(fs=50)), ("dwt", WaveletFeatures())]),
    RandomForestClassifier(),
)
# the same union as data:
spec = FeatureSet(extractors=[Extractor(kind="statistical"), Extractor(kind="spectral"), Extractor(kind="wavelet")])
union = spec.build(fs=50, channel_names=windows.channel_names)
```

## Multi-scale windows: a ticker

Some things happen fast (a step, a gesture) and some slowly (a commute, a posture held for minutes). A
`Ticker` anchors windows of several lengths to one clock: every `every` seconds it cuts one window per scale,
all ending at the tick, so each row sees the last second, the last five and the last twenty at once.

```
                                               tick (every 1 s)
                                                        │
 20 s @ 10 Hz  [========================================]
  5 s @ 50 Hz                                [==========]
  1 s @ 50 Hz                                        [==]
 ───────────────────────────────────────────────────────┴──► time
```

One row per tick: `X` is the 1 s window (labels come from it); `views["5s"]` and `views["20s"]` hold the
context for the same moment.

```python
from har_datasets.flows import Flow, Resample, Scale, Select, Ticker

flow = Flow(
    steps=[Select(modalities=["acc"]), Resample(fs=50)],
    window=Ticker(every=1.0, scales=[1, 5, Scale(size=20, fs=10)]),   # long scales can be decimated
)
w = flow(ds)                    # Windows(..., scales={'1s': (3, 50), '5s': (3, 250), '20s': (3, 200)})
w.X                             # the 1 s windows (the label scale; default: the shortest)
w.views["20s"].X                # the 20 s windows of the same ticks, at 10 Hz
w.view("5s")                    # any scale as plain Windows: everything that takes windows takes it

# features per scale, side by side ("1s/...", "5s/...", "20s/..."), each scale cached on its own
hd.fit_evaluate(w, LogisticRegression(), features={"1s": "hand_crafted", "5s": "statistical", "20s": "statistical"})
```

* `anchor="end"` (default) uses only the past, as an online system would; `"center"` and `"start"` are also
  available. `label="anchor"` labels a tick by the activity at the tick instead of the label window's mode,
  and `label_scale="5s"` labels by another scale.
* Ticks whose longest window does not fit in the session are dropped (the first 20 s of each session above);
  `pad=True` keeps them, repeating the session's edge values.
* A one-scale `Ticker(every=1.28, scales=[2.56], anchor="start")` produces exactly `Window(size=2.56, step=1.28)`.
* Models without `features=` (and per-fold feature transformers) see `X` only. Multi-branch deep models
  over all scales are not built in yet.

## Pooling datasets

A `Pool` does for many datasets what a `Flow` does for one. Every member is brought into a common space: the
same body sites, sensors, sampling rate and label vocabulary, via `hd.harmonise`. Members go through the same
steps and are windowed alike, then stacked. Subjects become `<dataset>:<subject>`, so they stay distinct.

```python
from har_datasets.flows import Pool, Window

pool = Pool(sites=["wrist"], modalities=["acc"], fs=25, window=Window(size=2.56, step=1.28, keep_unlabelled=True))
P = pool(cache=cache)                    # every prepared dataset with a wrist accelerometer
target = pool.member("pamap2", cache=cache).labelled()

learned = hd.fit_features(target, SparseCodingFeatures(fs=25), folds, pretrain=P)   # learn from everything
lodo = hd.fit_evaluate(pool.model_copy(update={"classes": "common"})().labelled(), model,
                       features="hand_crafted", strategy="lodo")                     # leave one dataset out
```

* `datasets="all"` (the default) takes every dataset already downloaded that has the sites. Datasets without
  them are skipped with a note.
  `max_hours` caps each member.
* Each member's windows are fingerprinted and cached on their own, so adding a dataset only processes that one.
* `Window(keep_unlabelled=True)` keeps unlabelled windows (label `""`), useful for unsupervised pre-training;
  `windows.labelled()` drops them again.
* Harmonising covers units, sampling rates, sites and labels, but not sensor orientation. Wrist axes differ
  between datasets, and in `notebooks/09_pooled_data.ipynb` neither pre-training on the pool nor training on
  other datasets (`lodo`) does well.

## Several tasks per recording

Some datasets label more than the activity. The SPHERE challenge, for instance, also records which room the
participant is in, and `opportunity` has six more tracks: gestures, high-level activities, and each arm's action
and object. Each extra label track is a *task*, labelled per sample next to the activity and kept aligned
by every step (resampling, trimming, cutting out unlabelled stretches, pooling). One task is the *target*: the
activity, unless you choose another. Windows get labels for every task by the same rule; `y` holds the target's,
and `windows.task(name)` switches to another:

```python
ds.task_names                        # ("activity", "location")
w = flow(ds)                         # y: the activity; w.tasks["location"].y: the room of each window
rooms = w.task("location")           # y: the room, keeping only windows that have one
hd.fit_evaluate(rooms, model, features="hand_crafted")
results = hd.fit_evaluate_tasks(w, model, features="hand_crafted")  # {"activity": Evaluation, "location": ...}
```

* The target decides which windows a flow keeps (`keep_unlabelled`, `min_purity`), so the windows above are
  those with an activity label. To keep every window with a room, start the flow with `Task(name="location")`,
  or window with `keep_unlabelled=True` and then select the task.
* `ds.task("location")` does the same for a dataset: `class_durations()`, `relabel()`, `DropUnlabelled` and
  `hd.viz.plot_labels` then work on rooms. `Relabel(task="location", mapping={"bed1": "bedroom", "bed2": "bedroom"})`
  merges rooms and leaves the target alone. `Relabel(task="gestures", unlabelled="null")` gives the time between
  gestures a class of its own, so that a model can also say "no gesture".
* `windows.task(...)` has a fingerprint of its own, so features and models are cached per task.
  `fit_evaluate_tasks` uses the same folds for every task, so the results pair up by subject; give it a
  precomputed feature matrix (one row per window) to compute the features once for every task.
* A fitted model remembers its task: `hd.fit(rooms, model).evaluate(test)` scores the room even when the target
  of `test` is the activity. Reports record the task in `provenance.task`.
* Each task gets its own model; models that predict several tasks jointly are not built in.
* A builder declares extra tasks in `DatasetInfo.tasks` (`{"location": {native_label: room, ...}}`) and yields
  `RawSession(..., tasks={"location": labels_per_sample})`. Datasets with only the activity are stored and cached
  exactly as before.

`notebooks/12_several_tasks.ipynb` goes through all of this on Opportunity: the tracks of one recording, windows
for every task, one evaluation per task on shared folds, a null class for gestures and a model per task.

## Caching

Every dataset from the registry carries a **fingerprint**: a hash of its name, builder version, pinned
file hashes and the information that shapes its data (rate, channels, labels, tasks, splits). Each declarative step derives its output's fingerprint as `hash(parent fingerprint, step JSON)`.
Windows and feature matrices extend the same chain. A key therefore describes *how a result was made*,
whichever flow made it:

```python
cache = hd.Cache()                                   # memory LRU + disk under $HAR_DATA_HOME/cache/flows
a = Flow(steps=[Resample(fs=50), SeparateGravity()])
b = Flow(steps=[Resample(fs=50), SeparateGravity(), AddMagnitude()])
a(ds, cache=cache)
b(ds, cache=cache)                                   # resumes after SeparateGravity: nothing recomputed
```

* Results of ad-hoc code (`ds.select(...)` called directly) have no fingerprint and are never cached, so stale
  hits are impossible.
* Keys include the package version, so a new version recomputes what it needs. Writes are atomic (several
  processes can share a cache) and a damaged entry is recomputed. `cache.usage()` reports the space taken,
  `cache.prune(max_bytes=20 * 2**30, unused_for=timedelta(days=30))` removes the least recently used entries, and
  `har clean --cache` removes them all.
* `persist="windows"` (the default) writes windows and features to disk. `"all"` also writes every
  intermediate dataset, and `"none"` keeps everything in memory.
* `compute_features(windows, features, cache)` computes features once for all windows. Extractors are
  stateless per window, so `fit_evaluate(windows, classifier, features=F)` reuses them across every fold without
  leakage. The benchmark does this automatically.
* `Cache(models=True)` also stores every fold's **fitted model**, keyed by the data (windows and features),
  the model's parameters and the fold's training windows. Repeating an identical fit loads it instead of
  refitting, and `evaluation.model(fold, cache)` reloads one. Models are saved with
  `hd.save_model` / `hd.load_model`: a class with `save(directory)` and a classmethod `load(directory)`
  stores itself (native checkpoints), anything else is pickled with joblib, and a `model.json` manifest records
  the class, library versions and what it was trained on. Only load pickles you wrote.

## Features

Every extractor maps `(n, channels, time)` to a 2D matrix with readable names
(`wrist.acc.x__spectral_entropy`).

| module | features |
|---|---|
| `statistical` | mean, std, var, cv, min/max/range, quantiles, iqr, mad, rms, skew, kurtosis, histogram entropy |
| `temporal` | zero/mean crossing rate, slope sign changes, waveform length, mean/max abs diff, longest runs, argmax/argmin position, trend |
| `norms` | Lp norms over time (L1, L2, L4, L∞), log energy; vector norms across a sensor's axes (orientation invariant) |
| `peaks` | peak rate, heights, prominences, inter-peak intervals and their CV, widths, valley rate |
| `spectral` | log power, dominant frequency/ratio, centroid, spread, entropy, roll-off, flatness, band powers |
| `filterbank` | Butterworth filter-bank band energies; cepstral coefficients (linear or mel triangular banks + DCT) |
| `wavelets` | multilevel DWT sub-band energy, relative energy, std, entropy (any PyWavelets wavelet) |
| `emd` | empirical mode decomposition: per-IMF energy share, mean frequency and spread |
| `autoregressive` | AR coefficients (Burg / Yule-Walker), reflection coefficients, autocorrelation features |
| `complexity` | Hjorth activity/mobility/complexity, permutation entropy, Katz/Petrosian/Higuchi fractal dimension |
| `waveform` | crest, impulse, shape and clearance factors (vibration analysis), L-moments (scale, skewness, kurtosis), Teager-Kaiser energy |
| `poincare` | Poincaré plots at several lags (heart-rate variability): SD1, SD2, SD1/SD2, Guzik's and Porta's asymmetry indices |
| `entropy` | sample, approximate, fuzzy, multiscale, dispersion and SVD entropy; Jensen-Shannon statistical complexity |
| `fluctuation` | detrended fluctuation analysis (short- and long-range α), Hurst exponent (rescaled range) |
| `symbolic` | Porta's symbolic patterns (0V, 1V, 2LV, 2UV), Lempel-Ziv complexity, fragmentation (short segments, alternation) |
| `recurrence` | recurrence quantification at a fixed recurrence rate: determinism, laminarity, line lengths and their entropy, trapping time |
| `correlation` | cross-channel correlation (all pairs or within sensor) |
| `ecdf`, `raw` | ECDF representation, flattened raw signal |

Presets: `hand_crafted` (fast, strong default), `comprehensive` (the classic families except EMD, without
repeated columns), `nonlinear` (`complexity` and the six families after it in the table: the measures of
heart-rate, EEG and vibration analysis, for any signal; `notebooks/13_nonlinear_features.ipynb`), and
one per family. Entropy and recurrence compare every pair of samples in a window, so `nonlinear` costs far more
than `hand_crafted`. Use them with `make_features(name, fs)`, or compose extractors directly.
Extractors that measure time or frequency need `fs`; `make_features` and `FeatureSet.build` pass the windows'
rate. Filter-bank bands start where the window can resolve them (2 / duration: 0.78 Hz for 2.56 s windows);
measure lower bands on whole sessions with `Bandpass(..., into=...)`. Feature matrices are float32.

**Tapers.** `spectral` and `cepstral` features taper every window before the Fourier transform, Hann by default
(`taper=` any `scipy.signal.get_window` name: `"hamming"`, `"blackman"`, `("tukey", 0.25)`, or `"boxcar"` for none).
To taper windows before anything else, put `Taper("hann")` first in a pipeline (`make_pipeline(Taper("hann"),
WaveletFeatures(fs=50))`, still computed once and cached), or call `har_datasets.transforms.taper` on an array.

Features are computed in parallel batches (`compute_features(..., n_jobs=None)`: every core, or one inside a
joblib worker, so nothing is oversubscribed). Results never depend on `n_jobs`, and execution settings are not
part of any cache key. Without a `Cache`, the features of fingerprinted windows are kept in memory
(`hd.features.feature_memory`, 2 GiB by default, least recently used first), so repeated evaluations on the same
windows compute them once.

### Learned features

`SparseCodingFeatures` (a dictionary of short multichannel atoms; scikit-learn only) and
`ConvAutoencoderFeatures` (the code of a 1D convolutional autoencoder; `torch` extra, imported when fitted) are fitted to
data, so they are part of the model. `hd.fit_features` fits one per outer fold, on that fold's training subjects
only, and `fit_evaluate` uses fold *k*'s extractor for fold *k*:

```python
folds = hd.Folds.make(ds, "kfold-5")
sc = hd.fit_features(windows, SparseCodingFeatures(fs=windows.fs), folds, cache=hd.Cache(models=True))
a = hd.fit_evaluate(windows, LogisticRegression(), features=sc)        # strategy defaults to sc's folds
b = hd.fit_evaluate(windows, RandomForestClassifier(), features=sc)    # same dictionaries, not refitted
c = hd.fit_evaluate(windows, LogisticRegression(), features=sc.with_columns(*compute_features(windows, "hand_crafted")))
```

* Any number of classifiers reuse the fitted extractors. With `Cache(models=True)` a later session loads them
  (keyed by windows, extractor settings and training subjects).
* `fit_evaluate` raises if the folds or windows differ from the ones the extractors were fitted for, so a
  representation is never tested on subjects it saw.
* **Per time scale:** for multi-scale windows, pass `{"1s": SparseCodingFeatures(...), "20s": ...}`. Each
  scale gets its own extractor, and the features sit side by side.
* **Pre-training on more data:** `hd.fit_features(windows, extractor, folds, pretrain=P)` fits fold *k*'s
  extractor, without labels, on other windows in the same layout, minus fold *k*'s test subjects. Typically `P`
  is a pool of many datasets, unlabelled windows included (see [Pooling datasets](#pooling-datasets)).
* **A universal background model.** `UBMFeatures(features, n_components=64, fs=...)` fits a Gaussian mixture
  (diagonal, full, tied or spherical covariances) by EM, without labels, to a feature set's view of many windows:
  a profile of movement, best fitted on a pool. Each window becomes its statistics against it (the components'
  occupancies, which are its posteriors, and first-order statistics), its MAP-adapted supervector, its posteriors or
  its per-component log-likelihoods (`output=`, one or several). `MAPClassifier` registers each class to the UBM by
  one MAP step (the speaker-verification recipe) and scores windows against every class.
  `ubm.specialise(windows)` makes a narrower background model the same way, without labels: for one body site,
  or one dataset's people. The UBM is fitted on a random sample of `max_frames` windows (`None` for all of them);
  `fit(X, groups=site)` spreads the sample evenly over sites or datasets. See
  `notebooks/15_universal_background_model.ipynb`: on mHealth, a logistic regression on the windows' per-component
  log-likelihoods under a UBM of every site's accelerometers comes within 0.01 macro F1 of a random forest.

  ```python
  ubm = UBMFeatures("hand_crafted", n_components=64, fs=25).fit(pool_windows)   # every site, every dataset
  wrist = ubm.specialise(wrist_windows)                                         # the profile at the wrist
  hd.fit_evaluate(target, MAPClassifier(64), features=wrist.transform(target.X), strategy=folds)
  ```

* `notebooks/06_learned_features.ipynb` walks through sparse coding and the autoencoder on `uci_har`;
  `notebooks/09_pooled_data.ipynb` pre-trains them on a pool. For `mhealth` that does not help, probably
  because wrist orientation differs between datasets.

## Models: bring your own, and tune them

`hd.fit_evaluate(windows, model=..., features=..., strategy=..., grid_search=...)` is the whole interface:

* **`model`**: any scikit-learn compatible classifier instance (your own included). It is cloned for every fold.
* **`features`**: what the model sees. Pass a preset name (`"hand_crafted"`), a `FeatureSet`, a transformer
  (`FeatureUnion([...])` of extractors, or your own), or a precomputed `(n_windows, n_features)` matrix. Leave
  it out and the model gets the raw `(n, channels, time)` windows, as deep models do. The built-in
  extractors are stateless per window, so they are computed **once** for all windows and shared by every fold
  and grid candidate (cached if you pass `cache=Cache()`). Anything stateful (e.g. a scaler) is fitted inside
  each training fold.
* **`strategy`**: `"loso"`, `"kfold-5"`, `"predefined"`, `"holdout"` or explicit `(train, test)` splits.
* **`grid_search`**: a parameter grid using the **model's own parameter names**. Within every outer
  training fold, a grid search picks the parameters using subject-wise inner CV (`inner_splits=3`), refits on
  the whole training fold and is scored on the held-out subjects. This is nested CV, so the test subjects never
  influence tuning. Use `n_iter=20` for a randomised search over the same grid, and `scoring=` to change the
  selection metric. The parameters each fold chose are recorded in the results.
* **`n_jobs`**: folds run in parallel by default, one process per fold up to the number of cores. Evaluations of
  fewer than 2,000 windows, and models that parallelise themselves (`n_jobs=-1` forests, torch), stay sequential,
  and the memory the inputs need caps the number of processes. Workers get the feature matrix through shared
  memory, never the windows. Results do not depend on `n_jobs`. A pipeline that starts with stateless feature
  extractors (`make_pipeline(StatisticalFeatures(), StandardScaler(), model)`) has that start computed once too.

```python
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import FeatureUnion
from har_datasets.features import StatisticalFeatures, WaveletFeatures

result = hd.fit_evaluate(
    windows,
    model=HistGradientBoostingClassifier(),
    features=FeatureUnion([("stats", StatisticalFeatures()), ("wavelets", WaveletFeatures())]),
    strategy="kfold-5",
    grid_search={"learning_rate": [0.05, 0.1], "max_leaf_nodes": [15, 31, 63]},
    n_jobs=5,                                   # outer folds in parallel (default: chosen for you)
)
[f.best_params for f in result.report.folds]  # what each fold chose
```

To cross-validate a full pipeline instead (features fitted per fold), pass it as `model` and prefix grid keys
the scikit-learn way (`"randomforestclassifier__max_depth"`). If you want the search object itself,
`har_datasets.models.subject_search(estimator, grid)` builds it; `fit_evaluate` passes subjects as `groups` to
any search, and logs a warning if a search's `cv` ignores subjects.

**Models as data.** For configs and the benchmark, a `Component` describes any importable class or factory
by import path and parameters. Parameters can nest further components (pipelines, unions, searches, your own
classes):

```python
from har_datasets.models import Component, build_model
spec = Component.from_object(model).named("wavelet_mine")   # from a Python object...
spec.model_dump_json()                                    # ...to JSON: {"class": "sklearn.pipeline.Pipeline", ...}
build_model(spec, fs=50)                                  # ...and back; fs / channel_names / random_state injected
```

A parameter that is a function or class (a network, a kernel, a callback) is written as `{"ref": "my_pkg.nets:Net"}`
and imported back when the component is built; one without an import path (a lambda, or a definition inside a
function) cannot be described, and is refused with a message saying so.

`har_datasets.models.BASELINES` holds a few labelled reference specs (`rf_hand_crafted`, `logreg_ecdf`,
`fcn`, ...). They are only examples; nothing requires using them.

### Deep learning

A network is a scikit-learn classifier, `TorchClassifier`, with PyTorch Lightning inside, so it goes through
`fit_evaluate`, the model cache, `Component` descriptions and `hd.compare` like any model. Early stopping uses a
validation split of the training subjects, and the best epoch's weights are kept.

```python
from har_datasets.models.deep import TorchClassifier, HARClassifierModule, HARDataModule, fit_module

clf = TorchClassifier("resnet", network_params={"width": 32}, epochs=40)   # built in: fcn, resnet, deepconvlstm
hd.fit_evaluate(windows, model=clf, strategy="loso")

TorchClassifier(MyNet, network_params={"hidden": 64})          # your nn.Module class (or a function, or an import path)
TorchClassifier("resnet", module=FocalLoss, module_params={"gamma": 2.0})       # your LightningModule
TorchClassifier("fcn", trainer_params={"gradient_clip_val": 1.0, "callbacks": [MyCallback]})  # Trainer settings
```

* **Your network**: any `nn.Module` mapping `(batch, channels, time)` windows to logits. It gets whichever of
  `n_channels`, `n_classes` and `n_timesteps` its constructor asks for, plus `network_params`.
* **Your training**: `module=` a `LightningModule` class, typically a subclass of `HARClassifierModule` (override
  `loss`, `training_step` or `configure_optimizers`; its own arguments come through `module_params`).
* **Your Trainer settings**: `trainer_params` go to `lightning.Trainer`. Give callbacks as classes to keep the
  classifier describable (and its fitted folds cacheable); what they log is in `history_`.
* After fitting: `history_` (one row per epoch), `best_epoch_`, `epochs_trained_`, `module_`.
* **The base trainer**: `fit_module(module, data, epochs=..., patience=...)` trains *any* `LightningModule` on a
  `HARDataModule` (windows standardised on the training split, augmentation, a validation split by subject) or a
  `DataLoader`, quietly, keeping the best epoch's weights in memory, and returns the history.

Classes and functions given as parameters are written as their import paths when the classifier is described, so a
network defined at the top level of a notebook works, cache included (the key follows its source code).
`notebooks/16_neural_networks.ipynb` goes through all of it; `examples/deep_learning.py` is a script version.

### Sequence models

Windows of one recording are not independent: activities last, and some follow others. A sequence model labels
a whole chain of windows (consecutive windows of one session; a chain breaks where windows are missing) jointly.

```python
from har_datasets.models import LinearChainCRF, TwoStageClassifier

base = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
crf = TwoStageClassifier(base)                       # classifier, then a CRF on its probabilities
hmm = TwoStageClassifier(base, second="hmm")         # baseline: plain HMM smoothing of the same probabilities
r = hd.fit_evaluate(windows, crf, features="hand_crafted", strategy=folds)
```

* `TwoStageClassifier` follows Hoefel and Elkan's two-stage SVM/CRF (CIKM 2008). Stage 1 is any classifier
  with `predict_proba`. The CRF learns how far to trust those probabilities (an inverse temperature, or a
  matrix with `unary="linear"`, optionally the features too with `use_features=True`) and how activities follow
  each other. It is trained on stage-1 probabilities for windows stage 1 was **not** fitted on, from an inner
  split by subject of the training fold; stage 1 is then refitted on the whole training fold.
* `LinearChainCRF` is a CRF directly on the features. Both are numpy/scipy: exact forward-backward, Viterbi
  decoding (`predict`), marginals (`predict_proba`), L-BFGS training.
* They are ordinary scikit-learn classifiers whose `fit` / `predict` also take `sequences=`
  (`windows.sequences`: each window's recording and start time). `fit_evaluate` passes it to any model whose
  `fit` accepts it, so folds, caching and comparisons work unchanged.
* `notebooks/07_sequence_models.ipynb` compares them on a scripted dataset with postural transitions (`uci_har`,
  12 activities) and a free-living one (`harth`). On `uci_har` every smoother helps, the transitions most. On
  `harth`, plain HMM smoothing beats the learned CRF, which over-smooths short activities, so compare against
  `second="hmm"`.

## Evaluation and results

* **Strategies:** `loso`, `kfold-<k>` (subject-wise), `predefined` (the dataset's official split) and
  `holdout` (30% of subjects). Splits are `(train, test)` index pairs, compatible with scikit-learn's `cv=`.
* **Fixed folds.** `hd.Folds` is a strategy made concrete: the held-out subjects of every fold, as data. Make
  them once (from the dataset, so every flow of it gets the same ones), save them, and pass them as `strategy=`
  to every experiment you want to compare fold by fold. `evaluation.fold_subjects` gives the folds an earlier
  run used. A fold whose subjects have no windows (dropped by a flow) is skipped and the others keep their
  numbers.

  ```python
  folds = hd.Folds.make(ds, "kfold-5")
  folds.save(hd.results_dir("pamap2_folds.json"))
  a = hd.fit_evaluate(windows_a, model, features="hand_crafted", strategy=folds)
  b = hd.fit_evaluate(windows_b, model, features="hand_crafted", strategy=a.fold_subjects)
  ```
* **Validation is nested.** Tuning and early stopping only ever see the training fold, split by subject. Subjects
  reach the model as `groups`, also inside pipelines and searches, and a search whose inner folds ignore them
  is flagged. Sequence models cannot be tuned with `grid_search=` yet.
* **Unlabelled windows** (from `keep_unlabelled=True` or a pool) are left out of training and scoring.
  Reported labels are the model's own `predict()`; probabilities feed the probabilistic metrics. A fold whose
  probabilities are not finite keeps its label metrics, with a warning, and has no probabilistic ones.
* **Fit once, predict anything.** `fitted = hd.fit(windows, model, features=...)` trains on all the windows (tuned
  by subject with `grid_search=`); `fitted.predict(new_windows)` gives every window's label and class
  probabilities, labelled or not, and `fitted.evaluate(other)` the same complete report as `fit_evaluate`.
* **Transfer.** `hd.fit_evaluate_transfer(train, test, model)` (`hd.fit(train, ...).evaluate(test)`) trains on one
  set of windows (dataset A) and tests on another (dataset B); a `Pool` with `strategy="lodo"` holds out each
  dataset in turn.
* **Per subject.** `hd.evaluation.scores(results, metric, unit="subject")` recomputes any metric per test subject
  from the saved predictions, whatever the strategy; `viz.plot_subjects(result)` draws them, worst to best.
* **Everything is measured once and stored.** `fit_evaluate` returns an `Evaluation`. It holds a typed
  `EvaluationReport` (pydantic, written as `results.json`) and every out-of-fold prediction with class
  probabilities (`predictions.parquet`). You look results up instead of recomputing them:

```
EvaluationReport
├── strategy, classes, all_classes (the windows' full class list, which fixes plot colours), schema_version
├── provenance: dataset, windows fingerprint and recipe (the flow or pool), features, model, package
│               versions, time
├── folds[]: fold, train_subjects, test_subjects, n_train, n_test, fit/predict seconds,
│            best_params, best_inner_score, report
├── pooled: report on all out-of-fold predictions together
├── across_folds: {metric: mean / std / min / max / median / n}
└── per_class_across_folds: {class: {metric: mean / std / ...}}

report
├── overall: accuracy, error rate, balanced accuracy (raw and chance-adjusted), precision / recall / F1 /
│            Jaccard / specificity as macro, micro and weighted, G-mean, Cohen's kappa, MCC; with
│            probabilities also log loss, Brier, top-2/top-3 accuracy, AUROC and average precision
│            (macro / micro / weighted), ECE, MCE, mean confidence, over-confidence
├── per_class: {class: support, predicted, tp, fp, fn, tn, precision, recall, specificity, F1, Jaccard,
│               AUROC, average precision, Brier}
├── confusion: labels, counts, row-normalised, column-normalised
├── calibration: reliability bins (count, confidence, accuracy), ECE, MCE
└── segments: the predictions over time: segments, over-segmentation, switches per minute, edit score,
              segmental F1 at IoU 0.1 / 0.25 / 0.5, Ward et al.'s event errors (fragmented, merged,
              deleted, inserted)
```

```python
r = hd.Evaluation.load(hd.results_dir("pamap2_sgd")).report
r.pooled.overall.f1.weighted                    # pooled weighted F1
r.across_folds["auroc_macro"].std               # spread of macro AUROC across folds
r.folds[3].test_subjects, r.folds[3].report.per_class["walking"].recall
r.pooled.confusion.frame("true")                # row-normalised contingency table as a DataFrame
```

Undefined values (recall of a class a test subject never performed, AUROC with one class) are `null`, never
NaN. Macro and weighted averages run over the classes in the true or the predicted labels, as in scikit-learn.
Every number comes from `har_datasets.evaluation.metrics.compute_report` (window metrics) and
`har_datasets.evaluation.timeline` (segment metrics: per-window scores cannot tell flickering predictions from
slightly late ones). Reports written by earlier versions (schema versions 1 and 2) still load; a report from a
newer version is refused with a message saying so.

`notebooks/04_predictions.ipynb` goes through everything one evaluation measures;
`notebooks/04a_ways_of_evaluating.ipynb` compares strategies, shows what a window-level (leaky) split does,
tunes inside the folds and transfers a model between two datasets.

### Comparing methods statistically

`hd.compare` tests whether differences are real. It covers one model in different settings, several models on
one dataset, and several models on several datasets:

```python
c = hd.compare({"logistic": a, "forest": b, "two-stage CRF": r})          # one dataset: paired by subject
c = hd.compare({"pamap2": {...}, "mhealth": {...}, "harth": {...}})        # several datasets: ranks (Demšar)
c.summary_frame()      # mean, sd, median and mean rank per method
c.omnibus              # Friedman (with Iman-Davenport F and Kendall's W), for three or more methods
c.table()              # every pair: mean difference with bootstrap CI, Wilcoxon (or t) test, effect size,
                       # wins / ties / losses, Holm-adjusted p-value
viz.plot_critical_difference(c); viz.plot_differences(c); viz.plot_paired(c)
```

* By default a block is a subject: scores are recomputed per subject from the saved predictions, so this works
  for k-fold too. `unit="fold"` and `unit="dataset"` (the default with several datasets) are also available.
  So is the Nadeau-Bengio corrected t-test for folds (`test="corrected_ttest"`).
* Pairing is checked: methods compared on one dataset must have been tested on the same subjects (or folds).
* `c.frame()` is the long `dataset, method, block, score` table that statistics packages expect, e.g.
  `pingouin.friedman(data=c.frame(), dv="score", within="method", subject="block")`. Pingouin is not a
  dependency (it is GPL-3.0); notebook 08 uses it as a cross-check.
* `Comparison` is typed and saves as JSON like reports.

## Plots

`har_datasets.viz` (the `viz` extra) draws the usual pictures in one consistent style. Each function takes an
optional `ax` and returns it (or a figure), so plots drop into your own layouts.

```python
from har_datasets import viz

viz.plot_session(ds, session=0, duration=120)        # every channel, one subplot per sensor, over the activity timeline
viz.plot_session(ds, subplots="modality")            # or one per modality / placement / channel, or None: one plot
viz.plot_class_durations(ds)                         # labelled time per activity
viz.plot_window(w, index=500)                        # every time scale of a multi-scale row, one time axis
viz.plot_embedding(F, w.y, classes=w.classes)        # PCA / t-SNE of features, one panel per activity
viz.plot_parallel(F, names, w.y, classes=w.classes)  # the 10 features that best separate the classes, class bands
viz.plot_confusion(result)                           # row-normalised contingency table
viz.plot_reliability(result)                         # calibration, with windows per confidence bin
viz.plot_per_class(result, "f1")                     # mean ± sd over folds, best first
viz.plot_subjects(result)                            # every test subject's score, worst to best
viz.plot_comparison({"1 s": a, "1 s + 5 s + 20 s": b})
viz.plot_class_delta(a, b, labels=("1 s", "1 s + 5 s + 20 s"))   # which activities gained or lost
viz.plot_timeline({"logistic": a, "two-stage CRF": b})          # true and predicted activities over time
viz.plot_critical_difference(hd.compare({...}))      # mean ranks, with groups not significantly different
```

A class keeps its colour from plot to plot: colours follow the dataset's full class list (`ds.classes`, which
windows and reports keep even when some classes are filtered out). `plot_timeline` takes it from the report,
or from `classes=`. Past eight classes, colours repeat with a hatch texture rather than inventing new hues, and
every multi-series plot has a legend.

Long recordings stay quick to draw. `plot_session` and `plot_signals` draw at most `points` points per line
(4,000 by default): a longer span becomes the minimum and maximum of each short stretch, which looks the same at
screen resolution and keeps every peak (`points=None` draws every sample). Activity strips draw one shape per
class, however many segments there are.

Without `ax`, each function opens a new matplotlib figure. Notebooks show and close them for you; in a script,
close each one after saving it (`plt.close(fig)` or `plt.close("all")`), or they stay in memory and matplotlib
warns once more than 20 are open.

## Configuration

Settings come from environment variables or a `.env` file (see `.env.example`), looked for in the working
directory and its parents up to the project root; a relative path in it is relative to the `.env` file:

| variable | default | meaning |
|---|---|---|
| `HAR_DATA_HOME` | `.data_caches` | everything written: `catalogue/{raw,processed}/<name>`, `cache/`, `results/`. Unset, the first `.data_caches` in the working directory or a parent up to the project root (the folder with `pyproject.toml` or `.git`) is used, so notebooks in a sub-folder find the project's data |
| `HAR_LOG_LEVEL` | `INFO` | level used by `enable_logging()` |
| `HAR_LOG_FILE` | unset | also log to this file |

Logging uses loguru. It is silent by default, like any library, until you call `hd.enable_logging()`. That
only adds the package's messages: your application's own loguru messages print as before. A script can pass
`also=["__main__"]` to give its own messages the same level and format.

## Command line, benchmark and examples

```bash
uv run har datasets                       # list datasets (* marks those prepared locally)
uv run har info pamap2                    # metadata as JSON
uv run har prepare pamap2 uci_har         # download + convert (every dataset if none is named)
uv run har prepare --keep-going           # every dataset, carrying on past failures (make prepare)
uv run har checksums pamap2               # compare downloaded files with their pinned sha256
uv run har urls                           # check that every download link still answers (nothing is downloaded)
uv run har clean                          # how much space the cache, downloads, datasets and results take
```

`har --help` and `har <command> --help` list every option.

**Benchmark.** `har bench` runs *suites*: grids of datasets, flows, models and evaluation strategies.

```bash
uv run har bench list                     # the suites, and the flows and models a run can choose from
uv run har bench run --suite smoke        # one small dataset, one quick model
uv run har bench run --suite linear --only-prepared                  # linear models, every prepared dataset
uv run har bench run --suite standard --datasets '["uci_har"]' --models '["rf_hand_crafted"]'
uv run har bench report --markdown docs/benchmarks.md               # tables per suite (make report)
```

Each experiment is saved in its own folder under `results/benchmark/<suite>/` (`results.json`,
`predictions.parquet` and `experiment.json`), and a run skips those already done (`--rerun` recomputes them).
`summary.csv` lists every experiment saved for the suite, whichever run made it. A `kfold-<k>` strategy on a
dataset with fewer than `k` subjects runs as `loso` (the summary's `evaluated_as`). `--flows`, `--models`,
`--strategies` and `--features` replace the suite's own; `--only-prepared` skips datasets that are not
downloaded yet. The same from Python:

```python
from har_datasets.benchmark import SUITES, Suite, run_suite
from har_datasets.flows import get_flow

run_suite(SUITES["smoke"])
mine = Suite(name="mine", datasets=["uci_har", "pamap2"], models=["logreg_ecdf", "rf_hand_crafted"],
             flows={"standard": get_flow("standard"), "acc_only": get_flow("acc_only")}, strategies=["kfold-5"])
summary = run_suite(mine)               # one row per experiment, also in results/benchmark/mine/summary.csv
```

**Examples.** `examples/` has short scripts that each show one part of the library on a real dataset:
`quickstart.py`, `flows.py`, `features.py`, `sklearn_interop.py`, `tuning.py`, `cross_dataset.py`,
`custom_dataset.py` (fully offline) and `deep_learning.py` (the `torch` extra). Run one with
`uv run python examples/quickstart.py --dataset usc_had`; `--help` lists its options.

### Freeing disk space

Everything the package writes is under the data home (see [Configuration](#configuration)), and it adds up:
raw downloads can take tens of gigabytes. `har clean` shows how much each part takes, and deletes the parts you
choose:

| flag | deletes | afterwards |
|---|---|---|
| `--cache` | `cache/`: flows, features and fitted models | recomputed when needed |
| `--raw` | `catalogue/raw/`: downloads and extracted files | prepared datasets still load; rebuilding one downloads it again |
| `--processed` | `catalogue/processed/`: prepared datasets | downloaded (if needed) and converted again on next use |
| `--results` | `results/`: saved evaluations and benchmark results | gone for good |
| `--all` | all of the above | |

`--dry-run` lists what would go and its size, and every run ends with the space freed. Only those folders of the
configured data home are touched; a folder that is a link to another disk is emptied, not removed. The Makefile
wraps the usual cases:

```bash
make clean          # build and tool artefacts (.pytest_cache, dist, __pycache__, ...); never data
make clean-cache    # har clean --cache
make clean-raw      # har clean --raw
make clean-all      # all three; keeps prepared datasets and results
```

## Development

```bash
make install        # uv sync --all-extras
make format         # ruff format + safe fixes
make check          # lint, strict mypy, fast tests, generated-docs check and the documentation site
make test           # full test suite including deep-learning tests
make coverage       # fast tests with coverage; fails below the floor CI uses
make test-examples  # run every script in examples/ on small synthetic data
make docs           # regenerate docs/ and the table above
make site           # build the documentation site into build/site (make site-serve to browse it)
make prepare        # download and convert every dataset, carrying on past failures
make help           # everything else
```

Tests mirror the source tree (`tests/har_datasets/features/test_wavelets.py` tests
`src/har_datasets/features/wavelets.py`). Tests that download real data are opt-in: `make test-network`.

**Documentation site.** `make site` builds an API reference from the docstrings (MkDocs Material with
mkdocstrings, the `docs` dependency group), one page per subpackage, together with this README, `docs/*.md` and
the changelog. Any warning, such as a broken link, fails the build. `.github/workflows/docs.yml` publishes it to
GitHub Pages on every push to `main`, once the repository variable `PUBLISH_DOCS` is `true` and Pages is set
to deploy from GitHub Actions; until then nothing is published.

**Continuous integration** (`.github/workflows/ci.yml`) runs on every pull request and push to `main`:
lint, strict mypy, the generated-docs check and the site build; the fast tests on Linux with Python 3.12, 3.13
and 3.14 and on macOS, with a coverage floor on one of them; the fast tests with the lowest dependency versions
`pyproject.toml` allows; and the fast tests against the built wheel installed without extras. Environments come
from `uv.lock` (`uv sync --locked`), and on Linux PyTorch comes from its CPU-only index. Every Monday,
`.github/workflows/links.yml` runs `har urls` to check that every dataset's download links still answer.

Before merging into `main` or releasing, also run `make test-notebooks`. It runs every notebook in
`notebooks/` and fails on any error, on a notebook that runs past its time budget, or on output that shows a local
path. The notebooks are run in memory and never saved, so their committed outputs don't change. They do use your
data home: missing datasets are downloaded, and flows, features, models and results are cached there. With the
datasets prepared and the caches warm, the whole set takes about 40 minutes. Budgets are in
`tests/test_notebooks.py`; `HAR_NOTEBOOK_BUDGET_SCALE=3` allows three times as long, e.g. for a cold cache.
`make test-notebooks NB=alignment` runs only the notebooks whose names match. `make notebooks` re-runs them and
saves the new outputs.

### Releasing

1. `make version V=0.2.0` sets the version in `pyproject.toml`, `uv.lock` and `CITATION.cff`.
2. In `CHANGELOG.md`, move the notes under "Unreleased" to a new `## [0.2.0] - YYYY-MM-DD` section.
3. Merge into `main` once `make check` and `make test-notebooks` pass.
4. Tag the merge commit and push the tag: `git tag v0.2.0` then `git push origin v0.2.0`.

Pushing the tag starts `.github/workflows/release.yml`. It checks that the tag matches the version, builds the
sdist and wheel, runs the fast tests against the wheel installed without extras, and creates a GitHub release
with both files and the version's CHANGELOG section as notes. Publishing to PyPI is off until the repository
variable `PUBLISH_TO_PYPI` is `true`; it then uploads with PyPI's trusted publishing, from the `pypi`
environment. After a release, `make version V=0.3.0.dev0` starts the next version.

## License

MIT (code). Each dataset has its own license. See its entry in [docs/datasets.md](docs/datasets.md).
