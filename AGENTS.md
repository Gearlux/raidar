# Raidar Mandates

Rules only. The reasons, measurements and mechanism detail are the records of
[`docs/architecture.md`](docs/architecture.md) (cited as §N); usage is the [README](README.md) and the comments of
`examples/train_cppe5.yaml`; open work is [`TASKS.md`](TASKS.md). Workspace rules are not repeated here. A `tests/…`
path is the pin that holds a rule; a bare `::name` is in the test file named just before it.

## What it is

Object detection on ten training backends driven by one config: package `raidar`, CLI `raidar train|evaluate|predict`
(`raidar.cli:main`, a liquifai app). Nine backends are in core, one extra each — `lightning`, `torch` (a hand-written
loop), `fastai`, `huggingface`, `keras`, `tensorflow`, `jax`, `mlx`, `rfdetr` (RF-DETR's own loop) — and `ultralytics`
ships in the `raidar-ultralytics` distribution. Core dependencies: confluid, recordstream, liquifai, loggair,
matrainer; no ML framework. On PyPI as a pre-release (the version is `pyproject.toml`'s).

## Structure

Each runnable `raidar/<backend>_detector.py` is task hooks (here) + a matrainer machinery base + its own full flat
`__init__` (§5):

| backends | task hooks | matrainer base |
|---|---|---|
| lightning · torch · fastai | `DetectionTorchHooks` (`detection_torch.py`) | `LightningRunnable` · `TorchLoopRunnable` · `FastaiRunnable` |
| keras · tensorflow | `DetectionKerasHooks` (`detection_keras.py`) | `KerasRunnable` · `TensorFlowRunnable` |
| huggingface · jax · mlx | `DetectionBase` (`detection_base.py`, torch-free) | `HuggingFaceRunnable` · `JaxLoopRunnable` · `MlxLoopRunnable` |
| rfdetr | none | none: `RFDETRDetector` drives RF-DETR's loop, with `stream_rfdetr_dataset.py` as its stream bridge |

| module | holds |
|---|---|
| `cli.py` | the `FRAMEWORKS` table only |
| `__init__.py` | lazy exports over `_BACKEND_NAMES` |
| `torch_detection.py` | the torch engine's registered metrics and `native_batch` (not `detection_torch.py`) |
| `torchvision_detection.py`, `torchvision_model.py` | the nine builder registrations; `TorchVisionDetectionModel` |
| `rfdetr.py` | `RFDETRModel`, `RFDETRPredictor`, `predict_as_tensors`, `nested`, the variant table |
| `huggingface_model.py` | `HuggingFaceDetectionModel` |
| `lowering.py` | the predictor's lowering for the package compiler (`[compile]` extra) |
| `fcos/` | `spec.py`, five implementations (`torch_fcos`, `keras_fcos`, `tensorflow_fcos`, `flax_fcos`, `mlx_fcos`), `targets.py` (`FcosTargets`) |
| `_keras.py`, `_tensorflow.py` | the one door to keras / tensorflow |
| `yolo_sink.py`, `yolo_source.py`, `coco_source.py`, `coco_or_yolo_source.py` | the dataset folder writer and its readers |
| `label_update_sink.py` | `LabelUpdateSink`: a picture's boxes written back into the label files it was read from |
| `relabel.py` | `RelabelLabels` |
| `detection_evaluation.py` | `DetectionEvaluation`: a detector scored on one set, its tables in `<run>/evaluation/<set>/` |
| `graphs/*.model.yaml` | the flow graphs a model package is written from (package data) |
| `annotaide/` | the annotation workspace's `detection` source and sink graphs (entry point `annotaide.templates`) |

`examples/`: `train_cppe5.yaml` (every backend), `evaluate_cppe5.yaml`, `sweep/`, `merge_yolo.yaml`, `relabel.yaml`,
`package_torchvision.yaml`, `package_rfdetr.yaml`, `package_huggingface.yaml`. Docs: `docs/architecture.md`,
`docs/relabel.md`; every other topic is a README section.

**Who owns what:** recordstream owns records, collate, `batch_boxes` / `batch_metadata`, the target ops,
`DetectionOutput`, and the ops on a picture with its boxes and mask outlines: the cut and the piece source
(`recordstream.ops.crop.RandomCropDetection`, `recordstream.sources.PieceSource`), the flip
(`recordstream.ops.flip.FlipDetection`) and the outline key (`recordstream.items.POLYGONS`). A generic record op is
recordstream's; raidar imports it and never keeps a copy. matrainer owns the trainer machinery, tracking, metric slots, the generic checkpoint loader, the
CLI factory and the lazy exports. raidar owns the detection hooks, model wrappers, the FCOS spec, registrations and
configs.

## Architecture decisions

Each is a record of `docs/architecture.md`, by number.

- Backends: §1 the backend is a config dimension, not a CLI surface · §2 a backend earns its module by the loop
  upstream ships · §5 the backends run on the workspace trainer bases · §8 every random draw that shapes the network
  is seeded before the build.
- FCOS spec: §3 the shared spec is a package apart from the zoo wrappers · §4 dense targets, encoded before
  collation.
- Model wrappers: §6 the torchvision zoo has two spellings · §7 RF-DETR's own checkpoints load through RF-DETR's
  loader · §10 prediction from RF-DETR's checkpoint is a class described by the file · §11 the any-class score · §13
  the checkpoint says how its pictures were resized · §18 a wrapper says where its network saw the picture and
  answers with a gradient when asked · §19 a Hub checkpoint is packaged as its folder · §20 the predictor's lowering.
- RF-DETR pictures: §12 a picture is cut to one piece before the resize · §14 a picture at its own size · §17 a
  validation set of every piece is a source.
- Dataset folders: §9 one bridged ring per instance, one label form per split · §15 a folder read whichever way it is
  labelled · §16 relabelling starts from the kept original · §22 a label file is the mark that a picture was looked
  at · §23 boxes are written back into the label files they came from.
- Evaluation: §21 an evaluation scores what a stream predicted and writes its tables beside the run.

## Rules

### Backends

- **Each concrete backend keeps its FULL flat `__init__`** (introspection reads it) and extends through the hooks;
  never shadow the inherited machinery (`_build_trainer`, `_live_trackers`, `_run_eval`, `_report_epoch_metrics`,
  `_log_run_context`, `fit`, `_score`; in the keras family also `_callbacks`, `_compile`, `initialize`). A machinery
  change goes into matrainer with every consumer updated (§5; `tests/test_tracking_parity.py`).
- **A new backend touches:** `raidar/<name>_detector.py`, a `FRAMEWORKS` row, a scope block in the example, an entry
  point, `_BACKEND_NAMES` + an extra + a choice of `[tool.aisland.selection.framework]`, `BACKENDS` /
  `METRIC_BRIDGES` in `tests/test_tracking_parity.py`, and a `sweep.yaml` row (§1).
- **A backend gets its own module only when upstream ships a training loop worth driving;** it drives that loop and
  adds only a Dataset/DataModule bridge. No adapter layer, no `{losses, predictions}` step contract, no
  per-checkpoint preset classes (§2).
- **License decides core admission:** permissive (RF-DETR) in core, AGPL (ultralytics) outside.
- **Every backend puts its final metrics on the trackers**, not only in the sidecar
  (`tests/test_tracking_parity.py::test_every_backend_puts_its_METRICS_on_the_trackers`).
- **Every random draw that shapes the network is seeded BEFORE the build and the RNG is never restored:** the FCOS
  `seed`, the torchvision family's `seed` in `DetectionTorchHooks.initialize()`, huggingface's `seed`, rfdetr's
  `train_config.seed`. Fix seeding before comparing devices or refactors (§8, which lists the pins).
- **Device pins are config, never a silent guard in library code:** the torchvision blocks pin cpu and huggingface
  pins `use_cpu: true` (the reasons are comments in `examples/train_cppe5.yaml`).
- **`TorchDetector` imports no training framework**
  (`tests/test_torch_detector.py::test_it_needs_no_training_framework`).
- **`TensorFlowDetector` is a sibling of `KerasDetector`** (shared `DetectionKerasHooks`), never a subclass, and
  reaches keras/tf only through `raidar._tensorflow`, which sets `KERAS_BACKEND=tensorflow` first
  (`tests/test_tensorflow_detector.py`).
- **Spec engines (keras, tensorflow, jax, mlx) have no `loss:` slot** and score with `spec.average_precision_50` over
  `spec.decode_predictions` (`<split>/map_50`, `/precision`, `/recall`), a fit the val split after EVERY epoch, on the
  trackers and in the history. jax and mlx `initialize()` call `solidify()`
  explicitly; jax jits its steps once; `MlxFcos` keeps its network in the PUBLIC attribute `net`
  (`tests/test_jax_detector.py`, `tests/test_mlx_detector.py`).
- **fastai:** the recorded `valid_loss` is meaningless under the no-op-loss bridge and is dropped; the `device:` knob
  writes the private `dataloaders._device` on purpose.
- **huggingface:** no loss slot, `registrations` is `None`, and `transformers` objects stay deferred dotted strings
  (`tests/test_huggingface_detector.py::test_transformers_stays_a_deferred_dotted_target`). The `Trainer` is handed
  the checkpoint's image processor (`_processing_class`), so every folder it saves predicts; the backend saves
  NOTHING by itself — a training keeps its model through `training_arguments` (`save_strategy: epoch`,
  `save_only_model: true`, `save_total_limit: 1`). Never add a `checkpoint_dir` or a save of raidar's own (§19;
  `::TestWhatATrainingLeavesOnDisk`).

### The rfdetr backend

Pins are in `tests/test_rfdetr_detector.py` unless named.

- **No `predict`:** prediction is `LightningDetector` + `RFDETRModel`, or `RFDETRPredictor` for one of RF-DETR's own
  checkpoint files. The run-name knob is `run_name`, never `run`, which would shadow `run()`
  (`::test_run_name_does_not_shadow_run_method`).
- **`train_config:` merges verbatim over the floor; `model_config:` is the same pass-through to the model's
  build-time settings**, and a key with a parameter of its own is refused
  (`::test_model_config_refuses_a_key_with_its_own_parameter`).
- **`fit` and the evaluation run inside matrainer's `ending_the_run`**, which finishes the manifest — as `failed`
  when the run raises (`::test_a_run_that_raises_still_ends_its_trackers_run`). Stream mode is drift-guarded by the
  gated `::test_stream_train_smoke`.
- **`weights` on a fit is where the training starts, at epoch 0:** both fit paths hand it to `_build_rfdetr`'s
  `weights_file` (winning over `pretrained`); with `train_config.resume` it is refused before anything is built
  (`::test_a_fit_starts_from_the_weights_file_it_is_given`, `::test_weights_and_a_resume_together_are_refused`).
- **In stream mode every wired tracker is ADDED to the loggers of RF-DETR's trainer** through matrainer's
  `TrackerLogger` (`_log_to_trackers`), so a training is ONE tracker run, and the final scores are logged at the
  trainer's last step. Never set RF-DETR's `mlflow` knob beside a tracker. Disk mode cannot: RF-DETR's `train()`
  builds the trainer (§2; `::test_a_stream_fit_sends_every_epochs_values_to_the_trackers_own_run`). A `CsvTracker`
  whose folder is `output_dir` replaces RF-DETR's CSV logger: never two writers of one `metrics.csv`
  (`::test_a_csv_tracker_writing_into_the_output_folder_is_the_only_one_to_write_its_metrics_file`).
- **`mps_low_watermark` is a BODY slot**, handed to `matrainer.torch.apply_mps_low_watermark` FIRST in `run()`; never
  a raidar copy of the helper (`::test_mps_low_watermark_is_handed_to_torch_before_the_task`).
- **The variants are ONE table, `raidar.rfdetr._VARIANT_CLASSES`:** `VariantName` (the backend, every entry) and the
  four detection names on `RFDETRModel` are read off it. A `seg-*` model trains from a folder (a box label read as
  its four-corner polygon) or from a stream whose targets carry `extras[POLYGONS]`. A new variant is a table row
  (`tests/test_rfdetr.py::TestTheVariantTable`).
- **Stream mode reads a record's labels in the SAME read as its picture**, never walked ahead or cached; a `seg-*`
  model gets each instance's mask from `Boxes.extras[POLYGONS]` through RF-DETR's own `ConvertCoco`; the transforms
  take every argument RF-DETR's own folder loader passes them, `scale_jitter` included (§12, §13;
  `tests/test_stream_rfdetr_dataset.py`).
- **The cut, the flip and the piece source are recordstream's** (`recordstream.ops.crop`, `recordstream.ops.flip`,
  `recordstream.sources.piece`; their rules and tests are there). A raidar config names them by those paths, and
  the cut stays in the stream before RF-DETR's resize, never in RF-DETR's `aug_config` (§12).
- **`keep_picture_size=True` skips RF-DETR's resize and NOTHING else** (`stream_rfdetr_dataset._unresized_transforms`
  keeps its augmentation routing and normalization); a second picture size is refused where it is read; a disk
  dataset is refused. Never pad or resize there to make sizes agree. Its prediction twin is
  `RFDETRPredictor(keep_picture_size=True)`: RF-DETR's OWN `predict` with `shape=` the picture's `(H, W)` (§14;
  `tests/test_stream_rfdetr_dataset.py`, `::test_keep_picture_size_is_refused_on_a_disk_dataset`,
  `tests/test_rfdetr_predictor.py::TestKeepPictureSize`).

### Model wrappers

- **The native contract:** train `forward(images, targets) → loss dict`, eval `forward(images) → [{boxes, scores,
  labels}]`. torchvision detectors conform raw. Predictions are `recordstream.DetectionOutput` (a list of them is
  `DetectionPredictions`); never a parallel schema.
- **A wrapper builds in `solidify()` only.** `RFDETRModel` imports `rfdetr` and registers its buffers there; config
  readers use `_requested_resolution`
  (`tests/test_rfdetr.py::test_construction_materializes_nothing_and_does_not_import_the_library`).
  `huggingface_model.py` imports no torch and no transformers at import
  (`tests/test_huggingface_model.py::test_importing_the_module_imports_no_framework`).
- **`num_classes` unset is read off the checkpoint's head; an explicit value wins and a disagreement fails the
  load; there is no `checkpoint_strict`** (§6; `TestNumClassesIsBakedIntoTheCheckpoint` in
  `tests/test_torchvision_model.py` and `tests/test_rfdetr.py`). On `HuggingFaceDetectionModel` unset (`0`) is the
  checkpoint's OWN head, loaded strictly, while a count the checkpoint lacks builds a NEW untrained head (that is
  fine-tuning) — so a graph that predicts never writes one, and an unset count is never refused at the build (§19;
  `tests/test_huggingface_model.py::TestTheHeadACheckpointIsLoadedWith`).
- **`TorchVisionDetectionModel` is the inference spelling, the raw builders the training one.** `label_indexing`
  is never made unconditional, an unknown `weights` name warns, and the signature is append-only (§6;
  `tests/test_torchvision_model.py`).
- **`RFDETRModel` sends RF-DETR's own checkpoint files to `rfdetr`'s loader**; matrainer's generic loader never
  learns their shapes (§7; `tests/test_rfdetr.py`).
- **`model_refs` reads stored config only**, returns `[]` when nothing external was loaded, and uses `hf_model_ref`
  / `file_model_ref` (`tests/test_model_refs.py`).
- **A wrapper answers `last_frames()` from its library's own values, never from a restated resize rule, and never
  sets the gradient mode — the caller does.** How each wrapper reads its step and keeps a gradient is §18. Pins:
  `::test_a_rectangle_lands_in_the_networks_picture_where_the_step_says` in `tests/test_rfdetr_predictor.py` and
  `tests/test_huggingface_model.py`, `::TestTheStageApi` in those two and `tests/test_rfdetr.py`,
  `tests/test_staged_package.py`.
- **`RFDETRModel`'s eval forward runs the library's own code as it is:** the batch goes in as `rfdetr.nested(...)`
  and `PostProcess.forward` is called through its `__wrapped__` — never its body rebuilt from `_select_topk` and
  `_gather_and_scale_boxes` (§18).
- **`RFDETRPredictor` predicts only, from RF-DETR's own checkpoint file, and takes NO architecture setting:** the
  variant, resolution, `group_detr`, head and class names come from the file. Never add a `variant` / `model_config`
  knob, and never open `RFDETRModel`'s variants to `seg-*`. Boxes and masks are in the INPUT picture's pixels, a
  label outside the vocabulary is dropped, a grey picture is read as three equal channels, and the file is read at
  the first prediction (§10; `tests/test_rfdetr_predictor.py`).
- **The predictor's picture size at the network is the TRAINING's**, read off the file's
  `args.square_resize_div_64` at the build — never off the loaded model's args, never a size setting; `input_size`
  is the one place it is worked out, and the lowering calls it too; one `predict` call per size (§13;
  `::TestTheTrainingsResize`).
- **`score_mode`:** `class` is the library's answer unchanged; `any_class` rewrites the `pred_logits` handed to the
  library's OWN post-processing — never override `PostProcess` internals or copy `predict`'s tail. An unknown
  `any_class_excludes` name is refused at the build (§11; `::TestTheAnyClassRewrite`, `::TestAnyClassScoring`).
- **`rfdetr.predict_as_tensors` is the ONE mirror of `predict`, with two callers** (the lowering, and the predictor
  when a caller asks for a gradient: its gradient mode on AND a picture that requires one). Any other call is
  `predict`. The mirror answers `boxes`, `scores`, `labels`, never `masks`; never a second copy, never `predict`
  un-gated by patching the library's object. `get_submodule` hands `ModelPredict(taps=)` a module of the library's
  network (§18; `::TestAGradientWhenOneIsAsked`).
- **`raidar.lowering` calls the library's post-processing, never copies it**, runs the network in its traceable
  form (`lowering.traceable`) and hands it a `NestedTensor` built without a per-picture loop (`rfdetr.nested`) (§20;
  `tests/test_lowering.py`).
- **`HuggingFaceDetectionModel` called with ONE list of pictures is a detector (`detect`):** the checkpoint's
  processor, the model, the processor's `post_process_object_detection`; raidar shapes nothing. A float picture is
  taken as already in 0..1. Any other call stays the live model's (§18;
  `tests/test_huggingface_model.py::TestTheDetectionCall`).

### Model packages

- **A graph carries no stage block:** matrainer reads `model_input`, `model_output` and `output` off its predict
  step, and the config that writes the package adds only what the graph cannot say — each stage's frame, the
  input's type, the feature map (`::test_the_example_declares_the_stages_the_graph_gives` in
  `tests/test_staged_package.py`, `tests/test_rfdetr_staged_package.py`, `tests/test_huggingface_staged_package.py`).
- **The score cut is a STEP of its own, `cut` (`recordstream.ops.predict.CutScores`), after `detect`, whose wrapper
  answers every box (`score_threshold: 0.0`), in all three graphs.** Never move it back into the detector's step: a
  setting there is part of the space id of everything that step writes (§18;
  `::test_the_feature_maps_space_does_not_depend_on_the_score_cut`,
  `::test_the_score_cut_is_part_of_the_predictions_space_and_of_nothing_before`). A `seg-*` package that cannot
  afford a mask per detection sets a floor with `flow.detect.op.model.score_threshold`.
- **The `raw` entry is the `model_output` stage:** the wrapper's own answer per picture, `per: detection`; its
  scores keep their graph (`::test_a_detections_score_can_be_differentiated_with_respect_to_the_picture`).
- **The Hub graph's weights slot is `model_name`, filled with the checkpoint's FOLDER**, never the weights file
  alone and never a Hub name; `num_classes` stays unset there; its tap is RT-DETR v2's and another family overrides
  `flow.detect.op.taps`; it pins `device: cpu` (§19; `tests/test_huggingface_staged_package.py`).
- **The RF-DETR graph's example states the `stride`** of the backbone's projection (16 px for a detection model,
  12 px for a `seg-*` one) (§18; `tests/test_rfdetr_staged_package.py`).

### Config and CLI

Pins are in `tests/test_cli_frameworks.py` unless named.

- **The backend is a flag:** `--framework X` → `--scope framework=X`. No backend subcommand, no separate binary
  (§1).
- **`cli.py` is data only.** The dispatch through `materialize_runnable`, the flag rewrite and the
  registration-import order are `matrainer.cli`'s; never copy a helper back.
- **A runnable with no `task` attribute (the ultralytics trainer) runs under `train` and must RAISE under
  `evaluate` / `predict`**; the guard is `matrainer.cli.default_dispatch`
  (`::test_a_taskless_runnable_raises_on_any_other_verb`).
- **`runnable:` sits inside each `!scope:framework=` block**, `default_scopes: [framework=lightning]` picks the
  default, and `model`, `detection_ops`, `num_classes`, `class_names` are TOP-LEVEL siblings
  (`::test_the_default_backend_is_a_block_named_by_default_scopes`,
  `::test_every_declared_framework_resolves_to_a_complete_runnable`).
- **Labels:** torchvision blocks use `label_offset: 1` and count background (`num_classes: 6` on cppe-5); every
  other backend is 0-indexed and its block RESTATES both keys
  (`::test_the_zero_indexed_backends_restate_the_label_convention`).
- **`Framework.registrations` names every registration module a backend needs;** one registration module never
  imports another for its side effect (`::test_every_framework_names_registrations_that_import`).
- **raidar never imports `ultralytics`.** Code that only writes the YOLO format (`YoloSink`) may live here. The
  backend ships as `raidar.ultralytics` in the `raidar-ultralytics` distribution; raidar carries only its
  `FRAMEWORKS` row, imported best-effort, and the example's scope block, wired by dotted path. Code that tolerates
  its absence checks the dotted name `raidar.ultralytics`, never `raidar`. The sweep leaves it out.
- **A dataset-processing example (`DatasetProcessor`) is a `runnable:` without a `task`;**
  `tests/test_examples_load.py` holds only a runnable that has one to the task vocabulary.
- **The sweep:** `examples/sweep/sweep.yaml` is the matrix (nine frameworks, no model dimension) and
  `all_backends.yaml` the overlay adding only tracker blocks; each restates its whole `trackers:` list with
  `!ref:experiment_name` / `!ref:run_name`. The driver is `matrainer sweep` (`tests/test_sweep_config.py`).

### Registrations and discovery

- **`import raidar` registers nothing.** Every registering module gets its own `confluid.configurables` entry point
  in the SAME change (a module, never `module:attr`) (`tests/test_entry_points.py`).
- **A registration module is named for its content**, `<engine|library>_<task>.py`.
- **Every backend runnable is `(detection, trainer, <framework>)`**, so detection has nine trainers in core.
  Evaluate/test/predict are `@entrypoint` markers, never evaluator classes. `framework` is what a class is wired to
  (fastai → `torch`, TensorFlow → `keras`). Wrappers are `role="model"`; there is no `role="loss"`
  (`tests/test_categories.py`).
- **The nine torchvision builders are `register`-ed with `lazy=True`;** Mask/Keypoint R-CNN stay out. `native_batch`
  is not `@configurable` (`tests/test_categories.py`).

### Task pipeline and slots

Pins are in `tests/test_lightning_trainer.py` unless named.

- **`run()` is `run_entrypoint(self, self.task)`**; never a hand-written `{task: method}` dict
  (`::test_entrypoint_markers_cover_every_task_literal_value`).
- **`num_classes` on fit:** concrete model head → explicit → lazy model's pinned kwarg → derived from train
  targets. Injected into a `!lazy:` model only when the builder accepts it; read off the model on eval
  (`::test_initialize_*` there and in `tests/test_detection_evaluator.py`).
- **No `train_metrics` slot;** wiring one raises (`::test_there_is_deliberately_no_train_metrics_slot`).
- **`metrics:` covers every eval split;** `val_metrics` / `test_metrics` merge over it through
  `matrainer.metric_slots.merge_metric_specs`. Defaults are `None` sentinels resolved in
  `_resolve_task_defaults()`; a wired metric is never replaced
  (`::test_metric_slots_default_to_sentinels_resolved_at_initialize`).
- **`_reportable()` drops MAP's `classes` key** (`::test_reportable_metrics_filters_the_classes_bookkeeping_key`).
- **Every slot flowed at run time is `Partial[T]`** (`Mandatory[Partial[T]]` when required), never `Any` or a
  hand-written union (`tests/test_lazy_slots.py`).
- **`trackers` is a constructor param**, `Optional[Union[Partial[Tracker], Iterable[Partial[Tracker]]]]`, stored
  verbatim; there is no `logger:` slot. `metric_names` is declared on every backend too
  (`::test_there_is_no_logger_knob_and_trackers_is_a_ctor_param`).
- **`model` is `Mandatory`;** `trained_model` and `computed_metrics` are outputs that raise before a run
  (`::test_trained_model_output_raises_before_run_returns_after_flow`).

### Batching and the FCOS spec

- **raidar owns no collate.** Torch-family loaders declare `collate_fn=collate_list` and read the batch with
  `native_batch` + `batch_boxes` / `batch_metadata`; the batch keeps the configured `input_key` / `target_key`
  (`test_default_loader_DECLARES_the_list_collate` in the lightning, torch and evaluator tests;
  `tests/test_torch_detection_batching.py`).
- **Spec-engine chains end in `FcosTargets`, which ADDS the dense maps and keeps the `Boxes`**
  (`tests/test_keras_detector.py::TestFcosTargets`). The boxes-outside-the-frame guard lives ONLY in
  `spec.assign_targets` (§4; `tests/test_fcos_spec.py::TestBoxesMustBeInTheFrame`).
- **`fcos/__init__.py` imports nothing.** An implementation's knobs ARE the architecture: no pretrained or variant
  knobs. A new one joins `tests/test_fcos_spec.py::IMPLEMENTATIONS` (§3).
- **Decoding exists once, in `spec.decode_predictions`;** only the loss is per engine.
- **`TensorFlowFcos` never touches `tf.initializers` / `tf.keras` / `tf.losses` / `tf.metrics`**
  (`tests/test_tensorflow_detector.py::test_the_raw_tf_model_reaches_no_keras_initializer`).

### Dataset folders

Pins are in `tests/test_yolo_sink.py` unless named.

- **`YoloSink` is a recordstream `DatasetStorage`:** what a sink writes is its type, and it writes every record into
  a folder `YoloSource` reads back (`::test_the_sink_says_by_its_type_that_it_writes_a_dataset`). It names its
  reader for a host: `read_by` is `raidar.coco_or_yolo_source.CocoOrYoloSource`, which reads either layout.
- **`YoloSink.layout` is the only difference between the Ultralytics folder (`images/<split>`) and RF-DETR's**
  (`<split>/images`, the COCO sidecar at `<split>/_annotations.coco.json`); the default stays `ultralytics`. Keep
  the `rfdetr` layout while raidar allows an RF-DETR under 1.11.2, the first that reads the default one
  (`::test_rfdetr_reads_the_rfdetr_layout_and_the_default_one_from_1_11_2`).
- **`mode`:** `replace` (default) wipes the split; `append` continues it after the last stem and refuses a
  vocabulary that disagrees id for id BEFORE writing; `facts` lists distinct record entries in `data.yaml` (the
  "append mode and facts" block).
- **`planned_changes()` names what `open()` deletes in `replace` mode**, read off the disk with nothing changed, `[]`
  for an `append`; a change to what `open()` deletes changes it in the same commit (`tests/test_yolo_sink_plan.py`).
- **`split_in_name` is the one naming setting** (`train_000000.png`, its label, the COCO `file_name`, the
  `metadata.jsonl` paths); an `append` continues after the last picture so named (the "split_in_name" block).
- **`image_mode: grey` writes ONE channel only for a picture whose three are equal and refuses any other;**
  `data.yaml` keeps `channels: 3`. Pictures are written on `image_threads` threads under the index their record got
  in `write()`, `flush()` drains them before any sidecar, and the files equal a one-thread run's
  (`::TestGreyPictures`, `::TestPicturesWrittenOnThreads`).
- **Instance masks ride `Boxes.extras[recordstream.items.POLYGONS]`** (the contract is `yolo_sink`'s module
  docstring). The sink writes ONE YOLO-seg ring per instance and COCO `segmentation` as the polygons apart; a split holding any ring
  holds NO box line, rewritten at `flush`; nothing goes in `data.yaml`; no key → byte-identical to the box-only
  output (§9; `::TestBoxOnlyRecordsAreUnchanged`, `::TestSeveralPolygonsOfOneInstance`, `::TestOneFormPerSplit`,
  `::TestRfdetrReadsTheFolderAsSegmentation`, `tests/test_yolo_source.py::TestPolygons`).
- **`_bridged_ring` is held vertex for vertex to the walk its docstring describes**, ties included; a faster form
  changes how the distances are gathered, never the walk
  (`::test_the_ring_is_the_walk_its_description_gives_ties_included`). `_jsonable_metadata` never raises
  (`::test_jsonable_metadata_*`).
- **`YoloSource` is the sink's mirror and reads both layouts;** class ids are remapped by NAME to the vocabulary
  given and an unknown name is refused, never renumbered; construction touches no disk. Merging folders is readers +
  `ConcatSource` + the sink in `append` (`examples/merge_yolo.yaml`; `tests/test_yolo_source.py`).
- **A label file is the mark that a picture was looked at:** with lines it reads as the picture's boxes, EMPTY as a
  `target` of no boxes (looked at, nothing there), and a picture WITHOUT one carries no `target` entry at all (not
  labelled yet). The sink writes the same three: a record without `target` is its picture alone, no label file and
  no `label` in its `metadata.jsonl` row. Never give a picture without a label file an empty `target`, never write
  an empty label file for a record without one, and never a type of its own for "nothing here". The annotation
  source graph declares `target` in `optional_records` (§22;
  `::test_a_record_without_a_target_writes_its_picture_and_no_label_file`,
  `tests/test_yolo_source.py::TestAPictureNotLabelled`,
  `tests/test_annotation_source.py::test_a_picture_not_labelled_yet_is_delivered_without_a_target`).
- **`LabelUpdateSink` changes only what a person changed, in every kind of label the folder holds (§23):** a box found
  again in the file keeps its line or its annotation whole, another class changes the class alone, no boxes left is
  an EMPTY label file. Everything is checked as the records come and written in `flush()`, each file whole and moved
  over the old one: a refused record leaves every file as it was. A folder `RelabelLabels` changed is refused. A
  layout a reader learns, the sink learns in the same change, through `data_file` / `split_folders`
  (`tests/test_label_update_sink.py`).
- **`CocoSource` reads its file again once it changed on disk**, so a reader already open says the boxes just written
  (`tests/test_label_update_sink.py::test_a_reader_already_open_reads_the_boxes_written`).
- **`CocoSource` numbers labels by the categories' ORDER sorted by id, never by the ids;** two candidate files are
  refused, naming both. Every reader DECLARES `class_names` (§15; `tests/test_coco_source.py`,
  `tests/test_yolo_source.py::TestTheVocabulary`).
- **`CocoOrYoloSource`:** both label kinds present → `labels` picks; one present → that one. Every folder refusal is
  a `DatasetFolderError`, a `ValueError` — never let a reader's `FileNotFoundError` through. Settings are read on
  every use (§15; `tests/test_coco_or_yolo_source.py`).
- **`RelabelLabels` remaps BY NAME from the original it keeps on the first run** — never a remap of a remap, never a
  dropped or moved line; a YOLO line changes only its class id; a name the map leaves out is refused as
  `RelabelError`, naming file and line; `mode: restore` leaves no `.orig` behind (§16; `tests/test_relabel.py`).
- **The annotation source graph (`raidar/annotaide/`) wraps `CocoOrYoloSource`, the sink graph `LabelUpdateSink`,** its
  contract asking for the picture alone, so another package's sink for its own records is not taken; raidar imports nothing of the
  annotation app, and its workspace checks skip where the app is not installed (§15;
  `tests/test_annotation_source.py`).

### Evaluation

- **`DetectionEvaluation` SCORES records and predicts nothing:** the stream it is given predicts (a `ModelPredict`
  step), so every model is evaluated the same way. It is no backend's evaluator — a backend's `test` task stays its
  own `@entrypoint` (§21).
- **It is a `matrainer.evaluation.Evaluation`, tagged `@configurable(task="detection", role="evaluation")`:** the
  folder `<run>/evaluation/<name>/`, `summary.yaml`'s common part, `records.csv`, the record loop and the
  whole-folder write are matrainer's (its `docs/evaluation.md`); this class keeps only its settings, its scoring and
  its tables. Its IoU is recordstream's `box_iou` (`tests/test_detection_evaluation.py::TestTheFolderItWrites`).
- **Its mAP is COCO's, held to torchmetrics' `MeanAveragePrecision`** (50, 75, 50:95, per class); a change to the
  matching or the accumulation keeps that test green
  (`tests/test_detection_evaluation.py::test_the_map_is_cocos_as_torchmetrics_computes_it`).
- **The outcomes at a confidence use every box scoring at least it:** matched in its own class first (pycocotools'
  matching at `iou_threshold`), then a truth box left over paired with a left-over box of another class
  (misclassified); the rest are missed and false alarms (`tests/test_detection_evaluation.py::TestTheOutcomes`).
- **`outcomes.csv` holds a row per box and STRETCH of confidence** (`from`, `to`) over which its outcome and its pair
  hold, so a reader finds a confusion cell's boxes at any confidence without the evaluation run again; a predicted
  box has no row above its score. A predicted box without a vocabulary is named by the truth's `Boxes.classes`.
- **`records.csv` names each record's file** (the record's `file` entry, unwrapped from a `Label`, blank when it names
  none): an outcome's
  `record` is an id, never a path, and a reader opens a box's record through this table
  (`tests/test_detection_evaluation.py::TestEachRecordsFile`).

### Packaging and release

- **`pip install raidar` installs no framework.** The spec-engine extras name their own engine plus bare `torch`,
  not `raidar[torch]`. Keep `_BACKEND_NAMES` in step with the extras (the smoke test of
  `.github/workflows/release.yml`).
- **`fastcore<2` and `fastprogress<1.1` are upstream breaks**, not hardcoded versions; see `pyproject.toml`.
- **Releases go through the hand-written `release.yml`;** README links are absolute (`tests/test_docs_links.py`);
  the newest CHANGELOG entry is the version (`tests/test_packaging.py`).
- **`--cov-branch` is required on the command line** (a child process would otherwise write statement data the
  combine refuses) (`tests/test_coverage_config.py`).

## Standing user rulings

- `num_classes` unset is read off `checkpoint_path`'s head, and `checkpoint_strict` stays removed.
- `TorchVisionDetectionModel.label_indexing` is a setting; the label shift is never unconditional.
- RF-DETR's checkpoint shapes belong to `RFDETRModel`; matrainer's generic loader is never taught them, and a load
  that matches nothing does not raise there.
- `YoloSink` records mixed picture scales in `facts`, never refuses them.
- A dataset is loaded into the annotation app through the source graph, not through a tool that adds files.
- A picture a person looked at and found nothing in is marked by an EMPTY set (an empty label file, a `target` of no
  boxes); a picture not labelled yet carries no `target`. There is no `NullAnnotation` type.
- Each release raises every workspace floor, core and extras, to the newest release and runs the suite there; a
  dependent's next release raises its `raidar>=` the same way (aisland
  `tests/test_workspace_dependency_specs.py` checks each is satisfiable).

## Working on it

- **After an entry-point change:** `uv pip install -e ./raidar --no-deps` from the workspace root. Run from
  `raidar/`, Python reads the gitignored `raidar.egg-info` before the installed metadata: regenerate it too, or the
  new entry point is invisible there.
- **CI runs `mypy .` here with only its own extras:** list extra-gated imports in `[[tool.mypy.overrides]]`.
- **CI does not install fastai, and mlx runs on Apple silicon only:** those suites skip there; install the extra
  before trusting a change.
- **TF-engine tests skip unless Keras runs on TensorFlow:** `tests/test_on_the_tensorflow_engine.py` runs them in a
  process of their own, so a full run and CI cover them; a new `test_tensorflow_*.py` joins by its name.
  By hand: `pytest tests/test_tensorflow_detector.py`, that file alone.
- **Two runs:** plain `pytest` is the fast one (`-m 'not slow'` in `addopts`), `pytest -m slow` the slow one. The
  lowering is held to a real checkpoint only when `RAIDAR_RFDETR_CHECKPOINT` names one (slow).
- **A new constructor param on `LightningDetector` or `RFDETRModel` stales a consumer's generated detection
  example:** regenerate it in the same change.
