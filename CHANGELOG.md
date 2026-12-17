# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the versioning is
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed
- **A graph can wire a dataset's class names into a step.** `!ref:dataset.class_names` on a `CocoSource`, `YoloSource` or
  `CocoOrYoloSource` is drawn as a wire; before, the graph reported that the dataset has no such output.
- **`KerasFcos` trains with TensorFlow and JAX underneath.** The centerness loss dropped an axis Keras had already
  dropped: *Cannot squeeze axis=-1, because the dimension is not 1*. With torch it ran, and gives the same numbers as
  before.
- **`KerasFcos` trains on a dataset of one class with torch on a Mac**, where Keras's cross-entropy drops the class
  axis: *The size of tensor a (32) must match the size of tensor b (4)*.

### Changed
- **`FcosTargets` is written as a typed function**, as recordstream's algorithms are: it reads the `Boxes` and writes
  `fcos_cls`, `fcos_box` and `fcos_ctr`. Its settings `target_key`, `cls_key`, `box_key` and `ctr_key` are gone: name
  other entries with `keys` (`keys: {fcos_cls: cls}`).
- **The FCOS networks learn at one pace in every framework:** `KerasFcos`, `FlaxFcos` and `TensorFlowFcos` update batch
  norm's running averages by a tenth per step, as `TorchFcos` and `MlxFcos` do, instead of a hundredth
  (`spec.BATCH_NORM_UPDATE`). A short training no longer ends with a network that finds nothing: 100 epochs on 16
  pictures go from a mAP 50 of 0 to 0.49 (JAX), 0.01 to 0.58 (Keras) and 0.28 to 0.58 (TensorFlow). A model trained
  before loads and answers as it did.
- **`spec.decode_predictions` is faster and returns the same boxes:** it skips the candidates that cannot be among the
  `max_detections` best. A crowded map of an untrained network takes 5 ms instead of 35 with 2 classes, 11 ms instead of
  1.4 s with 80.
- **The cut, the flip, the piece source and the outline key are recordstream's:** `raidar.crop`, `raidar.flip`
  and `raidar.POLYGONS` are gone. A config names `recordstream.ops.crop.RandomCropDetection`,
  `recordstream.ops.flip.FlipDetection` and `recordstream.sources.piece.PieceSource`; a producer imports
  `recordstream.items.POLYGONS`. They run as they did.
- **`DetectionEvaluation` is a `matrainer.evaluation.Evaluation`:** the folder, its summary's common part, `records.csv` and the
  whole-folder write are matrainer's, which owns the format; the folder written is unchanged. A record's `file` wrapped in a `Label` is now listed in `records.csv`; it was blank. It is now tagged `task="detection", role="evaluation"` like the other tasks' evaluations, and `FILES`, `RECALL_BY_FILE`, `EVALUATION_DIR` and `box_iou` are gone: a reader finds a table by its key in the summary's `files`, and the IoU is recordstream's.

- **A torch detector trains on a YOLO or COCO folder read by its source.** `YoloSource` and `CocoSource` read boxes as
  numpy, which the validation score refused (*Expected all boxes in `target` to be of type Tensor*); `native_batch` now
  hands them on as tensors, on the pictures' device.
- **A picture of a dataset folder is named by its file:** a record of `YoloSource`, `CocoSource` and `CocoOrYoloSource`
  had its place in the folder as its id (`…?split=train#2`), so a picture added or taken away gave the ones after it
  another picture's id. The id is now the picture's path (`$DATA_ROOT#…/train/images/a.png` under a named root).

### Added
- **The wheel on PyPI tells a coding agent how to use raidar.** It carries the README and the docs pages as an agent
  skill, at `raidar/.agents/skills/raidar/` in the installed package.
- **The Keras, TensorFlow, JAX and MLX detectors log their mAP after every epoch:** `val/map_50`, `val/precision` and
  `val/recall` reach the trackers and the history, so a run shows how the detection improves, and a Keras
  `ModelCheckpoint` can watch `val_map_50`. Before, they were worked out once after the training and written only to the
  metrics sidecar.
- **A JAX or MLX training keeps its model** — `JaxDetector` and `MlxDetector` write
  `model.safetensors` into their `checkpoint_dir` after the last epoch, and `FlaxFcos` and `MlxFcos` read it back
  through `checkpoint_path`. `raidar[jax]` installs `safetensors`.
- **An RF-DETR run over streams fits in one folder.** With a `CsvTracker` whose folder is the `output_dir`, the tracker
  alone writes `metrics.csv` there, beside the checkpoints; before, RF-DETR's own CSV logger wrote the same file.
- **Boxes drawn in the annotation workspace are saved into the dataset's own label files.** *update* writes the boxes
  of every picture changed into its YOLO `.txt` and into the folder's COCO file, whichever are there, in place
  (`raidar.label_update_sink.LabelUpdateSink`); a box not touched keeps its line, its outline included.
- **`YoloSink` says what reads its folder back:** `YoloSink.read_by` is
  `raidar.coco_or_yolo_source.CocoOrYoloSource` (recordstream's `DatasetStorage.read_by`), so a host handed a
  folder it wrote knows how to read it without asking.
- **A run names the YOLO folder it read.** `YoloSource.dataset_uri` is `file://<folder>?split=<split>`, so a
  run's manifest lists it; `RFDETRDetector` records its `data` folder there too in disk mode, and keeps its
  manifest in `output_dir` when no tracker is wired.
- **Evaluating a detector writes its tables beside the run** — `raidar.detection_evaluation.DetectionEvaluation`, a
  runnable, scores a stream whose last step predicts (`ModelPredict`) and writes `<run>/evaluation/<set>/`: COCO mAP,
  precision, recall and F1 at every confidence with the optimal one, per class correct, misclassified, missed and false
  alarms, the confusion with background, every box's outcome over each stretch of confidence it holds (`from`,
  `to`), the median time per record and the device. A predicted box whose model names no classes is named by the
  truth's. With `recall_by` (a value every truth box carries, its SNR) the recall is also written per band of it
  (`recall_by.csv`, the bands `recall_edges`), and each truth box lists its value and band in `outcomes.csv`. The
  summary's `picture` is the median size of the pictures the truth lies on (`Boxes.canvas`). `records.csv` names the
  file each record was read from (its `file` entry, the setting `file`), so a reader opens a box's record.
  `examples/evaluate_cppe5.yaml` evaluates the cppe-5 RF-DETR run: `recordstream run examples/evaluate_cppe5.yaml`.
- **An RF-DETR training starts from a checkpoint file at epoch 0** — `RFDETRDetector(weights=…)` on a fit builds the
  model from that file (RF-DETR's `pretrain_weights` route, winning over `pretrained`), with a fresh optimizer,
  learning rate and epoch count. Until now a fit ignored `weights` and started from the published weights.
  `weights` with `train_config.resume` (which carries a run on) is refused.

### Changed
- **The annotation workspace's source graph is `raidar.annotaide`**, the module named after the app that reads it
  (its `annotaide.templates` entry point): `from raidar.annotaide import templates`. An editable install is made
  again (`aisland setup`) so the entry point names it.
- **A picture without a label file is not labelled, and reads without a `target`.** `YoloSource` gave such a
  picture a `target` of no boxes, the same as a picture whose label file is empty, so "nobody looked yet" and
  "looked, nothing there" could not be told apart. Now a label file is the mark: with lines it is the picture's
  boxes, empty it is a `target` of no boxes, and without one the record carries no `target` entry. `YoloSink`
  writes the same three: a record without `target` is its picture alone — no label file, no `label` in its
  `metadata.jsonl` row — where it wrote an empty label file before. The annotation source graph declares
  `optional_records: {target: Boxes}`, so a folder being annotated lists its pictures not labelled yet. A reader
  that needs a `target` on every record keeps the labelled ones with recordstream's
  `FilterSource {key: target, drop_missing: true}`.
- **The torchvision detector package cuts by score in a step of its own** — `raidar/graphs/torchvision_detector.model.yaml`
  ends in a `cut` step (`recordstream.ops.predict.CutScores`, threshold 0.5) and its detector answers every box.
  The cut is set with `flow.cut.op.threshold` (it was `flow.detect.op.model.score_threshold`). The prediction
  is the same boxes at the same cut; the feature map and the detector's own answer (`model_output`, now every
  box the detector gives) no longer depend on it, so their data stays comparable across cuts.
- `TorchVisionDetectionModel` in eval mode no longer turns gradients off itself: the caller's mode decides. Every
  loop and `ModelPredict` turn them off; `AnalysisModel.forward` asks for them, so a feature map can be
  differentiated with respect to the picture.
- `RFDETRModel` in eval mode keeps the caller's gradient mode too: a detection's score, or a module inside the
  network, can be differentiated with respect to the picture. A picture that requires a gradient used to raise
  inside RF-DETR (`A view was created in no_grad mode and is being modified inplace`), and the scores came back
  without a graph. Without gradients the answer is unchanged, bit for bit.
- `HuggingFaceDetectionModel` with `num_classes` unset builds the checkpoint's OWN head, weights included, where
  it used to refuse to build (`num_classes must be >= 1`): what a prediction from a trained checkpoint needs. A
  count still builds a head of that width, and a training still gets its count from the backend.
- `HuggingFaceDetectionModel` called with one list of pictures answers each picture's detections (see Added); it
  used to hand the list to the transformers model, which refused it. A call with the model's inputs by name is
  unchanged.
- **`YoloSink` says by its type that it writes a dataset**: it is a recordstream `DatasetStorage`
  (`recordstream.storage.base`), so a program offering the sinks that write a dataset finds it. raidar requires
  recordstream 0.1.0a5 (was `>=0.1.0a4`), in the core and in every extra.

### Added
- **A Hub training's saved model predicts** — the huggingface backend hands its `Trainer` the checkpoint's image
  processor, so a folder the `Trainer` saves holds `preprocessor_config.json` beside the model. A training keeps
  its model by pinning `save_strategy: epoch`, `save_only_model: true` and `save_total_limit: 1` on
  `training_arguments`; the folder it writes (`<output_dir>/checkpoint-<steps>`) predicts as a `model_name` and
  packages with `examples/package_huggingface.yaml`. Such a folder used to fail with `Can't load image
  processor`. The default is unchanged: nothing is saved.
- **A Hub checkpoint as a model package with stages** — `raidar/graphs/huggingface_detector.model.yaml` runs
  `HuggingFaceDetectionModel` on one record and writes, beside its boxes, a feature map of the network and the
  frame the checkpoint's processor put the picture in; `examples/package_huggingface.yaml` writes it as a package
  with the stages `model_input`, `feature_map`, `model_output` and `output`. The package holds the checkpoint's
  FOLDER (its settings, its weights, its processor's settings), so it runs with no Hub and no network, and its
  feature map and a detection's score differentiate with respect to the picture.
- **A Hub checkpoint as a detector** — `HuggingFaceDetectionModel([pictures])` (`detect`) answers
  `[{boxes, scores, labels}]` in each picture's own pixels: the checkpoint's image processor shapes the batch, the
  model runs, the processor decodes. `score_threshold` (default 0.5) is its cut. With `eval()`, `to()` and
  `get_submodule()` it is a model a prediction step (`recordstream.ops.predict.ModelPredict`) runs, and a score or a
  module inside it can be differentiated with respect to the picture.
- **RF-DETR's own checkpoint as a model package with stages** — `raidar/graphs/rfdetr_detector.model.yaml` runs
  `RFDETRPredictor` on one record and writes, beside its boxes, the backbone's projected feature map and the frame
  the network saw the picture in; `examples/package_rfdetr.yaml` writes it as a package with the stages
  `model_input`, `feature_map`, `model_output` and `output`. The graph ends in a `cut` step
  (`recordstream.ops.predict.CutScores`, threshold 0.5, set with `flow.cut.op.threshold`) and its predictor
  answers every detection, so the feature map and the predictor's own answer do not depend on the cut. A `seg-*`
  model then builds a mask for every detection; `flow.detect.op.model.score_threshold` is a floor for it.
- **A gradient through `RFDETRPredictor`** — with the caller's gradient mode on and a picture that requires a
  gradient, the predictor answers `boxes`, `scores` and `labels` with their graph, so a detection's score or a
  module inside the network can be differentiated with respect to the picture, for any checkpoint it loads (a
  `seg-*` model, any `group_detr`). The numbers are `predict`'s own: the answer comes from
  `raidar.rfdetr.predict_as_tensors`, `predict`'s steps as torch, which the package compiler's lowering runs too.
  A prediction is unchanged, and so is a call that only left gradients on.
- `last_frames()` on `RFDETRModel`, `RFDETRPredictor` and `HuggingFaceDetectionModel` — per picture of the last
  call, the step from the picture as handed in to the one the network saw, read from what the library did.
- `RFDETRPredictor.get_submodule(path)` — a module of RF-DETR's network, so a prediction step can write its output
  beside the prediction (`ModelPredict(taps=)`).
- **A detection's score can be explained** — the detector graph writes the detector's own answer under `raw`, the
  `model_output` stage of the package `examples/package_torchvision.yaml` writes. Its scores keep their gradient graph
  (`matrainer.model_stages.AnalysisModel.forward`), so one detection's score can be differentiated with respect to
  the picture.
- **A torchvision detector as a model package with stages** — `raidar/graphs/torchvision_detector.model.yaml` runs
  the detector on one record and writes, beside its boxes, the backbone's last feature map and the frame the network
  saw the picture in; `examples/package_torchvision.yaml` writes it as a package with the stages `model_input`,
  `feature_map`, `model_output` and `output`, naming only what the graph does not say (the frames, the input's
  type, the feature map). `matrainer.model_stages.PoolBoxes` then gives each labelled box a feature vector.
- `TorchVisionDetectionModel.last_frames()` — per picture of the last forward, the step from the picture as handed
  in to the one the detector's own resize gave its network.

## [0.1.0a2] — 2026-11-27

### Added
- **`YoloSink` says what a run deletes** — `planned_changes()`: in `replace` mode, the split's picture folder and
  label folder with their file count and size, when they are there. A plan of the run (`recordstream run --dry_run`)
  lists them before anything is deleted.
- **`YoloSink.split_in_name`** — `true` names every file after its split (`train_000000.png`, `val_000000.png`), so
  two splits of one folder never hold a picture of the same name; off by default (`README.md`).
- **`RandomCropDetection` placement `densest`** — the piece that keeps the most boxes, the same one every call: for a
  dataset of smaller pictures, one piece a picture. Pieces keeping as many boxes are told apart by the box area they
  keep, then by how near the picture's middle they start; a picture without boxes gets the middle piece (`README.md`).
- **`raidar.crop.PieceSource`** — a validation set of every piece of every picture, side by side (no overlap, the
  piece past an edge padded with the median), each piece cut as `RandomCropDetection` cuts it; indexable, so RF-DETR's
  loader reads it. `RandomCropDetection.cut_at(record, top, left)` is the cut both make (`README.md`).
- **The wheel ships the example configs** (`examples/*.yaml`) under `share/raidar/examples/`, where
  `pkg://raidar/examples/<file>.yaml` names them from any install.
- **`raidar.relabel.RelabelLabels`** remaps a YOLO or COCO dataset folder's classes by name, many to one, always from
  the original labels the first remap keeps (`labels.orig/`, `data.orig.yaml`, `<stem>.orig.json`; each remapped
  COCO annotation names its `original_label`); `mode: restore` puts the folder back byte for byte
  (`docs/relabel.md`, `examples/relabel.yaml`).
- **`raidar.CocoSource`** reads one split of a COCO dataset folder as detection records — the COCO file in
  `<split>/_annotations.coco.json`, `annotations/<split>.json` or the official `annotations/instances_<split>*.json`,
  classes numbered by the categories' order, polygon segmentations as `extras["polygons"]` (`README.md`).
- **`raidar.CocoOrYoloSource`** reads a dataset folder labelled either way: `labels: yolo | coco` picks when the
  folder holds both; a wrong folder or a split it lacks is a `DatasetFolderError` (a `ValueError`).
- **`YoloSource.class_names`** — the folder's class list in label order, declared on the source.
- **The annotation workspace's detection source**: in a detection workspace, *tools ▾ → load a COCO or YOLO
  dataset…* opens a folder, split and labels setting, and the list shows that split with its boxes and classes.
- **`RFDETRDetector.mps_low_watermark`** — on Apple's GPU, torch gives its cached memory back above that share of the
  GPU's working set (`PYTORCH_MPS_LOW_WATERMARK_RATIO`, set before the model is built); settable in a config or on
  the command line (`runnable.mps_low_watermark=0.5`). Unset leaves torch's default.
- **`RFDETRDetector(keep_picture_size=True)`** hands every picture to the model at its own size in stream mode —
  RF-DETR's resize (a square, or a long side capped at 1333 px) skipped, its augmentation and normalization kept;
  every picture must be one size, a second size refused naming both (`README.md`).
- **`RFDETRPredictor(keep_picture_size=True)`** predicts each picture at its own size (RF-DETR's `predict` told the
  picture's shape), as a model trained with `keep_picture_size` saw them; its lowering for the package compiler
  skips the resize to the square the same way.
- **`raidar.crop.RandomCropDetection`** cuts a picture to one `height` x `width` piece with its boxes and mask
  outlines, before a detector's own resize: `placement: random` (a new piece each epoch) or `centre`; a smaller
  picture is padded with its median, a box cut under `min_size_px` dropped. Pictures of any height then train an
  RF-DETR seg model, whose batch needs every picture one size (`README.md`).
- **RF-DETR stream mode trains `seg-*` models**: each instance's mask from its target's `extras["polygons"]`, a
  box without one masked by its rectangle; a picture's labels are read with the picture, per item.
- **`raidar.RFDETRPredictor`** predicts from one of RF-DETR's own checkpoint files, the model rebuilt
  from what the file records (variant, resolution, query groups, head, class names): boxes, scores and
  labels in the input picture's pixels, and each instance's mask for a `seg-*` checkpoint. A model trained keeping its pictures' aspect
  (`square_resize_div_64: false`, read off the file's `args`) is shown each picture at that aspect — the short side
  at its resolution — and `input_size(height, width)` says the size.
- **RF-DETR stream mode passes `train_config`'s `scale_jitter`** to RF-DETR's transforms, as RF-DETR's own folder
  loader does: off, pictures that keep a non-square aspect train a `seg-*` model in batches.
- **`RFDETRPredictor(score_mode="any_class")`** keeps one detection per query, scored by the chance that any of
  its classes is right (`1 - prod(1 - p)`) and named by its best class — a query torn between classes is found
  where a per-class cut drops it. `any_class_excludes` leaves named classes out of the score. `score_mode="class"`,
  the default, is RF-DETR's own scoring.
- **`YoloSink(image_mode="grey")`** writes a grey picture (three equal channels) as one channel — 2.2x
  faster to encode and a third smaller; every reader turns it back into the same three channels, and a
  picture whose channels differ is refused.
- **`YoloSink(image_threads=4)`** encodes and writes the pictures on threads, each under its record's
  index — the same files as one thread writes.
- **Instance masks through `YoloSink`.** A record's `Boxes` target may carry each instance's
  polygons in `extras["polygons"]` (`raidar.POLYGONS` names the key; per box a list of non-overlapping
  polygons of `[x, y]` pixel points, `[]` for a box with no mask of its own). The sink writes the
  YOLO-seg line `class x1 y1 x2 y2 ...` — one ring per instance, several polygons joined by
  zero-width bridges — and the COCO sidecar's `segmentation` (the polygons apart) and `area` (their
  shoelace sum); a split holding any ring holds no box line. `raidar.YoloSource` reads a ring back
  as the instance's polygon, so a merge keeps the masks. RF-DETR's own YOLO reader yields the masks
  and its COCO reader decodes the sidecar. Records without the key are written as before.
- **`YoloSink(mode="append")`** continues a split after its last record — the index, `metadata.jsonl`
  and the COCO sidecar grow; a vocabulary that disagrees id for id is refused before anything is
  written. `replace`, the default, wipes the split first as before.
- **`YoloSink(facts=[...])`** lists the distinct values of the named record entries in `data.yaml`
  (a picture's scale: a folder of mixed scales is recorded, never refused).
- **`raidar.YoloSource`** reads one split of a YOLO folder back as records — either layout, the
  labels scaled by the picture, the `metadata.jsonl` row re-attached, class ids remapped by name to a
  vocabulary — and `examples/merge_yolo.yaml` merges folders with it (readers → the sink in `append`).
- **`YoloSink(layout="rfdetr")`** writes the folder RF-DETR's own reader accepts — `<split>/images`,
  `<split>/labels`, the COCO sidecar at `<split>/_annotations.coco.json` — beside the default
  Ultralytics layout (`images/<split>`), which is unchanged.
- **The segmentation variants** `seg-nano` / `seg-small` / `seg-medium` / `seg-large` / `seg-xlarge`
  on the `rfdetr` backend (`RFDETRDetector`): RF-DETR's instance-segmentation models, trained from a
  box dataset on disk (`dataset_file: yolo`, a box label read as its four-corner polygon). One table,
  `raidar.rfdetr._VARIANT_CLASSES`, names every variant; `RFDETRModel` keeps the four detectors.

### Changed
- **raidar requires the newest workspace releases** — confluid 0.5.0 (was `>=0.3.1`), liquifai 0.4.0 (was
  `>=0.3.0`), loggair 0.3.0 (was `>=0.2.0`), recordstream 0.1.0a4 (was `>=0.1.0a2`) and matrainer 0.1.0a3 (was
  `>=0.1.0a1` in the extras), in the core and in every extra, and the `[compile]` extra's torpaido 0.1.0a1 (`>=0.1.0a1`,
  was unversioned, before torpaido was on PyPI); the suite is tested against them.
- **RF-DETR 1.11.2 and later read `YoloSink`'s default layout too**: they follow the split paths `data.yaml` names.
  The `rfdetr` layout is unchanged. It is still what an older RF-DETR needs, and a uv install gets RF-DETR 1.9.4
  (`README.md`).
- **An RF-DETR run over streams logs every epoch to its trackers.** Each wired tracker is added to the loggers of
  RF-DETR's trainer, so the losses and mAP per epoch land in the same tracker run as the config, the log file and
  the final scores (one MLflow run, no `mlflow: true` in `train_config`). A run over a dataset folder (`data:`) is
  unchanged (`README.md`).
- **The licence is now the PolyForm Noncommercial License 1.0.0** (`LICENSE`, `pyproject.toml`): free for personal, academic and other noncommercial use; commercial use needs a separate licence from the author. It was MIT; the versions released under MIT keep that licence.
- `--framework ultralytics` loads the separate Ultralytics package as the `raidar.ultralytics`
  subpackage, and `examples/train_cppe5.yaml` names its trainer
  `raidar.ultralytics.ultralytics_trainer.UltralyticsTrainer`.

### Fixed
- **An RF-DETR run that raises ends its trackers' run** — as `failed`, or `interrupted` for a Ctrl-C, with the log
  file uploaded; it was left running on the tracker for ever. The error is raised as before.

## [0.1.0a1] — 2026-09-28

First public pre-release. The surface it ships:

### Backends
- **Nine training engines over one config**, each a runnable class behind its own extra:
  `LightningDetector` (`[lightning]`, the reference), `TorchDetector` (`[torch]`, a
  hand-written loop), `FastaiDetector` (`[fastai]`), `HuggingFaceDetector` (`[huggingface]`,
  `transformers.Trainer`), `KerasDetector` (`[keras]`), `TensorFlowDetector` (`[tensorflow]`),
  `JaxDetector` (`[jax]`), `MlxDetector` (`[mlx]`, Apple silicon) and `RFDETRDetector`
  (`[rfdetr]`, RF-DETR's own training recipe). Each runnable dispatches on `task`: `fit` /
  `evaluate` / `test` / `predict`.
- **Backend-free core:** `import raidar` loads no ML framework. Touching a backend that is not
  installed raises an `ImportError` naming the extra to install.

### Models
- The torchvision detectors (Faster R-CNN, RetinaNet, FCOS, SSD) used as-is, plus
  `TorchVisionDetectionModel` — the same zoo behind one configured wrapper for inference from a
  trained checkpoint.
- `RFDETRModel` (the RF-DETR family as a torchvision-style module) and
  `HuggingFaceDetectionModel` (any Hub object-detection checkpoint by name).
- The `raidar.fcos` package: one small FCOS spec with five native implementations
  (`TorchFcos`, `KerasFcos`, `TensorFlowFcos`, `FlaxFcos`, `MlxFcos`), for comparing engines on
  one network.

### Data, metrics and results
- COCO-style detection metrics (mAP) with per-split additions and a detection confusion matrix.
- `YoloSink` writes a dataset in the on-disk YOLO layout.
- RF-DETR trains either from a dataset directory or straight from a record stream in memory.

### Command line
- `raidar train | evaluate | predict <config.yaml> [--framework <name>]` and `raidar frameworks`;
  the same config also runs under `recordstream run`.
