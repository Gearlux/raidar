# Raidar Mandates

Rules only. The reasons are in [`docs/architecture.md`](docs/architecture.md) (cited as §N),
and usage is in the [README](README.md) and the comments of `examples/train_cppe5.yaml`. Root
`AGENTS.md` rules are not repeated here.

## Current state

Object detection on ten backends, all driven by one config: `lightning`, `torch` (a
hand-written loop), `fastai`, `huggingface`, `keras`, `tensorflow`, `jax`, `mlx`, `rfdetr`
(RF-DETR's own loop), and `ultralytics`, which ships in a separate distribution. On PyPI as
pre-release `0.1.0aN` (the version in `pyproject.toml`); the repo is public.

Each runnable `<backend>_detector.py` = task hooks (here) + a matrainer machinery base + its
own full flat `__init__` (§5):

| backends | task hooks | matrainer base |
|---|---|---|
| lightning · torch · fastai | `DetectionTorchHooks` | `LightningRunnable` · `TorchLoopRunnable` · `FastaiRunnable` |
| keras · tensorflow | `DetectionKerasHooks` | `KerasRunnable` · `TensorFlowRunnable` |
| huggingface · jax · mlx | `DetectionBase` | `HuggingFaceRunnable` · `JaxLoopRunnable` · `MlxLoopRunnable` |
| rfdetr | none | none: `RFDETRDetector` drives RF-DETR's loop, plain-function tracking |

Other modules: `detection_base.py` (torch-free); `torch_detection.py` (the torch engine's
registered metrics + `native_batch`, not to be confused with `detection_torch.py`);
`torchvision_detection.py` (builder registrations); the model wrappers `rfdetr.py`,
`huggingface_model.py`, `torchvision_model.py`; `fcos/` (spec, five implementations,
`FcosTargets`); `crop.py` (`RandomCropDetection`, one piece size before a detector's own resize); `cli.py` (the `FRAMEWORKS` table only); `__init__.py` (lazy exports over
`_BACKEND_NAMES`); `detection_evaluation.py` (`DetectionEvaluation`, a detector scored on one set, its tables in
`<run>/evaluation/<set>/`). Examples: `examples/train_cppe5.yaml`, `examples/evaluate_cppe5.yaml`. Sweep:
`examples/sweep/`.

**Who owns what:** recordstream owns records, collate, `batch_boxes`/`batch_metadata`, the
target ops and `DetectionOutput`. matrainer owns the trainer machinery, tracking, metric slots,
the generic checkpoint loader, the CLI factory and the lazy exports. raidar owns the detection
hooks, model wrappers, the FCOS spec, registrations and configs.

## Model packages

- `raidar/graphs/*.model.yaml` are the flow graphs a model package is written from (shipped as package data). The
  graph carries no stage block: matrainer reads `model_input`, `model_output` and `output` off its predict step,
  and the config that writes the package (`examples/package_torchvision.yaml`) adds only what the graph cannot say
  — each stage's frame, the input's type, the feature map — never a step or an entry the predict step already names
  (`tests/test_staged_package.py::test_the_example_declares_the_stages_the_graph_gives`).
- The torchvision detector graph's score cut is a STEP of its own, `cut` (`recordstream.ops.predict.CutScores`),
  after `detect`, whose wrapper answers every box (`score_threshold: 0.0`). Never move the cut back into the
  detector's step: a setting there is part of the space id of everything that step writes, so two cuts would
  give two feature-map spaces that hold the same data. `output` is the stage at `cut`; `model_output` holds
  every box the detector gives (`tests/test_staged_package.py::test_the_feature_maps_space_does_not_depend_on_the_score_cut`,
  `::test_the_score_cut_drops_boxes_from_the_prediction_and_none_from_the_detectors_own_answer`).
- A wrapper whose library resizes the picture inside itself reports that step itself (`last_frames()`, read by
  `ModelPredict(model_frame=)`): `TorchVisionDetectionModel` notes it with a forward hook on the detector's own
  transform — never a re-statement of the library's resize rule (`tests/test_staged_package.py`).
- `TorchVisionDetectionModel`'s eval forward never sets the gradient mode: the caller does (the loops and
  `ModelPredict` turn gradients off, `AnalysisModel.forward` asks for them)
  (`tests/test_staged_package.py::test_the_feature_map_can_be_differentiated_with_respect_to_the_picture`).
- The detector graph's `raw` entry is the `model_output` stage: the wrapper's own answer per picture (`boxes`,
  `scores`, `labels`, on the picture as handed in), `per: detection` because the detector picks its rows. Its scores
  keep their graph; `_decode` never detaches them
  (`tests/test_staged_package.py::test_a_detections_score_can_be_differentiated_with_respect_to_the_picture`).
- The other wrappers answer `last_frames()` from their library's own values too, never from its resize rule (§18):
  `RFDETRModel` off the batch it hands the network (the identity: it resizes nothing), `RFDETRPredictor` off the
  batch RF-DETR's `predict` hands the network (a forward pre-hook; pictures that go in several calls each get their
  own call's step), `HuggingFaceDetectionModel` off what the checkpoint's processor returned (`pixel_values`' size,
  or the valid part of `pixel_mask` when it pads, whose start is the offset). Each is held to a rectangle that must
  land where the step says in the batch the network got (`::test_a_rectangle_lands_in_the_networks_picture_where_the_step_says`
  in `tests/test_rfdetr_predictor.py` and `tests/test_huggingface_model.py`).
- `RFDETRModel`'s eval forward keeps the caller's gradient mode by running the library's own code as it is: the
  batch goes in as `rfdetr.nested(...)` (the network's conversion of a plain batch copies in place and refuses a
  picture that requires a gradient), and `PostProcess.forward` is called through the `__wrapped__` its `no_grad`
  decorator keeps — never its body rebuilt from `_select_topk` and `_gather_and_scale_boxes`, never a gradient mode
  of raidar's. Under `no_grad` the answer is the library's, bit for bit
  (`tests/test_rfdetr.py::TestTheStageApi`). §18.
- `RFDETRPredictor.get_submodule` hands `ModelPredict(taps=)` a module of the library's network. RF-DETR's `predict`
  keeps no gradient (inference mode, numpy arrays out), so a caller that ASKS for one — its gradient mode on AND a
  picture that requires a gradient — is answered from `rfdetr.predict_as_tensors`, the steps the lowering traces,
  under autograd: `boxes`, `scores`, `labels` of each picture's kept rows, never `masks`. Any other call is `predict`
  (gradients on with no picture requiring one included: that caller keeps its masks). `predict_as_tensors` is the ONE
  mirror of `predict`, with two callers; never a second copy, never `predict` un-gated by patching the library's
  object. The gradient path does what `predict` does on every call and the mirror does not: the network on its
  device and in eval mode (a model just built is in training mode — measured: other scores and row counts). Held to
  `predict`'s own answer in the default run, the gradient asked FIRST of a fresh predictor
  (`tests/test_rfdetr_predictor.py::TestAGradientWhenOneIsAsked`, `::TestTheStageApi`). §18.
- `HuggingFaceDetectionModel` called with ONE list of pictures is a detector (`detect`): the checkpoint's processor,
  the model, the processor's `post_process_object_detection`, each picture answered in its own pixels — raidar
  shapes nothing and sets no gradient mode. A float picture is taken as already in 0..1, any other is the
  processor's to rescale. Any other call stays the live model's (a trainer's). The module still imports no torch and
  no transformers; `score_threshold` was appended (`tests/test_huggingface_model.py::TestTheDetectionCall`,
  `::TestTheStageApi`, `::test_importing_the_module_imports_no_framework`). §18.
- `HuggingFaceDetectionModel.num_classes` unset (`0`) is the checkpoint's OWN head, weights included, loaded
  strictly — what a prediction needs, and the 2026-08-31 "read it off the checkpoint" ruling applied here. A count is
  a head of that width: a count the checkpoint lacks builds a NEW, untrained head with no error (that is
  fine-tuning, and the backend always hands a training its count), so a graph that predicts never writes one.
  Never refuse an unset count at the build again (`tests/test_huggingface_model.py::TestTheHeadACheckpointIsLoadedWith`). §19.
- `raidar/graphs/huggingface_detector.model.yaml` is the graph of a Hub checkpoint, written as a package by
  `examples/package_huggingface.yaml`. Its weights slot is `model_name`, filled with the checkpoint's FOLDER
  (`config.json`, the weights, the processor's settings — matrainer holds a weights folder whole), never the
  weights file alone and never a Hub name: the package then runs with no Hub. `num_classes` stays unset there. The
  graph's tap is RT-DETR v2's (`model.decoder_input_proj.2`, 32 px a cell): another family overrides
  `flow.detect.op.taps`. It ends in the `cut` step like the torchvision graph, and pins `device: cpu` (RT-DETR and
  D-FINE fail on Apple's GPU; a device pin is config). A training that keeps its model writes such a folder
  (`<output_dir>/checkpoint-<steps>`, the backend rule below) (`tests/test_huggingface_staged_package.py`). §19.
- `raidar/graphs/rfdetr_detector.model.yaml` is the graph of one of RF-DETR's own checkpoints (`RFDETRPredictor`),
  written as a package by `examples/package_rfdetr.yaml`. Its feature map is the backbone's projection, one cell per
  patch, so the example states the `stride` (16 px for a detection model, 12 px for a `seg-*` one); its feature map
  and a detection's score differentiate with respect to the picture (`tests/test_rfdetr_staged_package.py`).
  It ends in the `cut` step like the torchvision graph, its predictor at `score_threshold: 0.0`
  (`::test_the_score_cut_is_part_of_the_predictions_space_and_of_nothing_before`). A `seg-*` model then builds
  a mask for every detection, all of them in `raw`; a package that cannot afford them sets a floor with
  `flow.detect.op.model.score_threshold`, never by moving the graph's cut back into the predictor's step.

## Backends

- Keep each concrete backend's FULL flat `__init__` (introspection reads it). Extend through
  the hooks; never shadow the inherited machinery (`_build_trainer`, `_live_trackers`,
  `_run_eval`, `_report_epoch_metrics`, `_log_run_context`, `fit`, `_score`; in the keras family
  also `_callbacks`, `_compile`, `initialize`). Machinery changes go into matrainer with every
  consumer updated. (`tests/test_tracking_parity.py`) §5.
- A new backend touches: `raidar/<name>_detector.py`, a `FRAMEWORKS` row, a scope block in the
  example, an entry point, `_BACKEND_NAMES` + an extra + a choice of `[tool.aisland.selection.framework]`,
  `BACKENDS`/`METRIC_BRIDGES` in `tests/test_tracking_parity.py`, and a `sweep.yaml` row. §1.
- A backend gets its own module only when upstream ships a training loop worth driving; it
  drives that loop and adds only a Dataset/DataModule bridge. No adapter layer, no
  `{losses, predictions}` step contract, no per-checkpoint preset classes. §2.
- License decides core admission: permissive (RF-DETR) in core, AGPL (ultralytics) outside.
- Every backend puts its final metrics on the trackers, not only in the sidecar
  (`tests/test_tracking_parity.py::test_every_backend_puts_its_METRICS_on_the_trackers`).
- `TorchDetector` imports no training framework (`tests/test_torch_detector.py::test_it_needs_no_training_framework`).
- `TensorFlowDetector` is a sibling of `KerasDetector` (shared `DetectionKerasHooks`), never a
  subclass, and reaches keras/tf only through `raidar._tensorflow`, which sets
  `KERAS_BACKEND=tensorflow` first. (`tests/test_tensorflow_detector.py`)
- fastai: the recorded `valid_loss` is meaningless under the no-op-loss bridge and is dropped;
  the `device:` knob writes the private `dataloaders._device` on purpose.
- huggingface: no loss slot, `registrations` is `None`, and `transformers` objects stay deferred
  dotted strings (`tests/test_huggingface_detector.py::test_transformers_stays_a_deferred_dotted_target`).
- huggingface: the `Trainer` is handed the checkpoint's image processor (`_processing_class`, the trainer
  machinery's hook), so every folder it saves holds `preprocessor_config.json` and predicts. The backend saves
  NOTHING by itself: a training keeps its model by pinning the `Trainer`'s own saving on `training_arguments`
  (`save_strategy: epoch`, `save_only_model: true`, `save_total_limit: 1`) — never add a `checkpoint_dir` or a
  save of raidar's own for it, and never change the default (`tests/test_huggingface_detector.py::TestWhatATrainingLeavesOnDisk`). §19.
- rfdetr: no `predict` (prediction is `LightningDetector` + `RFDETRModel`, or `RFDETRPredictor` for one of
  RF-DETR's own checkpoint files); the run-name knob is
  `run_name`, never `run`, which would shadow `run()`
  (`tests/test_rfdetr_detector.py::test_run_name_does_not_shadow_run_method`);
  `train_config:` merges verbatim over the floor, `model_config:` is the same pass-through to the model's build-time settings (`group_detr`, …; keys with a parameter of their own are refused: `tests/test_rfdetr_detector.py::test_model_config_refuses_a_key_with_its_own_parameter`); `fit` and the evaluation run inside matrainer's
  `ending_the_run`, which finishes the manifest — as `failed` when the run raises (`tests/test_rfdetr_detector.py::test_a_run_that_raises_still_ends_its_trackers_run`); Stream mode is drift-guarded by the gated
  `::test_stream_train_smoke`.
- rfdetr `weights` on a FIT is where the training starts, at epoch 0: both fit paths hand it to `_build_rfdetr`'s
  `weights_file` (winning over `pretrained`); with `train_config.resume` — which carries a run on — it is refused
  before anything is built (`tests/test_rfdetr_detector.py::test_a_fit_starts_from_the_weights_file_it_is_given`,
  `::test_weights_and_a_resume_together_are_refused`).
- rfdetr stream mode (fit and evaluate): every wired tracker is ADDED to the loggers of RF-DETR's trainer through
  matrainer's `TrackerLogger` (`_log_to_trackers`), after RF-DETR's own, so a training is ONE tracker run; the final
  scores are logged at the trainer's last step, never without a step (a stray point at step 0). Never set RF-DETR's
  `mlflow` knob beside a tracker for this — it opens a second run. Disk mode cannot (RF-DETR's `train()` builds the
  trainer). (`tests/test_rfdetr_detector.py::test_a_stream_fit_sends_every_epochs_values_to_the_trackers_own_run`)
- The RF-DETR variants are ONE table, `raidar.rfdetr._VARIANT_CLASSES`, and the two Literals are
  read off it: `VariantName` (the backend, every entry — the `seg-*` models train from the dataset
  on disk, a box label read as its four-corner polygon, a polygon line as that polygon, or from a stream whose
  targets carry `extras[POLYGONS]`) and the four detection names on
  `RFDETRModel`, which builds box targets and no masks. A new variant is a table row
  (`tests/test_rfdetr.py::TestTheVariantTable`).
- `RFDETRPredictor` predicts only, from RF-DETR's own checkpoint file, and takes NO architecture setting: the variant,
  resolution, `group_detr`, head and class names come from the file (`RFDETR.from_checkpoint`) — never add a
  `variant`/`model_config` knob to it, and never open `RFDETRModel`'s variants to `seg-*` to predict masks (it is the
  lightning backend's training wrapper). Boxes and masks are in the INPUT picture's pixels, a label outside the
  vocabulary (the no-object slot) is dropped, a grey picture is read as three equal channels; the file is read at the
  first prediction. §10. (`tests/test_rfdetr_predictor.py`) The picture's size at the network is the TRAINING's,
  read off the file's `args.square_resize_div_64` (tensor-free, at the build) — never off the loaded model's args,
  which hold the library default, and never a size setting: square at the resolution, or the short side at it with
  the long side scaled, capped at 1 333 and both rounded UP to a block (`input_size`, which the lowering calls too);
  one `predict` call per size. §13. (`tests/test_rfdetr_predictor.py::TestTheTrainingsResize`)
- `RFDETRPredictor.score_mode`: `class` (default) is the library's answer unchanged; `any_class` rewrites the
  `pred_logits` handed to the library's OWN post-processing (one slot per query: its best counted class carrying
  `1 - prod(1 - p)`), so selection, boxes and masks stay the library's — never override `PostProcess` internals or
  copy `predict`'s tail. The no-object slot never counts; an unknown `any_class_excludes` name is refused at the build.
  §11. (`tests/test_rfdetr_predictor.py::TestTheAnyClassRewrite`, `::TestAnyClassScoring`)
- `raidar.lowering` (the `[compile]` extra, entry point `torpaido.lowerings`) lowers `RFDETRPredictor` for the package
  compiler as the library's own inference path, fixed-size (the steps are `rfdetr.predict_as_tensors`, which the
  predictor also runs when a gradient is asked; the lowering hands them the compiler's network and buffers): `interpolate(bilinear, antialias=False)` to the
  predictor's `input_size` (what `predict`'s `F.resize(antialias=False)` is; read at the trace), `(x - means) / stds`, the network, the library's
  `PostProcess._select_topk` and `_gather_and_scale_boxes` on its own outputs, and `keep = score > threshold & label <
  known` in place of the row-dropping cut; `any_class` reuses `_any_class_logits` and `_counted_slots`; a `seg-*`
  model's `pred_masks` leave as the SELECTED rows' logits at the head's resolution (`mask_logits`), gathered as the
  library gathers them — the upsample and the cut at zero are the consumer's. Never copy the library's post-processing
  — call it. The network runs in its TRACEABLE form (`lowering.traceable`, 2026-10-13): the segmentation head's
  `DepthwiseConvBlock` routes its depthwise convolution through a custom autograd Function (cuDNN off in forward and
  backward, a GPU training workaround) that `torch.jit.save` refuses (`Could not export Python function call
  '_DepthwiseConvWithoutCuDNN'`, measured on a real D package); `traceable` binds the same `F.conv2d` on each block in
  place — identical under `no_grad`, how the predictor runs. The batch reaches the network as a `NestedTensor` built
  directly (`rfdetr.nested`, which the lowering imports: the pictures and an all-False mask): the library's `nested_tensor_from_tensor_list`
  copies image by image and a trace bakes that loop's count (measured: `Expected 5 elements in a list but found 3` on
  the next capture's piece count). Pinned against the library's pieces on a stand-in network, and against the
  predictor on a real checkpoint when `RAIDAR_RFDETR_CHECKPOINT` is set (slow).
  (`tests/test_lowering.py`, `::test_the_segmentation_head_s_depthwise_convolution_is_traced_as_a_plain_convolution`,
  `::test_the_batch_reaches_the_network_as_a_nested_tensor_built_without_a_per_image_loop`)
- RF-DETR stream mode reads a record's labels in the SAME read as its picture, never walked ahead or cached, and a
  `seg-*` model gets each instance's mask from `Boxes.extras[POLYGONS]` through RF-DETR's own `ConvertCoco` (a box
  without an outline masked by its rectangle), and its transforms take every argument RF-DETR's own folder loader
  passes them — `scale_jitter` included (default on), the zoom-crop a non-square set turns off. §12, §13.
  (`tests/test_stream_rfdetr_dataset.py::test_a_pictures_labels_come_from_the_read_that_gave_the_picture`,
  `::test_a_seg_model_gets_each_instances_mask_from_its_outline_and_a_box_without_one_is_its_box`,
  `::test_the_scale_jitter_setting_reaches_the_training_transforms_as_on_rfdetrs_own_loader`)
- `RandomCropDetection` (`raidar/crop.py`) cuts in the picture's OWN pixels before RF-DETR's resize: exactly
  `height` x `width` out, boxes clipped and a box under `min_size_px` dropped, outlines clipped exactly, a smaller
  picture padded with its median and never stretched; `random` draws from Python's `random` (seeded per loader
  worker and epoch), never an instance RNG (pickled into every worker it would repeat); `densest` is the piece that
  keeps the most boxes by the cut's own keep rule (then most kept box area, then nearest the middle), searched
  exactly at the places a piece edge meets a box edge — never a sliding grid. Never move the cut into
  RF-DETR's `aug_config` — it runs after the resize and its 1 333 px cap. §12.
  (`tests/test_crop.py`, `tests/test_stream_rfdetr_dataset.py::test_cut_pictures_of_any_height_batch_into_masks_of_one_size`)
- `PieceSource` (`raidar/crop.py`) is a validation set of EVERY piece of every picture: side by side at whole
  multiples of the piece, never overlapping (each pixel in exactly one piece), the piece past an edge padded with the
  median, each piece `RandomCropDetection.cut_at` at its place — never a second cut. It is a SOURCE, indexable with a
  length (a step making several records from one makes a stream iterable-only, and RF-DETR's loader indexes); it never
  merges finds across pieces — a whole-picture score is an inference graph's, outside the loop. §17.
  (`tests/test_crop.py`, the `PieceSource` block)
- `RFDETRDetector(keep_picture_size=True)` skips RF-DETR's resize and NOTHING else: the augmentation RF-DETR routes
  `aug_config` to (`None` its flip, `{}` none, else its Albumentations stack) and its normalization stay
  (`stream_rfdetr_dataset._unresized_transforms`); a second picture size is refused where it is read, naming both and
  the record's `file`; stream mode only (a disk dataset is refused). Never pad or resize there to make sizes agree —
  a crop before it does. (`tests/test_stream_rfdetr_dataset.py::test_a_kept_picture_reaches_the_model_at_its_own_size_where_the_resize_would_change_it`,
  `::test_a_kept_picture_of_another_size_is_refused_naming_both_sizes_and_the_file`,
  `tests/test_rfdetr_detector.py::test_keep_picture_size_is_refused_on_a_disk_dataset`)
  Its prediction twin is `RFDETRPredictor(keep_picture_size=True)`: RF-DETR's OWN `predict` with `shape=` the
  picture's `(H, W)`, one call per picture size, answers in input order — never a resize or post-processing of
  raidar's; `raidar.lowering` skips its resize to the square for it, the network getting the pictures as they are
  (`tests/test_rfdetr_predictor.py::TestKeepPictureSize`,
  `tests/test_lowering.py::test_a_predictor_that_keeps_the_picture_size_runs_the_network_on_the_picture_as_it_is`).
- `RFDETRDetector.mps_low_watermark` is a BODY slot (not a constructor param), handed to
  `matrainer.torch.apply_mps_low_watermark` FIRST in `run()`, before RF-DETR touches the GPU — the same setting
  matrainer's torch trainers carry; never a raidar copy of the helper
  (`tests/test_rfdetr_detector.py::test_mps_low_watermark_is_handed_to_torch_before_the_task`).
- `YoloSink.layout` is the only difference between the Ultralytics folder (`images/<split>`) and
  RF-DETR's (`<split>/images`, the COCO sidecar at `<split>/_annotations.coco.json`); the default
  stays `ultralytics`. RF-DETR reads the default one only from 1.11.2 (it follows `data.yaml`'s split paths), and a
  uv install stops at 1.9.4, so keep the `rfdetr` layout while raidar allows an older RF-DETR.
  (`tests/test_yolo_sink.py::test_rfdetr_reads_the_rfdetr_layout_and_the_default_one_from_1_11_2`)
- `YoloSink.mode`: `replace` (default) wipes the split, `append` continues it after the last stem and
  refuses a vocabulary that disagrees id for id BEFORE writing; `facts` lists distinct record entries
  in `data.yaml` (mixed picture scales are recorded, never refused — user ruling 2026-10-06).
  (`tests/test_yolo_sink.py`, the "append mode and facts" block)
- `YoloSink.planned_changes()` names what `open()` deletes in `replace` mode — the split's picture and label folders
  that exist, each `delete <folder> (<n> files, <size>)` — read off the disk, nothing changed, `[]` for an `append`;
  recordstream's `DatasetProcessor.plan()` lists them. A change to what `open()` deletes changes this in the same
  commit. (`tests/test_yolo_sink_plan.py`)
- `YoloSink.split_in_name` (default off) puts the split before the number in every file name
  (`train_000000.png`, its label, the COCO `file_name`, the `metadata.jsonl` paths); an `append` continues
  after the last picture so named. Never a second naming setting beside it.
  (`tests/test_yolo_sink.py`, the "split_in_name" block)
- `YoloSource` is the sink's mirror and reads both layouts; class ids are remapped by NAME to the
  vocabulary given and an unknown name is refused, never renumbered; construction touches no disk.
  Merging folders is readers + `ConcatSource` + the sink in `append` (`examples/merge_yolo.yaml`).
  (`tests/test_yolo_source.py`)
- `CocoSource` is its COCO twin: the file looked for in `<split>/_annotations.coco.json`, `annotations/<split>.json`,
  then `annotations/instances_<split>*.json` (two of those refused, naming both); labels numbered by the categories'
  ORDER sorted by id, never by the ids (the official 1 … 90 have gaps); a polygon `segmentation` read into
  `extras[POLYGONS]`, a run-length one `[]`. Both readers DECLARE `class_names` (a graph's class list reads it
  without walking a record). (`tests/test_coco_source.py`, `tests/test_yolo_source.py::TestTheVocabulary`) §15.
- `RelabelLabels` (`raidar/relabel.py`) remaps a folder's classes BY NAME from the original it keeps on the first run
  (`labels.orig/` renamed once, `data.orig.yaml` / `<stem>.orig.json` copied once) — every remap starts from it,
  never from the previous remap; a YOLO line changes only its class id (every other character and its place kept: a
  mask numbering instances by line still matches) and is built in `labels.new/` first; a name of the original
  vocabulary the map leaves out (no `"*"`), a class not in `classes` and an id outside the original are refused as
  `RelabelError` (a `DatasetFolderError`), naming the file and line; `mode: restore` leaves no `.orig` behind.
  Never a remap of a remap, never a dropped line. (`tests/test_relabel.py`) §16.
- `CocoOrYoloSource` reads a folder labelled either way: both present → `labels` picks (YOLO by default), one
  present → that one whatever `labels` says. Every folder refusal (empty, unset `$VAR`, missing, a file, a split the
  folder lacks, labels of neither kind) is a `DatasetFolderError` — a `ValueError`, because a host reports only a
  `ValueError` as a wrong setting and lets anything else escape; check a split's folder explicitly, never let the
  reader's `FileNotFoundError` through. Settings are read on every use (the reader cached per settings).
  (`tests/test_coco_or_yolo_source.py`) §15.
- raidar ships the annotation workspace's `detection` SOURCE graph (`raidar/annotation/`, entry point
  `annotaide.templates`): `CocoOrYoloSource` with `image_key: input`, its `classes` the source itself, `app:` asking
  folder/split/labels and `tools: load a COCO or YOLO dataset` (the workspace's tools menu opens its settings).
  raidar imports nothing of annotaide; the workspace checks run where it is installed and skip elsewhere.
  Run from `raidar/`, Python reads the gitignored `raidar.egg-info` before the installed metadata: after an
  entry-point change, regenerate it too or the new entry point is invisible there. (`tests/test_annotation_source.py`) §15.
- Instance masks ride `Boxes.extras[raidar.POLYGONS]`: per box a LIST of non-overlapping polygons
  (≥ 3 `[x, y]` pixel points, first point not repeated), `[]`/`None` meaning the box rectangle; the
  contract is `yolo_sink`'s module docstring. `YoloSink` writes ONE YOLO-seg ring per instance (YOLO-seg
  holds one polygon a line; several are joined by zero-width bridges, each walked once each way) and
  COCO `segmentation` as the polygons apart; a split holding any ring holds NO box line, rewritten at
  `flush` (an `append` too), because Ultralytics refuses a file that mixes the forms; nothing goes
  in `data.yaml`; no key → byte-identical to the box-only output; `YoloSource` reads a ring back as
  `[ring]`. §9. (`tests/test_yolo_sink.py::TestBoxOnlyRecordsAreUnchanged`, `::TestSeveralPolygonsOfOneInstance`,
  `::TestOneFormPerSplit`, `::TestRfdetrReadsTheFolderAsSegmentation`; `tests/test_yolo_source.py::TestPolygons`)
- A dataset-processing example (`DatasetProcessor`) is a `runnable:` without a `task`; `tests/
  test_examples_load.py` holds only a runnable that has one to the task vocabulary.
- Spec engines (keras, tensorflow, jax, mlx) have no `loss:` slot and score with
  `spec.average_precision_50` over `spec.decode_predictions` (`<split>/map_50`, `/precision`,
  `/recall`). jax and mlx `initialize()` call `solidify()` explicitly. jax jits its steps once;
  `MlxFcos` keeps its network in the PUBLIC attribute `net`. (`tests/test_jax_detector.py`,
  `tests/test_mlx_detector.py`)

## Evaluation

- `DetectionEvaluation` SCORES records and predicts nothing: the stream it is given predicts (a `ModelPredict` step),
  so every model is evaluated the same way. It is no backend's evaluator — a backend's `test` task stays its own
  `@entrypoint`. §20.
- It writes `<run>/evaluation/<name>/` whole, built in a hidden folder beside it and moved in place (a reader never
  sees half), and a second evaluation replaces the first. The parameter is `run_folder`, never `run`, which would
  shadow `run()`. (`tests/test_detection_evaluation.py::TestTheFolderItWrites`)
- Its mAP is COCO's, held to torchmetrics' `MeanAveragePrecision` (50, 75, 50:95, per class); a change to the matching
  or the accumulation keeps that test green
  (`tests/test_detection_evaluation.py::test_the_map_is_cocos_as_torchmetrics_computes_it`).
- The outcomes at a confidence use every box scoring at least it: matched in its own class first (pycocotools'
  matching at `iou_threshold`), then a truth box left over paired with a left-over box of another class
  (misclassified); the rest are missed and false alarms.
  (`tests/test_detection_evaluation.py::TestTheOutcomes`)
- `outcomes.csv` holds a row per box and STRETCH of confidence (`from`, `to`) over which its outcome and its pair
  hold, so a reader finds a confusion cell's boxes at any confidence without the evaluation run again; a predicted
  box has no row above its score. A predicted box without a vocabulary is named by the truth's `Boxes.classes`.
- `records.csv` names each record's file (the record's `file` entry, blank when it names none): an outcome's
  `record` is an id, never a path, and a reader opens a box's record through this table
  (`tests/test_detection_evaluation.py::TestEachRecordsFile`).

## Config and CLI

- The backend is a flag: `--framework X` → `--scope framework=X`. No backend subcommand, no
  separate binary. §1.
- `cli.py` is data only. The dispatch through `materialize_runnable`, the flag rewrite and the
  registration-import order are `matrainer.cli`'s; never copy a helper back.
- A runnable with no `task` attribute (the ultralytics trainer) runs under `train` and must
  RAISE under `evaluate`/`predict`. The guard is `matrainer.cli.default_dispatch`
  (`tests/test_cli_frameworks.py::test_a_taskless_runnable_raises_on_any_other_verb`).
- `runnable:` sits inside each `!scope:framework=` block, `default_scopes:
  [framework=lightning]` picks the default, and `model`, `detection_ops`, `num_classes`,
  `class_names` are TOP-LEVEL siblings
  (`::test_the_default_backend_is_a_block_named_by_default_scopes`,
  `::test_every_declared_framework_resolves_to_a_complete_runnable`).
- Labels: torchvision blocks use `label_offset: 1` and count background (`num_classes: 6` on
  cppe-5). Every other backend is 0-indexed (`label_offset: 0`, `num_classes: 5`) and its block
  RESTATES both keys (`::test_the_zero_indexed_backends_restate_the_label_convention`).
- `Framework.registrations` names every registration module a backend needs; one registration
  module never imports another for its side effect
  (`::test_every_framework_names_registrations_that_import`).
- Device pins are config, not code: the torchvision blocks pin cpu (MPS is ~30x slower) and
  huggingface pins `use_cpu: true` (D-FINE cannot run on MPS). Never add a silent device guard
  in library code.

## The ultralytics boundary

- raidar never imports `ultralytics`. Code that only writes the YOLO format (`YoloSink`) may live
  here.
- The backend ships in the `raidar-ultralytics` distribution as `raidar.ultralytics` (the root
  "ships INSIDE another package" rule). raidar carries only its `FRAMEWORKS` row, imported
  best-effort, and the example's scope block, wired by dotted path. Code that tolerates its
  absence checks the dotted name `raidar.ultralytics`, never `raidar`
  (`tests/test_cli_frameworks.py::test_every_framework_names_registrations_that_import`).
  The sweep leaves it out.

## Registrations and discovery

- `import raidar` registers nothing. Every registering module gets its own
  `confluid.configurables` entry point in the SAME change (a module, never `module:attr`), then
  `uv pip install -e ./raidar --no-deps`. (`tests/test_entry_points.py`)
- A registration module is named for its content, `<engine|library>_<task>.py`.
- Every backend runnable is `(detection, trainer, <framework>)`, so detection has nine trainers
  in core. Evaluate/test/predict are `@entrypoint` markers, never evaluator classes. `framework`
  is what a class is wired to (fastai → `torch`, TensorFlow → `keras`). Wrappers are
  `role="model"`; there is no `role="loss"`. (`tests/test_categories.py`)
- The nine torchvision builders are `register`-ed with `lazy=True`; Mask/Keypoint R-CNN stay out.
  `native_batch` is not `@configurable`. (`tests/test_categories.py`)
- A new constructor param on `LightningDetector` or `RFDETRModel` stales navigaitor's
  `examples/detection_train.yaml`: run `python -m navigaitor.scripts.regen_examples` in the same
  change (navigaitor `tests/test_examples_are_fresh.py`).

## Task pipeline

- `run()` is `run_entrypoint(self, self.task)`; never a hand-written `{task: method}` dict
  (`tests/test_lightning_trainer.py::test_entrypoint_markers_cover_every_task_literal_value`).
- `num_classes` on fit: concrete model head → explicit → lazy model's pinned kwarg → derived from
  train targets. Injected into a `!lazy:` model only when the builder accepts it; read off the
  model on eval. (`tests/test_lightning_trainer.py::test_initialize_*`,
  `tests/test_detection_evaluator.py::test_initialize_*`)
- No `train_metrics` slot; wiring one raises
  (`tests/test_lightning_trainer.py::test_there_is_deliberately_no_train_metrics_slot`).
- `metrics:` covers every eval split; `val_metrics`/`test_metrics` merge over it through
  `matrainer.metric_slots.merge_metric_specs`. Defaults are `None` sentinels resolved in
  `_resolve_task_defaults()`; a wired metric is never replaced
  (`::test_metric_slots_default_to_sentinels_resolved_at_initialize`).
- `_reportable()` drops MAP's `classes` key (`::test_reportable_metrics_filters_the_classes_bookkeeping_key`).
- Predictions are `recordstream.DetectionOutput`/`DetectionPredictions`; never a parallel schema.

## Batching

- raidar owns no collate. Torch-family loaders declare `collate_fn=collate_list` and read the
  batch with `native_batch` + `batch_boxes`/`batch_metadata`. No raidar collate, container class
  or key convention; the batch keeps the configured `input_key`/`target_key`.
  (`test_default_loader_DECLARES_the_list_collate` in the lightning, torch and evaluator tests;
  `tests/test_torch_detection_batching.py`)
- Spec-engine chains end in `FcosTargets`, which ADDS the dense maps and keeps the `Boxes`
  (`tests/test_keras_detector.py::TestFcosTargets`). The boxes-outside-the-frame guard lives
  ONLY in `spec.assign_targets`; never copy it into a caller
  (`tests/test_fcos_spec.py::TestBoxesMustBeInTheFrame`). §4.

## Slots and models

- Every slot flowed at run time is `Partial[T]` (`Mandatory[Partial[T]]` when required), never
  `Any` or a hand-written union (`tests/test_lazy_slots.py`).
- `trackers` is a constructor param, `Optional[Union[Partial[Tracker],
  Iterable[Partial[Tracker]]]]`, stored verbatim; there is no `logger:` slot. `metric_names` is
  declared on every backend too.
  (`tests/test_lightning_trainer.py::test_there_is_no_logger_knob_and_trackers_is_a_ctor_param`)
- `model` is `Mandatory`; `trained_model` and `computed_metrics` are outputs that raise before a
  run (`::test_trained_model_output_raises_before_run_returns_after_flow`).
- The native contract: train `forward(images, targets) → loss dict`, eval `forward(images) →
  [{boxes, scores, labels}]`. torchvision detectors conform raw.
- `model_refs` reads stored config only, returns `[]` when nothing external was loaded, and uses
  `hf_model_ref`/`file_model_ref` (`tests/test_model_refs.py`).
- `RFDETRModel` builds, imports `rfdetr` and registers its buffers in `solidify()` only; config
  readers use `_requested_resolution` (`tests/test_rfdetr.py::test_construction_materializes_nothing_and_does_not_import_the_library`).
- `RFDETRModel` sends RF-DETR's own checkpoint files to `rfdetr`'s loader; never teach matrainer
  their shapes (user ruling 2026-09-27, do not re-litigate). §7.
- In both wrappers `num_classes` is optional and, unset, is read off `checkpoint_path`'s head
  (user ruling 2026-08-31, "only use checkpoint_path"). An explicit value wins, a disagreement
  fails the load, and there is no `checkpoint_strict`
  (`TestNumClassesIsBakedIntoTheCheckpoint` in `test_torchvision_model.py` and `test_rfdetr.py`). §6.
- `TorchVisionDetectionModel` is the inference spelling and the raw builders the training one.
  `label_indexing` is a user decision (never make the shift unconditional), an unknown `weights`
  name warns, and the signature is append-only. (`tests/test_torchvision_model.py`) §6.

## FCOS spec and seeding

- `fcos/__init__.py` imports nothing. An implementation's knobs ARE the architecture: no
  pretrained or variant knobs. A new one joins `tests/test_fcos_spec.py::IMPLEMENTATIONS`. §3.
- Decoding exists once, in `spec.decode_predictions`; only the loss is per engine.
- `TensorFlowFcos` never touches `tf.initializers`/`tf.keras`/`tf.losses`/`tf.metrics`
  (`tests/test_tensorflow_detector.py::test_the_raw_tf_model_reaches_no_keras_initializer`).
- Every random draw that shapes the network is seeded BEFORE the build and the RNG is never
  restored: the FCOS `seed`, the torchvision family's `seed` in `DetectionTorchHooks.initialize()`,
  huggingface's `seed`, rfdetr's `train_config.seed`. Fix seeding before comparing devices or
  refactors. Pins and canonical numbers: §8.

## YoloSink

- `_jsonable_metadata` must never raise (`tests/test_yolo_sink.py::test_jsonable_metadata_*`).
- `image_mode: grey` writes ONE channel only for a picture whose three are equal, and refuses any
  other (never reduces colour); `data.yaml` keeps `channels: 3`, what every reader turns it into.
  Pictures are written on `image_threads` threads under the index their record got in `write()`, at most
  `2 × image_threads` waiting; `flush()` drains them before any sidecar. The files equal a one-thread
  run's. (`tests/test_yolo_sink.py::TestGreyPictures`, `::TestPicturesWrittenOnThreads`)
- `_bridged_ring` is held vertex for vertex to the walk its docstring describes, ties included
  (`tests/test_yolo_sink.py::test_the_ring_is_the_walk_its_description_gives_ties_included`); a faster
  form changes how the distances are gathered, never the walk.

## Packaging, release, tests

- `pip install raidar` installs no framework. The spec-engine extras name their own engine plus
  bare `torch`, not `raidar[torch]`. Keep `_BACKEND_NAMES` in step with the extras.
  (`release.yml` smoke test)
- `fastcore<2` and `fastprogress<1.1` are upstream breaks; see `pyproject.toml`.
- Releases: hand-written `release.yml`; each release raises every workspace floor, core and extras, to the newest
  release and runs the suite there, and a dependent's next release raises its `raidar>=` the same way (user choice
  2026-11-26; aisland `tests/test_workspace_dependency_specs.py` checks each is satisfiable); README links are absolute
  (`tests/test_docs_links.py`); the newest CHANGELOG entry is the version (`tests/test_packaging.py`).
- CI runs `mypy .` here with only its own extras: list extra-gated imports in
  `[[tool.mypy.overrides]]`. `--cov-branch` is required (`tests/test_coverage_config.py`).
- CI installs no tensorflow, fastai, jax or mlx, so those suites skip there; install the extra
  before trusting a change. Run the TF behaviour tests alone: `pytest tests/test_tensorflow_detector.py`.

## Sweep

- `examples/sweep/sweep.yaml` is the matrix (nine frameworks, no model dimension) and
  `all_backends.yaml` the overlay adding only tracker blocks; each restates its whole
  `trackers:` list with `!ref:experiment_name`/`!ref:run_name`. The driver is
  `matrainer sweep`. (`tests/test_sweep_config.py`)
