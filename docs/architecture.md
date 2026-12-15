# Architecture decisions

Short decision records — **Context → Decision → Consequences → Example → What you may change** —
for the mechanisms whose existence or shape is not obvious from their names and the user docs.
Agent-facing rules live in `AGENTS.md`; this file is the human-readable rationale, and the two
cross-link but never duplicate.

---

## 1. The training backend is a config dimension, not a CLI surface

**Context.** Detection has more than one legitimate training loop: the generic Lightning path, RF-DETR's own recipe
(its EMA, COCO-mAP and LR schedule are part of what the model is), the AGPL ultralytics loop in the ultralytics
sibling package. With a surface per loop — one command, one separate binary rooted at another YAML key, the
sibling's own CLI — "the same experiment on another backend" meant another command, another config shape and
another tracking story.

**Decision.**

- One CLI of three verbs. The backend is a `!scope:framework=<name>` block in ONE config, picked by
  `--framework <name>`, which is rewritten to `--scope framework=<name>` so the flag means one thing whether or not
  the config declares the dimension.
- The `FRAMEWORKS` table in `cli.py` is the whole registry: name → description + a best-effort registrations import.
  The CLI around it is matrainer's factory (its `docs/architecture.md` record 10, which also holds the reason for a
  flag instead of a subcommand).
- Each backend is one merged train/evaluate runnable that dispatches on a `task` knob through its `@entrypoint`
  markers.

**Consequences.** One config trains on every installed backend, and the difference between backends is readable in
the config. A mistyped backend raises, listing the declared ones. The cost: a scope block replaces a key wholesale,
so every framework-specific key stays a top-level sibling, and a semantic difference between backends — the label
convention — is restated per block, never inherited. `tests/test_cli_frameworks.py` pins both.

**Example.**

```yaml
default_scopes: [framework=lightning]            # what a bare `raidar train cfg.yaml` picks
detection_ops:                                   # the torchvision-family defaults every block inherits
  - !class:recordstream.ops.target.CocoToTorchVisionDetection { label_offset: 1 }
num_classes: 6

lightning: !scope:framework=lightning            # the default, a block like every other
  runnable: !class:raidar.LightningDetector

rfdetr: !scope:framework=rfdetr                  # `raidar train cfg.yaml --framework rfdetr`
  runnable: !class:raidar.RFDETRDetector { variant: nano }
  detection_ops:
    - !class:recordstream.ops.target.CocoToTorchVisionDetection { label_offset: 0 }
  num_classes: 5
```

**What you may change.** Add a backend: the list of what it touches is the `AGENTS.md` rule "A new backend
touches". Not: a per-backend binary or subcommand, or a framework-specific key nested inside `runnable:`.

## 2. A backend earns its module by the LOOP upstream ships

**Context.** RF-DETR and the Hugging Face detectors both arrive with strong upstream opinions, and each could be "a
model the Lightning path drives" or "a backend of its own". Wrapping the Hugging Face detectors into the
torchvision-native forward contract (preset classes with variant tables, resize and decode inside the wrapper) and
training them under Lightning duplicated, badly, what `transformers.Trainer` already does.

**Decision.** The criterion is whether upstream ships a TRAINING LOOP worth driving.

- RF-DETR ships `RFDETRModelModule` + `build_trainer` (EMA, the COCO-mAP callback, best-checkpoint saving, the LR
  schedule). Reproducing its published results means running ITS loop, so `RFDETRDetector` wraps that loop.
- `transformers` ships `Trainer` (accelerate placement, the collator protocol, the eval loop), so
  `HuggingFaceDetector` drives it over ONE generic wrapper, `HuggingFaceDetectionModel`: a `model_name` string
  reaches any Hub object-detection checkpoint, and the checkpoint's own image processor shapes the batch.
- There is no per-checkpoint preset class: it would be a variant table restating what the Hub already indexes.
- `RFDETRModel` is the native-contract model: the bare LWDETR network, for OUR loop over RF-DETR's architecture.

**Consequences.**

- Detection is a multi-trainer task: `(detection, trainer)` resolves to many classes, and a discovery service must
  not assume one trainer per task.
- Neither backend has a loss slot: the loss lives inside the upstream model, and a slot would accept a wired value
  that never fires.
- Tracking follows who owns the loop. The Lightning backend's trackers are its metric sinks. The huggingface
  backend's curves are the `Trainer`'s own log, replayed to the trackers by matrainer's base after the fit. An
  RF-DETR run from a folder gets the run record and the final scores; its curves stay with RF-DETR's own reporting,
  because RF-DETR's `train()` builds the trainer.
- An RF-DETR run over streams is ONE tracker run: raidar builds that trainer, so each tracker is added to its
  loggers (matrainer's `TrackerLogger`). RF-DETR's own `mlflow` knob is not used: it opens a second run and reads
  its server from the environment alone. With it, one training was two MLflow runs, the curves in one and the
  machine's load in the other.

**Example.**

```yaml
# The SAME checkpoint family, both loops:
runnable: !class:raidar.HuggingFaceDetector          # transformers.Trainer — --framework huggingface
model: !lazy:raidar.HuggingFaceDetectionModel { model_name: ustc-community/dfine-small-coco }

runnable: !class:raidar.RFDETRDetector { epochs: 50 } # RF-DETR's own loop — --framework rfdetr
```

**What you may change.** Apply the criterion to the next arrival: an upstream loop worth driving → a
`<framework>_detector.py` runnable + a `FRAMEWORKS` row; loss inside `forward` and NO upstream loop → a
native-contract model wrapper under the torch-family backends. Not: per-checkpoint preset classes, a model wrapper
with its own trainer, a merged runnable split back into trainer and evaluator classes, RF-DETR's `mlflow` knob
beside a tracker.

## 3. The shared FCOS spec is a package, apart from the zoo wrappers

**Context.** Every detection zoo raidar wraps — torchvision, RF-DETR, `transformers` — is torch-only. A
cross-framework comparison built on zoos would compare different networks on different engines and say nothing
about the engines, and the keras, tensorflow, jax and mlx backends would have no detection model at all.

**Decision.** `raidar/fcos/` holds one small network, specified once and implemented per engine.

- `spec.py` owns the constants, DERIVES `trainable_parameter_count` (110,234 for 5 classes, the claim every
  implementation is tested against, custom widths included) and ships the numpy reference algorithms: FCOS
  center-sampling assignment, dense decode + NMS, AP50 / precision / recall.
- The transforms (sigmoid, exp) live in the decode in exactly ONE place, so every engine decodes identically. Only
  the LOSS is per engine, because it must be differentiable.
- `fcos_ctr_loss` takes the centerness map with or without its last axis of 1: `compile()` drops it before it calls
  the loss, the TensorFlow loop does not, and torch lets a second drop pass in silence where TensorFlow and JAX
  refuse it. The Keras fit is tested on all three
  (`tests/test_keras_detector.py::test_it_trains_on_the_engines_this_process_is_not_bound_to`).
- `spec.BATCH_NORM_UPDATE` is the share of a batch that goes into batch norm's running averages, passed by every
  implementation: the engines' own defaults differ tenfold, and the slower one scores a short training on averages
  still near their start (`tests/test_fcos_spec.py::test_batch_norm_averages_at_the_specs_pace_in_every_implementation`).
- Five implementations, each its own framework's model type: `TorchFcos` (all three torch-family backends),
  `KerasFcos`, `TensorFlowFcos` (raw `tf.nn`), `FlaxFcos`, `MlxFcos`. Each is checked against the derivation, not
  against whichever was written first.

**Consequences.** The comparison means something: on one cppe-5 run the five final losses landed within a factor of
about 1.2 of each other. The spec needs a FIXED input size (dense targets need one grid), so its configs carry the
joint image + boxes resize. An implementation's knobs are the architecture itself: a pretrained-weights or variant
knob would break the one claim the package makes.

**Example.**

```python
from raidar.fcos import spec
assert spec.trainable_parameter_count(5) == 110_234       # what every implementation must report
maps = spec.assign_targets(boxes, labels, num_classes=5)  # the numpy reference the engines share
```

**What you may change.** A sixth implementation joins by matching the derivation
(`tests/test_fcos_spec.py::IMPLEMENTATIONS`) and speaking its backend's batch contract. Not: zoo-style knobs on a
spec implementation, decode rules forked into an engine, an "optimization" that changes the parameter count.

## 4. Detection batches for the non-torch engines are DENSE, encoded before collation

**Context.** Detection targets are variable-length: N boxes per image. For the torch family the collate keeps a
`Boxes` column per record and `batch_boxes` reads it back (raidar owns no collate). The keras, tensorflow, jax and
mlx loops need regular stacking: their models take dense arrays, a ragged `[N, 4]` column is not one, and the
collate rule forbids padding.

**Decision.**

- Encode EARLY. `raidar.fcos.targets.FcosTargets` runs at the END of the ops chain and turns each record's `Boxes`
  into the spec's fixed-shape dense maps (class one-hot, ltrb distances, centerness) with the numpy assignment. Every
  batch then stacks regularly, and the per-engine batch adapter only reads arrays.
- It ADDS the maps and keeps the `Boxes`, which the eval pass reads. Only the dense maps need a regular shape; a
  detection target does not need flattening to batch.
- `spec.assign_targets` refuses boxes that cannot be in the frame it was handed. The guard is there, and nowhere
  else, because both callers reach assignment through it: the op for the four non-torch engines, `TorchFcos` for the
  three torch ones. The slack is deliberate (annotations are not always clipped; a box may sit a pixel or two past
  an edge). It is an error, not a warning, because there is no recovery.

**Consequences.**

- The four non-torch backends share one batching story, with no adapter code beyond a transpose.
- THREE config values must agree: `ResizeDetection`'s `width` / `height`, the op's `input_shape`, the model's. The
  op checks the one pair it can see — the boxes' own `canvas` against its `input_shape` — at the first record,
  naming the knobs. A real mismatch would also die in the model, but with tensor shapes several frames from the
  config lines responsible.
- What the spec's guard prevents: an image-only resize (`ConvertToImage` and the like) moves pixels and not boxes.
  The image then matches `input_shape`, the boxes stay in the source frame, and every SHAPE is valid. Measured: every
  box fell outside the grid, no cell was positive, and training ran to the end against pure background, `loss_box`
  and `loss_ctr` at `-0.0` while `loss_cls` climbed.

**Example.**

```yaml
detection_ops:
  - !class:recordstream.ops.target.CocoToTorchVisionDetection { bbox_format: xywh, label_offset: 0 }
  - !class:recordstream.ops.target.ResizeDetection { width: 256, height: 256 }
  - !class:recordstream.ops.image.ConvertMode { mode: RGB }
  - !class:recordstream.ops.numpy.Scale {}
  - !class:recordstream.ops.torch.ToTensor {}
  - !class:raidar.fcos.targets.FcosTargets { num_classes: 5, input_shape: [256, 256, 3] }
```

**What you may change.** The entries the maps are written under (the op's `keys`), with the `cls_key` / `box_key` /
`ctr_key` every spec backend's constructor shares. Not: ragged boxes padded through the collate, a detection special case in the collate, the frame guard
moved out of `spec.assign_targets` (`tests/test_fcos_spec.py::TestBoxesMustBeInTheFrame`).

## 5. The backends run on the workspace trainer bases

**Context.** The workspace's task projects were mirrors of each other: the same merged train / evaluate / test /
predict runnable per engine. The Lightning modules were 40–61 % byte-identical ACROSS projects (tracker wiring,
trainer construction, step skeletons, epoch reporting, sidecars, outputs), and the task logic near-identical WITHIN
a project across its engines.

**Decision.** The trainer machinery is matrainer's (its `docs/architecture.md` record 9 holds the shape: a neutral
`TrainerRunnable`, a family base that pins the framework types, one machinery base per framework). raidar keeps the
task half, written once for all engines:

- `detection_base.py` — `DetectionBase`, torch-free, importable by every backend;
- `detection_torch.py` — `DetectionTorchHooks`, the torch-typed hooks (lightning, torch, fastai);
- `detection_keras.py` — `DetectionKerasHooks` (keras, tensorflow): the dense-map collate, the spec's positional
  loss list, the numpy AP path behind one `_batch_predictor` seam.

A concrete backend is task hooks + a machinery base + its own FULL flat constructor, which is the surface confluid
introspects. Which hooks and which base each backend composes is the table of `AGENTS.md` → "Structure". The
rfdetr backend is the exception: it drives RF-DETR's loop (§2) and composes no machinery base.

What a backend adds to its base follows from where its loss lives. The loss is inside `forward`, so `TorchDetector`
overrides the three batch hooks (`_eval_batch` returns `None`: eval mode yields predictions and no loss) and
`FastaiDetector` bridges a no-op loss on the base's Learner seams. `FastaiDetector` and `HuggingFaceDetector`
restore the torch family's torchmetrics builders, which those two bases make no-ops.

**Consequences.** One task behaviour is one hook implementation, not one copy per engine. matrainer is load-bearing
for training: a base change ships with every consumer updated. The drift tests check "inherits the shared base and
does not shadow its wiring" (`tests/test_tracking_parity.py`). The seeded spec cells reproduced their losses
bit-exactly through every base (§8).

**Example.**

```python
@configurable(task="detection", role="trainer", framework="torch")
class LightningDetector(DetectionTorchHooks, LightningRunnable):
    def __init__(self, model, train_set=None, ..., num_classes=None):
        super().__init__(model=model, train_set=train_set, ...)  # shared slots
        self.num_classes = num_classes                           # task-specific state
```

**What you may change.** Hook implementations and task state freely; the concrete signature with care (it is the
config surface). Not: the inherited machinery shadowed (the names are in the `AGENTS.md` rule "Each concrete
backend keeps its FULL flat `__init__`") — extend through the hooks, or change the base in matrainer.

## 6. The torchvision zoo has TWO spellings — raw builders for training, ONE wrapper for inference

**Context.** The zoo's builder functions are registered as `detection_model` configurables and serve the trainers:
a `!lazy:` slot the runnable fills with the dataset-derived `num_classes` at `run()`. Four inference needs cannot be
stated on a builder as plain config values:

- the pretrained `weights` parameter is a torchvision ENUM OBJECT. In a generated form it is an object socket with
  no producer, so a fasterrcnn drawn on a canvas came up with random weights and detected nothing;
- torchvision reports every box above its internal 0.05;
- the zoo emits 1-indexed foreground labels (background at 0) where the RF-DETR and Hub wrappers emit 0-indexed,
  so labels compared across models were off by one;
- no builder knob loads a TRAINED checkpoint back.

**Decision.** One wrapper, `raidar.torchvision_model.TorchVisionDetectionModel`, shaped like `RFDETRModel`:

- `__init__` stores config; `solidify()` builds once and loads the checkpoint LAST, so its values win.
- Closed `Literal` knobs: `variant` (the nine builders `torchvision_detection.py` registers), `weights`
  (`none` / `DEFAULT` / `COCO_V1`, present on all nine zoo enums), `label_indexing` (`zero_based` / `one_based`).
- The eval decode drops rows under `score_threshold` and background rows, and renumbers the labels.
- A `weights` name the variant's enum lacks (a future torchvision) WARNS and builds with random init, because a
  checkpoint load legitimately follows.
- `num_classes` unset is read off the checkpoint (user ruling). The count is baked into the classification head's
  shapes, which `_checkpoint_num_classes` reads per variant, suffix-matched so Lightning's `model.` and the
  wrapper's `detector.` prefixes both resolve. An explicit value wins, and a disagreement fails the load:
  `load_state_dict` raises on a size mismatch even with `strict=False`.
- There is no `checkpoint_strict` (user ruling "only use `checkpoint_path`"): a load is always `strict=False`,
  missing keys are logged, a head-size disagreement raises by itself.
- `RFDETRModel` reads its count the same way: unset, the checkpoint's `class_embed` rows − 1; with no checkpoint,
  the pretrained COCO detector's 90, never a silent random 1-class head. `HuggingFaceDetectionModel`'s rule is §19.

The raw builders stay registered and stay the training spelling.

**Consequences.** Two spellings for one zoo, on purpose: the builder is the trainer's slot, the wrapper the
inference slot (it trains too — the loss dict passes through — but nothing ships configured that way).
`zero_based` is the default, so the wrapper's labels match the other wrappers' with no extra op; COCO-pretrained
output then uses 0-indexed COCO ids (person = 0), and `one_based` restores the native numbering.

**Example.** One cppe-5 frame, fasterrcnn_resnet50_fpn with COCO weights. Raw forward: 11 detections, labels
`[1, 1, 1, ...]`, scores `[0.95, 0.85, 0.57, 0.44, 0.27, ...]`. Through the wrapper (`score_threshold: 0.5`,
`zero_based`): 3 detections, labels `[0, 0, 0]`, scores `[0.95, 0.85, 0.57]`, boxes unchanged.

```yaml
model: !class:raidar.torchvision_model.TorchVisionDetectionModel()
  variant: fasterrcnn_resnet50_fpn
  weights: none                                 # random init …
  checkpoint_path: runs/frcnn_cppe5/best.ckpt   # … head sized FROM the checkpoint, weights loaded
```

**What you may change.** The decode's vocabulary (a new knob APPENDS to the signature: the widget order is
append-only once shipped), the `Literal` sets when torchvision's zoo moves. Not: the label shift made unconditional
(the knob is a user decision), the weights warning turned into an error, `checkpoint_strict` back, zoo-style knobs
on the spec models (§3). Pins: `tests/test_torchvision_model.py`, `TestNumClassesIsBakedIntoTheCheckpoint` there
and in `tests/test_rfdetr.py`.

## 7. RF-DETR's own checkpoints load through RF-DETR's own loader

**Context.** matrainer's generic checkpoint loader knows the generic shapes: a Lightning `.ckpt` (`state_dict`), an
Ultralytics `.pt` (a live module under `model`), a plain state dict. RF-DETR writes two shapes of its own. The one
of rfdetr 1.9 (`model` + `args` + a Lightning-style `state_dict`) loads through its `state_dict` key, by luck. The
older one — `{model, optimizer, lr_scheduler, epoch, args}`, the shape of `rf-detr-nano.pth` — has no `state_dict`:
the generic loader took the five top-level entries AS the state dict, matched none, and the model ran on random
weights with only a routine INFO line (`checkpoint missing 468 key(s)`) to show for it.

**Decision.** `RFDETRModel` routes by the file's own shape (`_is_rfdetr_checkpoint`): a top-level `model` MAPPING is
RF-DETR's, and it is handed to the library as the weights to build from — the `pretrain_weights` route, which reads
both shapes and aligns the head. Anything else (the lightning backend's `.ckpt`, a plain state dict) keeps the
generic loader, which knows the wrapper's `model.` / `detector.` prefixes.

Rejected (user ruling): teaching the generic loader RF-DETR's shapes, or making a load that matches nothing raise
there. A library's format belongs to the wrapper that owns the library.

**Consequences.** The checkpoint's values still win: an RF-DETR file replaces the COCO weights at build time. The
library would quietly re-size a head that disagrees with an explicit `num_classes`; the wrapper refuses that first
(`RuntimeError` naming both counts), which keeps §6's rule. The file is read once more to decide the route:
0.01–0.06 s for a 366 MB checkpoint.

**Example.** Tensors loaded into `RFDETRModel(checkpoint_path=…)`:

| file | through the generic loader | routed |
|---|---|---|
| `rf-detr-nano.pth` (the older shape) | 1 of 465 | 465 of 465, through the library |
| `checkpoint_best_total.pth` (the rfdetr 1.9 shape) | 466 of 466 | 466 of 466, through the library |
| the lightning backend's `.ckpt`, a plain state dict | loads | the generic loader, unchanged |

```yaml
model: !class:raidar.rfdetr.RFDETRModel()
  variant: nano
  checkpoint_path: rf-detr-nano.pth   # RF-DETR's own file -> rfdetr's loader; head size read off it
```

**What you may change.** The shape test, if RF-DETR ships a third checkpoint shape. Not: an RF-DETR file sent
through the generic loader, or RF-DETR's shapes moved into it. Pins: `tests/test_rfdetr.py`
(`test_every_checkpoint_shape_loads_every_weight`,
`test_rfdetr_files_go_to_the_library_and_the_rest_to_the_generic_loader`,
`test_an_explicit_count_the_file_disagrees_with_fails_loudly`,
`test_only_a_top_level_model_mapping_marks_an_rfdetr_file`).

## 8. Every random draw that shapes the network is seeded before the build

**Context.** A backend that cannot reproduce itself cannot confirm a refactor, and six could not:

- The keras FCOS cell had no seed: three runs of one config ended on train/loss 2.27, 2.18 and 2.12.
- `huggingface` and `rfdetr` seeded too late. `transformers.Trainer` applies `TrainingArguments.seed` when training
  starts and RF-DETR's module seeds in `on_fit_start`, both after the wrapper has built the network and randomly
  initialized its `num_classes` head. Two runs of one config gave rfdetr mAP50:95 0.3156 and 0.3819.
- The torchvision builders re-initialize their head on every build, and no framework covered that draw.

**Decision.** Seed at BUILD time, in each framework's own idiom, and never restore the RNG afterwards: it is a
run-level seed applied at the earliest useful moment, so it covers the loader shuffle too.

| what | knob | applied |
|---|---|---|
| each FCOS implementation | `seed: int = 0` | before its build: `torch.manual_seed`, `keras.utils.set_random_seed` (Keras has no per-layer seed), per-initializer `stateless_uniform` (raw TF), `nnx.Rngs`, `mx.random.seed` |
| lightning · torch · fastai | `seed: int = 0` on each flat constructor | once, in `DetectionTorchHooks.initialize()`, before the task base builds the model |
| huggingface | `seed: int = 42` (the transformers default) | `transformers.set_seed` before the build; the same value joins the `TrainingArguments` floor |
| rfdetr | `train_config: {seed: …}` (RF-DETR defaults it to `None`) | `seed_everything(seed, workers=True)` at the top of both fit paths; no seed, no call |

The FCOS seed and the torchvision-family seed are separate on purpose: the first binds the architecture
comparison, the second the run.

**Consequences.**

- **Runs reproduce.** Paired runs of torch, lightning and fastai matched on every metric, `metrics.csv` identical;
  huggingface ended on the same train/loss twice.
- **rfdetr reproduces on cpu only.** Seeded, two cpu runs gave mAP50:95 0.355725 both times; two mps runs gave
  0.29446 and 0.333115. That residual is Apple's MPS backend, not the seed: pin `device: cpu` on the rfdetr block
  for a run compared against itself.
- **Seed first, then vary the device.** A cpu-against-mps comparison of unseeded runs cannot isolate the device:
  the unseeded head dominates both arms.
- **The FCOS cells are bit-comparable across a refactor**: the seeded sweep of the example config reproduced
  bit-exactly through every trainer base (§5). A keras number is comparable only with one made the same way:
  matrainer's Keras base fits with `shuffle=False` (its record 9), because Keras shuffled batch order through
  Python's global `random`, which a tracker's own draw shifted.

**Example.**

```yaml
lightning: !scope:framework=lightning
  runnable: !class:raidar.LightningDetector
    seed: 0                          # the default; torch.manual_seed before the model is built
rfdetr: !scope:framework=rfdetr
  runnable: !class:raidar.RFDETRDetector
    train_config: { seed: 7 }        # without it RF-DETR seeds nothing
    device: cpu                      # reproducible; mps is faster but not reproducible
```

**What you may change.** Add `seed` to a new backend or model whose build draws random numbers, applied before the
build in that framework's own idiom. Not: the RNG restored after the build, the torchvision-family seed moved out
of the shared hook, a seed on a wrapper that only loads weights. Pins:
`tests/test_fcos_spec.py::test_every_implementation_is_SEEDED`,
`::test_the_keras_seed_actually_reproduces_the_weights`,
`tests/test_torch_detector.py::TestTheSeedCoversTheModelBuild`,
`tests/test_huggingface_detector.py::TestTheRunIsSeeded`, `tests/test_rfdetr_detector.py::TestTheSeedCoversTheMODEL`.

## 9. An instance's mask is ONE bridged ring, and a split holds one label form

**Context.** A producer that knows an instance's shape hands the sink its polygons, and an instance can be several
separate pieces. The two targets the folder must feed hold less:

- A YOLO-seg label line is `class x1 y1 x2 y2 ...` — ONE polygon per line.
- Ultralytics 8.4.126 refuses a label file that mixes the two forms (`labels mix segment and detection rows`), and
  a segment model refuses a dataset with fewer segments than boxes.
- RF-DETR 1.9.3's YOLO reader tells a box line (5 fields) from a polygon line (7 or more) line by line, rasterizes
  a polygon with `ImageDraw.polygon(fill=1)` and reads a box line as its four-corner polygon; its COCO reader
  decodes a list of polygons per instance to their union.

One line per piece would turn one instance into several, and the count, the class statistics and every metric that
matches instances to predictions would change with it. Only COCO would leave the YOLO folder without masks.

**Decision.**

- Per instance, ONE ring. Several polygons are joined by zero-width bridges: walk the first polygon round from the
  vertex nearest its closest neighbour and back to that vertex, cross to the neighbour's nearest vertex, walk it
  round and back, and so on, each next polygon the one nearest the vertex the walk stands on; then retrace the
  bridge vertices in reverse to the start. A bridge is walked once each way, so it encloses no area under even-odd
  or non-zero fill.
- The COCO sidecar keeps the polygons apart, with `area` their summed shoelace area.
- An instance without polygons is its box's four corners, in both.
- The form is decided for the SPLIT, not the record: as soon as one record carries a polygon, every line and every
  COCO annotation becomes a ring when the sink flushes — the earlier box-only records and the ones an `append`
  continues included.
- Nothing is written to `data.yaml`: neither reader asks for a marker.
- The ring code is written for this sink; it copies no Ultralytics code (AGPL).

**Consequences.**

- **The bridges light a pixel line.** RF-DETR's YOLO reader on two rectangles with one bridge: 302 pixels in the
  union of the rectangles, 311 in the ring's mask — nothing lost, 9 pixels along the bridge. The COCO reader's mask
  of the same instance is exactly the polygons' `area`, with no bridge.
- **A round trip keeps the ring, not the pieces.** `YoloSource` returns the ring as the instance's one polygon, so a
  merge writes COCO `segmentation` as that one ring. Its `area` is unchanged; the pieces are not recoverable from
  the YOLO folder.
- **Coordinates are six decimals**, like a box line; RF-DETR clips polygon points to the picture.
- **An `append` reads the split's label files at flush** to learn whether the earlier records are rings. A `replace`
  run without polygons reads none, and its output is byte-identical to the box-only one.

**Example.**

```python
from recordstream.items import POLYGONS
from recordstream import Boxes

target = Boxes(
    boxes=[[2, 2, 56, 28], [44, 2, 60, 10]],
    labels=[1, 0],
    extras={POLYGONS: [
        [[[2, 2], [10, 2], [10, 10], [2, 10]], [[40, 16], [56, 16], [56, 28], [40, 28]]],  # two pieces
        [],                                                                              # its box
    ]},
)
# 64 x 32 picture, labels/<split>/000000.txt:
# 1 0.156250 0.312500 0.031250 0.312500 0.031250 0.062500 0.156250 0.062500 0.156250 0.312500 0.625000 0.500000 0.875000 0.500000 0.875000 0.875000 0.625000 0.875000 0.625000 0.500000
# 0 0.687500 0.062500 0.937500 0.062500 0.937500 0.312500 0.687500 0.312500
```

**What you may change.** The bridge vertices and the order of the pieces, as long as the ring stays closed, its
first point is not repeated, every bridge is walked twice and the polygons' union is what it fills. Not: one line
per piece, a box line in a split that holds a ring, a `data.yaml` marker or a sink knob for it, a change to what a
record without the key writes. Pins:
- `tests/test_yolo_sink.py::TestBoxOnlyRecordsAreUnchanged`
- `tests/test_yolo_sink.py::TestSeveralPolygonsOfOneInstance`
- `tests/test_yolo_sink.py::TestOneFormPerSplit`
- `tests/test_yolo_sink.py::TestRfdetrReadsTheFolderAsSegmentation`
- `tests/test_yolo_source.py::TestPolygons`
- `tests/test_yolo_source.py::TestMasksSurviveTheRoundTrip`

## 10. Prediction from RF-DETR's own checkpoint is a class of its own, described by the file

**Context.** A `seg-*` model the rfdetr backend trained could not be loaded to predict. `RFDETRModel`, the lightning
backend's model, offers the four detection variants on purpose (it builds box targets and no masks, so a seg
variant would train nothing it can score), and it builds from the variant's defaults. Measured on a seg-medium
trained with `model_config: {group_detr: 4}`:

```
RFDETRModel(variant="seg-medium", ...)   → ValidationError: Input should be 'nano', 'small', 'medium' or 'large'
(the variant forced past that check)     → size mismatch for refpoint_embed.weight: [800, 4] in the checkpoint,
                                            [2600, 4] in the model (13 query groups, the variant's default)
```

Nothing returned a mask either. But the checkpoint records the model it is — `model_name`, `model_config`
(resolution, `group_detr`, the class count), the class names — and `rfdetr`'s own `RFDETR.from_checkpoint` rebuilds
it from that record.

**Decision.** A prediction-only class, `RFDETRPredictor`, beside `RFDETRModel` in `rfdetr.py`. It is built from the
file through `from_checkpoint` at the first prediction, predicts through the library's own `predict` (its resize,
normalisation and post-processing) and answers the torchvision eval contract plus `masks`, everything in the INPUT
picture's pixels. Its settings are the file, the score (`score_threshold`, `score_mode`, `any_class_excludes`: §11)
and `keep_picture_size` (§14). It takes no architecture setting at all.

Rejected: `RFDETRModel`'s variants opened to `seg-*` with a `model_config` pass-through — it breaks the training
wrapper's box-only rule, makes a config restate settings the file already holds (and fail when they drift), and
still returns no masks; and a `variant` knob on the predictor — the file names its class.

**Consequences.** A config names a checkpoint and a score cut. Any input size goes in: RF-DETR resizes as the model
was trained (§13) and maps everything back, so a pipeline feeds the picture it trained on (a 1024 px picture to a
1008 px model). It is not an `nn.Module`: the network is the library's, held by its `RFDETR` object, and `to()`
moves that object's device too, because `predict` places the input by it. A Lightning `.ckpt` of rfdetr <= 1.11
carries no `args` and is refused by the library: predict from the `.pth` files.

**Example.** That seg-medium on a 1024 x 1024 validation picture (score cut 0.3, CUDA, 0.05 s a picture warm):

```yaml
model: !class:raidar.rfdetr.RFDETRPredictor
  checkpoint_path: runs/signal_detection/a/checkpoint_best_total.pth
  score_threshold: 0.3
```

```
RFDETRSegMedium, resolution 1008, group_detr 4, 33 class names — all read off the file
boxes [7, 4] · scores [7] · labels [7] · masks [7, 1024, 1024] bool
```

**What you may change.** The input forms `_rgb_picture` accepts, and the output keys, appending only. Not: an
architecture setting on the predictor, or the seg variants taught to `RFDETRModel` to predict masks. Pins:
`tests/test_rfdetr_predictor.py`.

## 11. A query scored by ANY of its classes rewrites the logits RF-DETR ranks

**Context.** RF-DETR scores every class of a query with its own sigmoid, and its post-processing keeps the
(query, class) pairs above the cut. A model that has learnt WHERE objects are but not always WHAT they are spreads
a query over several classes, none over the cut. Measured on a signal-detection model: a query read 0.274, 0.127,
0.126, 0.092 and 28 smaller scores — dropped at 0.3, though `1 - prod(1 - p)` is 0.685. Across 81 captures, 115 of
1 724 objects had no detection at all, while a cut at 0.05 found every object at 125 false alarms on one capture,
most of them one query repeated under several classes.

**Decision.** `RFDETRPredictor(score_mode="any_class")` keeps ONE detection per query, scored by its any-class
chance and named by its best class. It wraps the post-processing call that `RFDETR.predict` makes
(`self.model.postprocess(outputs, target_sizes=..., score_threshold=...)`): before the library's own step runs,
each query's logits become one slot — its best counted class — holding `logit(1 - prod(1 - p))`, every other slot
`-inf`. The library then selects, scales the boxes, cuts and upsamples the masks exactly as for real logits.

Rejected:

- overriding `PostProcess._select_topk`: a private method, renamed or reshaped across releases, where the rewrite
  depends only on the `pred_logits` key and the call's signature;
- re-implementing `predict` past the network: its resize, normalisation, COCO-id mapping and mask path would be a
  copy to keep in step;
- summing the class scores or taking their max: the max is `class` mode again, and a sum is no probability and
  passes 1.

**Consequences.** `class` stays the default and gives the library's answer unchanged. In `any_class` mode a query
never answers twice and its score is never below its best class's, so at one cut it keeps every query `class` mode
keeps and possibly more; the name of a kept query may be wrong, and only the any-class score is reported. The
no-object slot never counts; `any_class_excludes` leaves named classes out the same way (an unknown name is refused
at the build, naming the checkpoint's classes). The sum is taken as `-expm1(sum(log1p(-p)))`, so 32 small scores
do not underflow and a certain class (`p = 1`) gives 1, not NaN.

**Example.** The query above, and the test set's totals (cut 0.3 per class, 0.5 any class):

```yaml
model: !class:raidar.rfdetr.RFDETRPredictor
  checkpoint_path: runs/signal_detection/a/checkpoint_best_total.pth
  score_mode: any_class
  score_threshold: 0.5
```

```
query     class 0.274 (best) → dropped        any_class 0.685 → kept, named by the 0.274 class
81 captures, 1 724 objects    class:     1 640 found, 115 missed, 200 false alarms, 1 097 accurate
                              any_class: 1 697 found,  73 missed, 199 false alarms, 1 158 accurate
```

**What you may change.** The aggregation (`_any_class_logits`) for another probability rule, keeping one slot per
query; the modes, appending to `ScoreMode`. Not: `class` mode's answer changed, or the library's post-processing
patched in place. Pins: `tests/test_rfdetr_predictor.py::TestTheAnyClassRewrite`, `::TestAnyClassScoring`.

## 12. A picture is cut to one piece before RF-DETR's resize; stream mode reads masks and labels per item

**Context.** An RF-DETR seg model's batch pads its pictures to one size but joins their masks as they come, so a
batch of pictures of different shapes stops the run (`RuntimeError: Sizes of tensors must match except in dimension
0. Expected size 564 but got size 1333`). Pictures of a whole capture — 504 columns, 100 to 7 143 rows — never
share a shape. RF-DETR's own levers do not fix it, measured on such pictures: its square resize squeezes every
picture (1 008 rows to 564); with `square_resize_div_64: false` its zoom-crop still cuts a SQUARE beside the uncut
1:2 pictures; a custom crop in `aug_config` runs AFTER its resize, which caps the long side at 1 333 px, so a
504 x 3 000 picture reaches it 224 px wide and any wider crop fails (`CropSizeError`).

**Decision.**

- `recordstream.ops.crop.RandomCropDetection` cuts each picture to one `height` x `width` piece in its OWN pixels, in the
  stream, so RF-DETR only ever sees squares and keeps its defaults (square resize, zoom-crop, flip).
- The cut moves and clips the boxes (a box under `min_size_px` is dropped), clips the outlines exactly
  (Sutherland–Hodgman against the piece) and pads a smaller picture with its median, never stretching it.
- Placements: `random` draws from Python's `random`, which the data loader seeds per worker and per epoch;
  `centre` is the middle piece; `densest` is the piece that keeps the most boxes, for a folder of smaller pictures
  with one piece a picture. `densest` counts a box by the cut's own keep rule, breaks a tie by the box area kept
  and then by the distance to the picture's middle, and tries only the places where a piece edge meets a box edge
  (the count and the area change nowhere else).
- `StreamRFDETRDataset` reads a record's labels in the same read as its picture, never walked ahead or cached. For
  a seg model (`segmentation_head`) it hands RF-DETR each instance's outlines as COCO polygons (its box rectangle
  when it has none), rasterised by RF-DETR's own `ConvertCoco`, so the masks follow its later resize and crop as
  the disk path's do.
- The step lives in raidar because it is an augmentation (recordstream ships none) and the outline contract is
  raidar's.

**Consequences.** A folder of any picture heights trains a seg model: one epoch of seg-nano at 504 over 130 + 65
pictures 504 wide and 100 / 1 008 / 3 000 tall wrote its mask losses and `val/segm_mAP_*`. A model trained on
pieces should be RUN on pieces; a validation over every piece is §17. Pictures of ONE shape that keep their aspect
need no cut: they train with the zoom-crop off (§13), or at their own size (§14).

**Example.**

```python
import random
from recordstream.ops.crop import RandomCropDetection

crop = RandomCropDetection(height=504, width=504, placement="random")
random.seed(0)
piece = crop(record)          # record: YoloSource's {image: 504 x 3000, target: Boxes + extras["polygons"]}
piece["image"].data.shape     # (504, 504, 3); piece["target"].canvas == (504, 504)
```

**What you may change.** The placements (a new one is a `Placement` value with its test), `min_size_px`, the pad
value with a measurement. Not: a crop moved into RF-DETR's `aug_config`, a stream that caches labels apart from
the picture it read, a picture stretched to the piece, an instance RNG for `random` (pickled into every worker, it
would repeat). Pins: recordstream's `tests/test_crop.py`, `tests/test_stream_rfdetr_dataset.py`.

## 13. The checkpoint says how its pictures were resized; the stream passes the zoom-crop switch

**Context.** A detection set's pictures were 504 x 1008, trained keeping that aspect
(`square_resize_div_64: false`, short side at a 504 resolution). Two things stood in the way.

- Training: one epoch of seg-nano stopped in RF-DETR's mask matcher (`Expected size 372 but got size 744`). Its
  zoom-crop (`scale_jitter`, on by default) cuts a SQUARE from half the pictures, the other half keep their 1:2
  shape, and the batch pads pictures but not masks. RF-DETR's own folder loader passes `scale_jitter` to the
  transforms; a stream builder that does not makes `train_config: {scale_jitter: false}` change nothing.
- Prediction: `RFDETR.predict` resizes to the square of the resolution unless handed a `shape`, so the model
  trained at 1008 x 504 was shown 504 x 504. Whether a model was trained keeping the aspect is recorded in the
  checkpoint's `args` only: the loaded model's args report the library's default (True) whatever the file says
  (rfdetr 1.13).

**Decision.**

1. The stream's transform builder passes `scale_jitter` (default on), as RF-DETR's loader does.
2. `RFDETRPredictor` reads `square_resize_div_64` off the file's `args` when it builds — a tensor-free read
   (`weights_only`, memory-mapped: 0.02 s on a 142 MB checkpoint) — and resizes each picture as that training
   validated: the square of the resolution, or the short side at the resolution with the long side scaled and
   capped at 1 333 px. Both are rounded UP to whole blocks of `patch_size x num_windows`, where validation padded
   the batch; `predict` takes only whole blocks.
3. `input_size` is the one place the size is worked out; the lowering (§20) resizes through it too.
4. Pictures needing different sizes go in one `predict` call per size, their answers back in order.

Rejected: a `shape` setting on the predictor. An input size is the model's training, which the file records, and a
setting could disagree with it (§10: no architecture setting).

**Consequences.** A model trained keeping the aspect needs no setting to run: its package hands the network a
1008 x 504 picture at 1008 x 504. A square-trained checkpoint, and every file without the key, predicts square. A
config that turns the zoom-crop off loses that augmentation. A set of pictures of SEVERAL shapes still needs the
piece cut (§12). A compiled package keeps the picture size it was compiled at (§20).

**Example.**

```yaml
train_config:
  square_resize_div_64: false   # the aspect kept; recorded in the checkpoint, read back by the predictor
  scale_jitter: false           # no square zoom-crop beside the 1:2 pictures
```

```python
predictor = RFDETRPredictor(checkpoint_path="runs/a/checkpoint_best_total.pth")
predictor.input_size(1008, 504)   # (1008, 504) at a 504 resolution trained keeping the aspect; (504, 504) square
```

**What you may change.** The rounding (up to a block), with a measurement against the training's validation. Not: a
size setting on the predictor, the flag read from the loaded model's args (they hold the default), a predict call
mixing pictures of two sizes. Pins: `tests/test_rfdetr_predictor.py::TestTheTrainingsResize`,
`tests/test_lowering.py::test_a_model_trained_keeping_the_aspect_is_resized_as_the_predictor_resizes`,
`tests/test_stream_rfdetr_dataset.py::test_the_scale_jitter_setting_reaches_the_training_transforms_as_on_rfdetrs_own_loader`.

## 14. A picture may reach RF-DETR at its own size: the resize skipped, nothing else

**Context.** RF-DETR resizes every picture: to a `resolution` square, or (`square_resize_div_64: false`) to a short
side of `resolution` with the long side capped at 1 333 px — `_COCO_MAX_SIZE`, a module constant of
`rfdetr/datasets/coco.py`, not a setting. A picture made tall on purpose, 504 x 2 040, never reaches the model whole
(330 x 1 333). The network itself takes a non-square input whose sides are multiples of its block (patch x windows):
measured, seg-medium at 504 x 2 040 ran, and 512 x 2 048 was refused (`Backbone requires input shape to be
divisible by 24`). RF-DETR's collate pads a batch up to that block.

**Decision.**

- Training: `RFDETRDetector(keep_picture_size=True)` hands `StreamRFDETRDataset` a pipeline of RF-DETR's own pieces
  without the resize (`_unresized_transforms`): the augmentation RF-DETR's router picks for `aug_config` (`None` its
  horizontal flip, `{}` none, otherwise its Albumentations stack), `ToImage`, the float scale, its `Normalize`.
- The dataset refuses a picture whose size differs from the first it read, naming both and the record's `file`: a
  seg batch joins masks of one size and would fail later with `Sizes of tensors must match`.
- Stream mode only: a disk dataset goes through RF-DETR's `build_dataset`, which this runnable does not build, and
  is refused.
- Prediction: `RFDETRPredictor(keep_picture_size=True)` makes `input_size(H, W)` (§13) answer `(H, W)`, so each
  picture's own size goes to `predict` as its `shape` argument and the library's resize changes nothing. Nothing of
  `predict` is copied, and the one-call-per-size grouping of §13 applies. The lowering reads the same `input_size`,
  so its resize is the identity.

**Consequences.** Pictures of one non-square size train whole; `resolution` only sizes the model. On the predictor
the setting wins over the size the checkpoint records (§13): a model trained keeping the aspect needs no setting,
one trained on whole pictures needs this one.

**Example.**

```python
from raidar.stream_rfdetr_dataset import StreamRFDETRDataset

dataset = StreamRFDETRDataset(stream, "val", 504, ns, keep_picture_size=True)
image, target = dataset[0]    # a 504 x 2040 picture -> image.shape == (3, 2040, 504)
```

**What you may change.** The augmentation kept, if RF-DETR's router changes (follow it, never diverge). Not: a
resize or a pad added to this path to make sizes agree — a crop in the stream does that (§12). Pins:
`tests/test_stream_rfdetr_dataset.py`,
`tests/test_rfdetr_detector.py::test_keep_picture_size_is_refused_on_a_disk_dataset`,
`tests/test_rfdetr_predictor.py::TestKeepPictureSize`.

## 15. A dataset folder is read whichever way it is labelled, and loaded by its settings alone

**Context.** The detection pictures a sink writes hold YOLO labels and a COCO sidecar for the same pictures, and
outside datasets come as either. A person reviewing one in the annotation workspace had to draw a source graph — a
reader node, a stream, the class list wired into the graph's root — before seeing a single picture. Two measured
facts shaped the answer. An annotation workspace adds only FILES through a tool, each then read by its files graph,
which has no labels: a tool listing pictures shows no boxes. And its source graph, applied from its settings alone,
lists records with their boxes and class names (a two-picture copy of a real split: `detection source: 2
recording(s), 33 class(es)`, six named boxes on the first).

**Decision.**

- `CocoSource` reads one split of a COCO folder in the three places a COCO file sits, numbering classes by the
  categories' ORDER (the official ids have gaps).
- `CocoOrYoloSource` picks the reader from what the folder holds; `labels` decides only when both kinds are there.
- Every reader (`YoloSource`, `CocoSource`, `CocoOrYoloSource`) DECLARES `class_names`, so a graph's class list is
  the source itself (`classes: !ref:dataset`), not a list typed or evaluated by an editor.
- Every reader names a record by its PICTURE (`record_keys`: `train/images/a.png`; `picture_ids`: under a named root
  `$DATA_ROOT#…`), never by its place: what is kept by id — tags, a list of records — would name another picture
  once one is added or taken away.
- raidar ships the workspace's `detection` source graph wrapping `CocoOrYoloSource`
  (`raidar/annotaide/coco_or_yolo_dataset_source.yaml`): three settings (folder, split, labels) and a `tools:` line
  the workspace lists in its tools menu, which opens those settings.
- Every folder refusal is a `DatasetFolderError`, a `ValueError`: the workspace reports a `ValueError` from a source
  as a wrong setting, and anything else escapes its sync.

Rejected (user choice): a tool adding the pictures as files plus a files graph that finds each picture's labels by
its path. Every dropped picture would run raidar's files graph, and a COCO file would be searched per picture.

**Consequences.** A detection workspace loads one split of one dataset at a time, replacing what its source listed.
With raidar installed, the detection type's source is this graph instead of an empty starter; its canvas still
opens. An entry point added without regenerating the gitignored `raidar.egg-info` is invisible when run from inside
`raidar/` (the workspace ran the type's empty source): `AGENTS.md` → "Working on it".

**Example.**

```python
from raidar.coco_or_yolo_source import CocoOrYoloSource

source = CocoOrYoloSource(folder="$DATA_ROOT/signal_detection/pictures/d", split="val")
source.class_names[:2]                   # ['5GNR', 'LTE']
source.labels = "coco"                   # the same pictures, from val/_annotations.coco.json
```

**What you may change.** Another place a COCO file sits (one more candidate, in order), another label kind (one
more branch, with its refusal). Not: a refusal that is not a `ValueError` (the workspace would crash on a wrong
folder), or a class numbering by the categories' ids. Pins: `tests/test_coco_source.py`,
`tests/test_coco_or_yolo_source.py`, `tests/test_annotation_source.py`.

## 16. A folder is relabelled from the original it keeps, never from its last remap

**Context.** A dataset is written once, in the finest vocabulary its writer knows (a waveform generator's standard,
not its family), and different trainers want different vocabularies of it: one class, a family per standard, the
finest names. A trainer that reads class ids from the files (a YOLO folder's label lines, a COCO file's
`category_id`) needs the files remapped; done in place without a record of the original, a remap to one class would
lose every name for good.

**Decision.** `raidar.relabel.RelabelLabels` keeps the original on the first remap — `labels/` renamed to
`labels.orig/` (instant, every file at once), `data.yaml` copied to `data.orig.yaml`, a COCO file to
`<stem>.orig.json` — and every remap writes the labels anew FROM it; `mode: restore` moves it back. The labels are
rewritten in place rather than into a new tree because readers find a sample's other trees by replacing the `labels`
part of the label path. Only a YOLO line's class id changes and no line moves: a mask that numbers instances by line
stays right. A map must cover every original name (`"*"` for the rest): a forgotten name is refused, never mapped to
nothing. COCO annotations carry their original class as `original_label`.

**Consequences.** A remap after a remap still reaches the finest names; a folder is never more than one remap away
from its original. A tree is built in `labels.new/` before it replaces `labels/`, so an interrupted run is finished by
running it again. A folder being read by a trainer must not be remapped (the tree is replaced under it).

**Example.**

```yaml
runnable: !class:raidar.relabel.RelabelLabels
  root: $DATA_ROOT/pictures/b
  label_map: {APCO25: LMR, DMR: LMR, "802.11ax HE": WLAN, "802.11n HT": WLAN}
  classes: {0: WLAN, 1: LMR}
```

**What you may change.** More layouts, a dry run, the refusals' words. What must hold: the original is kept once and
never written again, every remap starts from it, no line is dropped or moved, restore is byte for byte. Usage:
[Relabelling a dataset folder](relabel.md). Pin: `tests/test_relabel.py`.

## 17. A validation set of every piece is a source, not a step

**Context.** §12's cut gives one piece a picture: a random one for training, the middle one for validation. On
pictures much larger than the piece the middle one is a small, fixed sample: very wide pictures
(819 x 19 530 px, 819 px pieces) held 262 of their 5 124 validation boxes there, and a class whose bursts
missed the middle stretch read AP 0 on its one box while the model found 92 % of its boxes over the whole windows. The
best checkpoint and early stopping were chosen on that sample.

**Decision.** `recordstream.sources.piece.PieceSource` wraps an indexable picture source and lists every piece of every picture,
side by side along rows and columns, at whole multiples of the piece: no overlap, so each pixel is scored once, and
the piece past an edge padded with the picture's median. Each piece is `RandomCropDetection.cut_at` at its place —
the one cut, written once. It is a SOURCE because a step that makes several records from one turns a stream
iterable-only (recordstream refuses `len` and indexing), and RF-DETR's data loader reads a validation set by index.
The finds are not merged across pieces: a box across an edge is one truth per piece, as training's random cut clips
it; a merged whole-picture score is the inference graph's, outside the loop (§2: raidar drives the loop and adds only
a dataset bridge).

**Consequences.** Validation costs a pass over every piece: 5 112 pieces in 1.1 min (RF-DETR small at 832, M4 Max).
The count of truths grows by the boxes the edges split (the smoke folder: 55 boxes in its two pictures, 64 in their
48 pieces). The pieces are counted on first use by reading every picture once.

**Example.**

```yaml
val_set: !class:recordstream.core.stream.Stream
  source: !class:recordstream.sources.piece.PieceSource
    source: !class:raidar.YoloSource {root: ./runs/pictures, split: val}
    height: 819
    width: 819
```

**What you may change.** How pictures are counted (a size read without decoding), how many pictures are kept for
their pieces. What must hold: every pixel in exactly one piece, each piece the crop's own cut, indexable with a length.
Pin: recordstream's `tests/test_crop.py` (the `PieceSource` block).

## 18. A wrapper says where its network saw the picture, and answers with a gradient when one is asked

**Context.** An analysis reads a detector at a stage: the picture it is handed, a feature map inside it, its own
answer (`recordstream.ops.predict.ModelPredict` with `taps`, `model_frame` and `raw`; `matrainer.model_stages`).
`TorchVisionDetectionModel` serves that as torchvision ships it. The other libraries stand in the way, measured on
rfdetr 1.9.3 and transformers 5.15.1 with random weights:

| wrapper, called plainly | result | why |
|---|---|---|
| `RFDETRModel`, a picture that requires a gradient | `RuntimeError: A view was created in no_grad mode and is being modified inplace` | the network converts a plain batch with `nested_tensor_from_tensor_list`, which copies each picture in place |
| `RFDETRModel`, a detection's score | no gradient graph | `PostProcess.forward` is decorated `@torch.no_grad()` |
| `RFDETRPredictor`, a module inside the network | no `get_submodule` | it is not an `nn.Module` (§10) |
| `RFDETRPredictor`, a picture that requires a gradient | an answer with no graph | `RFDETR.predict` runs in inference mode and answers numpy arrays |
| `HuggingFaceDetectionModel`, a list of pictures | `AttributeError: 'list' object has no attribute 'shape'` | the transformers model takes its inputs by name |

**Decision.** Each wrapper answers `last_frames()` — per picture of its last call, the step `(sx, sy, ox, oy)` from
the picture as handed in to the one its network saw — from what its library DID, never from the library's resize
rule restated. No wrapper sets the gradient mode; the caller does.

- **`TorchVisionDetectionModel`** notes the step with a forward hook on the detector's own transform. Its eval
  forward sets no mode and `_decode` never detaches the scores.
- **`RFDETRModel`** resizes nothing (it refuses a picture not at its resolution), so its step is the identity. It
  hands the network the library's `NestedTensor` built directly (`raidar.rfdetr.nested`) and calls the library's
  `PostProcess.forward` without its `no_grad` decorator, through the `__wrapped__` the decorator keeps: the
  library's own code run as it is, bit-equal to the plain calls. Rejected: `_select_topk` and
  `_gather_and_scale_boxes` called and the per-picture answers rebuilt — that restates the body of `forward`.
- **`RFDETRPredictor`** reads the size of the batch `predict` hands the network with a forward pre-hook, beside the
  size of each picture given; pictures that go to the network in several calls each get the step of their own
  call. `predict` cannot keep a gradient: it is decorated `@torch.inference_mode()`, without the decorator it still
  raises on the in-place copy, and its answer leaves as numpy arrays. `RFDETRModel` cannot load these files instead
  (§10). So a caller that ASKS for a gradient — its gradient mode on AND a picture that requires one — is answered
  from `raidar.rfdetr.predict_as_tensors`: `predict`'s steps as torch, run under autograd. It is the ONE mirror of
  `predict`, with two callers: this path and the lowering (§20). It lives in `rfdetr.py`, so a gradient needs no
  compiler installed. It answers `boxes`, `scores` and `labels`, no `masks` (a mask is a cut at zero, with nothing
  to differentiate). The gradient path places the network and puts it in eval mode, as `predict` does on every
  call: a model just built is in training mode, and gave 172 rows of other scores where `predict` gave 199.
  `get_submodule` gives a module of the library's network, so a feature map is tapped and differentiates too.
- **`HuggingFaceDetectionModel`** called with ONE list of pictures is a detector (`detect`): the checkpoint's
  processor shapes the batch, the model runs, the processor's `post_process_object_detection` decodes. The step is
  read off the processor's answer: the size of `pixel_values`, or the valid rows and columns of its `pixel_mask`
  when it pads. The processor keeps the graph of a float tensor and the decode has no `no_grad`. Any other call
  still reaches the model.
- **The score cut of a package graph is a STEP after the detector** (`recordstream.ops.predict.CutScores`), the
  wrapper answering every box at `score_threshold: 0.0`, in all three graphs. A setting of the detector's step is
  part of the space id of everything that step writes: with the cut inside it, two cuts gave two feature-map spaces
  holding the same data.

Rejected for the predictor: `predict` itself un-gated (its undecorated function, a pre-hook handing the network a
`NestedTensor`, a post-processing wrapper keeping the graph) — it measured equal, but patches the library's object
three ways on every call; and gradient mode alone as the condition — a caller that only forgot `no_grad` would
silently lose its masks. Rejected for the Hub wrapper: a second predictor class beside it.

**Consequences.**

- One of RF-DETR's own checkpoints is packaged with `raidar/graphs/rfdetr_detector.model.yaml`, written by
  `examples/package_rfdetr.yaml`. Its feature map is the backbone's projection, one cell per patch (16 px for a
  detection model, 12 px for a `seg-*` one), so the example states the stride. A Hub checkpoint is §19.
- A graph's `raw` entry is the wrapper's own answer per picture (`per: detection`, because the detector picks its
  rows), and its scores differentiate with respect to the picture.
- The cut as a step differs from the library's in two accepted ways. RF-DETR's own cut drops a detection scoring
  exactly its threshold and the step keeps it. And a `seg-*` model builds a mask for every detection, where the
  library skips the masks under its cut: with a seg-nano at 96 px on a CPU, a 1024 x 1024 picture and a cut keeping
  5 detections, the answer went from 5 masks (5.2 MB, 71 ms a record) to 64 (67.1 MB, 98 ms). A package that cannot
  afford that sets a floor, `flow.detect.op.model.score_threshold`, and its feature map is then a space of its own.
- The gradient answer skips `predict`'s input checks (a picture outside 0..1), and groups a call's pictures by
  their own size where `predict` groups them by the size the network takes.
- A tapped module's output is one batch per network call: pictures that reach RF-DETR's network in several calls
  (§13, §14) are read at a stage one record at a time.

**Example.** A random nano at 96 px and a 240 x 400 picture, through the package:

```
frames into "model"      (0.24, 0.4, 0.0, 0.0)          the picture stretched to 96 x 96
feature_map              [256, 6, 6]                    one cell per 16 px
a box [200, 0, 400, 120] [48, 0, 96, 48] in that frame  pooled from cells x 3..5, y 0..2
```

The predictor's gradient answer equalled `predict`'s own bit for bit, with a non-zero `d(score)/d(picture)`, in five
cases (a seg-nano square, with `any_class`, trained keeping the aspect, at a kept size, and a nano detector); one
forward took 72 ms with a gradient and 72 ms without.

**What you may change.** Which module a graph taps, and its stride beside it. What must hold: a step read from the
library's own values; no gradient mode set by a wrapper; ONE mirror of `predict`, held to `predict`'s own answer in
the default test run; a prediction never answered by the mirror; the score cut never moved back into the
detector's step. Pins: `tests/test_rfdetr.py::TestTheStageApi`, `tests/test_rfdetr_predictor.py`
(`TestWhereTheNetworkSawThePicture`, `TestTheStageApi`, `TestAGradientWhenOneIsAsked`),
`tests/test_huggingface_model.py` (`TestTheDetectionCall`, `TestWhereTheNetworkSawThePicture`, `TestTheStageApi`),
`tests/test_rfdetr_staged_package.py`, `tests/test_staged_package.py` (the torchvision graph).

## 19. A Hub checkpoint is packaged as its folder, and predicts with its own head

**Context.** A `transformers` checkpoint is three files read from ONE folder: `config.json`, the weights, and the
image processor's settings (`preprocessor_config.json`). Measured against a package that holds weights as files
only, and a wrapper that needs a class count:

| what was tried | result |
|---|---|
| the package writer handed the folder | refused: the weights "do not exist" |
| handed `model.safetensors` alone | a package that cannot run: `Repo id must be in the form …` (the slot wants the folder) |
| the wrapper with `num_classes` unset | refused: `num_classes must be >= 1 to build` |
| `num_classes: 5` on a folder trained for 3 classes | a new head with random weights, no error |

**Decision.**

- The package holds the FOLDER: matrainer's writer takes a folder as a weights entry (its record 13), copies it
  whole and digests it, and the slot of the Hub graph is `model_name`. Nothing of the checkpoint is read from the
  Hub: the package runs offline, and the processor's settings are part of what its digest covers — a changed resize
  is another space.
- `num_classes` unset is the checkpoint's own head, loaded strictly: a graph that predicts never restates the
  head's width, and restating it wrongly would cost a silently untrained head. It is §6's ruling, with one
  difference kept on purpose: an explicit count the checkpoint lacks still builds a new head, because that is how a
  fine-tuning starts. A training is untouched: the backend resolves its count before the build.
- The graph (`raidar/graphs/huggingface_detector.model.yaml`) cuts its scores in a step after the wrapper (§18).
  Its tap is RT-DETR v2's last projected map; another family overrides it. It pins `device: cpu`, as the training
  example does.
- The huggingface backend hands the `Trainer` the checkpoint's image processor (the trainer machinery's
  `_processing_class` hook), so every folder a training saves predicts. A processor is a property of the built
  model, not a value a config can write: without the hook a saved `checkpoint-N` failed as a detector (`Can't load
  image processor`).
- The backend saves nothing by itself (its argument floor sets `save_strategy: "no"`). A training keeps its model
  through config: `save_strategy: epoch`, `save_only_model: true`, `save_total_limit: 1`.

Rejected:

- the weights file as the slot, with the Hub name left in the graph: the model's and the processor's settings would
  be fetched from the Hub at every first use and would not be in the digest;
- a `checkpoint_path` knob on the wrapper beside `model_name`: two settings for one folder;
- a `checkpoint_dir` setting like the torch backends': a setting on the trainer base and on each of its task
  classes, for what three `Trainer` arguments already do;
- saving after every fit: it changes what every training with this base writes.

**Consequences.** A package of RT-DETR v2 (r18) held 81 MB in three files and, offline, gave on a 240 x 400
picture the frame `(1.6, 2.667, 0, 0)` (640 x 640 at the network), a `[256, 20, 20]` feature map, 300 rows of its
own answer and a gradient of the first score over the whole picture. The folder is taken as named: a `checkpoint-N`
saved with the optimizer's state brings it along, twice the model. A cppe-5 training with the three arguments above
left `checkpoint-4/` with `config.json`, `model.safetensors` and `preprocessor_config.json`, and it packaged and
predicted as it was.

**Example.**

```
recordstream run examples/package_huggingface.yaml --checkpoint runs/hub/rtdetr_v2_r18vd
```

```yaml
- !class:matrainer.model_stages.ModelStage {path: runs/package/huggingface, to: feature_map}
- !class:matrainer.model_stages.PoolBoxes {stride: 32}
```

**What you may change.** The graph's tap and its stride, the cut's default. What must hold: the slot is the folder;
no count in a graph that predicts; an unset count never refused, and never a re-initialised head without a count;
no save of raidar's own in the backend. Pins: `tests/test_huggingface_staged_package.py`,
`tests/test_huggingface_model.py::TestTheHeadACheckpointIsLoadedWith`,
`tests/test_huggingface_detector.py::TestWhatATrainingLeavesOnDisk`.

## 20. The RF-DETR predictor is lowered as the library's own inference path, at a fixed size

**Context.** A package compiler turns a detection graph into one fixed-size torch program. `RFDETRPredictor`
predicts through the library's `RFDETR.predict` (§10), which a trace cannot follow: it drops the rows under the
score cut, so the row count changes with the picture, and it answers numpy arrays. Two pieces of the library's
network do not survive a trace either, both measured on a real segmenting package:

- the segmentation head's `DepthwiseConvBlock` routes its depthwise convolution through a custom autograd Function
  (cuDNN off, a workaround for GPU training), which `torch.jit.save` refuses (`Could not export Python function
  call '_DepthwiseConvWithoutCuDNN'`);
- the library's `nested_tensor_from_tensor_list` copies the batch picture by picture, so a trace bakes that loop's
  count in (`Expected 5 elements in a list but found 3` on the next capture's number of pieces).

**Decision.** `raidar.lowering` (the `[compile]` extra, found through the `torpaido.lowerings` entry point) lowers
the predictor as `predict`'s own steps written as torch: `raidar.rfdetr.predict_as_tensors`, the one mirror of
`predict` (§18), handed the compiler's network and buffers. The steps:

- `interpolate(bilinear, antialias=False)` to the predictor's `input_size` — what `predict`'s
  `F.resize(antialias=False)` is; read at the trace, and the identity for a predictor that keeps the picture size
  (§14);
- `(x - means) / stds`, then the network;
- the library's own `PostProcess._select_topk` and `_gather_and_scale_boxes` on its outputs — called, never copied;
- the row-dropping cut as a mask over the fixed `num_select` rows: `keep = score > threshold & label < known`;
- the `any_class` score mode through the predictor's `_any_class_logits` and `_counted_slots` (§11);
- a `seg-*` model's `pred_masks` as the selected rows' logits at the head's own resolution (`mask_logits`),
  gathered as the library gathers them. The upsample to the picture and the cut at zero are the consumer's, so the
  program's output stays bounded.

The network runs in its traceable form (`lowering.traceable`): the same `F.conv2d` the Function calls, bound on each
block in place — identical under `no_grad`, which is how the predictor runs. The batch reaches the network as a
`NestedTensor` built directly (`raidar.rfdetr.nested`: the pictures and an all-False mask, since the pictures are one
size already).

**Consequences.** A compiled program takes any batch size — any number of picture pieces — and keeps the picture
size it was compiled at (§13). The lowering follows the library release by release only through the two private
post-processing methods it calls; a rename there fails its tests, not a prediction. Nothing in the predictor changes
for the compiler.

**Example.**

```python
from raidar.lowering import traceable
from raidar.rfdetr import nested

network = traceable(network)                      # the segmentation head's depthwise convolutions as plain conv2d
outputs = network(nested(pictures))               # [B, 3, H, W] in, no per-picture loop for a trace to count
# the lowered program answers boxes [B, K, 4], scores [B, K], labels [B, K], keep [B, K] (and mask_logits)
```

**What you may change.** The outputs, appending. What must hold: the library's post-processing is called, never
restated; one mirror of `predict` with its two callers; no per-picture loop in the traced path. Pins:
`tests/test_lowering.py` (against the library's pieces on a stand-in network; against the predictor on a real
checkpoint when `RAIDAR_RFDETR_CHECKPOINT` is set, a slow test),
`::test_the_segmentation_head_s_depthwise_convolution_is_traced_as_a_plain_convolution`,
`::test_the_batch_reaches_the_network_as_a_nested_tensor_built_without_a_per_image_loop`,
`::test_a_predictor_that_keeps_the_picture_size_runs_the_network_on_the_picture_as_it_is`.

## 21. An evaluation scores what a stream predicted, and writes its tables beside the run

**Context.** A training dashboard opens a run on its evaluation: mAP, precision, recall and F1 against the
confidence with the optimal point, per class what was found, missed and confused, every box's outcome, and how long
a record takes. Each backend's own `test` task logs per-class mAP as text and a global TP/FP/FN
(`DetectionConfusionMatrix`), and keeps nothing as tables. The dashboard's design fixes where an evaluation lands,
`<run>/evaluation/<set>/`, and that it is a runnable config run from the command line, never a verb.

**Decision.** `DetectionEvaluation` is a runnable that scores a STREAM of records holding the truth and the model's
answer. The stream predicts: its last step is a `ModelPredict` over any model wrapper or package. The evaluation
owns no model and no loop, so it is not the evaluator class §2 forbids: a backend's `test` task is unchanged, and
this is the one scorer every model shares. It computes, numpy only:

- COCO's mAP as pycocotools does it (per image and class the best `max_detections` boxes, greedy matching in score
  order to the most-overlapping free truth box, precision made non-increasing and read at 101 recall points), held
  to torchmetrics' `MeanAveragePrecision` on random sets. A degenerate box (negative width) is the one place they
  part: pycocotools ignores it through its negative area;
- the outcomes at each confidence 0.00 … 1.00: matched in its own class first — a box's own-class match never
  depends on boxes scoring less, so a confidence only takes matches away — then a left-over truth box paired with a
  left-over box of another class (misclassified); the rest missed and false alarms;
- every box's outcome as STRETCHES of confidence: a row per stretch over which its outcome and its pair hold
  (`from`, `to`), so a reader lists a confusion cell's boxes at any confidence without the evaluation run again;
- the time from asking the stream for a record to having it, median over the set, and the device the `ModelPredict`
  step moved its model to (`ModelPredict.resolved_device`).

**Consequences.** `<run_folder>/evaluation/<name>/` is written whole — built in a hidden folder beside it and moved
in place — and a second evaluation replaces the first. `summary.yaml` names every table under `files`; the tables
are listed in the module docstring of `raidar/detection_evaluation.py`. The model answers EVERY box
(`score_threshold: 0.0`): the confidence is the evaluation's to sweep.

**Example.** `examples/evaluate_cppe5.yaml`, run with `recordstream run`:

```yaml
runnable: !class:raidar.detection_evaluation.DetectionEvaluation
  run_folder: ./runs/rfdetr_cppe5
  name: cppe5-test
  records: !class:recordstream.core.stream.Stream
    source: ...                                   # the test split, its truth under `target`
    ops:
      - !class:recordstream.ops.predict.ModelPredict
        model: !class:raidar.rfdetr.RFDETRPredictor {checkpoint_path: ./runs/rfdetr_cppe5/checkpoint_best_total.pth}
        kind: detection
        output: predictions
```

Measured on that RF-DETR nano run (29 test pictures, 207 boxes, Apple M3 Pro GPU): mAP 50:95 0.348 and mAP 50 0.601,
against 0.344 and 0.578 RF-DETR's own loop logged on the same split; optimal confidence 0.25 (F1 0.68); 34 ms a
record; 5 s in all.

**What you may change.** The files' columns grow by appending; a new table is a new file named in `summary.yaml`'s
`files`. What must hold: the stream predicts, the folder is written whole, the mAP stays torchmetrics' — pins in
`tests/test_detection_evaluation.py`.

---

## 22. A label file is the mark that a picture was looked at

**Context.** A folder being annotated holds three kinds of picture: one with boxes, one a person looked at and
found nothing in, and one nobody looked at yet. `YoloSource` read the last two alike — a `target` of no boxes —
because it built the entry for every picture, label file or not, and `YoloSink` wrote an empty label file for a
record that carried no `target`. So a count of what is left to annotate, and a filter on it, had nothing to go by,
and a round trip through the sink turned every picture not labelled into one found empty. A type of its own for
"nothing here" was weighed and refused: an empty set already says it, in the YOLO format too, where an empty label
file is how a picture of background is written.

**Decision.** The entry being there is the mark, and the label file is how the folder spells it.

- `YoloSource`: a label file with lines is the picture's boxes; an EMPTY label file is a `target` of no boxes; a
  picture WITHOUT a label file gives a record with no `target` entry.
- `YoloSink`: a record with boxes writes its lines; a record whose `target` holds no boxes writes an empty label
  file; a record without `target` writes its picture alone — no label file, and no `label` in its `metadata.jsonl`
  row.
- The annotation source graph (`raidar/annotaide/coco_or_yolo_dataset_source.yaml`) requires only the picture and
  declares `optional_records: {target: Boxes}`.

**Consequences.** A reader counts and filters the pictures still to label with what recordstream already has: a
record without the entry is left out of a count over that entry, and `FilterSource {key: target, drop_missing:
true}` keeps the ones a person looked at. A graph contract that REQUIRES `target` on every record refuses such a
folder at the first picture without a label file (`record #3 has no entry 'target' (expected Boxes)`), which is
why the annotation graph declares the entry optional: the picture not labelled yet is the one a person opens it
for. The COCO sidecar the sink writes still lists every picture, with no annotation for one found empty and for
one not labelled alike: a COCO file has no spelling for the difference, and `CocoSource` gives every image a
`target`. `DetectionEvaluation` refuses a record without its truth by name (`record 7 has no 'target'`), so a set
with a picture not labelled is never scored as if that picture held nothing. What a training does with a record
without `target` is not decided here (`TASKS.md`).

**Example.** One split, three pictures, read by `YoloSource` and written back by `YoloSink`:

| `labels/<split>/` | the record read | written back |
|---|---|---|
| `000000.txt`, one line | `target`: 1 box | `000000.txt`, one line |
| `000001.txt`, empty | `target`: 0 boxes | `000001.txt`, empty |
| no `000002.txt` | no `target` entry | the picture, and no `000002.txt` |

**What you may change.** How a reader of another format spells the three kinds. What must hold: a picture without
a label file never reads as an empty `target`, a record without `target` never writes a label file, and "nothing
here" stays an empty set, never a type — pins `tests/test_yolo_source.py::TestAPictureNotLabelled`,
`tests/test_yolo_sink.py::test_a_record_without_a_target_writes_its_picture_and_no_label_file`,
`tests/test_annotation_source.py::test_a_picture_not_labelled_yet_is_delivered_without_a_target`.

## 23. Boxes are written back into the label files they came from

**Context.** In the annotation workspace a person could open a YOLO or COCO folder, draw on a picture and have nowhere
to save it: the boxes stayed in the workspace's own file, and the folder a training reads still said what it said
before. `YoloSink` is no answer: it writes a NEW folder, every picture again, from records that carry everything.

**Decision.** `LabelUpdateSink`, an `AnnotationStorage`: it writes a record's boxes into the files the record names as
its source (`yolo_source`, `coco_source`), and nothing else.

- **In place, no copy.** The label files are what a person is editing; a second set beside them would be two truths.
- **Both kinds where both are there.** A folder `YoloSink` wrote with a COCO sidecar holds the same boxes twice, and a
  reader is free to take either.
- **Only what changed.** A record whose boxes are the file's own is not written. In a picture that is, a box found
  again keeps its line or its annotation whole — a YOLO line may be an outline, a COCO annotation may carry an area,
  a score or a note the record never had — and a box given another class keeps all but its class.
- **Checked first, written last.** A record is checked when it comes and the files are written in `flush()`, each whole
  and moved over the old one. One refused record leaves every file as it was.
- **Refused:** a class the folder does not name, boxes on a picture of another size than its file's, a record that
  names no label file, and a folder `RelabelLabels` changed: its labels are made from the kept originals (§16), so a
  box written into them would be gone at the next relabelling.

**Consequences.** A reader already open must see what was written: `YoloSource` opens a label file on every read, and
`CocoSource` now reads its one file again when the file changed on disk. A picture nobody labelled gets its first
label file from here, empty when a person found nothing (§22). An annotation's number in the COCO file is the next
free one; the numbers of the others do not move.

**Example.** `b.txt` holds an outline of class 0 and a box of class 1; a person deletes the box and draws another:

| before | after |
|---|---|
| `0 0.1 0.1 0.3 0.1 0.2 0.4` | `0 0.1 0.1 0.3 0.1 0.2 0.4` |
| `1 0.5 0.5 0.1 0.1` | `1 0.800000 0.800000 0.100000 0.100000` |

**What you may change.** How near a box must lie to be the file's own (`SAME_BOX_PX`), and which other layouts are
written. What must hold: an untouched box keeps its line, a refused record changes no file, and both kinds of labels
of one folder say the same afterwards — pins `tests/test_label_update_sink.py`,
`tests/test_annotation_source.py::TestInTheAnnotationWorkspace`.
