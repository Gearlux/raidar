# raidar — backlog

Open work for this project. Cross-cutting work lives in the workspace root `TASKS.md`. A finished item is deleted —
git history is the record.

- [ ] **An RF-DETR seg training on Apple's GPU (`mps`) holds about three times the CPU's memory** @medium @perf —
  where: `RFDETRDetector` with a `seg-*` variant and `device: mps`. Measured on an 18 GB M3 Pro (seg-nano, 130
  pictures of 504 x 504, `batch_size=1`, one epoch): 11 GB with torch's defaults, 8.8–9.7 GB with
  `mps_low_watermark: 0.5`, 2.1–3.1 GB on the CPU; at batch size 2 every GPU run reached 13–20 GB and stalled in
  swap. The watermark only bounds torch's cache. Missing: what the GPU path keeps (the mask loss's buffers, the
  cache). Done: the cause is named with a measurement, and either a fix or a README note states the batch size an
  18 GB machine can train at.

- [ ] **What a training does with a picture not labelled yet is not decided** @medium @design — a `YoloSource`
  record without a label file carries no `target` (architecture §22), and each training path meets it differently:
  `stream_rfdetr_dataset._labels_of` reads it as no boxes, so the picture trains as a NEGATIVE;
  `huggingface_detector._record_target` raises a bare `KeyError`; `FcosTargets` refuses the record; Ultralytics and
  RF-DETR's disk mode read the folder themselves and take a picture without a label file for background. Missing:
  the user's decision — refuse by name, skip, or train as background — and one behaviour on every path. Until then
  a training config keeps the labelled records with `FilterSource {key: target, drop_missing: true}`. Done: the
  decision is a rule in `AGENTS.md` with a test per path.

- [ ] **A COCO file cannot say "not labelled"** @small @design — `CocoSource` gives every image a `target`, of no
  boxes when no annotation names it, so in a COCO folder "looked at, nothing there" and "not labelled yet" read the
  same, and `YoloSink`'s COCO sidecar lists a not-labelled picture as an image with no annotations. Missing: a
  spelling for it in the COCO file that other tools still read. Done: a COCO folder round-trips the three kinds of
  picture as a YOLO folder does, or the README says a COCO folder cannot hold the difference.

- [ ] **`test_every_flowed_slot_is_declared_lazy` checks nothing for most runnables** @small @tests —
  `tests/test_lazy_slots.py::_slots_flowed_at_runtime` reads `flow(self.<slot>` from the concrete class's own module
  only, and the flows are in `raidar/detection_base.py`, `raidar/detection_keras.py` and matrainer's bases, so the
  set it compares is empty (`grep "flow(self\." raidar/lightning_detector.py` finds nothing). `RUNNABLES` also leaves
  out `KerasDetector`, `TensorFlowDetector`, `JaxDetector` and `MlxDetector`. Done: the scan walks the modules of
  the class's whole MRO (as `test_the_flow_scan_is_not_vacuous` already does) and `RUNNABLES` lists every runnable
  whose extra is installed.

- [ ] **`YoloSink(layout="rfdetr")` writes a COCO sidecar whose pictures RF-DETR's COCO reader cannot open** @small
  @bug — `raidar/yolo_sink.py` writes `file_name` as the bare `000000.png` into `<split>/_annotations.coco.json`
  while the pictures are in `<split>/images/`: `rfdetr.datasets.coco.CocoDetection(<out>/train,
  <out>/train/_annotations.coco.json)[0]` raises `FileNotFoundError: .../train/000000.png`. The YOLO reader
  (`dataset_file: yolo`, the one the layout is for) is unaffected. Done: either `file_name` is
  `images/000000.png` in this layout with a test that reads a picture through RF-DETR's COCO reader, or the README
  says the sidecar of this layout is not trainable from.

- [ ] **The energy finder: a class-free dense detector for spectrogram pictures** @medium @feature — missing: a
  model module under `raidar/` and its tests. A fully convolutional network with a U-Net trunk (the shape of
  deltaid's U-Net spec) at the picture's resolution and two heads per cell — occupancy (focal binary loss) and the
  log distances to the instance's four edges (the FCOS rectangle head, one class, an overlap loss on occupied
  cells) — decoded by fusing the occupied cells' rectangle votes (overlap ≥ 0.5, occupancy-weighted mean, the mask
  is the voters) and dropping instances under a cell count. Done: it answers the wrappers' eval contract plus masks
  (`boxes`, `scores`, `labels`, `masks`, as `RFDETRPredictor` does) and trains under the torch-family backends; the other engines only when asked. State
  the scope and get it reviewed before any code; the design and its measurement are a signal project's two-stage
  detection design.
