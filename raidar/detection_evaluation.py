"""``DetectionEvaluation`` — a detector scored on one evaluation set, its tables written beside its run.

The evaluation is a runnable (``recordstream run examples/evaluate_cppe5.yaml``): its ``records`` are a stream whose
records hold the truth (a :class:`~recordstream.Boxes`, ``target``) and the model's answer (a ``Boxes`` with scores,
``predictions``) — the stream does the predicting, a :class:`~recordstream.ops.predict.ModelPredict` step at its end,
so any model a wrapper answers for is evaluated the same way. It writes ``<run>/evaluation/<name>/``:

==================  ==============================================================================================
``summary.yaml``    COCO-style mAP (IoU 0.50, 0.75, 0.50:0.95), precision, recall and F1 at the optimal confidence
                    (where F1 peaks), the median time per record and the device the model ran on; ``picture``, the
                    median height and width of the pictures the truth lies on (``Boxes.canvas``), when they name it
``thresholds.csv``  precision, recall, F1 and their counts at each confidence 0.00, 0.01 … 1.00
``per_class.csv``   per class at each confidence: its truth boxes, correct, misclassified, missed; its false alarms
``confusion.csv``   per confidence: truth class × predicted class, ``background`` the column of the missed boxes and
                    the row of the false alarms
``classes.csv``     per class: its truth boxes, AP at IoU 0.50 and 0.50:0.95
``pr.csv``          per class (and ``all``): precision at the 101 recall points COCO samples, at ``iou_threshold``
``outcomes.csv``    every box, truth and predicted, with its outcome at every confidence: a row per stretch of
                    confidences (``from`` … ``to``) it holds one outcome and one pair over; a predicted box has none
                    above its score. With ``recall_by`` a truth box also lists its ``value`` and ``band``
``records.csv``     every record: its id (the ``record`` of ``outcomes.csv``) and the file it was read from, its
                    ``file`` entry (blank when it names none) — what a reader opens a box's record by
``recall_by.csv``   with ``recall_by`` set: per confidence, class (and ``all``) and band of a value every truth box
                    carries (``Boxes.extras[recall_by]``, its SNR): the truth boxes in the band, those found, recall
==================  ==============================================================================================

**mAP is COCO's** (pycocotools' ``evaluate``/``accumulate``, bbox, every area): per image and class the
``max_detections`` best-scoring boxes, each matched in score order to the unmatched truth box of its class it overlaps
most, at least by the IoU; precision made non-increasing and read at the 101 recall points; a class with no truth box
counts for nothing. ``tests/test_detection_evaluation.py`` holds it to torchmetrics' ``MeanAveragePrecision``.

**An outcome at a confidence** uses every predicted box scoring at least it, matched the same way at ``iou_threshold``:
a truth box matched is *correct*; one left is *misclassified* when a box of another class left over overlaps it (paired
in score order, the most overlapping first), else *missed*; a predicted box left is a *false alarm*. A box's match
in its own class never depends on boxes scoring less, so raising the confidence only takes matches away.

**The time is the record's**: from asking the stream for it to having it, so the reading, the rendering and the
prediction all count; the median over the records. The device is the one the stream's ``ModelPredict`` moved its
model to.
"""

import csv
import math
import os
import platform
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import yaml
from confluid import configurable
from loggair import get_logger

logger = get_logger(__name__)

#: The folder under a run every evaluation lies in, one folder per evaluation set.
EVALUATION_DIR = "evaluation"
#: The class name of no box: the confusion's column of missed boxes and its row of false alarms.
BACKGROUND = "background"
#: The confidences the tables are written at.
CONFIDENCES: Tuple[float, ...] = tuple(round(step / 100, 2) for step in range(101))
#: The IoUs COCO averages its mAP over, 0.50 … 0.95.
COCO_IOUS: Tuple[float, ...] = tuple(round(0.5 + 0.05 * step, 2) for step in range(10))
#: The recall points COCO reads precision at.
RECALLS = np.linspace(0.0, 1.0, 101)
#: What each file holds — the names ``summary.yaml`` lists.
FILES = {
    "thresholds": "thresholds.csv",
    "per_class": "per_class.csv",
    "confusion": "confusion.csv",
    "classes": "classes.csv",
    "pr": "pr.csv",
    "outcomes": "outcomes.csv",
    "records": "records.csv",
}
#: The recall per band of a truth box's value, written when ``recall_by`` names one.
RECALL_BY_FILE = "recall_by.csv"
#: The band of a truth box without the value.
NO_VALUE = "none"
#: Each box's outcome, by the side it is on.
TRUTH_OUTCOMES = ("correct", "misclassified", "missed")
PREDICTION_OUTCOMES = ("correct", "misclassified", "false_alarm", "below")


# ---------------------------------------------------------------------------------------------- one record's boxes


class Scored:
    """One record's boxes: the truth and the prediction, their classes as names, the prediction in score order."""

    def __init__(
        self,
        record_id: str,
        truth_boxes: np.ndarray,
        truth_classes: Sequence[str],
        boxes: np.ndarray,
        classes: Sequence[str],
        scores: np.ndarray,
        truth_values: Optional[Sequence[Optional[float]]] = None,
        canvas: Optional[Tuple[int, int]] = None,
        file: str = "",
    ) -> None:
        order = np.argsort(-scores, kind="mergesort")  # pycocotools' order: highest first, ties as given
        self.record_id = record_id
        self.truth_boxes = truth_boxes.reshape(-1, 4).astype(np.float64)
        self.truth_classes = list(truth_classes)
        self.boxes = boxes.reshape(-1, 4).astype(np.float64)[order]
        self.classes = [classes[i] for i in order]
        self.scores = scores.astype(np.float64)[order]
        self.iou = box_iou(self.boxes, self.truth_boxes)
        #: Each truth box's value the recall is read by (``recall_by``), ``None`` where it has none.
        self.truth_values: List[Optional[float]] = (
            list(truth_values) if truth_values is not None else [None] * len(self.truth_classes)
        )
        #: The picture the boxes lie on, ``(height, width)``, when the truth names it.
        self.canvas = canvas
        #: The file the record was read from, blank when it names none.
        self.file = file
        self._matched: Dict[float, np.ndarray] = {}

    def matched(self, iou_threshold: float) -> np.ndarray:
        """Each predicted box's truth box in its own class (its place), or -1 — every box, in score order."""
        if iou_threshold not in self._matched:
            self._matched[iou_threshold] = match(
                self.iou, self.classes, self.truth_classes, iou_threshold, range(len(self.classes))
            )
        return self._matched[iou_threshold]


def _band_names(edges: Sequence[float]) -> List[str]:
    """Each band's name, lowest first: ``< e0``, ``e0 … e1``, …, ``>= eN``, then the band of no value."""
    if not edges:
        return ["all values", NO_VALUE]
    names = [f"< {_edge(edges[0])}"]
    names += [f"{_edge(low)} … {_edge(high)}" for low, high in zip(edges, edges[1:])]
    return names + [f">= {_edge(edges[-1])}", NO_VALUE]


def _edge(value: float) -> str:
    return f"{value:g}"


def _band_of(value: Optional[float], edges: Sequence[float]) -> int:
    """The band (its place in :func:`_band_names`) a value lies in: a band holds its low edge, not its high one."""
    if value is None:
        return len(edges) + 1 if edges else 1
    return int(np.searchsorted(np.asarray(edges, dtype=float), value, side="right")) if edges else 0


def _canvas(boxes: Any) -> Optional[Tuple[int, int]]:
    """The ``(height, width)`` of the picture ``boxes`` lie on (``Boxes.canvas``), ``None`` when it names none."""
    canvas = getattr(boxes, "canvas", None)
    if canvas is None or len(canvas) != 2:
        return None
    return int(canvas[0]), int(canvas[1])


def box_iou(boxes: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """``[P, T]`` intersection over union of xyxy boxes — COCO's: a box's area its width times its height."""
    if not len(boxes) or not len(truth):
        return np.zeros((len(boxes), len(truth)))
    x0 = np.maximum(boxes[:, None, 0], truth[None, :, 0])
    y0 = np.maximum(boxes[:, None, 1], truth[None, :, 1])
    x1 = np.minimum(boxes[:, None, 2], truth[None, :, 2])
    y1 = np.minimum(boxes[:, None, 3], truth[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    truth_area = (truth[:, 2] - truth[:, 0]) * (truth[:, 3] - truth[:, 1])
    union = area[:, None] + truth_area[None, :] - inter
    return np.where(union > 0, inter / np.where(union > 0, union, 1), 0.0)


def match(
    iou: np.ndarray,
    classes: Sequence[str],
    truth_classes: Sequence[str],
    iou_threshold: float,
    order: Iterable[int],
    same_class: bool = True,
    free: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Each predicted box (taken in ``order``) matched to the free truth box it overlaps most, at least by
    ``iou_threshold`` — of its own class, or, ``same_class`` off, of another — as pycocotools matches: -1 for none."""
    found = np.full(len(classes), -1, dtype=np.int64)
    taken = np.zeros(len(truth_classes), dtype=bool) if free is None else ~free
    least = min(iou_threshold, 1 - 1e-10)
    for p in order:
        best, best_iou = -1, least
        for t in range(len(truth_classes)):
            if taken[t] or (classes[p] == truth_classes[t]) != same_class:
                continue
            if iou[p, t] < best_iou:
                continue
            best, best_iou = t, iou[p, t]
        if best >= 0:
            taken[best] = True
            found[p] = best
    return found


class Outcome:
    """One record's boxes at one confidence: each truth box's and each predicted box's outcome, and its pair."""

    def __init__(self, scored: Scored, confidence: float, iou_threshold: float) -> None:
        kept = int(np.sum(scored.scores >= confidence))  # in score order, the kept boxes come first
        own = scored.matched(iou_threshold)[:kept]
        self.kept = kept
        self.truth = ["missed"] * len(scored.truth_classes)
        self.truth_pair = np.full(len(scored.truth_classes), -1, dtype=np.int64)
        self.prediction = ["false_alarm"] * kept + ["below"] * (len(scored.classes) - kept)
        self.prediction_pair = np.full(len(scored.classes), -1, dtype=np.int64)
        for p, t in enumerate(own):
            if t >= 0:
                self.truth[t], self.prediction[p] = "correct", "correct"
                self.truth_pair[t], self.prediction_pair[p] = p, t
        free = np.array([outcome == "missed" for outcome in self.truth], dtype=bool)
        left = [p for p in range(kept) if own[p] < 0]
        other = match(scored.iou, scored.classes, scored.truth_classes, iou_threshold, left, False, free)
        for p in left:
            t = int(other[p])
            if t >= 0:
                self.truth[t], self.prediction[p] = "misclassified", "misclassified"
                self.truth_pair[t], self.prediction_pair[p] = p, t


# ---------------------------------------------------------------------------------------------- COCO's mAP


def average_precision(
    records: Sequence[Scored], cls: str, iou_threshold: float, max_detections: int
) -> Tuple[Optional[float], np.ndarray]:
    """COCO's AP of class ``cls`` at ``iou_threshold`` and its precision at :data:`RECALLS` — ``None`` (and no
    precision) when the class has no truth box."""
    truths = sum(record.truth_classes.count(cls) for record in records)
    if not truths:
        return None, np.full(len(RECALLS), np.nan)
    scores: List[float] = []
    hits: List[bool] = []
    for record in records:
        mine = [p for p, name in enumerate(record.classes) if name == cls][:max_detections]
        found = match(record.iou, record.classes, record.truth_classes, iou_threshold, mine)
        scores.extend(record.scores[mine].tolist())
        hits.extend(bool(found[p] >= 0) for p in mine)
    order = np.argsort(-np.array(scores), kind="mergesort")
    tp = np.cumsum(np.array(hits, dtype=bool)[order])
    fp = np.cumsum(~np.array(hits, dtype=bool)[order])
    recall = tp / truths
    precision = tp / np.maximum(tp + fp, np.spacing(1))
    for i in range(len(precision) - 1, 0, -1):  # non-increasing, as pycocotools makes it
        precision[i - 1] = max(precision[i - 1], precision[i])
    sampled = np.zeros(len(RECALLS))
    places = np.searchsorted(recall, RECALLS, side="left")
    for r, place in enumerate(places):
        if place < len(precision):
            sampled[r] = precision[place]
    return float(np.mean(sampled)), sampled


# ---------------------------------------------------------------------------------------------- the runnable


def _array(value: Any) -> np.ndarray:
    if value is None:
        return np.zeros(0)
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    return np.asarray(value)


def _classes(labels: np.ndarray, vocabulary: Optional[Sequence[str]], names: Mapping[int, str]) -> List[str]:
    """Each label as its class's name: a number through ``names`` (the evaluation's), else through the boxes' own
    vocabulary, else the number itself; a name as it is."""
    out = []
    for label in labels.tolist():
        if isinstance(label, (int, float)) and not isinstance(label, bool) and float(label).is_integer():
            number = int(label)
            if number in names:
                out.append(names[number])
            elif vocabulary and 0 <= number < len(vocabulary):
                out.append(str(vocabulary[number]))
            else:
                out.append(str(number))
        else:
            out.append(str(label))
    return out


def _rounded(value: Optional[float]) -> Any:
    return None if value is None or (isinstance(value, float) and math.isnan(value)) else round(float(value), 6)


def _write_csv(path: Path, columns: Sequence[str], rows: Iterable[Sequence[Any]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for row in rows:
            writer.writerow(["" if value is None else value for value in row])


def _ratio(part: int, whole: int) -> Optional[float]:
    return part / whole if whole else None


def _stretch(
    opened: Dict[str, List[Optional[List[Any]]]],
    stretches: List[Tuple[int, str, int, List[Any]]],
    place: int,
    confidence: float,
    outcome: Outcome,
) -> None:
    """Carry each box's stretch of one outcome on to ``confidence``, or close it and open the next — ``[from, to,
    outcome, pair]``; a predicted box under the confidence holds none (it is ``below`` there)."""
    for side, outcomes, pairs in (
        ("truth", outcome.truth, outcome.truth_pair),
        ("prediction", outcome.prediction, outcome.prediction_pair),
    ):
        for box, (what, pair) in enumerate(zip(outcomes, pairs.tolist())):
            stretch = opened[side][box]
            if stretch is not None and (stretch[2], stretch[3]) == (what, pair):
                stretch[1] = confidence
                continue
            if stretch is not None:
                stretches.append((place, side, box, stretch))
            opened[side][box] = None if what == "below" else [confidence, confidence, what, pair]


@configurable
class DetectionEvaluation:
    """A detector scored on one evaluation set, written to ``<run>/evaluation/<name>/`` (the module's table).

    Args:
        records: The evaluation set's records, each with its truth and the model's answer — a stream whose last step
            is a ``ModelPredict`` (``kind: detection``).
        run_folder: The folder of the run evaluated; the evaluation is written under it, in ``evaluation/<name>/``
            (never ``run``, which would shadow :meth:`run`).
        name: The evaluation set's name — its folder under the run's ``evaluation/``.
        truth: The record entry holding the truth boxes.
        predictions: The record entry holding the predicted boxes, with their scores.
        class_names: Each class id → its name; a box's own vocabulary (``Boxes.classes``) names the ids it leaves
            out — the truth's for a predicted box that carries none — and an id no one names is its number.
        iou_threshold: How much a predicted box overlaps a truth box to find it, for the outcomes and the curves.
        max_detections: COCO's cap: the best-scoring boxes of a class on one record its mAP counts.
        recall_by: A value each truth box carries in its ``Boxes.extras`` (``region_snr_db``): the recall is also
            written per band of it (``recall_by.csv``). Blank writes no such table.
        recall_edges: The edges of the bands, rising (``[0, 5, 10]``: under 0, 0 to 5, 5 to 10, 10 and over); empty
            cuts the truth boxes' values into five bands of as many boxes each.
        file: The record entry naming the file the record was read from, listed in ``records.csv``.
    """

    def __init__(
        self,
        records: Any = None,  # a stream of records — any iterable of mappings
        run_folder: str = "",
        name: str = "",
        truth: str = "target",
        predictions: str = "predictions",
        class_names: Optional[Dict[int, str]] = None,
        iou_threshold: float = 0.5,
        max_detections: int = 100,
        recall_by: str = "",
        recall_edges: Optional[List[float]] = None,
        file: str = "file",
    ) -> None:
        self.records = records
        self.run_folder = str(run_folder)
        self.name = str(name)
        self.truth = str(truth)
        self.predictions = str(predictions)
        self.class_names = {int(k): str(v) for k, v in (class_names or {}).items()}
        self.iou_threshold = float(iou_threshold)
        self.max_detections = int(max_detections)
        self.recall_by = str(recall_by or "")
        self.recall_edges = [float(edge) for edge in recall_edges] if recall_edges else []
        self.file = str(file or "")

    @property
    def run_path(self) -> Path:
        return Path(os.path.expanduser(os.path.expandvars(self.run_folder)))

    def folder(self) -> Path:
        """Where the evaluation is written: ``<run>/evaluation/<name>/``."""
        return self.run_path / EVALUATION_DIR / self.name

    def _check(self) -> None:
        if self.records is None:
            raise ValueError("DetectionEvaluation needs `records`: the evaluation set, predicted by its last step")
        if not self.run_folder or not self.name:
            raise ValueError("DetectionEvaluation needs `run_folder` (the run's) and `name` (the evaluation set's)")
        if not 0 < self.iou_threshold <= 1:
            raise ValueError(f"DetectionEvaluation: iou_threshold is in (0, 1], got {self.iou_threshold}")
        if any(b <= a for a, b in zip(self.recall_edges, self.recall_edges[1:])):
            raise ValueError(f"DetectionEvaluation: recall_edges rise, got {self.recall_edges}")

    def _ids(self) -> Iterator[str]:
        try:
            from recordstream.record_id import record_ids

            yield from record_ids(self.records)
        except Exception as exc:  # noqa: BLE001 - a stream that cannot name its records is numbered
            logger.debug(f"DetectionEvaluation: the records are numbered ({exc})")
        count = 0
        while True:
            yield str(count)
            count += 1

    def _scored(self) -> Tuple[List[Scored], List[float]]:
        """Every record's boxes, and how long each record took to come."""
        scored: List[Scored] = []
        times: List[float] = []
        ids = self._ids()
        records = iter(self.records)
        while True:
            started = time.perf_counter()
            try:
                record = next(records)
            except StopIteration:
                break
            times.append(time.perf_counter() - started)
            record_id = record.get("id") or record.get("record_id") or next(ids)
            truth, found = record.get(self.truth), record.get(self.predictions)
            if truth is None or found is None:
                missing = self.truth if truth is None else self.predictions
                raise ValueError(
                    f"DetectionEvaluation: record {record_id} has no {missing!r} — the truth is `truth`, the "
                    "model's answer `predictions` (a ModelPredict step's `output`)"
                )
            scores = _array(getattr(found, "scores", None))
            boxes = _array(getattr(found, "boxes", None))
            if len(scores) != len(boxes.reshape(-1, 4)):
                raise ValueError(f"DetectionEvaluation: record {record_id}'s predicted boxes carry no scores")
            scored.append(
                Scored(
                    str(record_id),
                    _array(getattr(truth, "boxes", None)),
                    _classes(_array(getattr(truth, "labels", None)), getattr(truth, "classes", None), self.class_names),
                    boxes,
                    _classes(
                        _array(getattr(found, "labels", None)),
                        getattr(found, "classes", None) or getattr(truth, "classes", None),
                        self.class_names,
                    ),
                    scores,
                    self._truth_values(truth, str(record_id)),
                    _canvas(truth),
                    self._file(record),
                )
            )
        return scored, times

    def _file(self, record: Mapping[str, Any]) -> str:
        """The file the record names under ``file``, blank when it names none."""
        named = record.get(self.file) if self.file else None
        return str(named) if isinstance(named, (str, os.PathLike)) else ""

    def _truth_values(self, truth: Any, record_id: str) -> Optional[List[Optional[float]]]:
        """The ``recall_by`` value of each truth box, ``None`` for one without — or ``None`` when none is asked."""
        if not self.recall_by:
            return None
        count = len(_array(getattr(truth, "boxes", None)).reshape(-1, 4))
        column = (getattr(truth, "extras", None) or {}).get(self.recall_by)
        if column is None:
            return [None] * count
        values = list(_array(column).reshape(-1).tolist())
        if len(values) != count:
            raise ValueError(
                f"DetectionEvaluation: record {record_id}'s truth holds {len(values)} {self.recall_by!r} values for "
                f"{count} boxes — the column is a value per box"
            )
        return [None if v is None or not math.isfinite(float(v)) else float(v) for v in values]

    def _bands(self, records: Sequence[Scored]) -> List[float]:
        """The band edges: ``recall_edges``, else the truth values cut into five bands of as many boxes each."""
        if self.recall_edges:
            return list(self.recall_edges)
        values = [v for record in records for v in record.truth_values if v is not None]
        if not values:
            return []
        return sorted({_rounded(float(q)) for q in np.quantile(values, [0.2, 0.4, 0.6, 0.8])})

    def _device(self) -> str:
        devices = [str(getattr(op, "resolved_device", "") or "") for op in getattr(self.records, "ops", None) or []]
        return ", ".join(dict.fromkeys(device for device in devices if device))

    def _class_order(self, records: Sequence[Scored]) -> List[str]:
        seen = {name for record in records for name in record.truth_classes + record.classes}
        named = [name for _, name in sorted(self.class_names.items())]
        return named + sorted(seen - set(named))

    def run(self) -> Dict[str, Any]:
        """Score the records and write the evaluation's folder; answers its summary."""
        self._check()
        records, times = self._scored()
        classes = self._class_order(records)
        logger.info(f"DetectionEvaluation: {len(records)} records of {self.name!r} scored; writing the tables")
        writing = self.folder().with_name(f".{self.name}.writing")
        if writing.exists():
            shutil.rmtree(writing)
        writing.mkdir(parents=True)

        # COCO's mAP and each class's AP; the precision-recall curves at the evaluation's IoU.
        ap: Dict[Tuple[str, float], Optional[float]] = {}
        curves: Dict[str, np.ndarray] = {}
        for cls in classes:
            for iou in sorted(set(COCO_IOUS) | {self.iou_threshold}):
                ap[(cls, iou)], sampled = average_precision(records, cls, iou, self.max_detections)
                if iou == self.iou_threshold:
                    curves[cls] = sampled

        def mean_ap(ious: Sequence[float]) -> Optional[float]:
            values = [value for cls in classes for iou in ious if (value := ap[(cls, iou)]) is not None]
            return float(np.mean(values)) if values else None

        truths = {cls: sum(record.truth_classes.count(cls) for record in records) for cls in classes}
        _write_csv(
            writing / FILES["classes"],
            ["class", "truth", "AP_50", "AP_50_95"],
            (
                [
                    cls,
                    truths[cls],
                    _rounded(ap[(cls, 0.5)]),
                    _rounded(
                        float(np.mean([ap[(cls, iou)] for iou in COCO_IOUS])) if ap[(cls, 0.5)] is not None else None
                    ),
                ]
                for cls in classes
            ),
        )
        rows: List[List[Any]] = []
        drawn = [cls for cls in classes if truths[cls]]
        for cls in drawn + (["all"] if drawn else []):
            curve = curves[cls] if cls != "all" else np.mean([curves[c] for c in drawn], axis=0)
            rows.extend([cls, _rounded(r), _rounded(p)] for r, p in zip(RECALLS, curve))
        _write_csv(writing / FILES["pr"], ["class", "recall", "precision"], rows)

        # The outcomes at every confidence: the counts, per class, and the confusion.
        threshold_rows: List[List[Any]] = []
        class_rows: List[List[Any]] = []
        confusion_rows: List[List[Any]] = []
        best: Tuple[float, float] = (-1.0, 0.0)
        edges = self._bands(records) if self.recall_by else []
        band_names = _band_names(edges)
        banded = [[_band_of(v, edges) for v in record.truth_values] for record in records]
        recall_rows: List[List[Any]] = []
        # Each box's outcome as the confidence rises: a stretch of confidences per outcome and pair it has.
        open_stretches: List[Dict[str, List[Optional[List[Any]]]]] = [
            {"truth": [None] * len(record.truth_classes), "prediction": [None] * len(record.classes)}
            for record in records
        ]
        stretches: List[Tuple[int, str, int, List[Any]]] = []
        for confidence in CONFIDENCES:
            counts = {cls: dict.fromkeys(("correct", "misclassified", "missed", "false_alarm"), 0) for cls in classes}
            confusion: Dict[Tuple[str, str], int] = {}
            kept = 0
            found_in: Dict[Tuple[str, int], List[int]] = {}
            for place, record in enumerate(records):
                outcome = Outcome(record, confidence, self.iou_threshold)
                kept += outcome.kept
                _stretch(open_stretches[place], stretches, place, confidence, outcome)
                for t, (cls, what) in enumerate(zip(record.truth_classes, outcome.truth)):
                    counts[cls][what] += 1
                    if self.recall_by:
                        for key in ((cls, banded[place][t]), ("all", banded[place][t])):
                            tally = found_in.setdefault(key, [0, 0])
                            tally[0] += 1
                            tally[1] += what == "correct"
                    pair = outcome.truth_pair[t]
                    named = record.classes[pair] if pair >= 0 else BACKGROUND
                    confusion[(cls, named)] = confusion.get((cls, named), 0) + 1
                for cls, what in zip(record.classes, outcome.prediction):
                    if what == "false_alarm":
                        counts[cls]["false_alarm"] += 1
                        confusion[(BACKGROUND, cls)] = confusion.get((BACKGROUND, cls), 0) + 1
            tp = sum(count["correct"] for count in counts.values())
            fp = kept - tp
            fn = sum(truths.values()) - tp
            precision, recall = _ratio(tp, tp + fp), _ratio(tp, tp + fn)
            f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
            if f1 > best[0]:
                best = (f1, confidence)
            threshold_rows.append([confidence, tp, fp, fn, _rounded(precision), _rounded(recall), _rounded(f1)])
            class_rows.extend(
                [confidence, cls, truths[cls]] + [counts[cls][what] for what in counts[cls]] for cls in classes
            )
            recall_rows.extend(
                [confidence, cls, band_names[band], truth, found, _rounded(_ratio(found, truth))]
                for (cls, band), (truth, found) in sorted(
                    found_in.items(), key=lambda item: ((classes + ["all"]).index(item[0][0]), item[0][1])
                )
            )
            confusion_rows.extend(
                [confidence, truth_cls, predicted, confusion[(truth_cls, predicted)]]
                for truth_cls in classes + [BACKGROUND]
                for predicted in classes + [BACKGROUND]
                if (truth_cls, predicted) in confusion
            )
        _write_csv(
            writing / FILES["thresholds"],
            ["confidence", "tp", "fp", "fn", "precision", "recall", "F1"],
            threshold_rows,
        )
        _write_csv(
            writing / FILES["per_class"],
            ["confidence", "class", "truth", "correct", "misclassified", "missed", "false_alarm"],
            class_rows,
        )
        _write_csv(writing / FILES["confusion"], ["confidence", "truth", "predicted", "count"], confusion_rows)
        files = dict(FILES)
        if self.recall_by:
            files["recall_by"] = RECALL_BY_FILE
            _write_csv(
                writing / RECALL_BY_FILE, ["confidence", "class", "band", "truth", "found", "recall"], recall_rows
            )

        # Every box's outcome at every confidence, a row per stretch of confidences it holds one outcome over.
        optimal = best[1]
        for place, sides in enumerate(open_stretches):
            for side, opened in sides.items():
                stretches.extend((place, side, box, stretch) for box, stretch in enumerate(opened) if stretch)
        box_rows = []
        for place, side, box, (start, end, what, pair) in sorted(
            stretches, key=lambda s: (s[0], s[1] != "truth", s[2], s[3][0])
        ):
            record = records[place]
            truth_side = side == "truth"
            corners = record.truth_boxes[box] if truth_side else record.boxes[box]
            cls = record.truth_classes[box] if truth_side else record.classes[box]
            paired = (record.classes[pair] if truth_side else record.truth_classes[pair]) if pair >= 0 else None
            overlap = (record.iou[pair, box] if truth_side else record.iou[box, pair]) if pair >= 0 else None
            row = (
                [record.record_id, side, box]
                + [_rounded(v) for v in corners]
                + [cls, None if truth_side else _rounded(record.scores[box]), start, end, what]
                + [pair if pair >= 0 else None, paired, _rounded(overlap)]
            )
            if self.recall_by:  # a truth box's value and its band; a predicted box has neither
                value = record.truth_values[box] if truth_side else None
                row += [_rounded(value), band_names[banded[place][box]] if truth_side else None]
            box_rows.append(row)
        _write_csv(
            writing / FILES["outcomes"],
            ["record", "side", "box", "x0", "y0", "x1", "y1", "class", "score", "from", "to", "outcome", "pair"]
            + ["paired_class", "iou"]
            + (["value", "band"] if self.recall_by else []),
            box_rows,
        )

        _write_csv(writing / FILES["records"], ["record", "file"], [[r.record_id, r.file] for r in records])

        at_best = next(row for row in threshold_rows if row[0] == optimal)
        summary: Dict[str, Any] = {
            "eval_set": self.name,
            "run": str(self.run_path.resolve()),
            "evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "records": len(records),
            "truth_boxes": int(sum(truths.values())),
            "predicted_boxes": int(sum(len(record.classes) for record in records)),
            "classes": classes,
            "iou_threshold": self.iou_threshold,
            "max_detections": self.max_detections,
            "metrics": {
                "mAP_50": _rounded(mean_ap([0.5])),
                "mAP_75": _rounded(mean_ap([0.75])),
                "mAP_50_95": _rounded(mean_ap(COCO_IOUS)),
                "precision": at_best[4],
                "recall": at_best[5],
                "F1": at_best[6],
                "optimal_confidence": optimal,
                "median_time_ms": _rounded(float(np.median(times)) * 1000) if times else None,
            },
            "device": self._device(),
            "machine": platform.machine(),
            "files": files,
        }
        if self.recall_by:
            summary["recall_by"] = {"value": self.recall_by, "edges": edges, "bands": band_names}
        canvases = [record.canvas for record in records if record.canvas is not None]
        if canvases:
            height, width = np.median(np.asarray(canvases, dtype=float), axis=0)
            summary["picture"] = {"height": int(round(height)), "width": int(round(width))}
        (writing / "summary.yaml").write_text(yaml.safe_dump(summary, sort_keys=False))
        final = self.folder()
        if final.exists():
            shutil.rmtree(final)
        os.replace(writing, final)
        logger.info(f"DetectionEvaluation: written to {final}")
        return summary


__all__ = [
    "BACKGROUND",
    "CONFIDENCES",
    "COCO_IOUS",
    "EVALUATION_DIR",
    "FILES",
    "NO_VALUE",
    "RECALL_BY_FILE",
    "DetectionEvaluation",
    "Outcome",
    "Scored",
    "average_precision",
    "box_iou",
    "match",
]
