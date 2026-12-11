"""``DetectionEvaluation``: a detector scored on one evaluation set — each box's outcome at a confidence, COCO's mAP
(held to torchmetrics'), and the folder it writes beside the run."""

import csv
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pytest
import yaml
from matrainer.evaluation import read_table
from recordstream import Boxes

from raidar.detection_evaluation import BACKGROUND, CONFIDENCES, DetectionEvaluation, Outcome, Scored, average_precision

NAMES = {0: "cat", 1: "dog"}


def _scored(
    truth: Any,
    truth_classes: Sequence[str],
    boxes: Any,
    classes: Sequence[str],
    scores: Any,
    record_id: str = "r",
) -> Scored:
    return Scored(
        record_id,
        np.array(truth, dtype=float).reshape(-1, 4),
        truth_classes,
        np.array(boxes, dtype=float).reshape(-1, 4),
        classes,
        np.array(scores, dtype=float),
    )


class TestTheOutcomes:
    def test_each_box_is_correct_misclassified_missed_or_a_false_alarm(self) -> None:
        record = _scored(
            truth=[[0, 0, 10, 10], [20, 20, 30, 30], [40, 40, 50, 50]],
            truth_classes=["cat", "dog", "cat"],
            boxes=[[0, 0, 10, 10], [20, 20, 30, 30], [60, 60, 70, 70]],
            classes=["cat", "cat", "dog"],
            scores=[0.9, 0.8, 0.7],
        )
        outcome = Outcome(record, 0.5, 0.5)
        assert outcome.truth == ["correct", "misclassified", "missed"]
        assert outcome.prediction == ["correct", "misclassified", "false_alarm"]
        assert outcome.truth_pair.tolist() == [0, 1, -1]
        assert outcome.prediction_pair.tolist() == [0, 1, -1]

    def test_a_box_scoring_under_the_confidence_counts_for_nothing(self) -> None:
        record = _scored([[0, 0, 10, 10]], ["cat"], [[0, 0, 10, 10]], ["cat"], [0.4])
        assert Outcome(record, 0.4, 0.5).truth == ["correct"]  # at least the confidence: kept
        outcome = Outcome(record, 0.41, 0.5)
        assert (outcome.truth, outcome.prediction, outcome.kept) == (["missed"], ["below"], 0)

    def test_a_box_overlapping_too_little_finds_nothing(self) -> None:
        record = _scored([[0, 0, 10, 10]], ["cat"], [[5, 0, 15, 10]], ["cat"], [0.9])  # IoU 1/3
        assert Outcome(record, 0.0, 0.5).truth == ["missed"]
        assert Outcome(record, 0.0, 0.3).truth == ["correct"]

    def test_the_highest_scoring_box_takes_the_truth_and_a_second_is_a_false_alarm(self) -> None:
        record = _scored([[0, 0, 10, 10]], ["cat"], [[0, 0, 10, 9], [0, 0, 10, 10]], ["cat", "cat"], [0.6, 0.9])
        outcome = Outcome(record, 0.0, 0.5)
        assert outcome.prediction == ["correct", "false_alarm"]  # in score order: the 0.9 box first
        assert record.scores.tolist() == [0.9, 0.6]

    def test_a_truth_found_in_its_own_class_is_never_also_misclassified(self) -> None:
        record = _scored([[0, 0, 10, 10]], ["cat"], [[0, 0, 10, 10], [0, 0, 10, 10]], ["dog", "cat"], [0.9, 0.5])
        outcome = Outcome(record, 0.0, 0.5)
        assert outcome.truth == ["correct"]
        assert outcome.prediction == ["false_alarm", "correct"]
        assert Outcome(record, 0.6, 0.5).truth == ["misclassified"]  # the cat box gone, the dog box finds it


def _random_set(seed: int, images: int = 12) -> List[Scored]:
    rng = np.random.default_rng(seed)
    out = []
    for image in range(images):
        truths = rng.integers(0, 6)
        corners = rng.uniform(0, 80, (truths, 2))
        truth = np.hstack([corners, corners + rng.uniform(5, 30, (truths, 2))])
        truth_classes = [NAMES[int(c)] for c in rng.integers(0, 2, truths)]
        # near copies of the truth, some shifted a lot, plus noise boxes
        copies = truth + rng.normal(0, 3, truth.shape)
        copies[:, 2:] = np.maximum(copies[:, 2:], copies[:, :2] + 1)  # a box a detector gives has a size
        noise_corners = rng.uniform(0, 80, (rng.integers(0, 5), 2))
        noise = np.hstack([noise_corners, noise_corners + rng.uniform(5, 30, noise_corners.shape)])
        boxes = np.vstack([copies, noise]) if len(noise) else copies
        classes = [
            name if rng.uniform() < 0.8 else NAMES[1 - [k for k, v in NAMES.items() if v == name][0]]
            for name in truth_classes
        ] + [NAMES[int(c)] for c in rng.integers(0, 2, len(noise))]
        out.append(_scored(truth, truth_classes, boxes, classes, rng.uniform(0.05, 1.0, len(boxes)), str(image)))
    return out


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_map_is_cocos_as_torchmetrics_computes_it(seed: int) -> None:
    torch = pytest.importorskip("torch")
    detection = pytest.importorskip("torchmetrics.detection")
    records = _random_set(seed)
    ids = {name: number for number, name in NAMES.items()}
    metric = detection.MeanAveragePrecision(iou_type="bbox", class_metrics=True)
    metric.update(
        [
            {
                "boxes": torch.tensor(r.boxes, dtype=torch.float32),
                "scores": torch.tensor(r.scores, dtype=torch.float32),
                "labels": torch.tensor([ids[c] for c in r.classes], dtype=torch.int64),
            }
            for r in records
        ],
        [
            {
                "boxes": torch.tensor(r.truth_boxes, dtype=torch.float32),
                "labels": torch.tensor([ids[c] for c in r.truth_classes], dtype=torch.int64),
            }
            for r in records
        ],
    )
    expected = metric.compute()
    ours: Dict[float, List[Any]] = {
        iou: [average_precision(records, name, iou, 100)[0] for name in NAMES.values()] for iou in (0.5, 0.75)
    }
    assert np.mean(ours[0.5]) == pytest.approx(float(expected["map_50"]), abs=1e-4)
    assert np.mean(ours[0.75]) == pytest.approx(float(expected["map_75"]), abs=1e-4)
    every = [
        np.mean([average_precision(records, name, iou, 100)[0] for iou in np.linspace(0.5, 0.95, 10).round(2)])
        for name in NAMES.values()
    ]
    assert np.mean(every) == pytest.approx(float(expected["map"]), abs=1e-4)
    assert every == pytest.approx([float(v) for v in expected["map_per_class"]], abs=1e-4)


def test_a_class_with_no_truth_counts_for_nothing() -> None:
    record = _scored([[0, 0, 10, 10]], ["cat"], [[0, 0, 10, 10], [50, 50, 60, 60]], ["cat", "dog"], [0.9, 0.8])
    assert average_precision([record], "cat", 0.5, 100)[0] == pytest.approx(1.0)
    assert average_precision([record], "dog", 0.5, 100)[0] is None


# ---------------------------------------------------------------------------------------------- the runnable


class _Predict:
    """A stream's ModelPredict step as the evaluation reads it: the device its model ran on."""

    resolved_device = "cpu"


class _Stream(list):  # type: ignore[type-arg]
    """Records with their truth and prediction, and the stream's steps."""

    ops = [_Predict()]


def _record(
    truth: List[List[float]],
    labels: List[int],
    boxes: List[List[float]],
    found: List[int],
    scores: List[float],
    record_id: Optional[str] = None,
) -> Dict[str, Any]:
    record: Dict[str, Any] = {
        "target": Boxes(boxes=truth, labels=labels),
        "predictions": Boxes(boxes=boxes, labels=found, scores=scores),
    }
    if record_id:
        record["id"] = record_id
    return record


def _records() -> _Stream:
    return _Stream(
        [
            _record(
                [[0, 0, 10, 10], [20, 20, 30, 30]],
                [0, 1],
                [[0, 0, 10, 10], [20, 20, 30, 30]],
                [0, 0],
                [0.9, 0.6],
                "set#a",
            ),
            _record([[0, 0, 10, 10]], [1], [[0, 0, 10, 10], [40, 40, 50, 50]], [1, 1], [0.8, 0.3], "set#b"),
        ]
    )


def _rows(path: Path) -> List[Dict[str, str]]:
    with path.open() as handle:
        return list(csv.DictReader(handle))


def test_a_predicted_box_without_a_vocabulary_is_named_by_the_truths(tmp_path: Path) -> None:
    named = Boxes(boxes=[[0, 0, 10, 10]], labels=[1], classes=["cat", "dog"])
    records = _Stream([{"target": named, "predictions": Boxes(boxes=[[0, 0, 10, 10]], labels=[1], scores=[0.9])}])
    summary = DetectionEvaluation(records=records, run_folder=str(tmp_path), name="test").run()
    assert summary["classes"] == ["dog"] and summary["metrics"]["mAP_50"] == 1.0


class TestTheFolderItWrites:
    def test_every_table_is_written_beside_the_run(self, tmp_path: Path) -> None:
        summary = DetectionEvaluation(
            records=_records(), run_folder=str(tmp_path), name="test", class_names=NAMES
        ).run()
        folder = tmp_path / "evaluation" / "test"
        tables = ["classes", "confusion", "outcomes", "per_class", "pr", "records", "thresholds"]
        assert sorted(summary["files"]) == tables
        assert sorted(p.name for p in folder.iterdir()) == sorted([f"{key}.csv" for key in tables] + ["summary.yaml"])
        assert yaml.safe_load((folder / "summary.yaml").read_text()) == summary
        assert (summary["records"], summary["truth_boxes"], summary["predicted_boxes"]) == (2, 3, 4)
        assert summary["classes"] == ["cat", "dog"] and summary["device"] == "cpu"
        assert not list((tmp_path / "evaluation").glob(".*"))  # nothing half-written left

    def test_the_optimal_confidence_is_where_f1_peaks(self, tmp_path: Path) -> None:
        summary = DetectionEvaluation(
            records=_records(), run_folder=str(tmp_path), name="test", class_names=NAMES
        ).run()
        thresholds = _rows(tmp_path / "evaluation" / "test" / "thresholds.csv")
        assert [float(row["confidence"]) for row in thresholds] == list(CONFIDENCES)
        best = max(thresholds, key=lambda row: float(row["F1"]))
        metrics = summary["metrics"]
        # 0.61: the 0.3 false alarm and the 0.6 cat box on the dog gone — two of three found, nothing wrong
        assert metrics["optimal_confidence"] == float(best["confidence"]) == 0.61
        assert (metrics["precision"], metrics["recall"], metrics["F1"]) == (1.0, pytest.approx(2 / 3), 0.8)
        assert metrics["median_time_ms"] >= 0

    def test_the_classes_outcomes_and_the_confusion_hold_background(self, tmp_path: Path) -> None:
        DetectionEvaluation(records=_records(), run_folder=str(tmp_path), name="test", class_names=NAMES).run()
        folder = tmp_path / "evaluation" / "test"
        at_zero = [row for row in _rows(folder / "per_class.csv") if row["confidence"] == "0.0"]
        assert [
            (r["class"], r["truth"], r["correct"], r["misclassified"], r["missed"], r["false_alarm"]) for r in at_zero
        ] == [("cat", "1", "1", "0", "0", "0"), ("dog", "2", "1", "1", "0", "1")]
        confusion = {
            (r["truth"], r["predicted"]): int(r["count"])
            for r in _rows(folder / "confusion.csv")
            if r["confidence"] == "0.0"
        }
        assert confusion == {("cat", "cat"): 1, ("dog", "cat"): 1, ("dog", "dog"): 1, (BACKGROUND, "dog"): 1}
        outcomes = _rows(folder / "outcomes.csv")
        assert [
            (r["record"], r["side"], r["box"], r["class"], r["from"], r["to"], r["outcome"], r["paired_class"])
            for r in outcomes
        ] == [
            ("set#a", "truth", "0", "cat", "0.0", "0.9", "correct", "cat"),
            ("set#a", "truth", "0", "cat", "0.91", "1.0", "missed", ""),
            ("set#a", "truth", "1", "dog", "0.0", "0.6", "misclassified", "cat"),  # the 0.6 cat box on it
            ("set#a", "truth", "1", "dog", "0.61", "1.0", "missed", ""),
            ("set#a", "prediction", "0", "cat", "0.0", "0.9", "correct", "cat"),
            ("set#a", "prediction", "1", "cat", "0.0", "0.6", "misclassified", "dog"),
            ("set#b", "truth", "0", "dog", "0.0", "0.8", "correct", "dog"),
            ("set#b", "truth", "0", "dog", "0.81", "1.0", "missed", ""),
            ("set#b", "prediction", "0", "dog", "0.0", "0.8", "correct", "dog"),
            ("set#b", "prediction", "1", "dog", "0.0", "0.3", "false_alarm", ""),  # none above its score
        ]

    def test_a_second_evaluation_replaces_the_first(self, tmp_path: Path) -> None:
        stale = tmp_path / "evaluation" / "test" / "stale.csv"
        stale.parent.mkdir(parents=True)
        stale.write_text("old")
        DetectionEvaluation(records=_records(), run_folder=str(tmp_path), name="test").run()
        assert not stale.exists()
        assert (tmp_path / "evaluation" / "test" / "summary.yaml").is_file()

    def test_a_record_without_an_id_is_named_by_recordstream(self, tmp_path: Path) -> None:
        records = _Stream([_record([[0, 0, 10, 10]], [0], [[0, 0, 10, 10]], [0], [0.9])])
        summary = DetectionEvaluation(records=records, run_folder=str(tmp_path), name="test").run()
        assert summary["classes"] == ["0"]
        outcomes = _rows(tmp_path / "evaluation" / "test" / "outcomes.csv")
        assert {row["record"] for row in outcomes} == {"#0"}  # recordstream's id of a place

    def test_a_record_without_the_models_answer_is_refused_by_name(self, tmp_path: Path) -> None:
        records = _Stream([{"id": "set#a", "target": Boxes(boxes=[[0, 0, 1, 1]], labels=[0])}])
        with pytest.raises(ValueError, match=r"set#a has no 'predictions'"):
            DetectionEvaluation(records=records, run_folder=str(tmp_path), name="test").run()
        assert not (tmp_path / "evaluation" / "test").exists()

    @pytest.mark.parametrize("settings", [{"run_folder": ""}, {"name": ""}, {"iou_threshold": 0.0}])
    def test_a_setting_it_cannot_use_is_refused(self, tmp_path: Path, settings: Dict[str, Any]) -> None:
        given: Dict[str, Any] = {"records": _records(), "run_folder": str(tmp_path), "name": "test", **settings}
        with pytest.raises(ValueError, match="DetectionEvaluation"):
            DetectionEvaluation(**given).run()


class TestTheRecallByAValueOfEachTruthBox:
    """``recall_by``: the recall per band of a value each truth box carries (``Boxes.extras``), its SNR say."""

    def _records(self) -> _Stream:
        records = _records()
        records[0]["target"].extras = {"snr": [2.0, 12.0]}  # cat found, dog misclassified at 0.0
        records[1]["target"].extras = {"snr": [None]}  # dog found, its value unknown
        return records

    def _run(self, tmp_path: Path, **settings: Any) -> List[Dict[str, str]]:
        summary = DetectionEvaluation(
            records=self._records(), run_folder=str(tmp_path), name="test", class_names=NAMES, **settings
        ).run()
        assert summary["files"]["recall_by"] == "recall_by.csv" and summary["recall_by"]["value"] == "snr"
        return _rows(tmp_path / "evaluation" / "test" / "recall_by.csv")

    def test_each_band_counts_its_truth_boxes_and_those_found(self, tmp_path: Path) -> None:
        rows = self._run(tmp_path, recall_by="snr", recall_edges=[0, 10])
        at_zero = [
            (r["class"], r["band"], r["truth"], r["found"], r["recall"]) for r in rows if r["confidence"] == "0.0"
        ]
        assert at_zero == [
            ("cat", "0 … 10", "1", "1", "1.0"),
            ("dog", ">= 10", "1", "0", "0.0"),
            ("dog", "none", "1", "1", "1.0"),
            ("all", "0 … 10", "1", "1", "1.0"),
            ("all", ">= 10", "1", "0", "0.0"),
            ("all", "none", "1", "1", "1.0"),
        ]
        high = [r for r in rows if r["confidence"] == "0.95" and r["class"] == "all"]
        assert [(r["band"], r["found"]) for r in high] == [("0 … 10", "0"), (">= 10", "0"), ("none", "0")]

    def test_each_truth_box_lists_its_value_and_band_among_the_outcomes(self, tmp_path: Path) -> None:
        self._run(tmp_path, recall_by="snr", recall_edges=[0, 10])
        rows = _rows(tmp_path / "evaluation" / "test" / "outcomes.csv")
        truth = {(r["record"], r["box"]): (r["value"], r["band"]) for r in rows if r["side"] == "truth"}
        assert truth == {
            ("set#a", "0"): ("2.0", "0 … 10"),
            ("set#a", "1"): ("12.0", ">= 10"),
            ("set#b", "0"): ("", "none"),
        }
        assert {(r["value"], r["band"]) for r in rows if r["side"] == "prediction"} == {("", "")}

    def test_without_edges_the_values_are_cut_into_bands_of_as_many_boxes(self, tmp_path: Path) -> None:
        rows = self._run(tmp_path, recall_by="snr")
        assert {r["band"] for r in rows} >= {"none"} and len({r["band"] for r in rows}) >= 2

    def test_a_column_of_another_length_is_refused_naming_the_record(self, tmp_path: Path) -> None:
        records = self._records()
        records[0]["target"].extras = {"snr": [1.0]}
        with pytest.raises(ValueError, match=r"set#a's truth holds 1 'snr' values for 2 boxes"):
            DetectionEvaluation(records=records, run_folder=str(tmp_path), name="test", recall_by="snr").run()

    def test_edges_that_do_not_rise_are_refused(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="recall_edges rise"):
            DetectionEvaluation(
                records=_records(), run_folder=str(tmp_path), name="test", recall_by="snr", recall_edges=[5, 5]
            ).run()

    def test_without_recall_by_no_table_is_written(self, tmp_path: Path) -> None:
        summary = DetectionEvaluation(records=self._records(), run_folder=str(tmp_path), name="test").run()
        assert "recall_by" not in summary and not (tmp_path / "evaluation" / "test" / "recall_by.csv").exists()


class TestThePictureTheModelSaw:
    """The summary's ``picture``: the median height and width of the pictures the truth boxes lie on
    (``Boxes.canvas``), so a reader can set it beside the model's input."""

    def test_it_is_the_median_canvas_of_the_records(self, tmp_path: Path) -> None:
        records = _records()
        records[0]["target"].canvas = (512, 2048)
        records[1]["target"].canvas = (512, 1024)
        summary = DetectionEvaluation(records=records, run_folder=str(tmp_path), name="test").run()
        assert summary["picture"] == {"height": 512, "width": 1536}
        assert "value" not in _rows(tmp_path / "evaluation" / "test" / "outcomes.csv")[0]

    def test_records_without_a_canvas_name_no_picture(self, tmp_path: Path) -> None:
        summary = DetectionEvaluation(records=_records(), run_folder=str(tmp_path), name="test").run()
        assert "picture" not in summary


class TestEachRecordsFile:
    """``records.csv`` names the file each record was read from, so a reader opens a box's record."""

    def test_each_record_lists_the_file_it_names(self, tmp_path: Path) -> None:
        records = _records()
        records[0]["file"] = "/data/a.png"
        records[1]["file"] = "/data/b.png"
        DetectionEvaluation(records=records, run_folder=str(tmp_path), name="test").run()
        rows = read_table(tmp_path / "evaluation" / "test", "records")
        assert [(row["record"], row["file"]) for row in rows] == [("set#a", "/data/a.png"), ("set#b", "/data/b.png")]

    def test_the_entry_naming_the_file_is_a_setting(self, tmp_path: Path) -> None:
        records = _records()
        records[0]["path"] = "/data/a.png"
        DetectionEvaluation(records=records, run_folder=str(tmp_path), name="test", file="path").run()
        rows = read_table(tmp_path / "evaluation" / "test", "records")
        assert [(row["record"], row["file"]) for row in rows] == [("set#a", "/data/a.png"), ("set#b", "")]

    def test_a_record_naming_no_file_is_listed_without_one(self, tmp_path: Path) -> None:
        DetectionEvaluation(records=_records(), run_folder=str(tmp_path), name="test").run()
        rows = read_table(tmp_path / "evaluation" / "test", "records")
        assert [(row["record"], row["file"]) for row in rows] == [("set#a", ""), ("set#b", "")]
