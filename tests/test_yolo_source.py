"""``YoloSource`` — a YOLO dataset folder read back as records, the sink's mirror (2026-10-06).

Merging folders is reading them and appending: ``ConcatSource`` of readers → ``YoloSink(mode:
append)``. The reader takes both layouts, scales the labels back by the picture, re-attaches the
``metadata.jsonl`` row (so a record's picture scale survives a merge) and remaps class ids by
NAME to a target vocabulary.
"""

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pytest
import torch
import yaml
from recordstream import Boxes
from recordstream import Image as SFImage
from recordstream import Record
from recordstream.core import Stream
from recordstream.items import POLYGONS
from recordstream.sources.concat import ConcatSource

from raidar.yolo_sink import YoloSink
from raidar.yolo_source import YoloSource


def _record(boxes: Any, labels: Any, height: int = 64, width: int = 96, polygons: Any = None, **extra: Any) -> Record:
    record: Record = {
        "image": SFImage((torch.rand(3, height, width) * 255).to(torch.uint8).numpy(), layout="CHW"),
        "target": Boxes(
            boxes=torch.as_tensor(boxes, dtype=torch.float32),
            labels=torch.as_tensor(labels, dtype=torch.int64),
            extras={} if polygons is None else {POLYGONS: polygons},
        ),
    }
    record.update(extra)
    return record


def _write(out: Path, records: Any, *, class_names: Dict[int, str], layout: str = "rfdetr", **kwargs: Any) -> None:
    sink = YoloSink(output_dir=str(out), class_names=class_names, layout=layout, **kwargs)  # type: ignore[arg-type]
    with sink:
        for record in records:
            sink.write(record)
        sink.flush()


@pytest.fixture()
def folder(tmp_path: Path) -> Path:
    out = tmp_path / "a"
    _write(
        out,
        [
            _record([[8.0, 16.0, 40.0, 48.0], [0.0, 0.0, 96.0, 64.0]], [0, 1], scale={"khz_per_px": 78.1}, pack="P1"),
            _record([], [], scale={"khz_per_px": 78.1}, pack="P2"),
        ],
        class_names={0: "signal", 1: "ignore"},
        facts=["scale"],
    )
    return out


class TestReading:
    def test_the_records_come_back(self, folder: Path) -> None:
        source = YoloSource(root=str(folder), split="train")
        assert len(source) == 2
        first = source[0]
        image = np.asarray(first["image"])
        assert image.shape == (64, 96, 3) and image.dtype == np.uint8 and first["image"].layout == "HWC"
        boxes = first["target"]
        np.testing.assert_allclose(
            np.asarray(boxes.boxes), [[8.0, 16.0, 40.0, 48.0], [0.0, 0.0, 96.0, 64.0]], atol=1e-3
        )
        assert np.asarray(boxes.labels).tolist() == [0, 1] and boxes.canvas == (64, 96)
        assert boxes.classes == ["signal", "ignore"]
        assert first["scale"] == {"khz_per_px": 78.1} and first["pack"] == "P1"
        assert first["yolo_source"] == {
            "root": str(folder.resolve()),
            "split": "train",
            "image": "train/images/000000.png",
        }
        assert np.asarray(source[1]["target"].boxes).shape == (0, 4) and source[1]["pack"] == "P2"
        assert [r["pack"] for r in source] == ["P1", "P2"]

    def test_the_ultralytics_layout_reads_too(self, tmp_path: Path) -> None:
        out = tmp_path / "u"
        _write(out, [_record([[0.0, 0.0, 48.0, 32.0]], [0])], class_names={0: "signal"}, layout="ultralytics")
        source = YoloSource(root=str(out))
        assert len(source) == 1
        np.testing.assert_allclose(np.asarray(source[0]["target"].boxes), [[0.0, 0.0, 48.0, 32.0]], atol=1e-3)
        assert source[0]["yolo_source"]["image"] == "images/train/000000.png"

    def test_a_polygon_label_is_read_as_its_box(self, tmp_path: Path) -> None:
        out = tmp_path / "p"
        _write(out, [_record([[0.0, 0.0, 48.0, 32.0]], [0])], class_names={0: "signal"})
        (out / "train" / "labels" / "000000.txt").write_text("0 0.25 0.25 0.75 0.25 0.75 0.75 0.25 0.75\n")
        boxes = np.asarray(YoloSource(root=str(out))[0]["target"].boxes)
        np.testing.assert_allclose(boxes, [[24.0, 16.0, 72.0, 48.0]], atol=1e-3)

    def test_a_folder_without_the_split_is_refused(self, folder: Path) -> None:
        with pytest.raises(FileNotFoundError, match="val"):
            len(YoloSource(root=str(folder), split="val"))

    def test_its_name_is_the_folder_and_the_split(self, folder: Path) -> None:
        assert YoloSource(root=str(folder), split="val").dataset_uri == f"{folder.resolve().as_uri()}?split=val"
        assert YoloSource().dataset_uri is None  # no folder named: nothing to name

    def test_a_run_reading_it_records_the_folder(self, folder: Path) -> None:
        from types import SimpleNamespace

        from matrainer.tracking.provenance import configured_datasets
        from recordstream import Stream

        (entry,) = configured_datasets(SimpleNamespace(train_set=Stream(source=YoloSource(root=str(folder)))))
        assert (entry["kind"], entry["name"]) == ("file", str(folder.resolve()))
        assert (entry["split"], entry["slot"]) == ("train", "train_set")

    def test_construction_touches_no_disk(self) -> None:
        source = YoloSource(root="/nowhere/at/all")
        assert source.root == "/nowhere/at/all"
        with pytest.raises(FileNotFoundError, match="nowhere"):
            len(source)
        with pytest.raises(ValueError, match="root"):
            len(YoloSource())


class TestAPictureNotLabelled:
    """A picture's label file says a person looked at it: with lines, its boxes; empty, nothing is there. A picture
    without one is not labelled yet, and its record carries no target at all."""

    @pytest.fixture()
    def three(self, tmp_path: Path) -> Path:
        out = tmp_path / "three"
        records = [_record([[8.0, 16.0, 40.0, 48.0]], [0], pack="P1"), _record([], [], pack="P2"), _record([], [])]
        _write(out, records, class_names={0: "signal"})
        (out / "train" / "labels" / "000002.txt").unlink()
        return out

    def test_a_label_file_with_lines_is_its_boxes(self, three: Path) -> None:
        assert np.asarray(YoloSource(root=str(three))[0]["target"].boxes).shape == (1, 4)

    def test_an_empty_label_file_is_a_target_of_no_boxes(self, three: Path) -> None:
        target = YoloSource(root=str(three))[1]["target"]
        assert isinstance(target, Boxes) and np.asarray(target.boxes).shape == (0, 4)
        assert target.classes == ["signal"] and target.canvas == (64, 96)

    def test_a_picture_without_a_label_file_carries_no_target(self, three: Path) -> None:
        record = YoloSource(root=str(three))[2]
        assert "target" not in record
        assert np.asarray(record["image"]).shape == (64, 96, 3)
        assert record["yolo_source"]["image"] == "train/images/000002.png"

    def test_the_three_survive_sink_source_sink(self, three: Path, tmp_path: Path) -> None:
        again = tmp_path / "again"
        _write(again, YoloSource(root=str(three)), class_names={0: "signal"})
        labels = again / "train" / "labels"
        assert sorted(path.name for path in labels.iterdir()) == ["000000.txt", "000001.txt"]
        assert (labels / "000001.txt").read_text() == ""
        read = [len(record["target"].boxes) if "target" in record else None for record in YoloSource(root=str(again))]
        assert read == [1, 0, None]
        assert len(list((again / "train" / "images").iterdir())) == 3


class TestTheVocabulary:
    def test_ids_are_remapped_by_name(self, folder: Path) -> None:
        source = YoloSource(root=str(folder), classes={0: "ignore", 1: "signal", 2: "other"})
        boxes = source[0]["target"]
        assert np.asarray(boxes.labels).tolist() == [1, 0] and boxes.classes == ["ignore", "signal", "other"]

    def test_the_source_declares_its_class_names(self, folder: Path) -> None:
        """What a consumer reads off the SOURCE (a graph's class list) is the list each record's boxes carry."""
        assert YoloSource(root=str(folder)).class_names == ["signal", "ignore"]
        assert YoloSource(root=str(folder), classes={0: "ignore", 2: "other", 1: "signal"}).class_names == [
            "ignore",
            "signal",
            "other",
        ]

    def test_an_unknown_name_is_refused(self, folder: Path) -> None:
        with pytest.raises(ValueError, match="'ignore'.*signal"):
            YoloSource(root=str(folder), classes={0: "signal"})[0]


class TestTheRoundTrip:
    def test_sink_source_sink_keeps_the_labels(self, folder: Path, tmp_path: Path) -> None:
        out = tmp_path / "b"
        _write(out, YoloSource(root=str(folder)), class_names={0: "signal", 1: "ignore"}, facts=["scale"])
        for name in ("000000.txt", "000001.txt"):
            a = (folder / "train" / "labels" / name).read_text().split()
            b = (out / "train" / "labels" / name).read_text().split()
            assert [float(x) for x in a] == pytest.approx([float(x) for x in b], abs=1e-5)
        assert yaml.safe_load((out / "data.yaml").read_text())["facts"] == {"scale": [{"khz_per_px": 78.1}]}
        meta = [json.loads(line) for line in (out / "metadata.jsonl").read_text().splitlines()]
        assert meta[0]["source_metadata"]["pack"] == "P1" and meta[0]["source_metadata"]["yolo_source"][
            "image"
        ].endswith("000000.png")

    def test_two_folders_merge_by_appending(self, folder: Path, tmp_path: Path) -> None:
        other = tmp_path / "c"
        _write(
            other,
            [_record([[0.0, 0.0, 10.0, 10.0]], [0], scale={"khz_per_px": 39.1})],
            class_names={0: "signal"},
            facts=["scale"],
        )
        merged = tmp_path / "m"
        readers = ConcatSource(
            sources=[YoloSource(root=str(folder)), YoloSource(root=str(other), classes={0: "signal", 1: "ignore"})]
        )
        _write(merged, Stream(source=readers), class_names={0: "signal", 1: "ignore"}, mode="append", facts=["scale"])
        assert sorted(p.name for p in (merged / "train" / "images").iterdir()) == [
            "000000.png",
            "000001.png",
            "000002.png",
        ]
        data = yaml.safe_load((merged / "data.yaml").read_text())
        assert data["facts"] == {"scale": [{"khz_per_px": 78.1}, {"khz_per_px": 39.1}]}


# --- instance masks: a ring read back as `extras["polygons"]` (2026-10-07) ------------------------
#
# The sink writes one ring per instance (the contract is in raidar.yolo_sink); the reader returns
# that ring as the instance's ONE polygon, so a merge of two folders keeps every mask.

# A 64 x 32 canvas, so every coordinate below normalises to an exact 6-decimal number.
TRIANGLE = [[8.0, 4.0], [40.0, 4.0], [24.0, 28.0]]
RECTS = [
    [[2.0, 2.0], [10.0, 2.0], [10.0, 10.0], [2.0, 10.0]],
    [[20.0, 3.0], [30.0, 3.0], [30.0, 12.0], [20.0, 12.0]],
]


def _seg_record() -> Record:
    """Instance 0 a triangle, instance 1 two rectangles (one ring), instance 2 no mask of its own."""
    return _record(
        [[8.0, 4.0, 40.0, 28.0], [2.0, 2.0, 30.0, 12.0], [44.0, 2.0, 60.0, 10.0]],
        [0, 1, 1],
        height=32,
        width=64,
        polygons=[[TRIANGLE], RECTS, []],
    )


@pytest.fixture()
def seg_folder(tmp_path: Path) -> Path:
    out = tmp_path / "seg"
    _write(
        out, [_seg_record(), _record([[0.0, 0.0, 16.0, 8.0]], [0], height=32, width=64)], class_names={0: "a", 1: "b"}
    )
    return out


class TestPolygons:
    def test_a_ring_comes_back_as_the_instances_one_polygon_and_its_box_is_the_rings(self, seg_folder: Path) -> None:
        target = YoloSource(root=str(seg_folder))[0]["target"]
        polygons = target.extras[POLYGONS]
        assert len(polygons) == 3
        assert polygons[0] == [TRIANGLE]  # one ring, in pixels
        assert (
            len(polygons[1]) == 1 and len(polygons[1][0]) == 5 + 5
        )  # each rectangle walked round and back to the bridge's end
        assert polygons[2] == [[[44.0, 2.0], [60.0, 2.0], [60.0, 10.0], [44.0, 10.0]]]  # the box's own ring
        np.testing.assert_allclose(
            np.asarray(target.boxes),
            [[8.0, 4.0, 40.0, 28.0], [2.0, 2.0, 30.0, 12.0], [44.0, 2.0, 60.0, 10.0]],
            atol=1e-3,
        )
        assert np.asarray(target.labels).tolist() == [0, 1, 1]

    def test_a_box_line_beside_a_ring_has_no_polygon_of_its_own(self, tmp_path: Path) -> None:
        out = tmp_path / "mixed"
        _write(out, [_record([[0.0, 0.0, 16.0, 8.0]], [0], height=32, width=64)], class_names={0: "a"})
        (out / "train" / "labels" / "000000.txt").write_text(
            "0 0.125000 0.125000 0.625000 0.125000 0.375000 0.875000\n0 0.250000 0.250000 0.500000 0.500000"
        )
        target = YoloSource(root=str(out))[0]["target"]
        assert target.extras[POLYGONS] == [[TRIANGLE], []]
        np.testing.assert_allclose(np.asarray(target.boxes)[1], [0.0, 0.0, 32.0, 16.0], atol=1e-3)

    def test_a_box_only_record_carries_no_polygons_entry(self, folder: Path) -> None:
        for record in YoloSource(root=str(folder)):
            assert POLYGONS not in record["target"].extras

    def test_a_record_without_instances_in_a_seg_folder_carries_none_either(self, seg_folder: Path) -> None:
        (seg_folder / "train" / "labels" / "000001.txt").write_text("")
        assert POLYGONS not in YoloSource(root=str(seg_folder))[1]["target"].extras

    def test_the_vocabulary_remap_leaves_the_polygons_alone(self, seg_folder: Path) -> None:
        target = YoloSource(root=str(seg_folder), classes={0: "b", 1: "a"})[0]["target"]
        assert np.asarray(target.labels).tolist() == [1, 0, 0] and target.extras[POLYGONS][0] == [TRIANGLE]


class TestMasksSurviveTheRoundTrip:
    def test_sink_source_sink_writes_the_same_lines_and_polygons(self, seg_folder: Path, tmp_path: Path) -> None:
        out = tmp_path / "again"
        _write(out, YoloSource(root=str(seg_folder)), class_names={0: "a", 1: "b"})
        for name in ("000000.txt", "000001.txt"):
            first = (seg_folder / "train" / "labels" / name).read_text().split()
            again = (out / "train" / "labels" / name).read_text().split()
            assert [float(x) for x in first] == pytest.approx([float(x) for x in again], abs=1e-5)
        sidecar = json.loads((out / "train" / "_annotations.coco.json").read_text())
        assert all(a["segmentation"] for a in sidecar["annotations"])  # the box-only record's too: one form per split

    def test_two_folders_merge_with_their_masks(self, seg_folder: Path, tmp_path: Path) -> None:
        other = tmp_path / "other"
        _write(other, [_record([[0.0, 0.0, 16.0, 8.0]], [0], height=32, width=64)], class_names={0: "a"})
        merged = tmp_path / "merged"
        readers = ConcatSource(
            sources=[YoloSource(root=str(seg_folder)), YoloSource(root=str(other), classes={0: "a", 1: "b"})]
        )
        _write(merged, Stream(source=readers), class_names={0: "a", 1: "b"}, mode="append")
        lines = [
            line.split()
            for path in sorted((merged / "train" / "labels").glob("*.txt"))
            for line in path.read_text().splitlines()
        ]
        assert len(lines) == 3 + 1 + 1 and all(
            len(line) > 5 for line in lines
        )  # the box-only folder's line is a ring too

    def test_rfdetr_reads_the_merged_masks(self, seg_folder: Path, tmp_path: Path) -> None:
        yolo = pytest.importorskip("rfdetr.datasets.yolo")
        out = tmp_path / "again"
        _write(out, YoloSource(root=str(seg_folder)), class_names={0: "a", 1: "b"})

        def masks(root: Path) -> np.ndarray:
            dataset = yolo.YoloDetection(
                img_folder=str(root / "train" / "images"),
                lb_folder=str(root / "train" / "labels"),
                data_file=str(root / "data.yaml"),
                include_masks=True,
            )
            return np.asarray(dataset[0][1]["masks"].numpy())

        assert (masks(seg_folder) == masks(out)).all()
