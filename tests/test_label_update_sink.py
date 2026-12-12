"""``LabelUpdateSink``: a picture's boxes written back into the YOLO and COCO files of the folder it was read from."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pytest
import yaml
from PIL import Image as PILImage
from recordstream import Boxes, Record
from recordstream.storage.base import AnnotationStorage

from raidar.coco_or_yolo_source import CocoOrYoloSource
from raidar.label_update_sink import LabelUpdateError, LabelUpdateSink

NAMES = ["drone", "bird", "plane"]
#: A box line of `drone` at pixels (100, 200)-(300, 400) of a 1000 x 800 picture, and an outline of a `bird`.
DRONE = "0 0.200000 0.375000 0.200000 0.250000"
BIRD = "1 0.500000 0.500000 0.600000 0.500000 0.550000 0.600000"


def _folder(
    root: Path, labels: Dict[str, Optional[str]], coco: bool = False, size: Tuple[int, int] = (1000, 800)
) -> Path:
    """A dataset folder in RF-DETR's layout: a picture a name, its label file's text (``None``: no label file)."""
    (root / "train" / "images").mkdir(parents=True)
    (root / "train" / "labels").mkdir()
    (root / "data.yaml").write_text(yaml.safe_dump({"names": dict(enumerate(NAMES)), "nc": 3}))
    images = []
    for number, (name, text) in enumerate(labels.items()):
        PILImage.new("RGB", size).save(root / "train" / "images" / f"{name}.png")
        images.append({"id": number, "file_name": f"{name}.png", "width": size[0], "height": size[1]})
        if text is not None:
            (root / "train" / "labels" / f"{name}.txt").write_text(text)
    if coco:
        categories = [{"id": 10 * (number + 1), "name": name} for number, name in enumerate(NAMES)]
        document = {"images": images, "annotations": [], "categories": categories}
        (root / "train" / "_annotations.coco.json").write_text(json.dumps(document))
    return root


def _edited(record: Record, boxes: Sequence[Sequence[float]], labels: Sequence[int], **given: Any) -> Record:
    """The record as an annotation workspace hands it on: the edit at ``target``, what was there beside it."""
    edit = Boxes(
        boxes=np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
        labels=np.asarray(labels, dtype=np.int64),
        canvas=given.get("canvas", record["image"].shape[:2]),
        classes=given.get("classes", NAMES),
    )
    beside = {"target_source": record["target"]} if "target" in record else {}
    return {**record, **beside, "target": edit}


def _written(*records: Record) -> None:
    with LabelUpdateSink() as sink:
        for record in records:
            sink.write(record)
        sink.flush()


def _records(root: Path, labels: Any = "yolo") -> List[Record]:
    return list(CocoOrYoloSource(folder=str(root), split="train", labels=labels))


def _text(root: Path, name: str) -> str:
    return (root / "train" / "labels" / f"{name}.txt").read_text()


def test_it_is_a_sink_of_annotations() -> None:
    assert issubclass(LabelUpdateSink, AnnotationStorage)
    assert LabelUpdateSink.__confluid_category__ == "sink"  # type: ignore[attr-defined]


class TestTheLabelFile:
    def test_the_first_box_of_a_picture_makes_its_label_file(self, tmp_path: Path) -> None:
        root = _folder(tmp_path / "d", {"a": None})
        _written(_edited(_records(root)[0], [[100, 200, 300, 400]], [0]))
        assert _text(root, "a") == DRONE
        assert _records(root)[0]["target"].boxes.tolist() == [[100, 200, 300, 400]]

    def test_a_picture_nobody_edited_is_left_alone(self, tmp_path: Path) -> None:
        root = _folder(tmp_path / "d", {"a": DRONE + "\n\n", "b": None, "c": ""})
        before = {path: (path.stat().st_mtime_ns, path.stat().st_ino) for path in root.rglob("*") if path.is_file()}
        _written(*_records(root))
        assert {
            path: (path.stat().st_mtime_ns, path.stat().st_ino) for path in root.rglob("*") if path.is_file()
        } == before

    def test_a_box_nobody_touched_keeps_its_line_and_its_outline(self, tmp_path: Path) -> None:
        root = _folder(tmp_path / "d", {"a": "\n".join(["2 0.1 0.1 0.2 0.1 0.2 0.2 0.1 0.2", BIRD]) + "\n"})
        record = _records(root)[0]
        bird = record["target"].boxes[1].tolist()
        _written(_edited(record, [bird, [0, 0, 500, 400]], [1, 0]))
        corners = "0 0.000000 0.000000 0.500000 0.000000 0.500000 0.500000 0.000000 0.500000"  # a split of outlines
        assert _text(root, "a") == f"{BIRD}\n{corners}\n"

    def test_a_box_given_another_class_keeps_its_outline(self, tmp_path: Path) -> None:
        root = _folder(tmp_path / "d", {"a": BIRD})
        record = _records(root)[0]
        _written(_edited(record, record["target"].boxes, [2]))
        assert _text(root, "a") == "2" + BIRD[1:]

    def test_the_first_box_in_a_split_of_outlines_is_written_as_its_corners(self, tmp_path: Path) -> None:
        root = _folder(tmp_path / "d", {"a": None, "b": "", "c": BIRD})
        _written(_edited(_records(root)[0], [[0, 0, 500, 400]], [0]))
        assert len(_text(root, "a").split()) == 9

    def test_all_boxes_taken_away_leave_an_empty_label_file(self, tmp_path: Path) -> None:
        root = _folder(tmp_path / "d", {"a": DRONE, "b": None})
        a, b = _records(root)
        _written(_edited(a, [], []), _edited(b, [], []))
        assert (_text(root, "a"), _text(root, "b")) == ("", "")

    def test_a_box_past_the_picture_stops_at_its_edge(self, tmp_path: Path) -> None:
        root = _folder(tmp_path / "d", {"a": None})
        _written(_edited(_records(root)[0], [[-50, 0, 1100, 800]], [0]))
        assert _text(root, "a") == "0 0.500000 0.500000 1.000000 1.000000"


class TestTheCocoFile:
    def test_a_folder_of_both_kinds_says_the_same_in_both(self, tmp_path: Path) -> None:
        root = _folder(tmp_path / "d", {"a": None, "b": None}, coco=True)
        _written(_edited(_records(root)[1], [[100, 200, 300, 400]], [1]))
        for labels in ("yolo", "coco"):
            target = _records(root, labels)[1]["target"]
            assert target.boxes.tolist() == [[100, 200, 300, 400]] and target.labels.tolist() == [1], labels
        document = json.loads((root / "train" / "_annotations.coco.json").read_text())
        [annotation] = document["annotations"]
        assert (annotation["image_id"], annotation["category_id"]) == (1, 20)  # the file's own numbers
        assert annotation["bbox"] == [100, 200, 200, 200]

    def test_an_annotation_nobody_touched_stays_whole_and_the_other_pictures_too(self, tmp_path: Path) -> None:
        root = _folder(tmp_path / "d", {"a": None, "b": None}, coco=True)
        (root / "data.yaml").unlink()  # a COCO folder only
        file = root / "train" / "_annotations.coco.json"
        document = json.loads(file.read_text())
        outline = [[10, 10, 60, 10, 60, 60]]
        mine = {
            "id": 7,
            "image_id": 0,
            "category_id": 10,
            "bbox": [10, 10, 50, 50],
            "segmentation": outline,
            "by": "me",
        }
        other = {"id": 8, "image_id": 1, "category_id": 30, "bbox": [0, 0, 5, 5], "iscrowd": 1}
        file.write_text(json.dumps({**document, "annotations": [mine, other], "licenses": ["x"]}))
        record = _records(root)[0]
        _written(_edited(record, [[10, 10, 60, 60], [100, 200, 300, 400]], [0, 2]))
        after = json.loads(file.read_text())
        assert mine in after["annotations"] and other in after["annotations"] and after["licenses"] == ["x"]
        [new] = [one for one in after["annotations"] if one not in (mine, other)]
        assert (new["id"], new["image_id"], new["category_id"]) == (9, 0, 30)
        assert new["segmentation"] == [[100, 200, 300, 200, 300, 400, 100, 400]]  # as the file's others: an outline

    def test_a_picture_the_coco_file_does_not_list_is_added_to_it(self, tmp_path: Path) -> None:
        root = _folder(tmp_path / "d", {"a": None}, coco=True)
        PILImage.new("RGB", (1000, 800)).save(root / "train" / "images" / "b.png")
        _written(_edited(_records(root)[1], [[100, 200, 300, 400]], [0]))
        assert _records(root, "coco")[1]["target"].boxes.tolist() == [[100, 200, 300, 400]]

    def test_a_reader_already_open_reads_the_boxes_written(self, tmp_path: Path) -> None:
        root = _folder(tmp_path / "d", {"a": None}, coco=True)
        source = CocoOrYoloSource(folder=str(root), split="train", labels="coco")
        _written(_edited(source[0], [[100, 200, 300, 400]], [0]))
        assert source[0]["target"].boxes.tolist() == [[100, 200, 300, 400]]

    def test_a_picture_nobody_edited_is_left_alone_though_the_two_kinds_differ(self, tmp_path: Path) -> None:
        root = _folder(tmp_path / "d", {"a": DRONE, "b": None}, coco=True)  # the COCO file holds no annotation
        _written(*_records(root), *_records(root, "coco"))
        assert _text(root, "a") == DRONE and not (root / "train" / "labels" / "b.txt").exists()
        assert json.loads((root / "train" / "_annotations.coco.json").read_text())["annotations"] == []


class TestWhatIsRefused:
    """Nothing is written, the pictures before the refused one included."""

    def _refused(self, root: Path, words: str, record: Record) -> None:
        good = _edited(_records(root)[0], [[0, 0, 10, 10]], [0])
        with pytest.raises(LabelUpdateError, match=words):
            _written(good, record)
        assert not (root / "train" / "labels" / "a.txt").exists()

    def test_CON_a_class_the_folder_does_not_name(self, tmp_path: Path) -> None:
        root = _folder(tmp_path / "d", {"a": None, "b": None})
        edit = _edited(_records(root)[1], [[0, 0, 10, 10]], [0], classes=["submarine"])
        self._refused(root, "b.png: .*data.yaml has no class 'submarine' — it names drone, bird, plane", edit)

    def test_CON_boxes_laid_on_a_picture_of_another_size(self, tmp_path: Path) -> None:
        root = _folder(tmp_path / "d", {"a": None, "b": None})
        edit = _edited(_records(root)[1], [[0, 0, 10, 10]], [0], canvas=(640, 640))
        self._refused(root, "a picture of 640 x 640, the file is 1000 x 800", edit)

    def test_CON_a_record_of_neither_reader(self, tmp_path: Path) -> None:
        root = _folder(tmp_path / "d", {"a": None})
        self._refused(
            root, "names no label file", {"target": _records(root)[0].get("target", Boxes(boxes=[], labels=[]))}
        )

    def test_CON_a_folder_whose_classes_were_relabelled(self, tmp_path: Path) -> None:
        root = _folder(tmp_path / "d", {"a": None})
        (root / "train" / "labels.orig").mkdir()
        with pytest.raises(LabelUpdateError, match="relabelled and labels.orig keeps the original"):
            _written(_edited(_records(root)[0], [[0, 0, 10, 10]], [0]))
        assert not (root / "train" / "labels" / "a.txt").exists()


def test_the_classes_go_by_name_where_the_records_number_them_otherwise(tmp_path: Path) -> None:
    root = _folder(tmp_path / "d", {"a": None})
    _written(_edited(_records(root)[0], [[100, 200, 300, 400]], [0], classes=["plane", "drone"]))
    assert _text(root, "a")[0] == "2"
