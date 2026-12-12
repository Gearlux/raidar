"""``LabelUpdateSink`` — a picture's boxes written back into the label files of the dataset folder it was read from.

The annotation workspace's save for a detection folder: a person draws, moves or takes away boxes on a picture of a
folder :class:`~raidar.coco_or_yolo_source.CocoOrYoloSource` reads, and the folder's own files say so afterwards —
nothing is copied and no picture is written. One record, one picture::

    boxes [[100, 200, 300, 400]], class "drone", on train/images/a.png (1000 x 800)
    ->  train/labels/a.txt:              0 0.200000 0.375000 0.200000 0.250000
        train/_annotations.coco.json:    {"bbox": [100, 200, 200, 200], "category_id": 0, ...}

A folder holding both kinds of labels gets both, so they keep saying the same. What a person did not touch stays as
it is written: a box found again in the file keeps its label line (its outline with it, where the line is one) or its
COCO annotation, whole; one given another class changes its class alone. Boxes all taken away leave an EMPTY label
file: looked at, nothing there (``docs/architecture.md`` §22).

Everything is checked as the records come and written once they all did (:meth:`LabelUpdateSink.flush`), so a record
that is refused leaves every file as it was. Rationale: ``docs/architecture.md`` §23.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml
from confluid import configurable
from PIL import Image as PILImage
from recordstream import Record
from recordstream.storage.base import AnnotationStorage, replaced

from raidar.coco_source import CocoSource
from raidar.relabel import original_of
from raidar.yolo_source import YoloSplit, _names_of, _parse_label_line, data_file, split_folders

#: How far a box may lie from one in the file and still be that box, in pixels: a label line holds six decimals of
#: the picture's size and a record's boxes are float32, so a box nobody touched comes back a little off.
SAME_BOX_PX = 0.05
#: A picture's ``(width, height)``.
Size = Tuple[int, int]
#: What an annotation workspace names the entry holding the boxes as they were before the edit.
SOURCE_SUFFIX = "_source"


class LabelUpdateError(ValueError):
    """Boxes the folder's label files cannot take; nothing is written."""


@dataclass(frozen=True)
class _Held:
    """One box as a label file holds it: its class there, its corners in pixels, and what spells it."""

    class_id: int
    box: Tuple[float, float, float, float]
    spelled: Any  # a label line, or a COCO annotation


def _found_again(held: Sequence[_Held], boxes: np.ndarray, class_ids: Sequence[int]) -> List[Optional[_Held]]:
    """For each box, the one of ``held`` it is — with its class first, then with another one — or ``None``."""
    left = list(held)
    found: List[Optional[_Held]] = [None] * len(boxes)
    for any_class in (False, True):
        for index, box in enumerate(boxes):
            if found[index] is not None:
                continue
            for one in left:
                same = bool(np.abs(np.asarray(one.box) - box).max() <= SAME_BOX_PX)
                if same and (any_class or one.class_id == class_ids[index]):
                    found[index] = one
                    left.remove(one)
                    break
    return found


def _class_in(
    label: int, classes: Sequence[str], names: Dict[int, str], numbered: Dict[int, int], picture: str, where: Path
) -> int:
    """The id the folder's file gives the class ``label``: by NAME where the boxes name their classes, else the id
    the reader numbers so (``numbered``)."""
    own = numbered.get(label)
    if not classes:
        if own is not None:
            return own
        raise LabelUpdateError(f"LabelUpdateSink: {picture}: {where} has no class number {label}")
    name = classes[label] if 0 <= label < len(classes) else str(label)
    if own is not None and names[own] == name:
        return own
    same = [class_id for class_id, held in names.items() if held == name]
    if len(same) == 1:
        return same[0]
    raise LabelUpdateError(
        f"LabelUpdateSink: {picture}: {where} has no class {name!r} — it names {', '.join(names.values()) or 'none'}"
    )


def _refuse_relabelled(labels: Path) -> None:
    """Refuse labels a relabel keeps the original of: its next run, or its restore, writes them anew from it."""
    original = original_of(labels)
    if original.exists():
        raise LabelUpdateError(
            f"LabelUpdateSink: the classes of {labels} were relabelled and {original.name} keeps the original — the "
            "next relabel or restore would write over these boxes; put the original back first (mode: restore)"
        )


class _YoloLabels:
    """One split's label files."""

    def __init__(self, root: Path, names_file: Path, images: Path, labels: Path) -> None:
        self.names_file = names_file
        self.names = _names_of(yaml.safe_load(names_file.read_text()) or {}, names_file)
        self.images = images
        self.labels = labels
        self.tree = labels if labels.name == "labels" else labels.parent
        self._outlines: Optional[bool] = None
        self.texts: Dict[Path, str] = {}  # what flush writes

    def holds_outlines(self) -> bool:
        """Whether the split's labels are outlines: a split keeps ONE form (§9), so its first box says which."""
        if self._outlines is None:
            self._outlines = False
            for path in sorted(self.labels.glob("*.txt")):
                lines = path.read_text().split("\n")
                first = next((line for line in lines if line.strip()), None)
                if first is not None:
                    self._outlines = len(first.split()) > 5
                    break
        return self._outlines

    def held(self, path: Path, width: int, height: int) -> List[_Held]:
        rows = []
        for line in path.read_text().splitlines() if path.is_file() else ():
            parsed = _parse_label_line(line, width, height)
            if parsed is not None:
                x0, y0, x1, y1 = parsed[1]
                rows.append(_Held(parsed[0], (x0, y0, x1, y1), line.strip()))
        return rows

    def line(self, class_id: int, box: np.ndarray, width: int, height: int) -> str:
        x0, y0, x1, y1 = (float(value) for value in box / [width, height, width, height])
        if self.holds_outlines():
            numbers = [x0, y0, x1, y0, x1, y1, x0, y1]
        else:
            numbers = [(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0]
        return " ".join([str(class_id), *(f"{number:.6f}" for number in numbers)])

    def said(
        self, picture: Path, boxes: np.ndarray, labels: List[int], classes: Sequence[str], size: Size
    ) -> Optional[Tuple[Path, str]]:
        """``(label file, its new text)``; ``None`` where the file says these boxes already."""
        width, height = size
        path = self.labels / f"{picture.stem}.txt"
        numbered = {class_id: class_id for class_id in self.names}
        ids = [_class_in(one, classes, self.names, numbered, picture.name, self.names_file) for one in labels]
        held = self.held(path, width, height)
        lines = []
        for box, class_id, kept in zip(boxes, ids, _found_again(held, boxes, ids)):
            if kept is None:
                lines.append(self.line(class_id, box, width, height))
            elif kept.class_id == class_id:
                lines.append(kept.spelled)
            else:
                lines.append(" ".join([str(class_id), *kept.spelled.split()[1:]]))
        if path.is_file() and lines == [one.spelled for one in held]:
            return None
        end = "\n" if lines and path.is_file() and path.read_text().endswith("\n") else ""
        return path, "\n".join(lines) + end

    def flush(self) -> None:
        for path, text in self.texts.items():
            with replaced(path) as written:
                written.write_text(text)
        self.texts = {}


class _CocoLabels:
    """One split's COCO file."""

    def __init__(self, source: CocoSource, file: Path) -> None:
        self.file = file
        self.source = source
        text = file.read_text()
        self.indent = 2 if text[:1] == "{" and text[1:2] in ("\n", "\r") else None
        self.document: Dict[str, Any] = json.loads(text)
        categories = sorted(self.document.get("categories") or [], key=lambda category: int(category["id"]))
        self.names = {int(one["id"]): str(one.get("name", one["id"])) for one in categories}
        self.numbered = dict(enumerate(self.names))
        self.images: List[Dict[str, Any]] = self.document.setdefault("images", [])
        self.by_file_name = {str(entry["file_name"]): place for place, entry in enumerate(self.images)}
        self.keys = source.record_keys()
        self.by_key = {key: place for place, key in enumerate(self.keys)}
        self.of_image: Dict[int, List[Dict[str, Any]]] = {}
        for annotation in self.document.setdefault("annotations", []):
            self.of_image.setdefault(int(annotation["image_id"]), []).append(annotation)
        self.next_id = 1 + max((int(one["id"]) for one in self.document["annotations"] if "id" in one), default=-1)
        self.outlines = any(one.get("segmentation") for one in self.document["annotations"])
        self.lists: Dict[int, List[Dict[str, Any]]] = {}  # what flush writes: an image's annotations, by its id
        self.added: Dict[str, Dict[str, Any]] = {}  # the pictures the file did not list, by their key

    def _entry(self, root: Path, picture: Path, size: Size) -> Dict[str, Any]:
        """The file's entry of the picture — a new one where the file does not list it."""
        key = picture.relative_to(root).as_posix()
        if key in self.by_key:
            return self.images[self.by_key[key]]
        if key in self.added:
            return self.added[key]
        beside = picture.parent in self.source._picture_folders(root, self.file)
        used = [int(entry["id"]) for entry in (*self.images, *self.added.values())]
        return {
            "id": 1 + max(used, default=-1),
            "file_name": picture.name if beside else key,
            "height": size[1],
            "width": size[0],
        }

    def said(
        self, root: Path, picture: Path, boxes: np.ndarray, labels: List[int], classes: Sequence[str], size: Size
    ) -> Optional[Tuple[Dict[str, Any], List[Dict[str, Any]]]]:
        """``(the picture's entry, its new annotations)``; ``None`` where the file says these boxes already."""
        ids = [_class_in(one, classes, self.names, self.numbered, picture.name, self.file) for one in labels]
        entry = self._entry(root, picture, size)
        now = self.of_image.get(int(entry["id"]), [])
        held = []
        for annotation in now:
            x, y, w, h = (float(value) for value in annotation["bbox"])
            held.append(_Held(int(annotation["category_id"]), (x, y, x + w, y + h), annotation))
        rows = []
        for box, class_id, kept in zip(boxes, ids, _found_again(held, boxes, ids)):
            if kept is None:
                rows.append(self._annotation(int(entry["id"]), class_id, box))
            elif kept.class_id == class_id:
                rows.append(kept.spelled)
            else:
                rows.append({**kept.spelled, "category_id": class_id})
        if len(rows) == len(now) and all(one is other for one, other in zip(rows, now)):
            return None
        return entry, rows

    def take(self, root: Path, picture: Path, entry: Dict[str, Any], rows: List[Dict[str, Any]]) -> None:
        key = picture.relative_to(root).as_posix()
        if key not in self.by_key:
            self.added[key] = entry
        self.lists[int(entry["id"])] = rows

    def _annotation(self, image_id: int, class_id: int, box: np.ndarray) -> Dict[str, Any]:
        x0, y0, x1, y1 = (float(value) for value in box)
        made = {
            "id": self.next_id,
            "image_id": image_id,
            "category_id": class_id,
            "bbox": [x0, y0, x1 - x0, y1 - y0],
            "area": (x1 - x0) * (y1 - y0),
            "iscrowd": 0,
            "segmentation": [[x0, y0, x1, y0, x1, y1, x0, y1]] if self.outlines else [],
        }
        self.next_id += 1
        return made

    def flush(self) -> None:
        if not self.lists:
            return
        others = [one for one in self.document["annotations"] if int(one["image_id"]) not in self.lists]
        self.images.extend(self.added.values())
        self.document["annotations"] = others + [one for rows in self.lists.values() for one in rows]
        with replaced(self.file) as written:
            written.write_text(json.dumps(self.document, indent=self.indent))
        self.lists, self.added = {}, {}


@dataclass
class _Split:
    """One split of one dataset folder, as the files there say: its labels of either kind."""

    root: Path
    yolo: Optional[_YoloLabels] = None
    coco: Optional[_CocoLabels] = None


@configurable(category="sink")
class LabelUpdateSink(AnnotationStorage):
    """Write each picture's boxes back into the label files of the YOLO or COCO folder it was read from.

    The annotation workspace's save: the sink of its update over a folder ``CocoOrYoloSource``, ``YoloSource`` or
    ``CocoSource`` reads. A picture whose boxes are the ones its file holds is left alone; a changed one's label file
    (``.txt``) is written anew, its entry in the COCO file too where the folder has one, IN PLACE — no copy of the
    old labels is kept. A box nobody touched keeps its line, its outline with it; no boxes left give an empty label
    file. Refused, nothing written: a class the folder does not name, boxes laid on a picture of another size, a
    record of neither reader, and a folder whose classes were relabelled.

    Args:
        target_key: Record key carrying the picture's boxes (default ``"target"``).
    """

    def __init__(self, target_key: str = "target") -> None:
        # Zero-arg: store config only; a folder's files are read at its first changed picture.
        self.target_key = str(target_key)
        self._splits: Dict[Tuple[str, str], _Split] = {}

    def open(self) -> "LabelUpdateSink":
        self._splits = {}
        return self

    def write(self, record: Record) -> None:
        target = record.get(self.target_key)
        if target is None:
            return  # not labelled, and nobody drew a box on it
        place = record.get("yolo_source") or record.get("coco_source")
        if not isinstance(place, dict):
            raise LabelUpdateError(
                "LabelUpdateSink: a record names no label file — it holds neither 'yolo_source' nor 'coco_source', "
                "which the readers of a YOLO or COCO folder write"
            )
        split = self._split(place)
        picture = self._picture(split, place)
        with PILImage.open(picture) as opened:
            size = opened.size
        canvas = getattr(target, "canvas", None)
        if canvas is not None and (int(canvas[1]), int(canvas[0])) != size:
            raise LabelUpdateError(
                f"LabelUpdateSink: {picture}: its boxes lie on a picture of {canvas[1]} x {canvas[0]}, the file is "
                f"{size[0]} x {size[1]} — take the step that resizes or cuts it out of the source graph"
            )
        corners = np.asarray(target.boxes, dtype=np.float64).reshape(-1, 4)
        boxes = np.clip(corners, 0.0, [size[0], size[1], size[0], size[1]])
        labels = [int(one) for one in np.asarray(target.labels).reshape(-1)]
        classes = [str(name) for name in getattr(target, "classes", None) or []]
        taken = (boxes, labels, classes, size)
        # What its own file says first: a picture nobody edited is left alone, whatever the other kind of label says.
        yolo, coco = split.yolo, split.coco
        of_coco = "coco_source" in record
        if f"{self.target_key}{SOURCE_SUFFIX}" not in record:
            own = coco.said(split.root, picture, *taken) if of_coco and coco else yolo and yolo.said(picture, *taken)
            if own is None:
                return
        new_lines = yolo.said(picture, *taken) if yolo else None
        new_rows = coco.said(split.root, picture, *taken) if coco else None
        if yolo and new_lines is not None:
            _refuse_relabelled(yolo.tree)
        if coco and new_rows is not None:
            _refuse_relabelled(coco.file)
            coco.take(split.root, picture, *new_rows)
        if yolo and new_lines is not None:
            yolo.texts[new_lines[0]] = new_lines[1]

    def _split(self, place: Dict[str, Any]) -> _Split:
        """The split ``place`` names, its files read once a run."""
        file = Path(str(place["annotations"])) if "annotations" in place else None
        root = file.parent.parent if file is not None else Path(str(place["root"]))
        name: YoloSplit = place["split"]
        key = (str(root), str(name))
        if key not in self._splits:
            split = _Split(root)
            names, folders = data_file(root), split_folders(root, name)
            if names is not None and folders is not None:
                split.yolo = _YoloLabels(root, names, *folders)
            source = CocoSource(root=str(root), split=name)
            found = file or source.annotation_file()
            if found is not None:
                split.coco = _CocoLabels(source, found)
            self._splits[key] = split
        return self._splits[key]

    @staticmethod
    def _picture(split: _Split, place: Dict[str, Any]) -> Path:
        """The picture's file: a YOLO reader names it under the folder, a COCO one as its file does."""
        name = str(place["image"])
        if "annotations" not in place:
            return split.root / name
        assert split.coco is not None
        return split.root / split.coco.keys[split.coco.by_file_name[name]]

    def flush(self) -> None:
        for split in self._splits.values():
            for labels in (split.coco, split.yolo):
                if labels is not None:
                    labels.flush()
        self._splits = {}

    def close(self) -> None:
        self._splits = {}


__all__ = ["LabelUpdateError", "LabelUpdateSink"]
