"""``YoloSource`` — a YOLO dataset folder read back as detection records, the sink's mirror.

Merging dataset folders is reading them and writing them again: a ``ConcatSource`` of readers
feeds ``YoloSink(mode="append")``. The reader takes either layout the sink writes
(``images/<split>`` + ``labels/<split>``, or ``<split>/images`` + ``<split>/labels``), reads the
class names from ``data.yaml``, scales each label line back up by its picture, re-attaches the
record's ``metadata.jsonl`` row (its ``source_metadata`` entries become plain record entries, so a
picture's scale or its provenance survives a merge) and, given a target vocabulary, remaps class
ids by NAME — a name the vocabulary lacks is refused rather than renumbered. A YOLO-seg line (a
polygon) comes back as the instance's polygon, so a merge of folders keeps every mask.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterator, List, Literal, Optional, Sequence, Tuple

import numpy as np
import yaml
from confluid import configurable, output
from PIL import Image as PILImage
from recordstream import Boxes, Image, Record
from recordstream.items import POLYGONS
from recordstream.record_id import dataset_part, rooted_ids

#: The split folders the sink writes.
YoloSplit = Literal["train", "val", "test"]
_IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")
_DATA_FILES = ("data.yaml", "data.yml")


def _names_of(data: Dict[str, Any], path: Path) -> Dict[int, str]:
    """``names`` as ``{id: name}`` — the sink writes a mapping, Ultralytics also accepts a list."""
    names = data.get("names")
    if isinstance(names, dict):
        return {int(k): str(v) for k, v in names.items()}
    if isinstance(names, list):
        return {i: str(v) for i, v in enumerate(names)}
    raise ValueError(f"YoloSource: {path} carries no usable 'names' (a mapping id -> name, or a list)")


def data_file(root: Path) -> Optional[Path]:
    """The folder's ``data.yaml`` (or ``.yml``), or ``None``."""
    return next((root / name for name in _DATA_FILES if (root / name).is_file()), None)


def split_folders(root: Path, split: str) -> Optional[Tuple[Path, Path]]:
    """``(pictures, label files)`` of a split, in whichever layout holds its pictures; ``None`` in neither."""
    layouts = (
        (root / "images" / split, root / "labels" / split),
        (root / split / "images", root / split / "labels"),
    )
    return next(((images, labels) for images, labels in layouts if images.is_dir()), None)


def _parse_label_line(
    line: str, width: int, height: int
) -> Optional[Tuple[int, List[float], Optional[List[List[float]]]]]:
    """One YOLO label line → ``(class_id, [x0, y0, x1, y1] px, ring)``.

    A box line has no ring (``None``). A polygon line (≥ 3 points) gives its box — the ring's bounding
    box — and the ring itself, ``[[x, y], ...]`` in pixels, the polygon the sink wrote for the instance.
    """
    values = line.split()
    if not values:
        return None
    class_id = int(float(values[0]))
    numbers = [float(v) for v in values[1:]]
    if len(numbers) == 4:
        cx, cy, w, h = numbers
        box = [(cx - w / 2) * width, (cy - h / 2) * height, (cx + w / 2) * width, (cy + h / 2) * height]
        return class_id, box, None
    if len(numbers) >= 6 and len(numbers) % 2 == 0:
        xs, ys = numbers[0::2], numbers[1::2]
        box = [min(xs) * width, min(ys) * height, max(xs) * width, max(ys) * height]
        return class_id, box, [[x * width, y * height] for x, y in zip(xs, ys)]
    raise ValueError(
        f"YoloSource: a label line holds {len(numbers)} numbers; 4 (a box) or an even count ≥ 6 (a polygon)"
    )


def picture_ids(source: Any, folder: Path, keys: Sequence[str]) -> List[str]:
    """The record ids of ``source``, whose records are the pictures ``keys`` name under ``folder``: a picture under a
    named root is ``$NAME#<its path under the root>``, as recordstream names any file; else the source's own name and
    the key. Never a picture's place in the folder: one taken away would give every picture after it another's name."""
    mine = dataset_part(source) + "#"
    return [rooted or mine + key for rooted, key in zip(rooted_ids([folder / key for key in keys]), keys)]


@configurable(category="source")
class YoloSource:
    """Read one split of a YOLO dataset folder as records of ``image`` + ``target``.

    Each record carries the picture (``Image``, HWC uint8), its boxes (``Boxes`` in absolute
    pixels with the class ids and the folder's class names as ``classes``), every entry of its
    ``metadata.jsonl`` row's ``source_metadata`` (a picture ``scale``, a provenance), and
    ``yolo_source`` — the folder, the split and the picture's path. Indexable, so
    ``ConcatSource`` / ``DatasetSplit`` / ``RangeSource`` wrap it. Construction touches no disk.

    A picture's label file says a person looked at it: with lines, its boxes; EMPTY, nothing is
    there — a target of no boxes. A picture WITHOUT a label file is not labelled yet and its record
    carries no target at all, so the two are never mistaken for each other.

    A YOLO-seg line (a polygon) is read as the instance's mask: its box is the polygon's bounding
    box and ``target.extras["polygons"]`` (:data:`recordstream.items.POLYGONS`, the contract the sink
    documents) holds, per instance, ``[ring]`` — the one ring the line carries, ``[[x, y], ...]`` in
    pixels, bridges and all — or ``[]`` for an instance read from a box line. A record with no polygon
    line has no ``polygons`` entry at all.

    Args:
        root: The dataset folder — the one holding ``data.yaml``.
        split: The split read (``train`` / ``val`` / ``test``).
        classes: A target vocabulary ``{id: name}``; given, every class id is remapped by name to it
            and a name it lacks is refused. ``None`` keeps the folder's own ids.
        image_key: Record key the picture is written to (default ``"image"``).
        target_key: Record key the boxes are written to (default ``"target"``).
    """

    def __init__(
        self,
        root: str = "",
        split: YoloSplit = "train",
        classes: Optional[Dict[int, str]] = None,
        image_key: str = "image",
        target_key: str = "target",
    ) -> None:
        # Partial / zero-arg: store config only; the folder is read on first use.
        self.root = root
        self.split: YoloSplit = split
        self.classes = None if classes is None else {int(k): str(v) for k, v in classes.items()}
        self.image_key = image_key
        self.target_key = target_key
        self._resolved: Optional[Tuple[Path, Path, Path, List[Path], Dict[int, str], Dict[str, Dict[str, Any]]]] = None

    @property
    def dataset_uri(self) -> Optional[str]:
        """``file://<folder>?split=<split>`` — what a run's record names the data it read by; ``None`` with no
        folder."""
        return f"{Path(self.root).expanduser().resolve().as_uri()}?split={self.split}" if self.root else None

    # -- the folder ----------------------------------------------------------------------------

    def _resolve(self) -> Tuple[Path, Path, Path, List[Path], Dict[int, str], Dict[str, Dict[str, Any]]]:
        """``(root, images_dir, labels_dir, image files, names, metadata rows by picture path)`` — read once."""
        if self._resolved is not None:
            return self._resolved
        if not self.root:
            raise ValueError("YoloSource: root is required — the dataset folder holding data.yaml")
        root = Path(self.root).expanduser().resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"YoloSource: {root} is not a folder")
        names_file = data_file(root)
        if names_file is None:
            raise FileNotFoundError(f"YoloSource: {root} holds no data.yaml")
        names = _names_of(yaml.safe_load(names_file.read_text()) or {}, names_file)
        found = split_folders(root, self.split)
        if found is None:
            raise FileNotFoundError(
                f"YoloSource: {root} has no split {self.split!r} (neither images/{self.split} nor {self.split}/images)"
            )
        images_dir, labels_dir = found
        files = sorted(p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_SUFFIXES)
        rows: Dict[str, Dict[str, Any]] = {}
        meta_path = root / "metadata.jsonl"
        if meta_path.is_file():
            for line in meta_path.read_text().splitlines():
                if line.strip():
                    row = json.loads(line)
                    if row.get("split") == self.split and isinstance(row.get("image"), str):
                        rows[row["image"]] = row
        self._resolved = (root, images_dir, labels_dir, files, names, rows)
        return self._resolved

    @property
    def names(self) -> Dict[int, str]:
        """The folder's class names, ``{id: name}``."""
        return self._resolve()[4]

    def _remap(self) -> Optional[Dict[int, int]]:
        """Folder id → vocabulary id, by name; ``None`` without a vocabulary."""
        if self.classes is None:
            return None
        by_name = {name: new for new, name in self.classes.items()}
        mapping: Dict[int, int] = {}
        for old, name in self.names.items():
            if name not in by_name:
                raise ValueError(
                    f"YoloSource: the folder's class {name!r} (id {old}) is not in the vocabulary "
                    f"{sorted(self.classes.values())}"
                )
            mapping[old] = by_name[name]
        return mapping

    def _vocabulary(self) -> List[str]:
        names = self.classes if self.classes is not None else self.names
        return [names.get(i, "") for i in range(max(names) + 1)] if names else []

    @property
    @output
    def class_names(self) -> List[str]:
        """The classes in label order — the list every record's boxes carry, DECLARED on the source so a consumer
        (a graph's class list) reads it without walking a record. The vocabulary when one is given, else
        ``data.yaml``'s names."""
        return self._vocabulary()

    # -- the records ---------------------------------------------------------------------------

    def record_keys(self) -> List[str]:
        """Every record's key, in record order: its picture's path under the folder (``train/images/a.png``)."""
        root, files = self._resolve()[0], self._resolve()[3]
        return [path.relative_to(root).as_posix() for path in files]

    def record_ids(self) -> List[str]:
        """Every record's id, in record order: its picture's (:func:`picture_ids`)."""
        return picture_ids(self, self._resolve()[0], self.record_keys())

    def __len__(self) -> int:
        return len(self._resolve()[3])

    def __getitem__(self, index: int) -> Record:
        root, _images_dir, labels_dir, files, _names, rows = self._resolve()
        path = files[index]
        pixels = np.asarray(PILImage.open(path).convert("RGB"))
        height, width = int(pixels.shape[0]), int(pixels.shape[1])
        remap = self._remap()
        boxes: List[List[float]] = []
        labels: List[int] = []
        polygons: List[List[List[List[float]]]] = []
        label_path = labels_dir / f"{path.stem}.txt"
        labelled = label_path.is_file()  # an empty file: looked at, nothing there; none: not labelled yet
        if labelled:
            for line in label_path.read_text().splitlines():
                parsed = _parse_label_line(line, width, height)
                if parsed is None:
                    continue
                class_id, box, ring = parsed
                if remap is not None:
                    if class_id not in remap:
                        raise ValueError(f"YoloSource: {label_path} names class {class_id}, which data.yaml does not")
                    class_id = remap[class_id]
                boxes.append(box)
                labels.append(class_id)
                polygons.append([ring] if ring is not None else [])
        rel = str(path.relative_to(root))
        record: Record = {}
        row = rows.get(rel)
        if row is not None and isinstance(row.get("source_metadata"), dict):
            record.update(
                {k: v for k, v in row["source_metadata"].items() if k not in (self.image_key, self.target_key)}
            )
        record[self.image_key] = Image(pixels, layout="HWC")
        if labelled:
            record[self.target_key] = Boxes(
                boxes=np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
                labels=np.asarray(labels, dtype=np.int64),
                canvas=(height, width),
                extras={POLYGONS: polygons} if any(polygons) else {},
                classes=self._vocabulary(),
            )
        record["yolo_source"] = {"root": str(root), "split": self.split, "image": rel}
        return record

    def __iter__(self) -> Iterator[Record]:
        for index in range(len(self)):
            yield self[index]


__all__ = ["YoloSource", "YoloSplit"]
