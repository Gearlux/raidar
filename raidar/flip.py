"""``FlipDetection`` — a picture mirrored together with its boxes and mask outlines.

A flip is the augmentation a library offers first, and the one that goes wrong most quietly: a library transform run
as it is mirrors the picture and leaves a record's ``Boxes`` where they were. This step mirrors the picture, the boxes
and the mask outlines (``Boxes.extras[POLYGONS]``, :mod:`raidar.yolo_sink`'s contract) in one go, so every box lies on
the pixels it lay on.

It ALWAYS flips. How often is not its business: a stream applies it to a share of its records
(recordstream's ``RandomApply``), which is also what makes the flip random.

It lives here beside ``RandomCropDetection``, not in recordstream: the outline contract is raidar's.
"""

import dataclasses
from typing import Any, List, Literal, Optional, Sequence

import numpy as np
from confluid import configurable
from recordstream import Boxes, Image, Record, Transform, item_data
from recordstream._compat import is_torch_tensor
from recordstream.frames import FrameMap, map_boxes, map_points
from recordstream.items import NDArrayItem, with_data

from raidar.yolo_sink import POLYGONS

#: Which way the picture is mirrored: left to right, top to bottom, or both (half a turn).
Direction = Literal["horizontal", "vertical", "both"]

__all__ = ["Direction", "FlipDetection"]


@configurable(category="op", group="detection", role="augment")
class FlipDetection(Transform):
    """Mirror a picture with its boxes and mask outlines (module docstring).

    Every record it is given is flipped; apply it to a share of the records to flip some and keep the others.

    Args:
        direction: ``horizontal`` — left to right; ``vertical`` — top to bottom; ``both`` — half a turn.
        input_key: Record key carrying the picture (default ``"image"``).
        target_key: Record key carrying the ``Boxes``; a record without it has its picture flipped alone.
    """

    consumes = (Boxes,)
    produces = (Boxes,)

    def __init__(
        self, direction: Direction = "horizontal", input_key: str = "image", target_key: str = "target"
    ) -> None:
        super().__init__()
        self.direction: Direction = direction
        self.input_key = str(input_key)
        self.target_key = str(target_key)

    def _mirror(self, height: int, width: int) -> FrameMap:
        """The mapping a point of the picture read goes through: ``x → width − x`` and / or ``y → height − y``."""
        across, down = self.direction in ("horizontal", "both"), self.direction in ("vertical", "both")
        return (
            -1.0 if across else 1.0,
            -1.0 if down else 1.0,
            float(width) if across else 0.0,
            float(height) if down else 0.0,
        )

    def __call__(self, record: Record) -> Record:
        if self.input_key not in record:
            raise ValueError(f"FlipDetection: no {self.input_key!r} in the record (keys: {list(record)})")
        item = record[self.input_key]
        pixels = np.asarray(item_data(item))
        if isinstance(item, Image) and item.layout == "CHW":
            raise ValueError("FlipDetection: a CHW picture — flip it before it is tensorized (HWC or 2-D)")
        if pixels.ndim < 2:
            raise ValueError(f"FlipDetection: the value under {self.input_key!r} is no picture (shape {pixels.shape})")
        height, width = int(pixels.shape[0]), int(pixels.shape[1])
        mirror = self._mirror(height, width)
        rows = slice(None, None, -1) if mirror[1] < 0 else slice(None)
        columns = slice(None, None, -1) if mirror[0] < 0 else slice(None)
        flipped = np.ascontiguousarray(pixels[rows, columns])
        out = dict(record)
        out[self.input_key] = with_data(item, flipped) if isinstance(item, NDArrayItem) else flipped
        target = record.get(self.target_key)
        if isinstance(target, Boxes):
            out[self.target_key] = self._flip_boxes(target, mirror)
        return out

    def _flip_boxes(self, target: Boxes, mirror: FrameMap) -> Boxes:
        held = target.boxes.detach().cpu().numpy() if is_torch_tensor(target.boxes) else target.boxes
        moved = map_boxes(held, mirror)  # a mirrored axis keeps x0 <= x1
        extras = dict(target.extras or {})
        if extras.get(POLYGONS) is not None:
            extras[POLYGONS] = [self._flip_rings(rings, mirror) for rings in extras[POLYGONS]]
        return dataclasses.replace(target, boxes=self._like(target.boxes, moved), extras=extras)

    @staticmethod
    def _flip_rings(rings: Optional[Sequence[Sequence[Sequence[float]]]], mirror: FrameMap) -> Optional[List[Any]]:
        """An instance's outlines mirrored, point by point; an instance holding none keeps what it held."""
        if rings is None:
            return None
        return [map_points(ring, mirror).tolist() for ring in rings]

    @staticmethod
    def _like(original: Any, values: np.ndarray) -> Any:
        """``values`` as the framework ``original`` was (torch stays torch, numpy numpy), its dtype kept."""
        if is_torch_tensor(original):
            import torch

            return torch.as_tensor(values, dtype=original.dtype)
        return np.asarray(values, dtype=np.asarray(original).dtype)
