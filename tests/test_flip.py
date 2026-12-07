"""``FlipDetection`` — a picture mirrored with its boxes and mask outlines: left to right, top to bottom, or both.
Every box and outline lies on the same pixels of the mirrored picture as it did on the picture read."""

from typing import Optional, Sequence

import confluid
import numpy as np
import pytest
import torch
from confluid import marks
from recordstream import Boxes, Image, Record
from recordstream.core import Stream

from raidar.flip import FlipDetection
from raidar.yolo_sink import POLYGONS

HEIGHT, WIDTH = 20, 30


def _picture() -> np.ndarray:
    """Every pixel its own value: its column in red, its row in green."""
    picture = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    picture[..., 0] = np.arange(WIDTH)[None, :]
    picture[..., 1] = np.arange(HEIGHT)[:, None]
    return picture


def _record(
    boxes: Sequence[Sequence[float]] = ((2, 3, 10, 9),),
    polygons: Optional[Sequence[Optional[Sequence[Sequence[Sequence[float]]]]]] = None,
) -> Record:
    extras = {POLYGONS: polygons} if polygons is not None else {}
    return {
        "image": Image(_picture(), layout="HWC"),
        "target": Boxes(
            boxes=np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
            labels=np.arange(len(boxes), dtype=np.int64),
            canvas=(HEIGHT, WIDTH),
            extras={**extras, "snr_db": [float(n) for n in range(len(boxes))]},
            classes=["a", "b"],
        ),
    }


def _pixels(record: Record) -> np.ndarray:
    return np.asarray(record["image"].data)


def test_left_to_right_mirrors_the_picture_and_the_boxes() -> None:
    out = FlipDetection()(_record())
    assert np.array_equal(_pixels(out), _picture()[:, ::-1])
    np.testing.assert_allclose(out["target"].boxes, [[20, 3, 28, 9]])  # x: 30 - 10, 30 - 2
    assert out["target"].canvas == (HEIGHT, WIDTH)


def test_top_to_bottom_mirrors_the_rows() -> None:
    out = FlipDetection(direction="vertical")(_record())
    assert np.array_equal(_pixels(out), _picture()[::-1])
    np.testing.assert_allclose(out["target"].boxes, [[2, 11, 10, 17]])  # y: 20 - 9, 20 - 3


def test_both_turns_the_picture_half_a_turn() -> None:
    out = FlipDetection(direction="both")(_record())
    assert np.array_equal(_pixels(out), _picture()[::-1, ::-1])
    np.testing.assert_allclose(out["target"].boxes, [[20, 11, 28, 17]])


def test_a_box_covers_the_same_pixels_after_the_flip() -> None:
    record = _record()
    before = _pixels(record)[3:9, 2:10]
    out = FlipDetection()(record)
    x0, y0, x1, y1 = (int(v) for v in out["target"].boxes[0])
    assert np.array_equal(_pixels(out)[y0:y1, x0:x1], before[:, ::-1])


def test_mask_outlines_are_mirrored_with_their_boxes() -> None:
    ring = [[2.0, 3.0], [10.0, 3.0], [10.0, 9.0]]
    out = FlipDetection()(_record(polygons=[[ring]]))
    assert out["target"].extras[POLYGONS] == [[[[28.0, 3.0], [20.0, 3.0], [20.0, 9.0]]]]
    down = FlipDetection(direction="vertical")(_record(polygons=[[ring]]))
    assert down["target"].extras[POLYGONS] == [[[[2.0, 17.0], [10.0, 17.0], [10.0, 11.0]]]]


def test_an_instance_without_an_outline_keeps_none() -> None:
    out = FlipDetection()(_record(boxes=[[2, 3, 10, 9], [12, 3, 20, 9]], polygons=[[], None]))
    assert out["target"].extras[POLYGONS] == [[], None]


def test_labels_classes_and_per_box_columns_stay_as_they_were() -> None:
    record = _record(boxes=[[2, 3, 10, 9], [12, 3, 20, 9]])
    out = FlipDetection()(record)
    assert list(out["target"].labels) == [0, 1] and out["target"].classes == ["a", "b"]
    assert out["target"].extras["snr_db"] == [0.0, 1.0]
    np.testing.assert_allclose(out["target"].boxes, [[20, 3, 28, 9], [10, 3, 18, 9]])


def test_flipping_twice_gives_the_record_back() -> None:
    record = _record(polygons=[[[[2.0, 3.0], [10.0, 3.0], [10.0, 9.0]]]])
    for direction in ("horizontal", "vertical", "both"):
        flip = FlipDetection(direction=direction)
        twice = flip(flip(record))
        assert np.array_equal(_pixels(twice), _picture())
        np.testing.assert_allclose(twice["target"].boxes, record["target"].boxes)
        assert twice["target"].extras[POLYGONS] == record["target"].extras[POLYGONS]


def test_the_record_given_is_left_as_it_was() -> None:
    record = _record()
    FlipDetection()(record)
    assert np.array_equal(_pixels(record), _picture())
    np.testing.assert_allclose(record["target"].boxes, [[2, 3, 10, 9]])


def test_a_record_without_a_target_has_its_picture_flipped_alone() -> None:
    out = FlipDetection()({"image": Image(_picture(), layout="HWC")})
    assert np.array_equal(_pixels(out), _picture()[:, ::-1]) and "target" not in out


def test_a_grey_picture_is_flipped_too() -> None:
    grey = _picture()[..., 0]
    out = FlipDetection()({"image": Image(grey)})
    assert np.array_equal(_pixels(out), grey[:, ::-1])


def test_torch_boxes_stay_torch() -> None:
    record = _record()
    record["target"] = Boxes(boxes=torch.tensor([[2.0, 3.0, 10.0, 9.0]]), labels=torch.tensor([0]))
    out = FlipDetection()(record)
    assert isinstance(out["target"].boxes, torch.Tensor) and out["target"].boxes.dtype == torch.float32
    assert out["target"].boxes.tolist() == [[20.0, 3.0, 28.0, 9.0]]


def test_a_record_without_its_picture_is_refused_naming_the_key() -> None:
    with pytest.raises(ValueError, match="'image'"):
        FlipDetection()({"target": _record()["target"]})


def test_a_tensorized_picture_is_refused() -> None:
    chw = Image(np.zeros((3, HEIGHT, WIDTH), dtype=np.uint8), layout="CHW")
    with pytest.raises(ValueError, match="CHW"):
        FlipDetection()({"image": chw})


def test_an_unknown_direction_is_refused_when_built() -> None:
    with pytest.raises(Exception, match="direction"):
        FlipDetection(direction="sideways")  # type: ignore[arg-type]


def test_it_is_an_augmentation_step() -> None:
    assert (marks(FlipDetection).category, marks(FlipDetection).role) == ("op", "augment")


def test_it_loads_from_a_config_and_runs_in_a_stream() -> None:
    flip = confluid.load("!class:raidar.flip.FlipDetection {direction: vertical}")
    (out,) = list(Stream(source=[_record()], ops=[flip]))
    np.testing.assert_allclose(out["target"].boxes, [[2, 11, 10, 17]])
