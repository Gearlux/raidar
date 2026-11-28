"""Tests for :class:`raidar.rfdetr_predictor.RFDETRPredictor` — prediction from one of RF-DETR's own checkpoints.

The fixture is a REAL checkpoint in the shape RF-DETR's training writes (`model`, `args`, `model_name`,
`model_config`): a seg-nano at 96 px with TWO query groups — a group count the variant's default (13) does not
have, which is exactly what made a trained seg model unloadable without restating its training settings.
"""

import os
from typing import Any, Dict, List

import numpy as np
import pytest
import torch

pytest.importorskip("rfdetr")

from recordstream.frames import frames_of, map_boxes  # noqa: E402 - after the importorskip
from recordstream.items import Boxes  # noqa: E402
from recordstream.ops.predict import ModelPredict  # noqa: E402

from raidar.rfdetr import RFDETRPredictor, _any_class_logits  # noqa: E402

CLASS_NAMES = ["tone", "chirp", "burst"]


@pytest.fixture(scope="module")
def seg_checkpoint(tmp_path_factory: Any) -> str:
    """A seg-nano checkpoint trained with `group_detr: 2` at 96 px, 3 classes — random weights, never downloaded."""
    import rfdetr

    rf = rfdetr.RFDETRSegNano(num_classes=3, pretrain_weights=None, resolution=96, group_detr=2, device="cpu")
    path = tmp_path_factory.mktemp("seg") / "checkpoint_best_total.pth"
    network = rf.model.model
    assert network is not None, "built, not optimized for inference"
    torch.save(
        {
            "model": network.state_dict(),
            "args": {"class_names": CLASS_NAMES},
            "model_name": "RFDETRSegNano",
            "model_config": rf.model_config.model_dump(),
        },
        path,
    )
    return str(path)


@pytest.fixture(scope="module")
def aspect_checkpoint(tmp_path_factory: Any) -> str:
    """The seg-nano above as a run with ``square_resize_div_64: false`` writes it: trained keeping each picture's
    aspect, its short side at the 96 px resolution. The flag lives only in the file's ``args``: the library's loaded
    model reports its default, True, whatever the file says (measured on rfdetr 1.13)."""
    import rfdetr

    rf = rfdetr.RFDETRSegNano(num_classes=3, pretrain_weights=None, resolution=96, group_detr=2, device="cpu")
    path = tmp_path_factory.mktemp("aspect") / "checkpoint_best_total.pth"
    network = rf.model.model
    assert network is not None
    torch.save(
        {
            "model": network.state_dict(),
            "args": {"class_names": CLASS_NAMES, "square_resize_div_64": False},
            "model_name": "RFDETRSegNano",
            "model_config": rf.model_config.model_dump(),
        },
        path,
    )
    return str(path)


@pytest.fixture(scope="module")
def detection_checkpoint(tmp_path_factory: Any) -> str:
    """A nano detector at 96 px, 3 classes — random weights: a checkpoint whose model answers no masks."""
    import rfdetr

    rf = rfdetr.RFDETRNano(num_classes=3, pretrain_weights=None, resolution=96, device="cpu")
    path = tmp_path_factory.mktemp("detection") / "checkpoint_best_total.pth"
    network = rf.model.model
    assert network is not None
    torch.save(
        {
            "model": network.state_dict(),
            "args": {"class_names": CLASS_NAMES},
            "model_name": "RFDETRNano",
            "model_config": rf.model_config.model_dump(),
        },
        path,
    )
    return str(path)


def _input_sizes(model: RFDETRPredictor, pictures: List[Any]) -> List[tuple]:
    """The (height, width) the network was handed, one per forward call, for these pictures."""
    seen: List[tuple] = []
    hook = model.solidify().model.model.register_forward_pre_hook(
        lambda _m, args: seen.append(tuple(args[0].shape[-2:]))
    )
    try:
        with torch.no_grad():
            model(pictures)
    finally:
        hook.remove()
    return seen


@pytest.fixture(scope="module")
def predictor(seg_checkpoint: str) -> RFDETRPredictor:
    model = RFDETRPredictor(checkpoint_path=seg_checkpoint, score_threshold=0.0)
    return model.eval().to("cpu")


class TestConstruction:
    def test_construction_reads_no_file_and_imports_no_library(self, tmp_path: Any) -> None:
        """The lazy-init mandate: a path that does not exist is not looked at until the first prediction."""
        model = RFDETRPredictor(checkpoint_path=str(tmp_path / "absent.pth"))
        assert model._rf is None

    def test_a_missing_checkpoint_is_named_when_the_model_is_built(self, tmp_path: Any) -> None:
        missing = tmp_path / "absent.pth"
        with pytest.raises(FileNotFoundError, match="absent.pth"):
            RFDETRPredictor(checkpoint_path=str(missing)).solidify()

    def test_no_checkpoint_is_a_clear_error(self) -> None:
        with pytest.raises(ValueError, match="checkpoint_path"):
            RFDETRPredictor().solidify()

    def test_it_is_offered_where_detection_models_are(self) -> None:
        from confluid.registry import get_registry

        assert getattr(RFDETRPredictor, "__confluid_category__") == "detection_model"
        assert "RFDETRPredictor" in get_registry().list_classes(category="detection_model")


class TestTheCheckpointDescribesTheModel:
    def test_variant_groups_resolution_and_classes_come_from_the_file(self, predictor: RFDETRPredictor) -> None:
        rf = predictor.solidify()
        assert type(rf).__name__ == "RFDETRSegNano"
        assert rf.model_config.group_detr == 2, "the TRAINED group count, not the variant's default 13"
        assert rf.model_config.resolution == 96
        assert predictor.class_names == CLASS_NAMES

    def test_solidify_builds_once(self, predictor: RFDETRPredictor) -> None:
        assert predictor.solidify() is predictor.solidify()

    def test_model_refs_name_the_checkpoint(self, predictor: RFDETRPredictor, seg_checkpoint: str) -> None:
        refs = predictor.model_refs
        assert len(refs) == 1 and refs[0].uri.endswith(os.path.basename(seg_checkpoint))


class TestPrediction:
    def _predict(self, predictor: RFDETRPredictor, images: List[Any]) -> List[Dict[str, torch.Tensor]]:
        with torch.no_grad():
            return predictor(images)

    def test_boxes_and_masks_are_in_the_pictures_own_pixels(self, predictor: RFDETRPredictor) -> None:
        """Any picture size: RF-DETR resizes to its 96 px and hands everything back at 100 x 140."""
        (out,) = self._predict(predictor, [torch.rand(3, 100, 140)])
        assert set(out) == {"boxes", "scores", "labels", "masks"}
        n = len(out["scores"])
        assert n > 0, "threshold 0 keeps every query"
        assert out["boxes"].shape == (n, 4)
        assert out["masks"].shape == (n, 100, 140) and out["masks"].dtype == torch.bool
        assert float(out["boxes"][:, [0, 2]].max()) <= 140 + 1e-3
        assert float(out["boxes"][:, [1, 3]].max()) <= 100 + 1e-3

    def test_no_label_outside_the_vocabulary_survives(self, predictor: RFDETRPredictor) -> None:
        """RF-DETR's head scores a no-object slot too (measured: label 3 of a 3-class head); it is no class."""
        (out,) = self._predict(predictor, [torch.rand(3, 96, 96)])
        assert out["labels"].dtype == torch.int64
        assert set(out["labels"].tolist()) <= set(range(len(CLASS_NAMES)))

    def test_a_grey_picture_is_read_as_its_three_equal_channels(self, predictor: RFDETRPredictor) -> None:
        """Training read a one-channel picture as RGB (`convert("RGB")`): a 2-D or 1-channel one predicts the same."""
        grey = torch.rand(96, 96)
        (two_d,) = self._predict(predictor, [grey])
        (one,) = self._predict(predictor, [grey[None]])
        (rgb,) = self._predict(predictor, [grey.expand(3, 96, 96).clone()])
        for out in (two_d, one):
            assert torch.allclose(out["scores"], rgb["scores"])
            assert torch.allclose(out["boxes"], rgb["boxes"])

    def test_a_uint8_picture_predicts_as_its_float_twin(self, predictor: RFDETRPredictor) -> None:
        pixels = np.random.default_rng(0).integers(0, 256, size=(96, 96, 3), dtype=np.uint8)
        (as_uint8,) = self._predict(predictor, [pixels])
        (as_float,) = self._predict(predictor, [torch.from_numpy(pixels).permute(2, 0, 1).float() / 255.0])
        assert torch.allclose(as_uint8["scores"], as_float["scores"], atol=1e-5)

    def test_several_pictures_give_one_answer_each(self, predictor: RFDETRPredictor) -> None:
        outs = self._predict(predictor, [torch.rand(3, 96, 96), torch.rand(3, 64, 80)])
        assert len(outs) == 2
        assert outs[1]["masks"].shape[1:] == (64, 80)

    def test_the_threshold_drops_low_scores(self, seg_checkpoint: str) -> None:
        strict = RFDETRPredictor(checkpoint_path=seg_checkpoint, score_threshold=0.99).eval().to("cpu")
        (out,) = self._predict(strict, [torch.rand(3, 96, 96)])
        assert all(float(s) > 0.99 for s in out["scores"])

    def test_a_detection_checkpoint_returns_no_masks(self, tmp_path: Any) -> None:
        import rfdetr

        rf = rfdetr.RFDETRNano(num_classes=2, pretrain_weights=None, resolution=96, device="cpu")
        path = tmp_path / "checkpoint_best_total.pth"
        network = rf.model.model
        assert network is not None, "built, not optimized for inference"
        torch.save(
            {
                "model": network.state_dict(),
                "args": {"class_names": ["a", "b"]},
                "model_name": "RFDETRNano",
                "model_config": rf.model_config.model_dump(),
            },
            path,
        )
        model = RFDETRPredictor(checkpoint_path=str(path), score_threshold=0.0).eval().to("cpu")
        (out,) = self._predict(model, [torch.rand(3, 96, 96)])
        assert set(out) == {"boxes", "scores", "labels"}


def _noisy_or(prob: torch.Tensor) -> torch.Tensor:
    """The chance that at least one of independent class scores is right: 1 - prod(1 - p) over the last axis."""
    return 1 - torch.prod(1 - prob, dim=-1)


class TestTheTrainingsResize:
    """The picture reaches the network at the size the model's training validated on, read off the checkpoint: the
    square of its resolution (RF-DETR's default, ``square_resize_div_64: true``), or — trained keeping the aspect —
    the short side at the resolution and the long side scaled with it, both rounded up to whole blocks of
    ``patch_size x num_windows`` (where training's validation padded), the long side first capped at 1 333 px."""

    def test_a_square_trained_model_sees_the_square_of_its_resolution(self, predictor: RFDETRPredictor) -> None:
        assert _input_sizes(predictor, [torch.rand(3, 200, 100)]) == [(96, 96)]

    def test_a_model_trained_keeping_the_aspect_sees_the_pictures_aspect(self, aspect_checkpoint: str) -> None:
        """A 200 x 100 picture at a 96 px resolution: 192 x 96 — the answer still in the picture's own pixels."""
        model = RFDETRPredictor(checkpoint_path=aspect_checkpoint, score_threshold=0.0).eval().to("cpu")
        assert _input_sizes(model, [torch.rand(3, 200, 100)]) == [(192, 96)]
        with torch.no_grad():
            (out,) = model([torch.rand(3, 200, 100)])
        assert out["masks"].shape[1:] == (200, 100)
        assert float(out["boxes"][:, [1, 3]].max()) <= 200 + 1e-3

    def test_the_long_side_is_capped_as_training_validation_capped_it(self, aspect_checkpoint: str) -> None:
        """2000 x 100: the long side capped at 1333 (short 66.65) and both rounded up to blocks of 24 → 1344 x 72."""
        model = RFDETRPredictor(checkpoint_path=aspect_checkpoint, score_threshold=0.0).eval().to("cpu")
        assert _input_sizes(model, [torch.rand(3, 2000, 100)]) == [(1344, 72)]

    def test_pictures_of_two_aspects_in_one_call_each_get_their_own_size_in_order(self, aspect_checkpoint: str) -> None:
        model = RFDETRPredictor(checkpoint_path=aspect_checkpoint, score_threshold=0.0).eval().to("cpu")
        pictures = [torch.rand(3, 200, 100), torch.rand(3, 100, 100), torch.rand(3, 200, 100)]
        assert _input_sizes(model, pictures) == [(192, 96), (96, 96)], "one network call per size"
        with torch.no_grad():
            outs = model(pictures)
        assert [tuple(out["masks"].shape[1:]) for out in outs] == [(200, 100), (100, 100), (200, 100)]
        with torch.no_grad():
            (alone,) = model([pictures[2]])
        assert torch.allclose(outs[2]["scores"], alone["scores"]), "a picture's answer does not depend on its company"


class TestTheAnyClassRewrite:
    """`_any_class_logits` on hand-made score tables — what RF-DETR's own top-k then ranks."""

    def test_each_query_keeps_its_best_class_carrying_the_any_class_score(self) -> None:
        """A query of the 2457 MHz link on `files#31` (rfdetr_a, measured 2026-10-12): LTE uplink 0.274, 802.11a/g
        0.127, BR/EDR 0.126, DVB-RCS2 0.092 and the other 28 classes together 0.373 — no class over the 0.3 cut,
        any class 0.685. The 28 are spread evenly: 1 - (1 - p)^28 = 0.373."""
        rest = 1 - (1 - 0.373) ** (1 / 28)
        prob = torch.tensor([[[0.274, 0.127, 0.126, 0.092] + [rest] * 28]])
        counted = torch.ones(32, dtype=torch.bool)
        out = _any_class_logits(torch.logit(prob), counted).sigmoid()
        assert float(out[0, 0, 0]) == pytest.approx(0.685, abs=1e-3)
        assert torch.all(out[0, 0, 1:] == 0), "every other class of the query scores nothing"

    def test_a_query_of_empty_air_stays_low(self) -> None:
        """`files#31` query 148: its highest classes 0.014, 0.008, 0.004, 0.003, the other 28 together 0.030."""
        rest = 1 - (1 - 0.030) ** (1 / 28)
        prob = torch.tensor([[[0.014, 0.008, 0.004, 0.003] + [rest] * 28]])
        out = _any_class_logits(torch.logit(prob), torch.ones(32, dtype=torch.bool)).sigmoid()
        assert float(out.max()) == pytest.approx(0.058, abs=1e-3)

    def test_an_uncounted_slot_neither_scores_nor_names(self) -> None:
        """The head's no-object slot (and any class left out) adds nothing and is never the name, however high."""
        prob = torch.tensor([[[0.2, 0.1, 0.9]]])
        out = _any_class_logits(torch.logit(prob), torch.tensor([True, True, False])).sigmoid()
        assert int(out[0, 0].argmax()) == 0
        assert float(out[0, 0, 0]) == pytest.approx(1 - 0.8 * 0.9, abs=1e-6)
        assert float(out[0, 0, 2]) == 0.0

    def test_a_certain_class_stays_certain(self) -> None:
        """A score of 1.0 (logit +inf) gives any-class 1.0, not NaN."""
        logits = torch.tensor([[[float("inf"), 0.0]]])
        out = _any_class_logits(logits, torch.ones(2, dtype=torch.bool)).sigmoid()
        assert float(out[0, 0, 0]) == pytest.approx(1.0) and not torch.isnan(out).any()


class TestAnyClassScoring:
    """`score_mode: any_class` on the real seg checkpoint: one detection per query, scored by any class."""

    @staticmethod
    def _predict_with_logits(model: RFDETRPredictor, image: torch.Tensor) -> tuple:
        """The predictor's answer and the network's raw class scores ``[Q, C]`` that produced it."""
        seen: List[torch.Tensor] = []

        def grab(_module: Any, _inputs: Any, output: Any) -> None:
            seen.append((output["pred_logits"] if isinstance(output, dict) else output[1]).detach()[0])

        handle = model.solidify().model.model.register_forward_hook(grab)
        try:
            with torch.no_grad():
                (out,) = model([image])
        finally:
            handle.remove()
        return out, seen[0]

    def test_class_mode_is_the_default_and_unchanged(self, seg_checkpoint: str) -> None:
        image = torch.rand(3, 96, 96, generator=torch.Generator().manual_seed(1))
        default = RFDETRPredictor(checkpoint_path=seg_checkpoint, score_threshold=0.0).eval().to("cpu")
        explicit = RFDETRPredictor(checkpoint_path=seg_checkpoint, score_threshold=0.0, score_mode="class")
        explicit = explicit.eval().to("cpu")
        assert default.score_mode == "class"
        with torch.no_grad():
            (a,) = default([image])
            (b,) = explicit([image])
        for key in ("boxes", "scores", "labels", "masks"):
            assert torch.equal(a[key], b[key])

    def test_no_query_answers_twice_and_each_score_is_its_any_class_chance(self, seg_checkpoint: str) -> None:
        image = torch.rand(3, 96, 96, generator=torch.Generator().manual_seed(2))
        model = RFDETRPredictor(checkpoint_path=seg_checkpoint, score_threshold=0.0, score_mode="any_class")
        out, logits = self._predict_with_logits(model.eval().to("cpu"), image)
        prob = logits.sigmoid()[:, : len(CLASS_NAMES)]  # the no-object slot is no class
        expected = _noisy_or(prob)
        order = torch.argsort(expected, descending=True)
        n = len(out["scores"])
        assert n == logits.shape[0], "every query once (threshold 0), never one query under two classes"
        assert torch.allclose(out["scores"], expected[order][:n], atol=1e-5)
        assert torch.equal(out["labels"], prob.argmax(-1)[order][:n])

    def test_class_mode_answers_one_query_under_several_classes(self, seg_checkpoint: str) -> None:
        """The contrast that makes the test above mean something: per class, one query (its box AND its mask)
        comes back under two labels."""
        model = RFDETRPredictor(checkpoint_path=seg_checkpoint, score_threshold=0.0).eval().to("cpu")
        with torch.no_grad():
            (out,) = model([torch.rand(3, 96, 96, generator=torch.Generator().manual_seed(2))])
        rows = list(zip(out["boxes"].tolist(), out["masks"], out["labels"].tolist()))
        twice = any(
            a[0] == b[0] and torch.equal(a[1], b[1]) and a[2] != b[2] for i, a in enumerate(rows) for b in rows[i + 1 :]
        )
        assert twice

    def test_any_class_keeps_every_query_class_mode_keeps(self, seg_checkpoint: str) -> None:
        """Any class is at least the best class, so at one cut it keeps a superset of the queries."""
        image = torch.rand(3, 96, 96, generator=torch.Generator().manual_seed(3))
        with torch.no_grad():
            (every,) = RFDETRPredictor(checkpoint_path=seg_checkpoint, score_threshold=0.0).eval().to("cpu")([image])
        cut = float(torch.sort(every["scores"], descending=True).values[10])
        with torch.no_grad():
            (per_class,) = (
                RFDETRPredictor(checkpoint_path=seg_checkpoint, score_threshold=cut).eval().to("cpu")([image])
            )
            (any_class,) = (
                RFDETRPredictor(checkpoint_path=seg_checkpoint, score_threshold=cut, score_mode="any_class")
                .eval()
                .to("cpu")([image])
            )
        assert len(per_class["scores"]) > 0
        kept = {tuple(box) for box in any_class["boxes"].tolist()}
        assert {tuple(box) for box in per_class["boxes"].tolist()} <= kept

    def test_a_query_keeps_its_mask_beside_its_box(self, seg_checkpoint: str) -> None:
        image = torch.rand(3, 100, 140, generator=torch.Generator().manual_seed(4))
        with torch.no_grad():
            (per_class,) = (
                RFDETRPredictor(checkpoint_path=seg_checkpoint, score_threshold=0.0).eval().to("cpu")([image])
            )
            (any_class,) = (
                RFDETRPredictor(checkpoint_path=seg_checkpoint, score_threshold=0.0, score_mode="any_class")
                .eval()
                .to("cpu")([image])
            )
        assert any_class["masks"].shape == (len(any_class["scores"]), 100, 140)

        # A query is known by its box — but an untrained model clamps many queries to the same edge box, so only
        # a box that ONE query gave (one box, one mask in either answer) identifies its query.
        def by_box(out: Dict[str, torch.Tensor]) -> Dict[tuple, List[torch.Tensor]]:
            found: Dict[tuple, List[torch.Tensor]] = {}
            for box, mask in zip(out["boxes"].tolist(), out["masks"]):
                found.setdefault(tuple(box), []).append(mask)
            return found

        ours, theirs = by_box(any_class), by_box(per_class)
        unique = [box for box, masks in ours.items() if len(masks) == 1 and box in theirs]
        unique = [box for box in unique if all(torch.equal(m, theirs[box][0]) for m in theirs[box])]
        assert len(unique) > 10
        for box in unique:
            assert torch.equal(ours[box][0], theirs[box][0])

    def test_an_excluded_class_neither_scores_nor_names(self, seg_checkpoint: str) -> None:
        image = torch.rand(3, 96, 96, generator=torch.Generator().manual_seed(5))
        model = RFDETRPredictor(
            checkpoint_path=seg_checkpoint, score_threshold=0.0, score_mode="any_class", any_class_excludes=["chirp"]
        )
        out, logits = self._predict_with_logits(model.eval().to("cpu"), image)
        prob = logits.sigmoid()[:, [0, 2]]  # tone and burst
        expected = torch.sort(_noisy_or(prob), descending=True).values
        assert 1 not in out["labels"].tolist()
        assert torch.allclose(out["scores"], expected[: len(out["scores"])], atol=1e-5)

    def test_an_exclusion_the_checkpoint_does_not_know_is_named(self, seg_checkpoint: str) -> None:
        model = RFDETRPredictor(checkpoint_path=seg_checkpoint, score_mode="any_class", any_class_excludes=["nope"])
        with pytest.raises(ValueError, match=r"'nope'.*tone, chirp, burst"):
            model.solidify()

    def test_an_unknown_score_mode_is_refused(self) -> None:
        """confluid's validation refuses it first (pydantic's error is a ValueError) ..."""
        with pytest.raises(ValueError, match=r"score_mode[\s\S]*'class' or 'any_class'"):
            RFDETRPredictor(score_mode="per_query")  # type: ignore[arg-type]

    def test_an_unknown_score_mode_is_refused_with_validation_off(self) -> None:
        """... and the constructor itself when that validation is off (`CONFLUID_VALIDATE_INIT=off`)."""
        from confluid.validation import override_init_mode

        with (
            override_init_mode("off"),
            pytest.raises(ValueError, match=r"score_mode 'per_query'.*'class', 'any_class'"),
        ):
            RFDETRPredictor(score_mode="per_query")  # type: ignore[arg-type]


class TestKeepPictureSize:
    """``keep_picture_size``: each picture reaches the network at its OWN size — RF-DETR's ``predict`` told the
    picture's shape, so its resize to the model's square changes nothing — as a model trained with
    ``RFDETRDetector(keep_picture_size=True)`` saw its pictures."""

    @staticmethod
    def _shapes(model: RFDETRPredictor, monkeypatch: Any) -> List[Any]:
        """The ``shape`` each ``predict`` call of ``model``'s RF-DETR object is given, recorded in order."""
        rf = model.solidify()
        seen: List[Any] = []
        original = rf.predict

        def spy(images: Any, **kwargs: Any) -> Any:
            seen.append(kwargs.get("shape"))
            return original(images, **kwargs)

        monkeypatch.setattr(rf, "predict", spy)
        return seen

    def test_a_tall_picture_is_predicted_at_its_own_shape(self, seg_checkpoint: str, monkeypatch: Any) -> None:
        model = RFDETRPredictor(checkpoint_path=seg_checkpoint, score_threshold=0.0, keep_picture_size=True)
        shapes = self._shapes(model.eval().to("cpu"), monkeypatch)
        with torch.no_grad():
            (out,) = model([torch.rand(3, 240, 48)])
        assert shapes == [(240, 48)]
        assert out["masks"].shape[1:] == (240, 48)
        assert float(out["boxes"][:, [1, 3]].max()) <= 240 + 1e-3

    def test_pictures_of_two_sizes_are_each_predicted_at_their_own_and_answered_in_order(
        self, seg_checkpoint: str, monkeypatch: Any
    ) -> None:
        model = RFDETRPredictor(checkpoint_path=seg_checkpoint, score_threshold=0.0, keep_picture_size=True)
        shapes = self._shapes(model.eval().to("cpu"), monkeypatch)
        with torch.no_grad():
            outs = model([torch.rand(3, 240, 48), torch.rand(3, 96, 48), torch.rand(3, 240, 48)])
        assert sorted(shapes) == [(96, 48), (240, 48)], "one call per size, the two 240-row pictures together"
        assert [tuple(o["masks"].shape[1:]) for o in outs] == [(240, 48), (96, 48), (240, 48)]

    def test_the_default_resizes_to_the_square_of_the_resolution(self, seg_checkpoint: str, monkeypatch: Any) -> None:
        model = RFDETRPredictor(checkpoint_path=seg_checkpoint, score_threshold=0.0)
        shapes = self._shapes(model.eval().to("cpu"), monkeypatch)
        with torch.no_grad():
            model([torch.rand(3, 240, 48)])
        assert shapes == [(96, 96)], "the predictor names the square itself (input_size), never the picture's shape"

    def test_a_side_the_backbone_does_not_divide_is_refused_by_rf_detr(self, seg_checkpoint: str) -> None:
        """seg-nano's block is 12 (patch 12 x 1 window): 250 rows are refused, naming the divisibility."""
        model = RFDETRPredictor(checkpoint_path=seg_checkpoint, keep_picture_size=True).eval().to("cpu")
        with pytest.raises(ValueError, match="divisible"):
            model([torch.rand(3, 250, 48)])


#: The backbone's projected feature map inside RF-DETR's network: one cell per patch (12 px for seg-nano).
_FEATURE_MAP = "backbone.0.projector.stages.0"

#: A white rectangle on a black 100 x 140 picture, as ``[x0, y0, x1, y1]``.
_RECTANGLE = [70.0, 0.0, 140.0, 50.0]


def _rectangle_picture() -> torch.Tensor:
    picture = torch.zeros(3, 100, 140)
    picture[:, 0:50, 70:140] = 1.0
    return picture


def _bright_box(picture: torch.Tensor) -> List[float]:
    """The ``[x0, y0, x1, y1]`` the bright pixels cover in a ``[3, H, W]`` picture as a network was handed it."""
    channel = picture[0]
    bright = channel > channel.max() / 2
    rows = bright.any(dim=1).nonzero().flatten()
    cols = bright.any(dim=0).nonzero().flatten()
    return [float(cols[0]), float(rows[0]), float(cols[-1]) + 1.0, float(rows[-1]) + 1.0]


class TestWhereTheNetworkSawThePicture:
    """``last_frames()``: per picture of the last call, the step ``(sx, sy, ox, oy)`` from the picture as handed in to
    the one RF-DETR's network was given — noted from the batch that network received, never worked out from the
    resize rule."""

    def test_a_square_trained_model_stretches_each_picture_to_its_square(self, predictor: RFDETRPredictor) -> None:
        with torch.no_grad():
            predictor([torch.rand(3, 100, 140), torch.rand(3, 64, 80)])
        expected = [(96 / 140, 96 / 100, 0.0, 0.0), (96 / 80, 96 / 64, 0.0, 0.0)]
        assert np.allclose(predictor.last_frames(), expected)

    def test_a_model_trained_keeping_the_aspect_answers_each_picture_its_own_step_in_order(
        self, aspect_checkpoint: str
    ) -> None:
        """Pictures of two aspects go to the network in two calls; each answer stays at its picture's place."""
        model = RFDETRPredictor(checkpoint_path=aspect_checkpoint, score_threshold=0.0).eval().to("cpu")
        with torch.no_grad():
            model([torch.rand(3, 200, 100), torch.rand(3, 100, 100), torch.rand(3, 200, 100)])
        tall, square = (96 / 100, 192 / 200, 0.0, 0.0), (96 / 100, 96 / 100, 0.0, 0.0)
        assert np.allclose(model.last_frames(), [tall, square, tall])

    def test_a_kept_picture_is_seen_as_it_is(self, seg_checkpoint: str) -> None:
        model = RFDETRPredictor(checkpoint_path=seg_checkpoint, score_threshold=0.0, keep_picture_size=True)
        with torch.no_grad():
            model.eval().to("cpu")([torch.rand(3, 240, 48)])
        assert model.last_frames() == [(1.0, 1.0, 0.0, 0.0)]

    def test_a_rectangle_lands_in_the_networks_picture_where_the_step_says(self, predictor: RFDETRPredictor) -> None:
        """Against RF-DETR's own resize: the rectangle, moved by the step the predictor answers, covers the bright
        pixels of the batch the network was handed (read by a hook of this test's own)."""
        seen: List[torch.Tensor] = []
        handle = predictor.solidify().model.model.register_forward_pre_hook(
            lambda _module, args: seen.append(getattr(args[0], "tensors", args[0])[0])
        )
        try:
            with torch.no_grad():
                predictor([_rectangle_picture()])
        finally:
            handle.remove()
        (step,) = predictor.last_frames()
        expected = map_boxes([_RECTANGLE], step)[0]
        assert np.allclose(expected, [48.0, 0.0, 96.0, 48.0])
        assert np.allclose(_bright_box(seen[0]), expected, atol=1.0)

    def test_nothing_is_answered_before_a_prediction(self, seg_checkpoint: str) -> None:
        assert RFDETRPredictor(checkpoint_path=seg_checkpoint).last_frames() == []


class TestTheStageApi:
    """Under ``ModelPredict``: the network's frame and a module inside the network reach the record, and a forward
    that asks for gradients gets them."""

    @staticmethod
    def _op(model: RFDETRPredictor) -> ModelPredict:
        return ModelPredict(
            model=model,
            kind="detection",
            output="predictions",
            device="cpu",
            taps={"feature_map": _FEATURE_MAP},
            model_frame="model",
            raw="raw",
        )

    def test_a_record_gets_its_frame_a_feature_map_and_the_predictors_own_answer(
        self, predictor: RFDETRPredictor
    ) -> None:
        out = self._op(predictor)({"image": torch.rand(3, 100, 140)})
        assert frames_of(out).into("model") == pytest.approx((96 / 140, 96 / 100, 0.0, 0.0))
        assert out["feature_map"].shape == (256, 8, 8), "one cell per 12 px patch of the 96 px picture"
        assert isinstance(out["predictions"], Boxes) and out["predictions"].canvas == (100, 140)
        assert sorted(out["raw"]) == ["boxes", "labels", "masks", "scores"]

    def test_a_module_the_network_does_not_have_is_named(self, predictor: RFDETRPredictor) -> None:
        op = ModelPredict(model=predictor, kind="detection", device="cpu", taps={"feature_map": "no.such.module"})
        with pytest.raises(ValueError, match="no.such.module"):
            op({"image": torch.rand(3, 96, 96)})

    def test_a_score_and_a_tapped_module_can_be_differentiated_with_respect_to_the_picture(
        self, predictor: RFDETRPredictor
    ) -> None:
        picture = torch.rand(3, 100, 140, requires_grad=True)
        (answer,), tapped = self._op(predictor).forward([picture], gradients=True)
        assert tuple(tapped["feature_map"].shape) == (1, 256, 8, 8) and len(answer["scores"]) > 0
        (of_the_score,) = torch.autograd.grad(answer["scores"][0], picture, retain_graph=True)
        assert of_the_score.shape == picture.shape and float(of_the_score.abs().sum()) > 0
        (of_the_map,) = torch.autograd.grad(tapped["feature_map"].abs().sum(), picture)
        assert of_the_map.shape == picture.shape and float(of_the_map.abs().sum()) > 0

    def test_a_forward_that_asks_for_no_gradients_keeps_none(self, predictor: RFDETRPredictor) -> None:
        """The caller's gradient mode decides: off, the answer is RF-DETR's own ``predict``'s, masks and all."""
        (answer,), tapped = self._op(predictor).forward([torch.rand(3, 100, 140, requires_grad=True)])
        assert not answer["scores"].requires_grad and not tapped["feature_map"].requires_grad
        assert "masks" in answer


def _cut_keeping_twenty(path: str, picture: torch.Tensor, **settings: Any) -> float:
    """A score cut that keeps about twenty detections of ``picture``: random weights score low, and a cut that
    keeps every row would not hold the gradient answer to the cut."""
    every = RFDETRPredictor(checkpoint_path=path, score_threshold=0.0, **settings).eval().to("cpu")
    with torch.no_grad():
        (found,) = every([picture])
    return float(torch.sort(found["scores"], descending=True).values[20])


class TestAGradientWhenOneIsAsked:
    """With the caller's gradient mode on and a picture that requires a gradient, the predictor answers from the
    steps the package compiler runs — RF-DETR's ``predict`` as torch, under autograd — so a score can be
    differentiated with respect to the picture. The numbers are ``predict``'s own. Any other call is ``predict``."""

    @pytest.mark.parametrize(
        "which, size, settings",
        [
            ("seg_checkpoint", (100, 140), {}),
            ("seg_checkpoint", (100, 140), {"score_mode": "any_class"}),
            ("aspect_checkpoint", (200, 100), {}),
            ("seg_checkpoint", (240, 48), {"keep_picture_size": True}),
            ("detection_checkpoint", (100, 140), {}),
        ],
        ids=["square", "any_class", "aspect kept", "kept size", "detector"],
    )
    def test_the_answer_with_a_gradient_is_rf_detrs_own(
        self, which: str, size: tuple, settings: Dict[str, Any], request: Any
    ) -> None:
        picture = torch.rand(3, *size, generator=torch.Generator().manual_seed(7))
        path = request.getfixturevalue(which)
        cut = _cut_keeping_twenty(path, picture, **settings)
        with torch.no_grad():
            (library,) = RFDETRPredictor(checkpoint_path=path, score_threshold=cut, **settings)([picture])
        # A predictor of its own, so the gradient is the FIRST thing asked of it: a model just built is still in
        # training mode and not yet on its device, both of which RF-DETR's ``predict`` sees to on every call.
        fresh = RFDETRPredictor(checkpoint_path=path, score_threshold=cut, **settings)
        asked = picture.clone().requires_grad_()
        with torch.enable_grad():
            (ours,) = fresh([asked])
        assert len(library["scores"]) > 0
        assert sorted(ours) == ["boxes", "labels", "scores"], "no masks: a cut at zero has nothing to differentiate"
        assert torch.equal(ours["labels"], library["labels"])
        assert torch.allclose(ours["scores"].detach(), library["scores"], atol=1e-6)
        assert torch.allclose(ours["boxes"].detach(), library["boxes"], atol=1e-4)
        ours["scores"][0].backward()
        assert asked.grad is not None and float(asked.grad.abs().sum()) > 0

    def test_pictures_of_several_sizes_each_get_their_answer_and_their_step_in_order(self, seg_checkpoint: str) -> None:
        model = RFDETRPredictor(checkpoint_path=seg_checkpoint, score_threshold=0.0).eval().to("cpu")
        pictures = [torch.rand(3, 100, 140), torch.rand(3, 64, 80), torch.rand(3, 100, 140)]
        with torch.no_grad():
            library = model(pictures)
        asked = [picture.clone().requires_grad_() for picture in pictures]
        with torch.enable_grad():
            ours = model(asked)
        wide, small = (96 / 140, 96 / 100, 0.0, 0.0), (96 / 80, 96 / 64, 0.0, 0.0)
        assert np.allclose(model.last_frames(), [wide, small, wide])
        assert len(ours) == 3
        for mine, expected in zip(ours, library):
            assert torch.allclose(mine["scores"].detach(), expected["scores"], atol=1e-6)
            assert torch.allclose(mine["boxes"].detach(), expected["boxes"], atol=1e-4)
        ours[0]["scores"][0].backward()
        assert asked[0].grad is not None and float(asked[0].grad.abs().sum()) > 0
        for other in asked[1:]:
            assert other.grad is None or float(other.grad.abs().sum()) == 0, "another picture's score moves nothing"

    def test_asked_for_a_gradient_rf_detrs_predict_is_not_called(self, seg_checkpoint: str, monkeypatch: Any) -> None:
        model = RFDETRPredictor(checkpoint_path=seg_checkpoint, score_threshold=0.0).eval().to("cpu")
        calls = TestKeepPictureSize._shapes(model, monkeypatch)
        with torch.enable_grad():
            (found,) = model([torch.rand(3, 100, 140, requires_grad=True)])
        assert calls == [] and found["scores"].requires_grad

    def test_gradients_on_but_no_picture_requiring_one_is_rf_detrs_predict(
        self, seg_checkpoint: str, monkeypatch: Any
    ) -> None:
        """A caller that only left gradients on gets the prediction it always got, masks included."""
        model = RFDETRPredictor(checkpoint_path=seg_checkpoint, score_threshold=0.0).eval().to("cpu")
        calls = TestKeepPictureSize._shapes(model, monkeypatch)
        with torch.enable_grad():
            (found,) = model([torch.rand(3, 100, 140)])
        assert calls == [(96, 96)] and "masks" in found and not found["scores"].requires_grad

    def test_gradients_off_is_rf_detrs_predict_whatever_the_picture_requires(
        self, seg_checkpoint: str, monkeypatch: Any
    ) -> None:
        model = RFDETRPredictor(checkpoint_path=seg_checkpoint, score_threshold=0.0).eval().to("cpu")
        calls = TestKeepPictureSize._shapes(model, monkeypatch)
        with torch.no_grad():
            (found,) = model([torch.rand(3, 100, 140, requires_grad=True)])
        assert calls == [(96, 96)] and "masks" in found and not found["scores"].requires_grad
