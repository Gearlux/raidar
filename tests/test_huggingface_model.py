# mypy: disable-error-code="attr-defined"
"""The ONE Hub zoo wrapper — light, generic, checkpoint-as-a-string.

There are deliberately no per-checkpoint preset classes (the old ``DFINEModel``/``RTDETRv2Model``
are DELETED): any Hub object-detection checkpoint is a ``model_name``. The first tests are
build-free — lazy storage, validation and ``model_refs``. The detection call, the frame and the
gradients are tested on a tiny DETR with random weights, written to a folder (no download).
"""

from typing import Any, List

import pytest

from raidar.huggingface_model import HuggingFaceDetectionModel


def test_zero_arg_construction_stores_only() -> None:
    model = HuggingFaceDetectionModel()
    assert model.model_name == "" and model.num_classes == 0
    assert model._model is None and model._processor is None


def test_solidify_requires_a_model_name() -> None:
    with pytest.raises(ValueError, match="model_name"):
        HuggingFaceDetectionModel(num_classes=5).solidify()


def test_a_negative_num_classes_is_refused_at_the_build() -> None:
    with pytest.raises(ValueError, match="num_classes"):
        HuggingFaceDetectionModel(model_name="ustc-community/dfine-small-coco", num_classes=-1).solidify()


def test_discovery_tags() -> None:
    assert HuggingFaceDetectionModel.__confluid_task__ == "detection"
    assert HuggingFaceDetectionModel.__confluid_role__ == "model"
    assert HuggingFaceDetectionModel.__confluid_framework__ == "huggingface"


def test_model_refs_names_the_checkpoint_without_building() -> None:
    """STORED CONFIG ONLY: the property is asked of a wrapper that may never run."""
    model = HuggingFaceDetectionModel(model_name="ustc-community/dfine-small-coco", num_classes=5)
    refs = model.model_refs
    assert len(refs) == 1 and refs[0].role == "pretrained"
    assert "dfine-small-coco" in refs[0].uri
    assert model._model is None, "model_refs must not build the model"


def test_model_refs_is_empty_for_random_weights_or_no_name() -> None:
    """Random weights referenced no artifact — inventing a ref would name something nobody loaded."""
    assert HuggingFaceDetectionModel(model_name="x/y", num_classes=2, pretrained=False).model_refs == []
    assert HuggingFaceDetectionModel().model_refs == []


def test_the_score_cut_is_stored_and_defaults_to_a_half() -> None:
    assert HuggingFaceDetectionModel().score_threshold == 0.5
    cut = HuggingFaceDetectionModel(model_name="x/y", num_classes=2, score_threshold=0.3)
    assert cut.score_threshold == 0.3 and cut._model is None


def test_importing_the_module_imports_no_framework() -> None:
    """The wrapper is read for its settings where no torch is installed; the detection call imports it when used."""
    import subprocess
    import sys

    code = "import sys, raidar.huggingface_model; print('torch' in sys.modules, 'transformers' in sys.modules)"
    answer = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert answer.stdout.split() == ["False", "False"]


# --- The detection call: a list of pictures in, each picture's detections out -------------------------------------
#
# A tiny DETR with random weights stands in for a Hub checkpoint: written to a folder (a ``model_name`` may be one),
# with its image processor beside it. Two processors, because where the picture lands differs: one resizes every
# picture to one fixed size, the other keeps the aspect and pads the batch at the right and the bottom.

#: A white rectangle on a black 100 x 140 picture, as ``[x0, y0, x1, y1]``.
_RECTANGLE = [70.0, 0.0, 140.0, 50.0]

#: The tiny DETR's last backbone feature map, projected: one cell per 32 px.
_FEATURE_MAP = "model.input_projection"


def _rectangle_picture() -> Any:
    import torch

    picture = torch.zeros(3, 100, 140)
    picture[:, 0:50, 70:140] = 1.0
    return picture


def _bright_box(picture: Any) -> List[float]:
    """The ``[x0, y0, x1, y1]`` the bright pixels cover in a ``[3, H, W]`` picture as the network was handed it."""
    channel = picture[0]
    bright = channel > channel.max() / 2
    rows = bright.any(dim=1).nonzero().flatten()
    cols = bright.any(dim=0).nonzero().flatten()
    return [float(cols[0]), float(rows[0]), float(cols[-1]) + 1.0, float(rows[-1]) + 1.0]


def _write_tiny_detr(folder: Any, **processor: Any) -> str:
    transformers = pytest.importorskip("transformers")
    torch = pytest.importorskip("torch")

    torch.manual_seed(0)
    backbone = transformers.ResNetConfig(
        embedding_size=8, hidden_sizes=[8, 16, 16, 32], depths=[1, 1, 1, 1], layer_type="basic", out_features=["stage4"]
    )
    config = transformers.DetrConfig(
        use_timm_backbone=False,
        backbone_config=backbone,
        use_pretrained_backbone=False,
        d_model=32,
        encoder_layers=1,
        decoder_layers=1,
        encoder_attention_heads=2,
        decoder_attention_heads=2,
        encoder_ffn_dim=32,
        decoder_ffn_dim=32,
        num_queries=7,
        num_labels=3,
    )
    transformers.DetrForObjectDetection(config).save_pretrained(folder)
    transformers.DetrImageProcessor(**processor).save_pretrained(folder)
    return str(folder)


@pytest.fixture(scope="module")
def fixed_size(tmp_path_factory: Any) -> HuggingFaceDetectionModel:
    """Its processor resizes every picture to 64 x 96, as RT-DETR's and D-FINE's resize to their square."""
    folder = _write_tiny_detr(tmp_path_factory.mktemp("fixed"), size={"height": 64, "width": 96}, do_pad=False)
    return HuggingFaceDetectionModel(model_name=folder, num_classes=3, score_threshold=0.0)


@pytest.fixture(scope="module")
def padded(tmp_path_factory: Any) -> HuggingFaceDetectionModel:
    """Its processor puts the short side at 64 (the long one at most 96) and pads the batch, as DETR's does."""
    folder = _write_tiny_detr(tmp_path_factory.mktemp("padded"), size={"shortest_edge": 64, "longest_edge": 96})
    return HuggingFaceDetectionModel(model_name=folder, num_classes=3, score_threshold=0.0)


def _network_pictures(model: HuggingFaceDetectionModel, pictures: List[Any]) -> Any:
    """The ``pixel_values`` batch the live network was handed for ``pictures`` (read by a hook of the test's own)."""
    import torch

    seen: List[Any] = []
    handle = model.model.register_forward_pre_hook(
        lambda _module, _args, kwargs: seen.append(kwargs["pixel_values"]), with_kwargs=True
    )
    try:
        with torch.no_grad():
            model(pictures)
    finally:
        handle.remove()
    return seen[0]


class TestTheHeadACheckpointIsLoadedWith:
    """``num_classes`` unset is the checkpoint's OWN head — what a prediction from a trained folder needs. A count
    is what a training gives, and a count the checkpoint does not have is a new head to train."""

    @staticmethod
    def _saved_head(folder: str) -> Any:
        import transformers

        return transformers.AutoModelForObjectDetection.from_pretrained(folder).class_labels_classifier.weight

    def test_unset_the_head_is_the_checkpoints_own_weights(self, fixed_size: HuggingFaceDetectionModel) -> None:
        import torch

        saved = self._saved_head(fixed_size.model_name)
        head = HuggingFaceDetectionModel(model_name=fixed_size.model_name).solidify().class_labels_classifier.weight
        assert tuple(head.shape) == (4, 32), "three classes and DETR's no-object slot"
        assert torch.equal(head, saved)

    def test_its_own_count_keeps_the_checkpoints_head(self, fixed_size: HuggingFaceDetectionModel) -> None:
        import torch

        model = HuggingFaceDetectionModel(model_name=fixed_size.model_name, num_classes=3).solidify()
        assert torch.equal(model.class_labels_classifier.weight, self._saved_head(fixed_size.model_name))

    def test_another_count_is_a_new_head_of_that_width(self, fixed_size: HuggingFaceDetectionModel) -> None:
        """Fine-tuning: the checkpoint's head is discarded, the rest stays."""
        model = HuggingFaceDetectionModel(model_name=fixed_size.model_name, num_classes=5).solidify()
        assert tuple(model.class_labels_classifier.weight.shape) == (6, 32)

    def test_unset_without_pretrained_weights_is_the_checkpoints_own_width(
        self, fixed_size: HuggingFaceDetectionModel
    ) -> None:
        model = HuggingFaceDetectionModel(model_name=fixed_size.model_name, pretrained=False).solidify()
        assert tuple(model.class_labels_classifier.weight.shape) == (4, 32)


class TestTheDetectionCall:
    def test_a_list_of_pictures_is_answered_in_each_pictures_own_pixels(
        self, fixed_size: HuggingFaceDetectionModel
    ) -> None:
        import torch

        with torch.no_grad():
            wide, tall = fixed_size([torch.rand(3, 100, 140), torch.rand(3, 80, 60)])
        for found, (height, width) in ((wide, (100, 140)), (tall, (80, 60))):
            assert set(found) == {"boxes", "scores", "labels"}
            assert len(found["scores"]) == 7, "the cut at 0 keeps every query"
            assert found["boxes"].shape == (7, 4) and found["labels"].dtype == torch.int64
            assert float(found["boxes"][:, [0, 2]].max()) <= width + 1e-3
            assert float(found["boxes"][:, [1, 3]].max()) <= height + 1e-3
            assert set(found["labels"].tolist()) <= {0, 1, 2}

    def test_the_answer_is_the_checkpoints_own_processor_and_decode(self, padded: HuggingFaceDetectionModel) -> None:
        """Nothing of the shaping is raidar's: the processor resizes, pads and normalizes, and decodes the boxes."""
        import torch

        pictures = [torch.rand(3, 100, 140), torch.rand(3, 80, 60)]
        processor = padded.image_processor
        with torch.no_grad():
            ours = padded(pictures)
            encoded = processor(images=pictures, return_tensors="pt", do_rescale=False)
            theirs = processor.post_process_object_detection(
                padded.model(**encoded), threshold=0.0, target_sizes=[(100, 140), (80, 60)]
            )
        for mine, expected in zip(ours, theirs):
            for key in ("boxes", "scores", "labels"):
                assert torch.equal(mine[key], expected[key])

    def test_the_score_cut_drops_low_scores(self, fixed_size: HuggingFaceDetectionModel) -> None:
        import torch

        strict = HuggingFaceDetectionModel(model_name=fixed_size.model_name, num_classes=3, score_threshold=0.9999)
        with torch.no_grad():
            (found,) = strict([torch.rand(3, 100, 140)])
        assert len(found["scores"]) == 0 and found["boxes"].shape == (0, 4)

    def test_a_uint8_picture_predicts_as_its_float_twin(self, fixed_size: HuggingFaceDetectionModel) -> None:
        """A float picture is taken as already in 0..1; any other is the processor's to rescale."""
        import numpy as np
        import torch

        pixels = np.random.default_rng(0).integers(0, 256, size=(100, 140, 3), dtype=np.uint8)
        with torch.no_grad():
            (as_uint8,) = fixed_size([pixels])
            (as_float,) = fixed_size([torch.from_numpy(pixels).permute(2, 0, 1).float() / 255.0])
        assert torch.allclose(as_uint8["scores"], as_float["scores"], atol=1e-2)
        assert torch.allclose(as_uint8["boxes"], as_float["boxes"], atol=1.0)

    def test_a_keyword_call_still_goes_to_the_model(self, fixed_size: HuggingFaceDetectionModel) -> None:
        """What a trainer does: the model's own inputs by name, the model's own output back."""
        import torch

        with torch.no_grad():
            output = fixed_size(pixel_values=torch.rand(1, 3, 64, 96))
        assert tuple(output.logits.shape) == (1, 7, 4), "seven queries, three classes and DETR's no-object slot"

    def test_eval_and_to_are_the_live_models(self, fixed_size: HuggingFaceDetectionModel) -> None:
        fixed_size.model.train()
        assert fixed_size.eval() is fixed_size and not fixed_size.model.training
        assert fixed_size.to("cpu") is fixed_size
        assert next(fixed_size.model.parameters()).device.type == "cpu"


class TestWhereTheNetworkSawThePicture:
    """``last_frames()``: per picture of the last detection call, the step ``(sx, sy, ox, oy)`` from the picture as
    handed in to the one the network was given — read off what the processor returned, never off its settings."""

    def test_a_fixed_size_processor_stretches_each_picture(self, fixed_size: HuggingFaceDetectionModel) -> None:
        import numpy as np
        import torch

        with torch.no_grad():
            fixed_size([torch.rand(3, 100, 140), torch.rand(3, 80, 60)])
        expected = [(96 / 140, 64 / 100, 0.0, 0.0), (96 / 60, 64 / 80, 0.0, 0.0)]
        assert np.allclose(fixed_size.last_frames(), expected)

    def test_a_padding_processor_keeps_each_pictures_aspect_inside_the_batch(
        self, padded: HuggingFaceDetectionModel
    ) -> None:
        """100 x 140 becomes 64 x 89 and 80 x 60 becomes 85 x 64, both in one 85 x 89 batch: each picture's step is
        its own valid part of the processor's ``pixel_mask``, never the batch's size."""
        import numpy as np
        import torch

        pictures = [torch.rand(3, 100, 140), torch.rand(3, 80, 60)]
        assert tuple(_network_pictures(padded, pictures).shape) == (2, 3, 85, 89)
        expected = [(89 / 140, 64 / 100, 0.0, 0.0), (64 / 60, 85 / 80, 0.0, 0.0)]
        assert np.allclose(padded.last_frames(), expected)

    @pytest.mark.parametrize(
        "which, landed", [("fixed_size", [48.0, 0.0, 96.0, 32.0]), ("padded", [44.5, 0.0, 89.0, 32.0])]
    )
    def test_a_rectangle_lands_in_the_networks_picture_where_the_step_says(
        self, which: str, landed: List[float], request: Any
    ) -> None:
        """Against the processor's own resize: the rectangle, moved by the step the wrapper answers, covers the
        bright pixels of the batch the network was handed."""
        import numpy as np
        from recordstream.frames import map_boxes

        model = request.getfixturevalue(which)
        handed = _network_pictures(model, [_rectangle_picture()])
        (step,) = model.last_frames()
        expected = map_boxes([_RECTANGLE], step)[0]
        assert np.allclose(expected, landed)
        assert np.allclose(_bright_box(handed[0]), expected, atol=1.0)

    def test_nothing_is_answered_before_a_detection_call(self) -> None:
        assert HuggingFaceDetectionModel(model_name="x/y", num_classes=2).last_frames() == []


class TestTheStageApi:
    """Under ``ModelPredict``: the frame, a module inside the network and the wrapper's own answer reach the record,
    and a score or a tapped module can be differentiated with respect to the picture."""

    @staticmethod
    def _op(model: HuggingFaceDetectionModel) -> Any:
        from recordstream.ops.predict import ModelPredict

        return ModelPredict(
            model=model,
            kind="detection",
            output="predictions",
            device="cpu",
            taps={"feature_map": _FEATURE_MAP},
            model_frame="model",
            raw="raw",
        )

    def test_a_record_gets_its_frame_a_feature_map_and_the_wrappers_own_answer(
        self, fixed_size: HuggingFaceDetectionModel
    ) -> None:
        import torch
        from recordstream.frames import frames_of
        from recordstream.items import Boxes

        out = self._op(fixed_size)({"image": torch.rand(3, 100, 140)})
        assert frames_of(out).into("model") == pytest.approx((96 / 140, 64 / 100, 0.0, 0.0))
        assert out["feature_map"].shape == (32, 2, 3), "one cell per 32 px of the 64 x 96 picture"
        assert isinstance(out["predictions"], Boxes) and out["predictions"].canvas == (100, 140)
        assert sorted(out["raw"]) == ["boxes", "labels", "scores"]

    def test_a_detections_score_can_be_differentiated_with_respect_to_its_own_picture(
        self, padded: HuggingFaceDetectionModel
    ) -> None:
        import torch

        first = torch.rand(3, 100, 140, requires_grad=True)
        second = torch.rand(3, 80, 60, requires_grad=True)
        (answer, _), _ = self._op(padded).forward([first, second], gradients=True)
        answer["scores"][0].backward()
        assert first.grad is not None and first.grad.shape == first.shape and float(first.grad.abs().sum()) > 0
        assert second.grad is None or float(second.grad.abs().sum()) == 0, "another picture's score moves nothing"

    def test_a_feature_map_can_be_differentiated_with_respect_to_the_picture(
        self, fixed_size: HuggingFaceDetectionModel
    ) -> None:
        import torch

        picture = torch.rand(3, 100, 140, requires_grad=True)
        _, tapped = self._op(fixed_size).forward([picture], gradients=True)
        features = tapped["feature_map"]
        assert tuple(features.shape) == (1, 32, 2, 3)
        features.abs().sum().backward()
        assert picture.grad is not None and float(picture.grad.abs().sum()) > 0

    def test_a_forward_that_asks_for_no_gradients_keeps_none(self, fixed_size: HuggingFaceDetectionModel) -> None:
        """The wrapper never sets the gradient mode: the caller does."""
        import torch

        (answer,), _ = self._op(fixed_size).forward([torch.rand(3, 100, 140, requires_grad=True)])
        assert answer["scores"].grad_fn is None
