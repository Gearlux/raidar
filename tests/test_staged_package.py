"""A torchvision detector as a model package with stages: the shipped graph, run end to end.

The small zoo member with random weights stands in for a trained detector. What is checked is the chain an
analysis relies on: the package's own graph gives the feature map, the detector says where its network saw the
picture, and a box stated on the stored picture is pooled from the right cells of that map.
"""

from pathlib import Path
from typing import Any, Dict

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")

from matrainer.model_package import PackageModel  # noqa: E402
from matrainer.model_stages import AnalysisModel, ModelStage, PoolBoxes, stage_space_id  # noqa: E402
from recordstream.frames import frames_of, map_record_boxes  # noqa: E402
from recordstream.items import Boxes  # noqa: E402

from raidar.torchvision_model import TorchVisionDetectionModel, TorchVisionVariant  # noqa: E402

_ROOT = Path(__file__).resolve().parents[1]
_GRAPH = _ROOT / "raidar" / "graphs" / "torchvision_detector.model.yaml"
_SLOT = "flow.detect.op.model.checkpoint_path"

# The small zoo member: its backbone's last block is `16`, stride 32 as the shipped graph's `layer4` is.
_VARIANT: TorchVisionVariant = "fasterrcnn_mobilenet_v3_large_320_fpn"
_SMALL: Dict[str, Any] = {
    "flow.detect.op.model.variant": _VARIANT,
    "flow.cut.op.threshold": 0.0,  # keep every box: random weights score them all alike
    "flow.detect.op.taps": {"feature_map": "detector.backbone.body.16"},
    "flow.detect.op.device": "cpu",
}


@pytest.fixture(scope="module")
def package(tmp_path_factory: pytest.TempPathFactory) -> str:
    folder = tmp_path_factory.mktemp("staged")
    torch.manual_seed(0)
    model = TorchVisionDetectionModel(variant=_VARIANT, weights="none", num_classes=3)
    model.solidify()
    weights = folder / "detector.pt"
    torch.save(model.state_dict(), weights)
    example = (_ROOT / "examples" / "package_torchvision.yaml").read_text()
    declared = yaml.safe_load(example[example.index("  stages:") :].replace("  stages:", "stages:", 1))["stages"]
    return PackageModel(
        graph=str(_GRAPH), weights={_SLOT: str(weights)}, output_dir=str(folder / "package"), stages=declared
    ).run()


def _record() -> Dict[str, Any]:
    picture = np.random.default_rng(0).integers(0, 255, (240, 400, 3), dtype=np.uint8)  # stored: 240 high, 400 wide
    truth = Boxes(boxes=[[200.0, 0.0, 400.0, 120.0], [0.0, 120.0, 100.0, 240.0]], canvas=(240, 400))
    return {"image": picture, "target": truth}


def test_the_example_declares_the_stages_the_graph_gives(package: str) -> None:
    stages = AnalysisModel(package).stages()
    assert list(stages) == ["model_input", "feature_map", "model_output", "output"]
    assert stages["model_output"].per == "detection" and stages["model_output"].frame == "record"
    assert stages["feature_map"].more == {"stride": 32} and stages["feature_map"].frame == "model"
    # The detector's step writes what is inside it and its own answer; the score cut after it holds the output.
    assert [stages[name].step for name in ("feature_map", "model_output", "output")] == ["detect", "detect", "cut"]


def test_each_stage_is_what_the_detector_saw_and_answered(package: str) -> None:
    model = AnalysisModel(package, overrides=_SMALL)
    record = _record()
    handed = model.transform(record, to="model_input")
    assert tuple(handed.shape) == (3, 240, 400) and float(handed.max()) <= 1.0
    predictions = model.transform(record)
    assert isinstance(predictions, Boxes) and predictions.canvas == (240, 400)  # boxes on the stored picture
    assert record["image"].dtype == np.uint8  # the stored picture is left as it was


def test_the_detector_says_where_its_network_saw_the_picture(package: str) -> None:
    out = ModelStage(path=package, to="feature_map", overrides=_SMALL)(_record())
    assert out is not None
    # torchvision resizes the 240x400 picture so its short side is 320: 320x533, then pads to a multiple of 32.
    sx, sy, ox, oy = frames_of(out).into("model")
    assert (sx, sy, ox, oy) == pytest.approx((533 / 400, 320 / 240, 0.0, 0.0))
    assert out["feature_map"].shape[1:] == (10, 17)


def test_a_labelled_box_is_pooled_from_its_own_cells(package: str) -> None:
    out = ModelStage(path=package, to="feature_map", overrides=_SMALL)(_record())
    assert out is not None
    pooled = PoolBoxes(stride=32)(out)["box_latent"]
    features = out["feature_map"]
    in_model = map_record_boxes(out, out["target"].boxes, to="model")
    assert np.allclose(in_model, [[266.5, 0.0, 533.0, 160.0], [0.0, 160.0, 133.25, 320.0]])
    by_hand = np.stack([features[:, 0:5, 8:17].mean(axis=(1, 2)), features[:, 5:10, 0:5].mean(axis=(1, 2))])
    # Relative, with no absolute slack: a randomly initialised backbone gives very small numbers, and an absolute
    # tolerance would call any two of them equal.
    assert float(np.abs(features).max()) > 0.0
    assert pooled.shape == (2, features.shape[0]) and np.allclose(pooled, by_hand, rtol=1e-5, atol=0.0)
    assert not np.allclose(pooled[0], pooled[1], rtol=1e-2, atol=0.0)


def test_the_feature_maps_space_does_not_depend_on_the_score_cut(package: str) -> None:
    other_cut = {**_SMALL, "flow.cut.op.threshold": 0.9}
    other_net = {**_SMALL, "flow.detect.op.model.variant": "fasterrcnn_mobilenet_v3_large_fpn"}
    assert stage_space_id(package, "model_input", _SMALL) == stage_space_id(package, "model_input", other_net)
    assert stage_space_id(package, "feature_map", _SMALL) != stage_space_id(package, "feature_map", other_net)
    # The score cut is a step AFTER the detector's, so it is part of the prediction's space and of nothing before.
    assert stage_space_id(package, "feature_map", _SMALL) == stage_space_id(package, "feature_map", other_cut)
    assert stage_space_id(package, "model_output", _SMALL) == stage_space_id(package, "model_output", other_cut)
    assert stage_space_id(package, "output", _SMALL) != stage_space_id(package, "output", other_cut)


def test_the_score_cut_drops_boxes_from_the_prediction_and_none_from_the_detectors_own_answer(package: str) -> None:
    record = _record()
    everything = AnalysisModel(package, overrides=_SMALL)
    nothing = AnalysisModel(package, overrides={**_SMALL, "flow.cut.op.threshold": 1.0})
    found = len(everything.transform(record).boxes)
    assert found > 0 and len(nothing.transform(record).boxes) == 0
    assert len(everything.transform(record, to="model_output")["scores"]) == found
    assert len(nothing.transform(record, to="model_output")["scores"]) == found
    np.testing.assert_array_equal(
        everything.transform(record, to="feature_map"), nothing.transform(record, to="feature_map")
    )


def test_the_feature_map_can_be_differentiated_with_respect_to_the_picture(package: str) -> None:
    model = AnalysisModel(package, overrides=_SMALL)
    assert model.gradient_paths() == [("model_input", "feature_map"), ("model_input", "model_output")]
    picture = model.transform(_record(), to="model_input").clone().requires_grad_()

    features = model.forward([picture], to="feature_map")  # a detector's batch is a list of pictures
    stored = model.transform(_record(), to="feature_map")
    scale = float(np.abs(stored).max())  # random weights give values near 1e-9: compare on the map's own scale
    np.testing.assert_allclose(features[0].detach().numpy(), stored, rtol=0, atol=1e-4 * scale)
    features.abs().sum().backward()
    assert picture.grad is not None and picture.grad.shape == picture.shape and float(picture.grad.abs().sum()) > 0

    inner = model.internal_model("feature_map")
    assert isinstance(inner, TorchVisionDetectionModel) and inner.detector is not None and not inner.training
    assert model.internal_model() is inner  # with no stage: the network step's, whichever step holds the output
    with pytest.raises(ValueError, match="written by step 'cut', a CutScores, which holds no network"):
        model.forward([picture], to="output")


def test_a_detections_score_can_be_differentiated_with_respect_to_the_picture(package: str) -> None:
    model = AnalysisModel(package, overrides=_SMALL)
    record = _record()
    picture = model.transform(record, to="model_input").clone().requires_grad_()

    (answer,) = model.forward(picture[None], to="model_output")  # a batch of one picture, stacked
    assert sorted(answer) == ["boxes", "labels", "scores"] and len(answer["scores"]) > 0
    answer["scores"][0].backward()
    assert picture.grad is not None and picture.grad.shape == picture.shape and float(picture.grad.abs().sum()) > 0

    stored = model.transform(record, to="model_output")  # the same answer as arrays, beside the prediction
    np.testing.assert_allclose(stored["scores"], answer["scores"].detach().numpy(), rtol=1e-5)
    predictions = model.transform(record)
    np.testing.assert_allclose(np.asarray(predictions.boxes), stored["boxes"], rtol=1e-5, atol=1e-4)
