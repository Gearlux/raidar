"""RF-DETR's own checkpoint as a model package with stages: the shipped graph, run end to end.

A nano detector with random weights, saved in the shape RF-DETR's training writes, stands in for a trained one.
What is checked is the chain an analysis relies on: the package's own graph gives the feature map, the predictor
says where RF-DETR's network saw the picture, a box stated on the stored picture is pooled from the right cells
of that map, and the feature map and a detection's score can be differentiated with respect to the picture.
"""

from pathlib import Path
from typing import Any, Dict

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")
rfdetr = pytest.importorskip("rfdetr")

from matrainer.model_package import PackageModel  # noqa: E402
from matrainer.model_stages import AnalysisModel, ModelStage, PoolBoxes, stage_space_id  # noqa: E402
from recordstream.frames import frames_of, map_record_boxes  # noqa: E402
from recordstream.items import Boxes  # noqa: E402

from raidar.rfdetr import RFDETRPredictor  # noqa: E402

_ROOT = Path(__file__).resolve().parents[1]
_GRAPH = _ROOT / "raidar" / "graphs" / "rfdetr_detector.model.yaml"
_SLOT = "flow.detect.op.model.checkpoint_path"

# Every detection at any score, on the CPU: the weights are random.
_SETTINGS: Dict[str, Any] = {"flow.cut.op.threshold": 0.0, "flow.detect.op.device": "cpu"}


@pytest.fixture(scope="module")
def package(tmp_path_factory: pytest.TempPathFactory) -> str:
    folder = tmp_path_factory.mktemp("staged")
    torch.manual_seed(0)
    built = rfdetr.RFDETRNano(num_classes=3, pretrain_weights=None, resolution=96, device="cpu")
    network = built.model.model
    assert network is not None, "built, not optimized for inference"
    weights = folder / "checkpoint_best_total.pth"
    torch.save(
        {
            "model": network.state_dict(),
            "args": {"class_names": ["tone", "chirp", "burst"]},
            "model_name": "RFDETRNano",
            "model_config": built.model_config.model_dump(),
        },
        weights,
    )
    example = (_ROOT / "examples" / "package_rfdetr.yaml").read_text()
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
    # The predictor's step writes what is inside it and its own answer; the score cut after it holds the output.
    assert [stages[name].step for name in ("feature_map", "model_output", "output")] == ["detect", "detect", "cut"]
    assert stages["feature_map"].more == {"stride": 16} and stages["feature_map"].frame == "model"


def test_each_stage_is_what_the_predictor_saw_and_answered(package: str) -> None:
    model = AnalysisModel(package, overrides=_SETTINGS)
    record = _record()
    handed = model.transform(record, to="model_input")
    assert tuple(handed.shape) == (3, 240, 400) and float(handed.max()) <= 1.0
    answer = model.transform(record, to="model_output")
    assert sorted(answer) == ["boxes", "labels", "scores"] and len(answer["scores"]) > 0
    predictions = model.transform(record)
    assert isinstance(predictions, Boxes) and predictions.canvas == (240, 400)  # boxes on the stored picture
    np.testing.assert_allclose(np.asarray(predictions.boxes), answer["boxes"], rtol=1e-5, atol=1e-4)
    assert record["image"].dtype == np.uint8  # the stored picture is left as it was


def test_the_predictor_says_where_its_network_saw_the_picture(package: str) -> None:
    out = ModelStage(path=package, to="feature_map", overrides=_SETTINGS)(_record())
    assert out is not None
    # RF-DETR stretches the 240x400 picture to the 96 px square its training validated on.
    assert frames_of(out).into("model") == pytest.approx((96 / 400, 96 / 240, 0.0, 0.0))
    assert out["feature_map"].shape[1:] == (6, 6)  # one cell per 16 px patch


def test_a_labelled_box_is_pooled_from_its_own_cells(package: str) -> None:
    out = ModelStage(path=package, to="feature_map", overrides=_SETTINGS)(_record())
    assert out is not None
    pooled = PoolBoxes(stride=16)(out)["box_latent"]
    features = out["feature_map"]
    in_model = map_record_boxes(out, out["target"].boxes, to="model")
    assert np.allclose(in_model, [[48.0, 0.0, 96.0, 48.0], [0.0, 48.0, 24.0, 96.0]])
    by_hand = np.stack([features[:, 0:3, 3:6].mean(axis=(1, 2)), features[:, 3:6, 0:2].mean(axis=(1, 2))])
    # Relative, with no absolute slack: a randomly initialised backbone gives small numbers, and an absolute
    # tolerance would call any two of them equal.
    assert float(np.abs(features).max()) > 0.0
    assert pooled.shape == (2, features.shape[0]) and np.allclose(pooled, by_hand, rtol=1e-5, atol=0.0)
    assert not np.allclose(pooled[0], pooled[1], rtol=1e-2, atol=0.0)


def test_the_score_cut_is_part_of_the_predictions_space_and_of_nothing_before(package: str) -> None:
    other_cut = {**_SETTINGS, "flow.cut.op.threshold": 0.9}
    for stage in ("model_input", "feature_map", "model_output"):
        assert stage_space_id(package, stage, _SETTINGS) == stage_space_id(package, stage, other_cut)
    assert stage_space_id(package, "output", _SETTINGS) != stage_space_id(package, "output", other_cut)


def test_the_score_cut_drops_boxes_from_the_prediction_and_none_from_the_predictors_own_answer(package: str) -> None:
    record = _record()
    everything = AnalysisModel(package, overrides=_SETTINGS)
    scores = np.sort(everything.transform(record, to="model_output")["scores"])
    found = len(scores)
    assert found > 2 and scores[0] < scores[-1]
    # A cut BETWEEN two scores: RF-DETR's own cut drops a detection scoring exactly its threshold, this step keeps
    # it, and between two scores the two agree.
    middle = found // 2
    between = (float(scores[middle - 1]) + float(scores[middle])) / 2
    half = AnalysisModel(package, overrides={**_SETTINGS, "flow.cut.op.threshold": between})
    kept = half.transform(record)
    assert len(everything.transform(record).boxes) == found and len(kept.boxes) == found - middle
    assert float(np.min(kept.scores)) > between
    assert len(half.transform(record, to="model_output")["scores"]) == found  # the predictor's answer: every detection
    np.testing.assert_array_equal(
        everything.transform(record, to="feature_map"), half.transform(record, to="feature_map")
    )


def test_the_feature_map_can_be_differentiated_with_respect_to_the_picture(package: str) -> None:
    model = AnalysisModel(package, overrides=_SETTINGS)
    assert model.gradient_paths() == [("model_input", "feature_map"), ("model_input", "model_output")]
    picture = model.transform(_record(), to="model_input").clone().requires_grad_()

    features = model.forward([picture], to="feature_map")  # a detector's batch is a list of pictures
    assert tuple(features.shape) == (1, 256, 6, 6)
    stored = model.transform(_record(), to="feature_map")  # the same map as a prediction writes it
    scale = float(np.abs(stored).max())
    np.testing.assert_allclose(features[0].detach().numpy(), stored, rtol=0, atol=1e-4 * scale)
    features.abs().sum().backward()
    assert picture.grad is not None and picture.grad.shape == picture.shape and float(picture.grad.abs().sum()) > 0

    inner = model.internal_model("feature_map")
    assert isinstance(inner, RFDETRPredictor)
    assert model.internal_model() is inner  # with no stage: the network step's, whichever step holds the output
    with pytest.raises(ValueError, match="written by step 'cut', a CutScores, which holds no network"):
        model.forward([picture], to="output")


def test_a_detections_score_can_be_differentiated_with_respect_to_the_picture(package: str) -> None:
    model = AnalysisModel(package, overrides=_SETTINGS)
    record = _record()
    picture = model.transform(record, to="model_input").clone().requires_grad_()

    (answer,) = model.forward([picture], to="model_output")
    assert sorted(answer) == ["boxes", "labels", "scores"] and len(answer["scores"]) > 0
    answer["scores"][0].backward()
    assert picture.grad is not None and picture.grad.shape == picture.shape and float(picture.grad.abs().sum()) > 0

    stored = model.transform(record, to="model_output")  # the same answer as a prediction writes it
    np.testing.assert_allclose(stored["scores"], answer["scores"].detach().numpy(), rtol=1e-5)
    np.testing.assert_allclose(stored["boxes"], answer["boxes"].detach().numpy(), rtol=1e-5, atol=1e-4)
