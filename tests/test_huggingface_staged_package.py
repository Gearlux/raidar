"""A Hub checkpoint as a model package with stages: the shipped graph, run end to end.

A tiny DETR with random weights, written to a folder with its image processor, stands in for a Hub checkpoint: what
a package holds of such a model is that FOLDER (its settings, its weights, its processor's settings). What is
checked is the chain an analysis relies on: the package's own graph gives the feature map, the wrapper says where
the checkpoint's processor put the picture, a box stated on the stored picture is pooled from the right cells, and
the feature map and a detection's score can be differentiated with respect to the picture.
"""

import shutil
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from matrainer.model_package import ModelPackage, PackageModel, read_package  # noqa: E402
from matrainer.model_stages import AnalysisModel, ModelStage, PoolBoxes, stage_space_id  # noqa: E402
from recordstream.frames import frames_of, map_record_boxes  # noqa: E402
from recordstream.items import Boxes  # noqa: E402

from tests.test_huggingface_model import _write_tiny_detr  # noqa: E402

_ROOT = Path(__file__).resolve().parents[1]
_GRAPH = _ROOT / "raidar" / "graphs" / "huggingface_detector.model.yaml"
_SLOT = "flow.detect.op.model.model_name"

# The tiny DETR's own feature map (the shipped graph names RT-DETR v2's), and every box at any score: the weights
# are random.
_SETTINGS: Dict[str, Any] = {
    "flow.detect.op.taps": {"feature_map": "model.input_projection"},
    "flow.cut.op.threshold": 0.0,
}


@pytest.fixture(scope="module")
def package(tmp_path_factory: pytest.TempPathFactory) -> str:
    folder = tmp_path_factory.mktemp("staged")
    checkpoint = _write_tiny_detr(folder / "model", size={"height": 64, "width": 96}, do_pad=False)
    example = (_ROOT / "examples" / "package_huggingface.yaml").read_text()
    declared = yaml.safe_load(example[example.index("  stages:") :].replace("  stages:", "stages:", 1))["stages"]
    written = PackageModel(
        graph=str(_GRAPH), weights={_SLOT: checkpoint}, output_dir=str(folder / "package"), stages=declared
    ).run()
    shutil.rmtree(checkpoint)  # the package holds the model: nothing outside it is read again
    return written


def _record() -> Dict[str, Any]:
    picture = np.random.default_rng(0).integers(0, 255, (240, 400, 3), dtype=np.uint8)  # stored: 240 high, 400 wide
    truth = Boxes(boxes=[[200.0, 0.0, 400.0, 120.0], [0.0, 120.0, 100.0, 240.0]], canvas=(240, 400))
    return {"image": picture, "target": truth}


def test_the_package_holds_the_checkpoints_folder(package: str) -> None:
    entry = read_package(package)["weights"][_SLOT]
    assert entry["path"] == "weights/model"
    assert [one["path"] for one in entry["files"]] == ["config.json", "model.safetensors", "preprocessor_config.json"]
    found = ModelPackage(path=package, overrides=_SETTINGS)(_record())
    assert found is not None and isinstance(found["predictions"], Boxes)


def test_the_example_declares_the_stages_the_graph_gives(package: str) -> None:
    stages = AnalysisModel(package).stages()
    assert list(stages) == ["model_input", "feature_map", "model_output", "output"]
    assert stages["model_output"].per == "detection" and stages["model_output"].frame == "record"
    assert stages["model_output"].step == "detect" and stages["output"].step == "cut"
    assert stages["feature_map"].more == {"stride": 32} and stages["feature_map"].frame == "model"


def test_each_stage_is_what_the_detector_saw_and_answered(package: str) -> None:
    model = AnalysisModel(package, overrides=_SETTINGS)
    record = _record()
    handed = model.transform(record, to="model_input")
    assert tuple(handed.shape) == (3, 240, 400) and float(handed.max()) <= 1.0
    answer = model.transform(record, to="model_output")
    assert sorted(answer) == ["boxes", "labels", "scores"] and len(answer["scores"]) == 7  # every query
    assert set(answer["labels"].tolist()) <= {0, 1, 2}, "the head is the folder's own: three classes"
    predictions = model.transform(record)
    assert isinstance(predictions, Boxes) and predictions.canvas == (240, 400)  # boxes on the stored picture
    np.testing.assert_allclose(np.asarray(predictions.boxes), answer["boxes"], rtol=1e-5, atol=1e-4)
    assert record["image"].dtype == np.uint8  # the stored picture is left as it was


def test_the_wrapper_says_where_the_processor_put_the_picture(package: str) -> None:
    out = ModelStage(path=package, to="feature_map", overrides=_SETTINGS)(_record())
    assert out is not None
    # The checkpoint's processor resizes every picture to 64 x 96.
    assert frames_of(out).into("model") == pytest.approx((96 / 400, 64 / 240, 0.0, 0.0))
    assert out["feature_map"].shape[1:] == (2, 3)  # one cell per 32 px


def test_a_labelled_box_is_pooled_from_its_own_cells(package: str) -> None:
    out = ModelStage(path=package, to="feature_map", overrides=_SETTINGS)(_record())
    assert out is not None
    pooled = PoolBoxes(stride=32)(out)["box_latent"]
    features = out["feature_map"]
    in_model = map_record_boxes(out, out["target"].boxes, to="model")
    assert np.allclose(in_model, [[48.0, 0.0, 96.0, 32.0], [0.0, 32.0, 24.0, 64.0]])
    by_hand = np.stack([features[:, 0:1, 1:3].mean(axis=(1, 2)), features[:, 1:2, 0:1].mean(axis=(1, 2))])
    # Relative, with no absolute slack: random weights give small numbers, and an absolute tolerance would call any
    # two of them equal.
    assert float(np.abs(features).max()) > 0.0
    assert pooled.shape == (2, features.shape[0]) and np.allclose(pooled, by_hand, rtol=1e-5, atol=0.0)
    assert not np.allclose(pooled[0], pooled[1], rtol=1e-2, atol=0.0)


def test_the_score_cut_is_part_of_the_predictions_space_and_of_nothing_before(package: str) -> None:
    other_cut = {**_SETTINGS, "flow.cut.op.threshold": 0.9}
    for stage in ("model_input", "feature_map", "model_output"):
        assert stage_space_id(package, stage, _SETTINGS) == stage_space_id(package, stage, other_cut)
    assert stage_space_id(package, "output", _SETTINGS) != stage_space_id(package, "output", other_cut)


def test_the_feature_map_can_be_differentiated_with_respect_to_the_picture(package: str) -> None:
    model = AnalysisModel(package, overrides=_SETTINGS)
    assert model.gradient_paths() == [("model_input", "feature_map"), ("model_input", "model_output")]
    picture = model.transform(_record(), to="model_input").clone().requires_grad_()

    features = model.forward([picture], to="feature_map")  # a detector's batch is a list of pictures
    assert tuple(features.shape) == (1, 32, 2, 3)
    stored = model.transform(_record(), to="feature_map")
    scale = float(np.abs(stored).max())
    np.testing.assert_allclose(features[0].detach().numpy(), stored, rtol=0, atol=1e-4 * scale)
    features.abs().sum().backward()
    assert picture.grad is not None and picture.grad.shape == picture.shape and float(picture.grad.abs().sum()) > 0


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
