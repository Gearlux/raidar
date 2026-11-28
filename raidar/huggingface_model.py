"""``HuggingFaceDetectionModel`` — an ``AutoModelForObjectDetection`` behind the model contract.

The Hub is the zoo here, so this is the same shape as the workspace's other Hub wrappers: ONE
light generic class taking a ``model_name`` — ``"ustc-community/dfine-small-coco"``,
``"PekingU/rtdetr_v2_r18vd"``, ``"facebook/detr-resnet-50"``, any Hub object-detection checkpoint
— with ``__init__`` storing only, the network built on first use by :meth:`solidify` (confluid's
``flow()``-time hook), and required configuration validated at build time so zero-arg
construction keeps working. There are deliberately NO per-checkpoint preset classes: a checkpoint
is a STRING, not a class.

Three things are specific to the Hub and are why this class exists rather than a config wiring
``transformers`` directly:

* **``num_classes`` arrives at run time.** A pretrained checkpoint carries its own head (80 COCO
  classes for most detectors), so pointing it at a 5-class dataset is a shape mismatch. The build
  passes ``num_labels`` plus ``ignore_mismatched_sizes=True``, which tells transformers to
  DISCARD the pretrained head and start a fresh one at the requested width while backbone /
  encoder / decoder stay pretrained. Left unset, the head is the checkpoint's OWN — what a
  prediction from a trained checkpoint needs, and what a model package's graph writes.
* **The model computes its own loss**, from ``labels=`` (the DETR-family Hungarian matcher), so
  the huggingface BACKEND drives it with no loss slot — see
  :mod:`raidar.huggingface_detector`.
* **The image processor is part of the checkpoint.** Resizing, padding, normalization and the
  decode back to pixel-space boxes are the PROCESSOR's job, so the wrapper exposes it
  (:meth:`image_processor`) and the backend's collator and eval path use it — raidar reimplements
  none of that shaping.

Labels are 0-indexed ``0..K-1`` with no background slot (the transformers detection convention —
wire ``CocoToTorchVisionDetection(label_offset=0)``, the opposite of torchvision's
background-at-0).

Called with a LIST of pictures the wrapper is a detector like the others (:meth:`HuggingFaceDetectionModel.detect`):
the processor shapes the batch, the model runs, the processor decodes — each picture answered in its own pixels.
That is the call a prediction op makes; a trainer's call (the model's inputs by name) still reaches the model.
"""

from typing import Annotated, Any, Dict, List, Optional, Sequence, Tuple

from annotated_types import Interval
from confluid import configurable
from loggair import get_logger
from matrainer.uri import ModelRef, hf_model_ref

logger = get_logger(__name__)

__all__ = ["HuggingFaceDetectionModel"]

#: A score cut, between 0 and 1 — the widget range a form or a picker offers.
Probability = Annotated[float, Interval(ge=0.0, le=1.0)]

#: ``(sx, sy, ox, oy)``: a point ``(x, y)`` of the picture as handed in is ``(x * sx + ox, y * sy + oy)`` in the
#: picture the network saw (``recordstream.frames``).
FrameStep = Tuple[float, float, float, float]


def _is_float(picture: Any) -> bool:
    """Whether ``picture`` is a float array or tensor (a PIL image and a uint8 array are not)."""
    dtype = getattr(picture, "dtype", None)
    return bool(getattr(dtype, "is_floating_point", False)) or getattr(dtype, "kind", "") == "f"


def _picture_size(picture: Any) -> Tuple[int, int]:
    """The ``(height, width)`` of a picture as handed in: a channels-first tensor, an ``H x W x C`` array or a
    PIL image."""
    shape = getattr(picture, "shape", None)
    if shape is None:
        width, height = picture.size
        return int(height), int(width)
    if len(shape) == 3 and shape[0] in (1, 3) and shape[-1] not in (1, 3):
        return int(shape[1]), int(shape[2])
    return int(shape[0]), int(shape[1])


def _network_frames(encoded: Any, sizes: Sequence[Tuple[int, int]]) -> List[FrameStep]:
    """Where the processor put each picture, read off what it returned.

    A processor that resizes every picture to one size returns ``pixel_values`` of that size. One that keeps the
    aspect pads the batch and says so in ``pixel_mask`` (1 on a picture's own pixels): the picture's part of the
    batch is the mask's valid rows and columns, and where they start is the offset.
    """
    values = encoded["pixel_values"]
    mask = encoded.get("pixel_mask")
    frames: List[FrameStep] = []
    for index, (height, width) in enumerate(sizes):
        top, left, seen_height, seen_width = 0, 0, int(values.shape[-2]), int(values.shape[-1])
        if mask is not None:
            rows = mask[index].any(dim=1).nonzero().flatten()
            cols = mask[index].any(dim=0).nonzero().flatten()
            top, seen_height = int(rows[0]), int(rows[-1]) - int(rows[0]) + 1
            left, seen_width = int(cols[0]), int(cols[-1]) - int(cols[0]) + 1
        frames.append((seen_width / width, seen_height / height, float(left), float(top)))
    return frames


@configurable(task="detection", role="model", lazy=True, framework="huggingface")
class HuggingFaceDetectionModel:
    """A Hub object-detection checkpoint with a head sized to your dataset.

    Args:
        model_name: A Hub model id, e.g. ``"ustc-community/dfine-small-coco"`` or
            ``"PekingU/rtdetr_v2_r18vd"``. Sentinel ``""`` is invalid but permitted so the class
            is zero-arg constructible; it is rejected at build time with a clear error.
        num_classes: Width of the class head (K foreground classes, 0-indexed labels). A detector
            backend injects the resolved count via ``flow(model, num_classes=N)`` at run time, so a
            training config does not write it; a checkpoint of another count gets a NEW head of
            that width. Unset (``0``), the head is the checkpoint's own, weights included — leave
            it unset to predict with a trained checkpoint.
        pretrained: Load the checkpoint's weights. ``False`` builds the same architecture from
            its config with fresh weights, which keeps a first run offline and reproducible.
        trust_remote_code: Allow a Hub repo to execute its own modelling code. Off by default
            because it runs code from the internet; turn it on only for a repo you trust.
        score_threshold: The detection call's confidence cut (the processor's
            ``post_process_object_detection`` threshold); a trainer has its own.
    """

    def __init__(
        self,
        model_name: str = "",
        num_classes: int = 0,
        pretrained: bool = True,
        trust_remote_code: bool = False,
        score_threshold: Probability = 0.5,
    ) -> None:
        # Partial: store only. No Hub call, no download — the workspace zero-arg mandate.
        self.model_name = model_name
        self.num_classes = int(num_classes)
        self.pretrained = pretrained
        self.trust_remote_code = trust_remote_code
        self.score_threshold = float(score_threshold)
        self._model: Optional[Any] = None
        self._processor: Optional[Any] = None
        # Where the network saw each picture of the last detection call (see `last_frames`).
        self._frames: List[FrameStep] = []

    def solidify(self) -> Any:
        """Build (once) and return the live ``transformers`` model."""
        if self._model is not None:
            return self._model
        if not self.model_name:
            raise ValueError("HuggingFaceDetectionModel.model_name is required (got empty).")
        if self.num_classes < 0:
            raise ValueError(
                f"HuggingFaceDetectionModel.num_classes must not be negative (got {self.num_classes}) — "
                "leave it unset for the checkpoint's own head."
            )
        from transformers import AutoConfig, AutoModelForObjectDetection

        # A count is a head of that width; unset, the checkpoint's own head, as it was saved.
        head = {"num_labels": self.num_classes} if self.num_classes else {}
        if self.pretrained:
            # `ignore_mismatched_sizes` is what makes fine-tuning possible at all: the checkpoint's
            # head is sized for ITS dataset, and without this the load raises on the mismatch
            # instead of reinitialising the head. With no count asked there is nothing to
            # re-initialise, and a checkpoint that does not fit its own settings is an error.
            self._model = AutoModelForObjectDetection.from_pretrained(
                self.model_name,
                ignore_mismatched_sizes=bool(head),
                trust_remote_code=self.trust_remote_code,
                **head,
            )
        else:
            config = AutoConfig.from_pretrained(self.model_name, trust_remote_code=self.trust_remote_code, **head)
            self._model = AutoModelForObjectDetection.from_config(config)
        width = f"a {self.num_classes}-class head" if head else "the checkpoint's own head"
        logger.info(f"Built {self.model_name} with {width} (pretrained={self.pretrained}).")
        return self._model

    @property
    def model(self) -> Any:
        """The live ``transformers`` model, built on first access."""
        return self.solidify()

    @property
    def image_processor(self) -> Any:
        """The checkpoint's OWN image processor (resize / pad / normalize / box decode), built once.

        Shaping belongs to the checkpoint, not to raidar: the backend's collator calls this with
        images + COCO-style annotations, and its eval path decodes predictions back into
        pixel-space boxes through ``post_process_object_detection``.
        """
        if self._processor is None:
            if not self.model_name:
                raise ValueError("HuggingFaceDetectionModel.model_name is required (got empty).")
            from transformers import AutoImageProcessor

            self._processor = AutoImageProcessor.from_pretrained(
                self.model_name, trust_remote_code=self.trust_remote_code
            )
        return self._processor

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """One list of pictures is the detection call (:meth:`detect`); any other call is the live model's own,
        so the wrapper is callable wherever the model is."""
        if len(args) == 1 and not kwargs and isinstance(args[0], (list, tuple)):
            return self.detect(args[0])
        return self.model(*args, **kwargs)

    def detect(self, images: Sequence[Any]) -> List[Dict[str, Any]]:
        """The detections of each picture, in that picture's own pixels: ``[{boxes, scores, labels}]``.

        The checkpoint's processor resizes, pads and normalizes; the model runs; the processor's
        ``post_process_object_detection`` decodes the boxes back onto each picture — raidar shapes nothing. A
        float picture (``[3, H, W]``, what the detection graphs hand a model) is taken as already in 0..1; any
        other is the processor's to rescale. The gradient mode is the caller's: with gradients on, a score or a
        module inside the network can be differentiated with respect to the picture.

        Args:
            images: The pictures, of any sizes.
        """
        import torch

        model = self.solidify()
        processor = self.image_processor
        pictures = list(images)
        already_scaled = {"do_rescale": False} if all(_is_float(picture) for picture in pictures) else {}
        device = next(model.parameters()).device
        encoded = processor(images=pictures, return_tensors="pt", **already_scaled).to(device)
        sizes = [_picture_size(picture) for picture in pictures]
        self._frames = _network_frames(encoded, sizes)
        decoded = processor.post_process_object_detection(
            model(**encoded), threshold=self.score_threshold, target_sizes=torch.tensor(sizes, device=device)
        )
        return [{"boxes": found["boxes"], "scores": found["scores"], "labels": found["labels"]} for found in decoded]

    def last_frames(self) -> List[FrameStep]:
        """Per picture of the last detection call, the step ``(sx, sy, ox, oy)`` from the picture as it was handed
        in to the one the network saw — what ``ModelPredict(model_frame=)`` writes into each record's frames, so a
        box of the handed-in picture can be looked up in a feature map."""
        return list(self._frames)

    def get_submodule(self, path: str) -> Any:
        """The module at the dotted ``path`` inside the live model, as ``nn.Module.get_submodule`` finds it — what
        ``ModelPredict(taps=)`` hooks. Builds the model."""
        return self.solidify().get_submodule(path)

    def eval(self) -> "HuggingFaceDetectionModel":
        """Put the live model in eval mode (building it); the wrapper comes back, as a prediction op expects."""
        self.solidify().eval()
        return self

    def to(self, device: Any) -> "HuggingFaceDetectionModel":
        """Move the live model to ``device`` (building it); the wrapper comes back."""
        self.solidify().to(device)
        return self

    @property
    def model_refs(self) -> List[ModelRef]:
        """The weights this wrapper loads, for the run manifest's ``models`` section.

        Reads STORED CONFIG ONLY — never builds, downloads or opens anything, because the
        property is asked of a wrapper that may never run. An EMPTY list when
        ``pretrained=False``: random weights referenced no artifact, and the architecture is
        already recorded in the run's params, so naming one would name something nobody loaded.
        """
        if not self.model_name or not self.pretrained:
            return []
        return [hf_model_ref(self.model_name, role="pretrained")]
