"""Architecture-compatible pretrained initialization for the local detectors.

The practical (post-submission) study's remaining Phase 4 item is pretrained
initialization: the frozen 3D-print folds cannot supply the visual features and
localization priors that large-scale detection pretraining provides. This module
implements the YOLO26 half of that item, which is the only half that needs code.
The custom Faster R-CNN already initializes from a torchvision ImageNet backbone
through ``--backbone-weights imagenet``.

Nothing here is guessed. An official Ultralytics checkpoint keys its layers by
``yaml`` index (``model.0.`` ... ``model.23.``), while the local implementation names
them by graph position (``b0.`` ... ``h22.``, ``detect.``). Every source tensor is
translated through the explicit table in :data:`YOLO26_OFFICIAL_LAYER_MODULES` and is
transferred only when the local tensor exists and its shape matches exactly.
Everything that does not transfer is reported with its reason, and a transfer that is
materially incomplete — a different architecture, or the wrong model scale — is
rejected rather than recorded as an initialization.

Transfer requires the file to be trustworthy: Ultralytics stores a pickled detector
object, so reading one executes its pickle. Pass only weights you would load in
Ultralytics itself, or pre-extract a plain tensor state dict.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import torch
from torch import nn

#: Official Ultralytics ``yolo26.yaml`` layer index -> local module name.
#:
#: Indices follow the published graph: ``0``-``10`` are stem/stage blocks, ``13``/``16``
#: are the two PAN top-down merges, ``17``/``20`` are the downsampling convs, ``19``/``22``
#: are the bottom-up merges, and ``23`` is the detection head. Upsample nodes (``11``,
#: ``14``) and ``Concat`` nodes carry no parameters, so they are absent by design.
YOLO26_OFFICIAL_LAYER_MODULES: dict[int, str] = {
    0: "b0",
    1: "b1",
    2: "b2",
    3: "b3",
    4: "b4",
    5: "b5",
    6: "b6",
    7: "b7",
    8: "b8",
    9: "b9",
    10: "b10",
    13: "h13",
    16: "h16",
    17: "h17",
    19: "h19",
    20: "h20",
    22: "h22",
    23: "detect",
}

#: Prefix used by every parameter tensor in an Ultralytics checkpoint.
ULTRALYTICS_YOLO26_KEY_PREFIX = "model."

#: Minimum fraction of each non-head module's local tensors that must transfer.
#:
#: Measured separation on the real files: the official ``yolo26n`` reaches at least
#: ``0.75`` in every module, while ``yolo11n`` (a different graph that shares the
#: ``model.0``-``model.10`` indices) drops to ``0.22`` in the neck and a wrong-scale
#: source drops to zero. The detection head is excluded because its class layers are
#: width-dependent by construction.
DEFAULT_MINIMUM_MODULE_COVERAGE = 0.5

#: Minimum fraction of all local parameters that must transfer.
DEFAULT_MINIMUM_PARAMETER_COVERAGE = 0.5


@dataclass(frozen=True)
class TensorShapeMismatch:
    """A source tensor whose local counterpart exists but has a different shape."""

    source_key: str
    target_key: str
    source_shape: tuple[int, ...]
    target_shape: tuple[int, ...]


@dataclass
class InitializationReport:
    """Measured outcome of one pretrained-initialization load."""

    source_path: str
    source_sha256: str
    source_format: str
    target_model: str
    transferred_tensors: int
    transferred_parameters: int
    target_tensors: int
    target_parameters: int
    module_coverage: dict[str, float]
    shape_mismatches: tuple[TensorShapeMismatch, ...]
    unmapped_source_keys: tuple[str, ...]

    @property
    def tensor_coverage(self) -> float:
        """Fraction of local tensors that took a pretrained value."""
        if self.target_tensors == 0:
            return 0.0
        return self.transferred_tensors / self.target_tensors

    @property
    def parameter_coverage(self) -> float:
        """Fraction of local parameters that took a pretrained value."""
        if self.target_parameters == 0:
            return 0.0
        return self.transferred_parameters / self.target_parameters

    def summary(self) -> str:
        """Return a compact, log-friendly description of the transfer."""
        weakest = sorted(self.module_coverage.items(), key=lambda item: item[1])[:3]
        lines = [
            f"Pretrained initialization: {self.source_format} weights {self.source_path}",
            f"  source_sha256={self.source_sha256}",
            (
                f"  transferred {self.transferred_tensors}/{self.target_tensors} tensors "
                f"({100.0 * self.tensor_coverage:.1f}%) and "
                f"{self.transferred_parameters}/{self.target_parameters} parameters "
                f"({100.0 * self.parameter_coverage:.1f}%) into {self.target_model}"
            ),
            (
                "  weakest modules: "
                + ", ".join(f"{name}={100.0 * value:.0f}%" for name, value in weakest)
                + f"; {len(self.shape_mismatches)} shape mismatches, "
                f"{len(self.unmapped_source_keys)} unmapped source tensors"
            ),
        ]
        if self.shape_mismatches:
            examples = ", ".join(
                f"{mismatch.source_key} {mismatch.source_shape}"
                f" vs {mismatch.target_key} {mismatch.target_shape}"
                for mismatch in self.shape_mismatches[:3]
            )
            lines.append(f"  shape-mismatch examples: {examples}")
        if self.unmapped_source_keys:
            lines.append(
                "  unmapped source examples: " + ", ".join(self.unmapped_source_keys[:3])
            )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable record for the run root."""
        return {
            "source_path": self.source_path,
            "source_sha256": self.source_sha256,
            "source_format": self.source_format,
            "target_model": self.target_model,
            "transferred_tensors": self.transferred_tensors,
            "transferred_parameters": self.transferred_parameters,
            "target_tensors": self.target_tensors,
            "target_parameters": self.target_parameters,
            "tensor_coverage": round(self.tensor_coverage, 6),
            "parameter_coverage": round(self.parameter_coverage, 6),
            "module_coverage": {
                name: round(value, 6) for name, value in sorted(self.module_coverage.items())
            },
            "shape_mismatches": [
                {
                    "source_key": mismatch.source_key,
                    "target_key": mismatch.target_key,
                    "source_shape": list(mismatch.source_shape),
                    "target_shape": list(mismatch.target_shape),
                }
                for mismatch in self.shape_mismatches
            ],
            "unmapped_source_keys": list(self.unmapped_source_keys),
        }


def sha256_file(path: Path) -> str:
    """Return the SHA-256 digest of ``path`` in lowercase hexadecimal."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _as_tensor_state(payload: Any) -> dict[str, torch.Tensor] | None:
    """Return ``payload`` as a tensor state dict when it already is one."""
    if not isinstance(payload, Mapping) or not payload:
        return None
    if not all(isinstance(value, torch.Tensor) for value in payload.values()):
        return None
    return {str(key): value for key, value in payload.items()}


def load_pretrained_state_dict(path: Path) -> tuple[dict[str, torch.Tensor], str]:
    """Read a pretrained weight file without applying it to any model.

    Supports an official Ultralytics checkpoint (``{"model": <detector>}``), a local
    project checkpoint (``{"model_state_dict": {...}}``), and a plain tensor state
    dict. Returns the tensors and a short label describing which form was read.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Pretrained initialization file does not exist: {path}")

    try:
        payload: Any = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        try:
            payload = torch.load(path, map_location="cpu", weights_only=False)
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                f"{path} stores a pickled detector object, so reading it needs the package that "
                "defined it (official Ultralytics checkpoints need `pip install ultralytics`). "
                "Pass a plain tensor state dict instead, or read the file on the host that has "
                f"Ultralytics installed. Original error: {exc}"
            ) from exc
        except Exception as exc:
            raise RuntimeError(f"Unable to read pretrained weights from {path}") from exc

    tensor_state = _as_tensor_state(payload)
    if tensor_state is not None:
        return tensor_state, "state_dict"

    if isinstance(payload, Mapping):
        labelled_payloads = (
            ("model", "ultralytics_model"),
            ("model_state_dict", "local_checkpoint"),
            ("state_dict", "state_dict"),
        )
        for key, label in labelled_payloads:
            value = payload.get(key)
            if value is None:
                continue
            if isinstance(value, nn.Module):
                return (
                    {name: tensor.detach().clone() for name, tensor in value.state_dict().items()},
                    label,
                )
            nested_state = _as_tensor_state(value)
            if nested_state is not None:
                return nested_state, label

    raise RuntimeError(
        f"{path} does not contain a readable tensor state dict; expected an Ultralytics "
        "checkpoint, a local project checkpoint, or a plain state-dict file"
    )


def translate_yolo26_source_key(source_key: str) -> str | None:
    """Translate one official ``yolo26`` tensor name into its local module name."""
    if not source_key.startswith(ULTRALYTICS_YOLO26_KEY_PREFIX):
        return None
    remainder = source_key[len(ULTRALYTICS_YOLO26_KEY_PREFIX) :]
    index_text, separator, suffix = remainder.partition(".")
    if not separator or not index_text.isdigit() or not suffix:
        return None
    module = YOLO26_OFFICIAL_LAYER_MODULES.get(int(index_text))
    if module is None:
        return None
    return f"{module}.{suffix}"


def map_yolo26_state(
    source_state: Mapping[str, torch.Tensor],
    target_state: Mapping[str, torch.Tensor],
) -> tuple[dict[str, torch.Tensor], tuple[TensorShapeMismatch, ...], tuple[str, ...]]:
    """Map source tensors onto local names, keeping only exact shape matches.

    A source key already equal to a local key is taken as-is, so a local checkpoint
    can warm-start the same architecture without any translation. Returns the mapped
    tensors, the shape mismatches that were rejected, and source keys this model has
    no counterpart for.
    """
    mapped: dict[str, torch.Tensor] = {}
    mismatches: list[TensorShapeMismatch] = []
    unmapped: list[str] = []
    for source_key, tensor in source_state.items():
        target_key = source_key if source_key in target_state else translate_yolo26_source_key(source_key)
        if target_key is None:
            unmapped.append(source_key)
            continue
        target_tensor = target_state.get(target_key)
        if target_tensor is None:
            unmapped.append(source_key)
            continue
        if tuple(target_tensor.shape) != tuple(tensor.shape):
            mismatches.append(
                TensorShapeMismatch(
                    source_key=source_key,
                    target_key=target_key,
                    source_shape=tuple(tensor.shape),
                    target_shape=tuple(target_tensor.shape),
                )
            )
            continue
        mapped[target_key] = tensor.detach().to(dtype=target_tensor.dtype)
    return mapped, tuple(mismatches), tuple(sorted(unmapped))


def module_tensor_coverage(
    mapped_keys: Mapping[str, torch.Tensor],
    target_state: Mapping[str, torch.Tensor],
) -> dict[str, float]:
    """Return per-module transfer coverage, excluding the class-dependent head."""
    coverage: dict[str, float] = {}
    for module in YOLO26_OFFICIAL_LAYER_MODULES.values():
        if module == "detect":
            continue
        prefix = f"{module}."
        total = sum(1 for key in target_state if key.startswith(prefix))
        if total == 0:
            continue
        covered = sum(1 for key in mapped_keys if key.startswith(prefix))
        coverage[module] = covered / total
    return coverage


def initialize_yolo26(
    model: nn.Module,
    weights_path: Path,
    *,
    minimum_module_coverage: float = DEFAULT_MINIMUM_MODULE_COVERAGE,
    minimum_parameter_coverage: float = DEFAULT_MINIMUM_PARAMETER_COVERAGE,
) -> InitializationReport:
    """Initialize ``model`` from a pretrained checkpoint and report the transfer.

    Only shape-compatible tensors are loaded. The local initialization of every other
    tensor is left untouched, including the detection head's class layers, which have
    to differ whenever the checkpoint's class count differs from the local one.
    A transfer that initializes less than ``minimum_module_coverage`` of any body
    module, less than ``minimum_parameter_coverage`` of all parameters, or no
    detection-head tensor at all, raises: shape coincidence is not evidence of an
    architecture-compatible initialization.
    """
    weights_path = Path(weights_path)
    source_state, source_format = load_pretrained_state_dict(weights_path)
    target_state = model.state_dict()

    mapped, mismatches, unmapped = map_yolo26_state(source_state, target_state)
    if not mapped:
        raise RuntimeError(
            f"None of the {len(source_state)} tensors in {weights_path} map onto "
            f"{type(model).__name__}; the file is not a compatible YOLO26 initialization"
        )

    detect_total = sum(1 for key in target_state if key.startswith("detect."))
    detect_covered = sum(1 for key in mapped if key.startswith("detect."))
    if detect_covered == 0:
        raise RuntimeError(
            f"{weights_path} transfers 0 of {detect_total} detection-head tensors, so it is "
            "a body-only checkpoint rather than a detector initialization; no detection class "
            "or box head would be initialized from it."
        )

    coverage = module_tensor_coverage(mapped, target_state)
    weakest_module, weakest_value = min(coverage.items(), key=lambda item: item[1])
    parameter_coverage = (
        sum(int(tensor.numel()) for tensor in mapped.values())
        / sum(int(tensor.numel()) for tensor in target_state.values())
    )
    if weakest_value < minimum_module_coverage or parameter_coverage < minimum_parameter_coverage:
        raise RuntimeError(
            f"{weights_path} does not initialize this model: {weakest_module} receives "
            f"{100.0 * weakest_value:.1f}% of its tensors and the model receives "
            f"{100.0 * parameter_coverage:.1f}% of its parameters, below the "
            f"{100.0 * minimum_module_coverage:.0f}% / {100.0 * minimum_parameter_coverage:.0f}% "
            "floors. A different architecture or model scale produces this pattern; pass "
            "explicitly lower floors only to accept a partial transfer on purpose."
        )

    model.load_state_dict(mapped, strict=False)
    loaded_state = model.state_dict()
    not_applied = [
        key for key, tensor in mapped.items() if not torch.equal(loaded_state[key], tensor)
    ]
    if not_applied:
        raise RuntimeError(
            "Pretrained initialization did not take effect for "
            f"{len(not_applied)} tensors, for example {not_applied[:5]}"
        )

    return InitializationReport(
        source_path=str(weights_path),
        source_sha256=sha256_file(weights_path),
        source_format=source_format,
        target_model=type(model).__name__,
        transferred_tensors=len(mapped),
        transferred_parameters=sum(int(tensor.numel()) for tensor in mapped.values()),
        target_tensors=len(target_state),
        target_parameters=sum(int(tensor.numel()) for tensor in target_state.values()),
        module_coverage=coverage,
        shape_mismatches=mismatches,
        unmapped_source_keys=unmapped,
    )


def write_initialization_report(report: InitializationReport, path: Path) -> Path:
    """Write ``report`` as JSON into the run root and return the written path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
    return path
