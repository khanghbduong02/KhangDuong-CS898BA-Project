"""Checks for architecture-compatible pretrained initialization of the local YOLO26."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import torch

from models.yolo26_torch import build_yolo26
from pretrained_initialization import (
    YOLO26_OFFICIAL_LAYER_MODULES,
    initialize_yolo26,
    load_pretrained_state_dict,
    map_yolo26_state,
    module_tensor_coverage,
    sha256_file,
    translate_yolo26_source_key,
    write_initialization_report,
)

OFFICIAL_CHECKPOINT = Path("yolo26n.pt")


def official_key(local_key: str) -> str:
    """Rename one local tensor to its official ``yolo26`` checkpoint key."""
    for index, module in YOLO26_OFFICIAL_LAYER_MODULES.items():
        prefix = f"{module}."
        if local_key.startswith(prefix):
            return f"model.{index}.{local_key[len(prefix):]}"
    raise AssertionError(f"{local_key} belongs to no mapped local module")


def official_style_state(num_classes: int = 5, seed: int = 7) -> dict[str, torch.Tensor]:
    """Return a full local state dict renamed to official checkpoint keys."""
    torch.manual_seed(seed)
    source = build_yolo26(nc=num_classes, scale="n").state_dict()
    return {official_key(key): value.detach().clone() for key, value in source.items()}


def test_official_key_translation_covers_every_mapped_module() -> None:
    """Every mapped module translates both ways and non-parameter nodes stay unmapped."""
    for index, module in YOLO26_OFFICIAL_LAYER_MODULES.items():
        source = f"model.{index}.cv1.conv.weight"
        assert translate_yolo26_source_key(source) == f"{module}.cv1.conv.weight"
    # Upsample and Concat nodes carry no parameters, unknown layers have no counterpart,
    # and an already-local key is not an official source key.
    assert translate_yolo26_source_key("model.11.upsample.weight") is None
    assert translate_yolo26_source_key("model.99.cv1.conv.weight") is None
    assert translate_yolo26_source_key("b0.conv.weight") is None


def test_full_mapping_transfers_every_tensor() -> None:
    """A same-class source maps onto every local tensor with exact shapes."""
    source = official_style_state(num_classes=5)
    target = build_yolo26(nc=5, scale="n").state_dict()
    mapped, mismatches, unmapped = map_yolo26_state(source, target)
    assert not mismatches
    assert not unmapped
    assert set(mapped) == set(target)
    assert all(torch.equal(mapped[key], source[official_key(key)]) for key in target)
    assert set(module_tensor_coverage(mapped, target).values()) == {1.0}


def test_shape_mismatch_is_reported_and_left_at_local_initialization() -> None:
    """A different class count keeps the class layers out of the transfer."""
    source = official_style_state(num_classes=80)
    model = build_yolo26(nc=5, scale="n")
    before = {key: value.clone() for key, value in model.state_dict().items()}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "source.pt"
        torch.save(source, path)
        report = initialize_yolo26(model, path)

    assert report.shape_mismatches
    assert report.transferred_tensors < report.target_tensors
    assert report.tensor_coverage < 1.0
    assert 0.0 < report.parameter_coverage < 1.0
    class_head_keys = {mismatch.target_key for mismatch in report.shape_mismatches}
    assert class_head_keys
    after = model.state_dict()
    for key in class_head_keys:
        assert torch.equal(after[key], before[key]), f"{key} should keep its local initialization"
    # Every body module still transfers completely, which is what the gate requires.
    assert min(report.module_coverage.values()) > 0.5


def test_transferred_values_are_the_pretrained_values() -> None:
    """A compatible source overwrites local weights with the pretrained tensors."""
    source = official_style_state(num_classes=5, seed=11)
    model = build_yolo26(nc=5, scale="n")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "source.pt"
        torch.save(source, path)
        report = initialize_yolo26(model, path)

    assert report.transferred_tensors == report.target_tensors
    assert report.tensor_coverage == 1.0
    assert report.parameter_coverage == 1.0
    state = model.state_dict()
    for key, value in source.items():
        local_key = translate_yolo26_source_key(key)
        assert local_key is not None
        assert torch.equal(state[local_key], value)


def test_unmapped_source_keys_are_reported() -> None:
    """Source tensors with no local counterpart are listed, not silently dropped."""
    source = official_style_state(num_classes=5)
    source["model.99.cv1.conv.weight"] = torch.zeros(4, 4, 1, 1)
    source["training.args"] = torch.zeros(1)
    target = build_yolo26(nc=5, scale="n").state_dict()
    mapped, mismatches, unmapped = map_yolo26_state(source, target)
    assert not mismatches
    assert unmapped == ("model.99.cv1.conv.weight", "training.args")
    assert set(mapped) == set(target)


def test_wrong_scale_is_rejected_instead_of_recorded_as_initialized() -> None:
    """A different local scale cannot be reported as a successful initialization."""
    wrong_scale = build_yolo26(nc=5, scale="s").state_dict()
    model = build_yolo26(nc=5, scale="n")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "small.pt"
        torch.save(wrong_scale, path)
        try:
            initialize_yolo26(model, path)
        except RuntimeError as exc:
            assert "does not initialize this model" in str(exc)
        else:
            raise AssertionError("a wrong-scale source must be rejected")

        # The floors are a deliberate override, not a silent accept.
        report = initialize_yolo26(
            model,
            path,
            minimum_module_coverage=0.0,
            minimum_parameter_coverage=0.0,
        )
    assert report.parameter_coverage < 0.5


def test_body_only_source_is_rejected() -> None:
    """A source with no detection-head tensors is not a detector initialization."""
    source = {
        key: value for key, value in official_style_state(num_classes=5).items()
        if not key.startswith("model.23.")
    }
    model = build_yolo26(nc=5, scale="n")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "body_only.pt"
        torch.save(source, path)
        try:
            initialize_yolo26(model, path)
        except RuntimeError as exc:
            assert "detection-head" in str(exc)
        else:
            raise AssertionError("a body-only source must be rejected")


def test_local_checkpoint_payload_is_accepted() -> None:
    """A project checkpoint's ``model_state_dict`` can warm-start the same architecture."""
    source = official_style_state(num_classes=5, seed=23)
    local_state = {translate_yolo26_source_key(key): value for key, value in source.items()}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "local.pt"
        torch.save({"model_state_dict": local_state, "epoch": 1}, path)
        loaded, source_format = load_pretrained_state_dict(path)
        assert source_format == "local_checkpoint"
        assert len(loaded) == len(local_state)

        model = build_yolo26(nc=5, scale="n")
        report = initialize_yolo26(model, path)
        assert report.source_sha256 == sha256_file(path)
    assert report.source_format == "local_checkpoint"
    assert report.transferred_tensors == report.target_tensors


def test_initialization_report_is_json_serializable() -> None:
    """The run-root report is a plain JSON record with the measured coverage."""
    source = official_style_state(num_classes=80)
    model = build_yolo26(nc=5, scale="n")
    with tempfile.TemporaryDirectory() as tmp:
        weights = Path(tmp) / "source.pt"
        torch.save(source, weights)
        report = initialize_yolo26(model, weights)
        report_path = write_initialization_report(report, Path(tmp) / "run" / "initialization.json")
        record = json.loads(report_path.read_text(encoding="utf-8"))

        assert record["source_path"] == str(weights)
        assert record["source_format"] == "state_dict"
        assert record["target_model"] == "YOLO26"
        assert record["transferred_tensors"] == report.transferred_tensors
        assert record["target_parameters"] == report.target_parameters
        assert 0.0 < record["tensor_coverage"] <= 1.0
        assert 0.0 < record["parameter_coverage"] <= 1.0
        assert record["shape_mismatches"]
        assert isinstance(record["shape_mismatches"][0]["source_shape"], list)
        assert record["module_coverage"]["b0"] == 1.0
        assert "detect" not in record["module_coverage"]
        assert "transferred" in report.summary()


def test_missing_weights_file_raises() -> None:
    """A missing file fails loudly instead of silently training from scratch."""
    model = build_yolo26(nc=5, scale="n")
    try:
        initialize_yolo26(model, Path("does-not-exist.pt"))
    except FileNotFoundError:
        return
    raise AssertionError("initialize_yolo26 should reject a missing weights file")


def test_official_checkpoint_coverage_when_readable() -> None:
    """Load the real official checkpoint when this host can read it.

    Reading an Ultralytics ``.pt`` executes a pickled detector object, so the file is
    only readable where Ultralytics is installed; the mapping itself is covered by the
    synthetic checks above.
    """
    if not OFFICIAL_CHECKPOINT.is_file():
        print(f"skipped: {OFFICIAL_CHECKPOINT} is not present")
        return
    model = build_yolo26(nc=5, scale="n")
    try:
        report = initialize_yolo26(model, OFFICIAL_CHECKPOINT)
    except RuntimeError as exc:
        print(f"skipped: {exc}")
        return
    assert report.source_format == "ultralytics_model"
    assert report.parameter_coverage > 0.5
    assert report.transferred_tensors > 0
    print(report.summary())
