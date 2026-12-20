from __future__ import annotations

import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.optim import SGD

from run_faster_rcnn_kfold_cv import (
    build_train_command as build_faster_rcnn_train_command,
    completed_run_matches as faster_rcnn_completed_run_matches,
)
from run_yolo26_kfold_cv import (
    build_train_command as build_yolo26_train_command,
    completed_run_matches as yolo26_completed_run_matches,
)
from training_control import (
    EpochLRScheduleConfig,
    EpochLRScheduler,
    PlateauEarlyStopping,
    PlateauEarlyStoppingConfig,
    checkpoint_selection_improved,
    gradient_accumulation_steps,
    initial_checkpoint_selection_value,
    validate_training_control_compatibility,
)


def _optimizer(lr: float = 0.1) -> SGD:
    parameter = torch.nn.Parameter(torch.tensor(1.0))
    return SGD([parameter], lr=lr)


def test_formula_validation() -> None:
    """Require early-stopping patience to leave room for two plateau reductions."""
    valid = PlateauEarlyStoppingConfig(
        reduce_lr_patience=4,
        reduce_lr_factor=0.5,
        reduce_lr_cooldown=3,
        min_lr=1e-6,
        early_stopping_patience=11,
    )
    valid.validate()
    assert valid.minimum_early_stopping_patience == 11

    invalid = PlateauEarlyStoppingConfig(
        reduce_lr_patience=4,
        reduce_lr_factor=0.5,
        reduce_lr_cooldown=3,
        min_lr=1e-6,
        early_stopping_patience=10,
    )
    try:
        invalid.validate()
    except ValueError as exc:
        assert "early_stopping_patience" in str(exc)
    else:
        raise AssertionError("An invalid early-stopping/plateau patience pair was accepted")


def test_lr_reduction_resets_early_stopping_counter() -> None:
    """A real learning-rate drop gives the new rate a fresh early-stop window."""
    control = PlateauEarlyStopping(
        _optimizer(),
        PlateauEarlyStoppingConfig(
            reduce_lr_patience=1,
            reduce_lr_factor=0.5,
            reduce_lr_cooldown=0,
            min_lr=1e-6,
            early_stopping_patience=2,
        ),
    )

    first = control.step(1.0)
    assert first.improved
    assert not first.lr_reduced

    first_bad_epoch = control.step(1.1)
    assert first_bad_epoch.bad_epochs == 1
    assert not first_bad_epoch.lr_reduced

    reduction_epoch = control.step(1.2)
    assert reduction_epoch.lr_reduced
    assert reduction_epoch.learning_rates == (0.05,)
    assert reduction_epoch.bad_epochs == 0
    assert not reduction_epoch.should_stop


def test_early_stopping_after_no_effective_lr_reduction() -> None:
    """Stop after patience when the scheduler cannot lower the configured minimum LR."""
    control = PlateauEarlyStopping(
        _optimizer(),
        PlateauEarlyStoppingConfig(
            reduce_lr_patience=1,
            reduce_lr_factor=0.5,
            reduce_lr_cooldown=0,
            min_lr=0.1,
            early_stopping_patience=2,
        ),
    )

    control.step(1.0)
    first_bad_epoch = control.step(1.1)
    assert not first_bad_epoch.should_stop
    stop_epoch = control.step(1.2)
    assert not stop_epoch.lr_reduced
    assert stop_epoch.bad_epochs == 2
    assert stop_epoch.should_stop


def test_disabled_controls_remain_inert() -> None:
    """Both controls can be explicitly disabled together for archival reproduction."""
    control = PlateauEarlyStopping(
        _optimizer(),
        PlateauEarlyStoppingConfig(
            reduce_lr_patience=0,
            reduce_lr_factor=0.5,
            reduce_lr_cooldown=0,
            min_lr=1e-6,
            early_stopping_patience=0,
        ),
    )
    control.step(1.0)
    result = control.step(2.0)
    assert not result.should_stop
    assert not result.lr_reduced
    assert result.bad_epochs == 0
    assert control.state_dict()["scheduler_state_dict"] is None


def test_warmup_cosine_schedule() -> None:
    """Warmup reaches the base rate before a deterministic cosine decay."""
    optimizer = _optimizer(lr=0.1)
    schedule = EpochLRScheduler(
        optimizer,
        EpochLRScheduleConfig(
            total_epochs=6,
            schedule="cosine",
            warmup_epochs=3,
            warmup_start_factor=0.1,
            cosine_final_factor=0.2,
        ),
    )
    expected = ((1, 0.1, 0.01), (2, 0.55, 0.055), (3, 1.0, 0.1), (4, 1.0, 0.1), (5, 0.6, 0.06), (6, 0.2, 0.02))
    for epoch, factor, lr in expected:
        step = schedule.set_epoch(epoch)
        assert abs(step.factor - factor) < 1e-12
        assert len(step.learning_rates) == 1
        assert abs(step.learning_rates[0] - lr) < 1e-12
    assert schedule.state_dict()["last_epoch"] == 6


def test_epoch_schedule_requires_disabled_plateau() -> None:
    """Do not mix a deterministic epoch schedule with validation-driven reductions."""
    plateau_config = PlateauEarlyStoppingConfig(
        reduce_lr_patience=1,
        reduce_lr_factor=0.5,
        reduce_lr_cooldown=0,
        min_lr=1e-6,
        early_stopping_patience=2,
    )
    schedule_config = EpochLRScheduleConfig(total_epochs=10, schedule="cosine")
    try:
        validate_training_control_compatibility(plateau_config, schedule_config)
    except ValueError as exc:
        assert "requires --reduce-lr-patience 0" in str(exc)
    else:
        raise AssertionError("A deterministic epoch schedule was mixed with plateau control")


def test_checkpoint_selection_modes() -> None:
    """Loss and mAP50 selection optimize in their respective directions."""
    assert initial_checkpoint_selection_value("val_loss") == float("inf")
    assert initial_checkpoint_selection_value("map50") == float("-inf")
    assert checkpoint_selection_improved("val_loss", 1.0, 2.0)
    assert not checkpoint_selection_improved("val_loss", 2.0, 1.0)
    assert checkpoint_selection_improved("map50", 0.30, 0.20)
    assert not checkpoint_selection_improved("map50", 0.20, 0.30)
    try:
        checkpoint_selection_improved("unknown", 1.0, 0.0)
    except ValueError:
        pass
    else:
        raise AssertionError("An unsupported checkpoint-selection mode was accepted")


def test_kfold_runners_accept_early_stopped_checkpoints() -> None:
    """An early-stopped `last.pt` is complete when its frozen settings match."""
    for matcher in (yolo26_completed_run_matches, faster_rcnn_completed_run_matches):
        with tempfile.TemporaryDirectory() as temporary_directory:
            fold_root = Path(temporary_directory) / "fold_1"
            fold_root.mkdir()
            checkpoint_path = fold_root / "last.pt"
            torch.save(
                {
                    "epoch": 42,
                    "args": {
                        "data_root": str(fold_root),
                        "epochs": 150,
                        "use_p2": True,
                    },
                    "class_names": ["defect"],
                    "training_completed": True,
                    "stop_reason": "early_stopping",
                },
                checkpoint_path,
            )
            matches, epoch, completed, mismatches = matcher(
                checkpoint_path,
                fold_root,
                {
                    "epochs": 150,
                    "use_p2": True,
                    "checkpoint_selection": "val_loss",
                    "lr_schedule": "constant",
                    "warmup_epochs": 0,
                    "warmup_start_factor": 0.1,
                    "cosine_final_factor": 0.02,
                    "online_augmentation": "none",
                    "resize_mode": "stretch",
                    "ema_decay": 0.0,
                },
                ("defect",),
            )
            assert matches, mismatches
            assert completed
            assert epoch == 42


def test_completed_run_matches_requires_the_same_pretrained_initialization() -> None:
    """A reused run root cannot mix a pretrained-initialized fold with a scratch one."""
    fold_root = Path("fold_1")
    names = ("defect",)
    settings = {"epochs": 50, "init_weights": "weights/yolo26n.pt"}
    with tempfile.TemporaryDirectory() as tmp:
        checkpoint_path = Path(tmp) / "last.pt"
        recorded_args = {
            "data_root": str(fold_root),
            "epochs": 50,
            "init_weights": "weights/yolo26n.pt",
        }
        torch.save(
            {
                "epoch": 50,
                "args": recorded_args,
                "class_names": list(names),
                "training_completed": True,
            },
            checkpoint_path,
        )
        matches, epoch, completed, mismatches = yolo26_completed_run_matches(
            checkpoint_path, fold_root, settings, names
        )
        assert matches, mismatches
        assert completed
        assert epoch == 50

        torch.save(
            {
                "epoch": 50,
                "args": {**recorded_args, "init_weights": None},
                "class_names": list(names),
                "training_completed": True,
            },
            checkpoint_path,
        )
        matches, _, completed, mismatches = yolo26_completed_run_matches(
            checkpoint_path, fold_root, settings, names
        )
        assert not matches
        assert completed
        assert any("init_weights" in mismatch for mismatch in mismatches)

        # The path can stay the same while the weights behind it change, so the digest
        # recorded in the checkpoint decides whether a completed fold is reusable.
        torch.save(
            {
                "epoch": 50,
                "args": recorded_args,
                "class_names": list(names),
                "training_completed": True,
                "initialization": {"source_sha256": "0" * 64},
            },
            checkpoint_path,
        )
        matches, _, completed, mismatches = yolo26_completed_run_matches(
            checkpoint_path, fold_root, settings, names, "a" * 64
        )
        assert not matches
        assert completed
        assert any("initialization" in mismatch for mismatch in mismatches)


def test_kfold_train_commands_forward_resize_mode() -> None:
    """New geometry studies cannot silently fall back to historical stretch mode."""
    shared = {
        "epochs": 1,
        "batch_size": 2,
        "nominal_batch_size": 0,
        "imgsz": 640,
        "resize_mode": "letterbox",
        "lr": 1e-4,
        "weight_decay": 5e-4,
        "workers": 0,
        "fraction": 0.01,
        "seed": 42,
        "device": "cpu",
        "scale": "s",
        "use_p2": False,
        "class_positive_weight_power": 0.0,
        "balanced_sampling": False,
        "balanced_sampling_power": 1.0,
        "online_augmentation": "none",
        "reduce_lr_patience": 0,
        "reduce_lr_factor": 0.5,
        "reduce_lr_cooldown": 0,
        "min_lr": 1e-6,
        "early_stopping_patience": 0,
        "early_stopping_min_delta": 0.0,
        "lr_schedule": "constant",
        "warmup_epochs": 0,
        "warmup_start_factor": 0.1,
        "cosine_final_factor": 0.02,
        "ema_decay": 0.0,
        "checkpoint_selection": "map50",
        "close_mosaic_epochs": 0,
    }
    fold_root = Path("fold_1")
    run_dir = Path("runs") / "fold_1"

    yolo_args = SimpleNamespace(
        **shared,
        box_gain=7.5,
        cls_gain=0.5,
        reg_gain=1.5,
        reg_max=1,
        one2many_topk=10,
        one2one_topk=1,
        focal_gamma=2.0,
        init_weights=None,
    )
    faster_args = SimpleNamespace(
        **shared,
        backbone_weights="none",
        backbone_lr_multiplier=1.0,
    )
    for command in (
        build_yolo26_train_command(yolo_args, fold_root, run_dir, num_classes=5),
        build_faster_rcnn_train_command(faster_args, fold_root, run_dir, num_classes=5),
    ):
        resize_index = command.index("--resize-mode")
        assert command[resize_index + 1] == "letterbox"
        nominal_index = command.index("--nominal-batch-size")
        assert command[nominal_index + 1] == "0"

    initialized = build_yolo26_train_command(
        SimpleNamespace(**{**vars(yolo_args), "init_weights": Path("weights/yolo26n.pt")}),
        fold_root,
        run_dir,
        num_classes=5,
    )
    init_index = initialized.index("--init-weights")
    assert initialized[init_index + 1] == str(Path("weights/yolo26n.pt"))
    assert "--init-weights" not in build_yolo26_train_command(yolo_args, fold_root, run_dir, num_classes=5)


def test_gradient_accumulation_matches_nominal_batch() -> None:
    """nbs 64 must average 8 micro-batches at batch 8 and 32 at batch 2, and 0 stays off."""
    assert gradient_accumulation_steps(64, 8) == 8
    assert gradient_accumulation_steps(64, 2) == 32
    assert gradient_accumulation_steps(0, 8) == 1
    assert gradient_accumulation_steps(8, 64) == 1


def main() -> None:
    test_formula_validation()
    print("formula_validation: passed")
    test_lr_reduction_resets_early_stopping_counter()
    print("lr_reduction_resets_early_stopping_counter: passed")
    test_early_stopping_after_no_effective_lr_reduction()
    print("early_stopping_after_no_effective_lr_reduction: passed")
    test_disabled_controls_remain_inert()
    print("disabled_controls_remain_inert: passed")
    test_warmup_cosine_schedule()
    print("warmup_cosine_schedule: passed")
    test_epoch_schedule_requires_disabled_plateau()
    print("epoch_schedule_requires_disabled_plateau: passed")
    test_checkpoint_selection_modes()
    print("checkpoint_selection_modes: passed")
    test_kfold_runners_accept_early_stopped_checkpoints()
    print("kfold_runners_accept_early_stopped_checkpoints: passed")
    test_kfold_train_commands_forward_resize_mode()
    print("kfold_train_commands_forward_resize_mode: passed")
    test_gradient_accumulation_matches_nominal_batch()
    print("gradient_accumulation_matches_nominal_batch: passed")


if __name__ == "__main__":
    main()
