@echo off
rem Phase 4 step 4: pretrained initialization, paired across both custom models.
rem Registered in POST_SUBMISSION_PRACTICAL_PLAN.md before this file existed.
rem
rem This is the last Phase 4 training item. It changes initialization only: the
rem letterbox geometry, train-only augmentation, optimization, loss, checkpoint
rem selection, epochs, folds, and evaluation are each model's selected baseline.
rem
rem Custom YOLO26: --init-weights yolo26n.pt loads the official COCO detector into the
rem local implementation through an explicit structural key map. Only tensors whose
rem local module exists with the same shape are transferred; measured on the official
rem file, that is 588 of 708 tensors and 84.7% of parameters at nc=5. The whole body
rem transfers except the three C3k2 bottlenecks (b2/b4/h22) whose hidden width differs
rem from the official yaml, and the class towers whose width depends on nc. Every run
rem writes the full report to <run-root>/fold_<n>/initialization.json.
rem
rem Custom Faster R-CNN: --backbone-weights imagenet initializes the ResNet-18 stem and
rem stages from torchvision ImageNet weights with a 0.1 backbone learning-rate
rem multiplier, matching the earlier pre-registered transfer protocol. No full-COCO
rem Faster R-CNN source exists for this BasicBlock backbone, so that item stays absent.
rem
rem Adoption rule (fixed in the plan before running): for each architecture the run is
rem adopted only if mAP50 rises on at least two of three folds, Spaghetti AP50 does not
rem fall, and the result stays scoped to selection-aligned grouped development data.
cd /d "%~dp0"

set PYTHON=python
set DEVICE=cuda
set DATA_ROOT=cv-data/roboflow-3d-print-fail-v1
set YOLO26_ROOT=runs/yolo26/post_submission_letterbox_affine_yolo26n_init
set FRCNN_ROOT=runs/faster_rcnn/post_submission_letterbox_affine_imagenet

echo ===== Custom YOLO26: letterbox + affine, initialized from yolo26n.pt =====
%PYTHON% run_yolo26_kfold_cv.py --data-root %DATA_ROOT% --run-root %YOLO26_ROOT% --epochs 50 --batch-size 8 --imgsz 960 --workers 0 --seed 42 --device %DEVICE% --scale n --focal-gamma 2 --class-positive-weight-power 0.25 --checkpoint-selection map50 --reduce-lr-patience 0 --reduce-lr-cooldown 0 --early-stopping-patience 0 --ema-decay 0 --resize-mode letterbox --online-augmentation affine --init-weights yolo26n.pt
if errorlevel 1 goto :failed

echo ===== Custom Faster R-CNN: letterbox + affine, ImageNet backbone =====
%PYTHON% run_faster_rcnn_kfold_cv.py --data-root %DATA_ROOT% --run-root %FRCNN_ROOT% --epochs 50 --batch-size 2 --imgsz 960 --workers 0 --seed 42 --device %DEVICE% --scale s --backbone-weights imagenet --backbone-lr-multiplier 0.1 --class-positive-weight-power 0.25 --checkpoint-selection map50 --lr-schedule cosine --warmup-epochs 3 --warmup-start-factor 0.1 --cosine-final-factor 0.02 --reduce-lr-patience 0 --reduce-lr-cooldown 0 --early-stopping-patience 0 --ema-decay 0 --resize-mode letterbox --online-augmentation affine
if errorlevel 1 goto :failed

echo ===== Evaluate Custom YOLO26 =====
%PYTHON% eval_yolo26_kfold_cv.py --data-root %DATA_ROOT% --run-root %YOLO26_ROOT% --imgsz 960 --batch-size 8 --workers 0 --device %DEVICE% --conf-thresh 0.25
if errorlevel 1 goto :failed

echo ===== Evaluate Custom Faster R-CNN =====
%PYTHON% eval_faster_rcnn_kfold_cv.py --data-root %DATA_ROOT% --run-root %FRCNN_ROOT% --imgsz 960 --batch-size 2 --workers 0 --device %DEVICE% --conf-thresh 0.25
if errorlevel 1 goto :failed

echo.
echo Phase 4 pretrained-initialization runs and evaluations finished.
echo Baselines for the paired comparison:
echo   Custom YOLO26          runs/yolo26/post_submission_letterbox_affine          mAP50 0.2320 +/- 0.0113
echo   Custom Faster R-CNN    runs/faster_rcnn/post_submission_letterbox_hflip_affine mAP50 0.4429 +/- 0.0084
echo Phase 3 parity target (YOLO11n, 960 px, letterbox): mAP50 0.4735 +/- 0.0326
exit /b 0

:failed
echo Phase 4 pretrained-initialization run failed. See the last command above.
exit /b 1
