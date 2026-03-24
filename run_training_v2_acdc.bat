@echo off
echo ==============================================
echo UNETR++ V2 Training (ACDC, Fold 0)
echo Architecture: Depthwise FFN + Gated Fusion
echo VRAM Mode: 4GB (batch=1, grad_accum=4, FP16)
echo ==============================================

set DATASET_PATH=.\DATASET_Acdc
set CHECKPOINT_PATH=.\unetr_pp\evaluation\unetr_pp_acdc_checkpoint
set PYTHONPATH=.

:: System env required by nnFormer/UNETR++
set RESULTS_FOLDER=%CHECKPOINT_PATH%
set unetr_pp_preprocessed=%DATASET_PATH%\unetr_pp_raw\unetr_pp_raw_data\Task01_ACDC
set unetr_pp_raw_data_base=%DATASET_PATH%\unetr_pp_raw

set OMP_NUM_THREADS=1

python unetr_pp\run\run_training.py 3d_fullres unetr_pp_trainer_acdc 1 0

pause
