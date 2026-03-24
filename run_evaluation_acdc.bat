@echo off
set DATASET_PATH=.\DATASET_Acdc
set CHECKPOINT_PATH=.\unetr_pp\evaluation\unetr_pp_acdc_checkpoint
set PYTHONPATH=.

:: System env required by nnFormer/UNETR++
set RESULTS_FOLDER=%CHECKPOINT_PATH%
set unetr_pp_preprocessed=%DATASET_PATH%\unetr_pp_raw\unetr_pp_raw_data\Task01_ACDC
set unetr_pp_raw_data_base=%DATASET_PATH%\unetr_pp_raw

echo ==============================================
echo Bắt đầu quá trình Inference (Evaluation) trên bộ dữ liệu ACDC (Fold 0)
echo ==============================================

set PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
set OMP_NUM_THREADS=1

python unetr_pp\run\run_training.py 3d_fullres unetr_pp_trainer_acdc 1 0 -val --disable_postprocessing_on_folds --val_disable_overwrite

pause
