# UNETR++ V2 — Hướng Dẫn Đầy Đủ Từ A-Z

## 1. Cài đặt Miniconda

1. Tải tại: [Miniconda Download](https://docs.conda.io/en/latest/miniconda.html)
2. Cài đặt, tick **"Add to PATH"** khi được hỏi

---

## 2. Tạo Conda Environment

```bash
cd "C:\New folder\Research\unetr_plus_plus"

conda create --name unetr_pp python=3.8 -y
conda activate unetr_pp

# Cài PyTorch + CUDA
pip install torch==1.11.0+cu113 torchvision==0.12.0+cu113 --extra-index-url https://download.pytorch.org/whl/cu113

# Cài dependencies
pip install -r requirements.txt
```

---

## 3. Tải Dataset ACDC & Checkpoint

### Dataset ACDC:
- **Link:** [SharePoint](https://mbzuaiac-my.sharepoint.com/:u:/g/personal/abdelrahman_youssief_mbzuai_ac_ae/EY9qieTkT3JFrhCJQiwZXdsB1hJ4ebVAtNdBNOs2HAo3CQ?e=VwfFHC)
- **Giải nén vào:** `unetr_plus_plus\DATASET_Acdc\`

### Checkpoint gốc (để so sánh):
- **Link:** [Google Drive](https://drive.google.com/file/d/15YXiHai1zLc1ycmXaiSHetYbLGum3tV5)
- **Lưu vào:** `unetr_plus_plus\unetr_pp\evaluation\unetr_pp_acdc_checkpoint\`

### Cấu trúc thư mục sau khi giải nén:
```
unetr_plus_plus/
├── DATASET_Acdc/
│   └── unetr_pp_raw/
│       ├── unetr_pp_cropped_data/
│       └── unetr_pp_raw_data/
│           └── Task01_ACDC/
│               └── Task001_ACDC/
│                   ├── nnFormerData_plans_v2.1/
│                   └── splits_final.pkl
├── unetr_pp/
│   └── evaluation/
│       └── unetr_pp_acdc_checkpoint/
└── run_training_v2_acdc.bat
```

---

## 4. Training UNETR++ V2

```bash
conda activate unetr_pp
cd "C:\New folder\Research\unetr_plus_plus"
.\run_training_v2_acdc.bat
```

### Cấu hình Training:
| Config | Value |
|---|---|
| Architecture | UNETR++ V2 (Depthwise FFN + Gated Fusion) |
| Parameters | **32.66M** (giảm 51.1% từ 66.8M gốc) |
| Batch size | 1 (gradient accumulation × 4 = effective 4) |
| Precision | FP16 Mixed Precision |
| Epochs | 500 |
| Patch size | 16 × 160 × 160 |
| Optimizer | SGD (lr=0.01, momentum=0.99, poly_lr) |
| Peak VRAM | ~1.35 GB (chạy được trên GPU 4GB) |

---

## 5. Evaluation (sau khi train xong)

```bash
conda activate unetr_pp
cd "C:\New folder\Research\unetr_plus_plus"
.\run_evaluation_acdc.bat
```

Kết quả sẽ xuất hiện tại:
```
unetr_pp_v2_results\...\fold_0\validation_raw\summary.json
```

---

## 6. Files đã cải tiến so với UNETR++ gốc

| File | Thay đổi |
|---|---|
| `unetr_pp/network_architecture/acdc/transformerblock.py` | Thay 2×UnetResBlock bằng DepthwiseSeparableFFN + Gated Fusion trong EPA |
| `unetr_pp/network_architecture/acdc/model_components.py` | Thêm gradient checkpointing encoder & decoder |
| `unetr_pp/network_architecture/acdc/unetr_pp_acdc.py` | Gradient checkpointing cho encoder1 |
| `unetr_pp/training/network_training/unetr_pp_trainer_acdc.py` | batch=1, grad_accum=4, FP16, cuDNN, num_threads=1 |

---

## Xử lý lỗi thường gặp

| Lỗi | Giải pháp |
|---|---|
| `WinError 1455` (paging file) | Đã fix: `num_threads=1` trong trainer |
| `CUDNN_STATUS_INTERNAL_ERROR` | Đã fix: cuDNN disabled khi inference |
| `CUDA out of memory` | Đã fix: gradient checkpointing + FP16 |
| `ModuleNotFoundError: unetr_pp` | Chạy bằng `.bat` file (có set PYTHONPATH=.) |
