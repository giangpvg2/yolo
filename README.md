# YOLOv8: truyền chi tiết P2 → P3, không thêm head P2

Hướng hiện tại là **B**: bắt đầu từ YOLOv8n, giữ ba head P3/P4/P5 và khảo sát
module truyền/nén chi tiết P2 → P3 có gate theo ngữ cảnh. **Module B chưa được
triển khai hoặc train.** Kế hoạch thử nghiệm nằm trong [PLAN.md](PLAN.md).

Ba baseline đã chạy là B0-Raw (raw + YOLOv8n), B1-Raw (raw + YOLOv8n-P2),
và B0-Enhanced (Gray World + CLAHE + YOLOv8n). D3 đã chạy trên checkpoint cố định;
[báo cáo D3](docs/research/d3-screening.md) giữ bằng chứng và các giới hạn.

## Cấu trúc cần dùng

| Đường dẫn | Vai trò |
|---|---|
| `train.py`, `configs/train.yaml` | Recipe baseline, telemetry và evaluation sau train |
| `eval.py`, `pipeline/evaluation.py` | COCO AP/AR, FP/FN, nhóm chất lượng ảnh/nền |
| `dataset_audit.py`, `configs/audit.yaml` | Audit dữ liệu, hash, trùng split, đề xuất nhóm |
| `pipeline/data.py` | Đọc dữ liệu/nhãn, ID và fingerprint ổn định |
| `diagnose.py`, `pipeline/diagnostics.py` | Xuất FP mới để review nhãn/nền |
| `preprocessing_data/` | Tạo dev split, YAML, sửa nhãn có backup, đối chứng CLAHE |
| `colab_baseline.ipynb` | Chuẩn bị dữ liệu và tái lập ba baseline trên Colab |
| `docs/research/literature-review.md`, `sources.json` | Đối chiếu nghiên cứu liên quan |
| `tests/` | Kiểm tra train/eval, dữ liệu và review FP |

Bản dọn hướng B đã bỏ notebook H-A/Haar, code spectral/assignment diagnostic,
workflow dataset năm lớp cũ và tài liệu lộ trình ngoài hướng hiện tại. Kết quả
D3 lịch sử vẫn giữ tại `reports/diagnostics/d3-verified/`; code tái lập D3 đầy đủ
có trong Git commit `4c9bb7a`.

## Môi trường

Python 3.11 trở lên; dùng môi trường riêng. Chọn backend phù hợp trước khi cài
requirements. Ví dụ CPU:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-dev.txt
```

Trên GPU Colab/T4, dùng cặp CUDA đã dùng cho baseline:

```bash
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements-dev.txt
```

Ultralytics được khóa ở 8.3.232. Train kiểm tra phiên bản Torch/Torchvision và
compiled operators; CUDA build suffix được chấp nhận. Test:

```bash
python -m pytest -q
```

## Dữ liệu và protocol

Nguồn hiện tại: `archive/URPC2020/`, với train/valid/test lần lượt 5543/1200/800
ảnh. `configs/data_urpc_raw.yaml` trỏ trực tiếp tới bộ dữ liệu giải nén đang giữ. Class IDs: `0=holothurian, 1=echinus, 2=scallop, 3=starfish`.
Xem [kiểm tra dữ liệu nguồn](docs/research/urpc-data-check.md).

Train nghiên cứu dùng bản dev loại ảnh train trùng chính xác với val/test.
Nếu chưa có `datasets/URPC2020_dev/` và `configs/data_dev.yaml`, tạo bằng:

```bash
python preprocessing_data/prepare_dev_split.py \
  --data configs/data_urpc_raw.yaml \
  --output datasets/URPC2020_dev \
  --yaml-output configs/data_dev.yaml \
  --report reports/data_decisions.md
```

Giữ nguyên nhãn/class mapping, manifest và fingerprint. File nhãn rỗng là ảnh âm;
thiếu nhãn là lỗi mặc định. YAML giải đường dẫn tương đối với vị trí file YAML.
Không dùng test để chọn module/ngưỡng. Nhóm severity/clutter tự động chỉ là proxy,
cần review trước khi dùng cho tuyên bố khoa học.

```bash
python dataset_audit.py --data configs/data_dev.yaml --splits train val --output reports/audit-dev-new
```

## Baseline và đối chứng

Recipe dùng chung: 640 px, 100 epochs, batch 16, seed 0, train từ đầu. B0 dùng
`yolov8n.yaml`; B1 dùng `yolov8n-p2.yaml` đóng gói trong Ultralytics. Không tải
pretrained weights tự động. Dùng tên run mới khi tái lập:

```bash
python train.py --baseline B0-Raw --data configs/data_dev.yaml --name B0-repeat-s0 --device 0
python train.py --baseline B1-Raw --data configs/data_dev.yaml --name B1-repeat-s0 --device 0
```

Tạo đối chứng enhancement khi cần; đây là **Gray World + CLAHE**:

```bash
python preprocessing_data/clahe.py --data configs/data_dev.yaml \
  --output datasets/URPC2020_dev_clahe --yaml-output configs/data_dev_clahe.yaml
python train.py --baseline B0-Enhanced --data configs/data_dev_clahe.yaml --name B0E-repeat-s0 --device 0
```

Ba run đã có nằm tại `runs/detect/dev-B0-s0/`, `dev-B1-s0/`, `dev-B0E-s0/`.
Giữ checkpoints, `experiment.json`, telemetry, `results.csv` và evaluation để đối
chiếu với hướng B. Không so kết quả screening ít epoch với bảng full training.

```bash
python eval.py --data configs/data_dev.yaml --split val \
  --weights runs/detect/dev-B0-s0/weights/best.pt \
  --groups reports/audit-dev/groups_val.json \
  --output reports/eval-B0-repeat --device 0
```

Evaluation xuất predictions/GT/metrics JSON, bảng CSV, FROC và lỗi từng ảnh.
AP_small dùng diện tích GT ở ảnh gốc ≤ 32²; FP/ảnh mặc định confidence 0.25,
IoU matching 0.5. Giữ cùng NMS, resolution và recipe khi so sánh.

## Review FP cho hướng B

Dùng predictions đã lưu để tìm FP mới của candidate so với baseline:

```bash
python diagnose.py new-fp --data configs/data_dev.yaml \
  --preds-b0 reports/eval-B0-s0/predictions.json \
  --preds-b1 reports/eval-B1-s0/predictions.json \
  --groups reports/audit-dev/groups_val.json \
  --output reports/fp_review_B0_B1 --sample-count 50
```

Tham số `--preds-b0`/`--preds-b1` cũng dùng được cho baseline/candidate hướng B.
Mẫu D3 đã có vẫn ở `reports/diagnostics/d3-verified/fp_review/`.
Xem [cách review FP](docs/fp-review.md) và [protocol pipeline](docs/pipeline.md).
