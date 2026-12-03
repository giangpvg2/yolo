# Gate D3: chạy chẩn đoán trước khi chọn cơ chế

D3 dùng checkpoint cố định và development/validation; không train lại detector.
Notebook `colab_d3_diagnostics.ipynb` chạy toàn bộ quy trình trên Drive/Colab.
Các lệnh dưới đây chạy từ repository root, với environment trong requirements.

## 1. Review khoảng 50 FP mới

```bash
python diagnose.py new-fp \
  --data configs/data_dev.yaml \
  --preds-b0 reports/eval-B0-s0/predictions.json \
  --preds-b1 reports/eval-B1-s0/predictions.json \
  --groups reports/audit-dev/groups_val.json \
  --output reports/diagnostics/fp_review --sample-count 50
```

TP/FP được matching score-first, cùng ảnh/lớp và IoU ≥ 0.5, một-một với toàn bộ
GT trước khi xét kích thước. FP B1 được ghép một-một với FP B0 để tìm FP mới.
Mẫu được chia đều theo các nhóm clutter hiện có, không đại diện tỷ lệ toàn tập.
Ảnh review có GT xanh, FP đỏ, kèm vùng phóng to. Điền `manual_verdict` trong CSV:
`clutter_noise`, `missing_gt`, `class_confusion`, `localization` hoặc `uncertain`.
Không tự coi mọi FP là nền nhiễu. Nhóm `reviewed: false` chỉ là proxy đề xuất.

## 2. H-A: assignment A/B

```bash
python diagnose.py ab-assignment --data configs/data_dev.yaml \
  --weights runs/detect/dev-B1-s0/weights/best.pt \
  --output reports/diagnostics/ab-assignment --max-images 400 --device 0
```

Ảnh A/B có cùng hình học và GT. Logger dùng TaskAlignedAssigner của Ultralytics,
model eval, BatchNorm cố định, FP32 và no-grad. Hỗ trợ raw head API của bản baseline
8.3.232 và dict API của 8.4; báo cáo ghi phiên bản thực dùng và SHA256 checkpoint.
Identity là **hai lần forward độc lập**; khác assignment/score sẽ dừng bằng lỗi.

CSV ghi positive counts, churn/Jaccard, mất/thêm positive, score/IoU và số candidate
hình học/điểm nằm trong nhiều GT. Khi cả hai tập positive rỗng, churn là null và
coverage được ghi riêng. Bảng tổng hợp theo kích thước gốc, kích thước sau resize
và lớp. Churn cao chưa chứng minh lỗi assignment: cần kiểm soát số candidate,
positive, lớp, confidence, và liên hệ với lỗi detection thực trước khi chọn H-A.
Logger là eval-mode diagnostic, không đại diện trực tiếp dynamics BatchNorm khi train.

## 3. H-F: P3 + phổ P2 so với các đối chứng

```bash
python diagnose.py spectral-probe --data configs/data_dev.yaml \
  --weights runs/detect/dev-B1-s0/weights/best.pt \
  --predictions reports/eval-B1-s0/predictions.json \
  --groups reports/audit-dev/groups_val.json \
  --output reports/diagnostics/spectral-probe --max-images 400 --device 0
```

Dùng predictions sau NMS từ **đúng checkpoint, split, imgsz=640, conf=0.001,
iou=0.7, max_det=300**. Probe xét các hộp score ≥ 0.25, xác định TP/FP bằng GT.
Không thể tự xác minh checkpoint sinh ra một JSON độc lập; CLI kiểm tra sidecar
GT/metrics khi có. Không trộn predictions của model/recipe khác.

Hook lấy đầu vào Detect ở stride 4/P2 và stride 8/P3 trước khi Detect sửa dữ liệu.
Đây là feature neck, không phải các tensor logits sau Detect. Tách Haar orthonormal
P2 theo ô 2×2, không padding, để cùng lưới stride 8 với P3. Ánh xạ ROI dùng đúng
resize và padding letterbox; hộp nhỏ hơn một ô vẫn lấy ít nhất một ô. Đặc trưng gồm
mean/std theo channel của P3 và log-energy/tỷ phần energy LL/LH/HL/HH của P2.
Không mặc định HH là nhiễu hay LL là màn mù vật lý.

So bốn probe logistic có L2=0.01 cố định, không tune trên holdout:

- confidence + log(width/height sau resize) + one-hot class;
- các control trên + P3;
- các control trên + spectral;
- các control trên + P3 + spectral.

Dùng cùng holdout 30% group cho mọi probe; chuẩn hóa chỉ fit trên 70% còn lại.
Mặc định group là SHA256 ảnh, giữ ảnh trùng chính xác cùng phía. Để giữ riêng scene,
thêm `--scene-groups scenes.json`, mapping **toàn bộ** `file_name` → scene ID đã review.
Không chấp nhận cùng ảnh hash nhưng thuộc hai scene khác nhau. Không chọn lại split
bằng nhãn để có kết quả đẹp; partition thiếu TP/FP sẽ báo lỗi.

Đầu ra: `features.npz`, `probe_boxes.csv` (partition và score holdout),
`spectral_probe_summary.json` (AUC/log-loss, nhóm lớp/clutter/size, ΔAUC và CI95%
bootstrap ghép cặp 200 lần theo group). Có seed, fingerprint, checkpoint hash và
phiên bản runtime. CI95% cắt qua 0 chưa hỗ trợ claim phổ bổ sung thông tin.
Image holdout không chứng minh độc lập cảnh quay; probe này không chứng minh nhân quả.

## 4. Can thiệp dải tần tại head P2

```bash
python diagnose.py spectral-intervention --data configs/data_dev.yaml \
  --weights runs/detect/dev-B1-s0/weights/best.pt \
  --groups reports/audit-dev/groups_val.json \
  --output reports/diagnostics/spectral-intervention \
  --max-images 100 --band HH --scales 1 0.5 0 --device 0
```

Cùng mẫu seed 0, đo baseline không hook, identity Haar→nghịch đảo, rồi giảm riêng
một band. Identity kiểm feature và prediction sau NMS trong tolerance số học;
thất bại thì dừng. Các condition lưu predictions và metric COCO/AP_small/FP/image.
P3/P4/P5 đã được tính và giữ nguyên: đây là can thiệp đường vào **head P2**, không
phải đánh giá module P2→P3. Nếu identity qua ngưỡng NMS gây khác biệt, điều tra trước
khi dùng kết quả attenuation. Không so VRAM inference ở đây với peak VRAM training T4.

## Quyết định

Lưu decision note cùng reports: bằng chứng thuận/nghịch, phần review còn thiếu,
đối chứng gần nhất và ngân sách. H-F cần lỗi phù hợp + spectral có thông tin bổ sung
+ can thiệp có đánh đổi AP/FP tốt. H-A cần tín hiệu không giải thích hết bằng
coverage/size/class/confidence và liên hệ lỗi thực. Nếu chưa đủ, ghi pending;
không suy ra tính mới của một module chỉ từ churn hoặc khác biệt phân bố phổ.
