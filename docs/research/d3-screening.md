# D3 screening — 2026-12-03

> Báo cáo lịch sử trước khi chọn thử hướng B. Kế hoạch hiện tại: [PLAN.md](../../PLAN.md).
> Code/notebook H-A/Haar đã được dọn khỏi workspace; bản tái lập đầy đủ nằm ở Git commit `4c9bb7a`.
> Các phép đo và giới hạn dưới đây được giữ nguyên.

**Quyết định: pending; chưa đủ bằng chứng để chốt module H-F hoặc H-A.**

Kết quả được chạy trên validation với checkpoint B1 seed 0 đã train, không train lại detector. Đầu ra đầy đủ ở `reports/diagnostics/d3-verified/` (được Git ignore).

## Môi trường và phạm vi

- Ultralytics 8.3.232; Torch 2.13.0; Torchvision 0.28.0; NumPy 2.5.1.
- GPU local GTX 1650 4 GB; đây là diagnostic inference, không đo peak VRAM training T4.
- Baseline gốc dùng Torch 2.9.1/cu126. Ultralytics 8.3.232 và pycocotools 2.0.11 được cài riêng trong /tmp; các dependency còn lại lấy từ môi trường local. Notebook Colab cài toàn bộ requirements đã khóa.
- Trên cùng 100 ảnh intervention: saved/local đều có 12.280 predictions ở conf≥0.001, 654 predictions ở conf≥0.25. Đây là kiểm tra số lượng, không khẳng định mọi tọa độ/score giống hệt.
- Dataset fingerprint: `0975d1994ea186973d8c51ce7a3493c1b5e5ceb0c8e4faedc268c8eacad163a9`.
- Checkpoint SHA256: `95bb2f7888b523238b64877602dfd0328013be2f0bfac2254243a1b7526a9046`.

## FP review

B1 có 2,257 FP; 1,078 FP mới so với FP B0 khi ghép cùng ảnh/lớp, IoU≥0.5, một-một theo score. Số FP mới khác kết quả công cụ cũ vì một FP B0 không còn được dùng để loại nhiều FP B1.

Mẫu 50 ca: 25 Hard Clutter, 25 Smooth Seabed. Đã kiểm tra bố cục ảnh toàn cảnh + crop; `manual_verdict` vẫn chưa điền. Cần review nhãn thiếu, nhầm lớp và sai localization; chưa được quy toàn bộ FP cho nhiễu nền. Các nhãn nhóm hiện là proxy chưa review. Không suy rộng tỷ lệ từ mẫu chia đều.

## Probe H-F: thông tin bổ sung của phổ

Lấy ngẫu nhiên 400 ảnh val seed 0. Fit: 2119 hộp/270 group; holdout: 869 hộp/116 group (631 TP, 238 FP). Group theo SHA256 ảnh, chưa có mapping scene đã review.

| Probe | AUC holdout | Log-loss |
|---|---:|---:|
| confidence_size_class | 0.868742 | 0.405779 |
| controls_p3 | 0.849059 | 0.421926 |
| controls_spectral | 0.866865 | 0.406792 |
| controls_p3_spectral | 0.848713 | 0.422488 |

ΔAUC khi thêm phổ vào controls+P3 = **-0.000346**, CI95% bootstrap theo group **[-0.002635, +0.001920]**. Phép đo này chưa cho thấy thông tin bổ sung từ các mô tả energy Haar đã chọn. P3 cũng kém control đơn giản trong holdout này; cần giữ control đó làm chuẩn mạnh.

Nhóm TP có GT_small so với FP có predicted box nhỏ chỉ có 26 hộp holdout, trong đó 20 TP. Số mẫu ít; probe trên toàn bộ kích thước không chứng minh hiệu quả cho vật thể nhỏ hoặc độc lập scene.

## Can thiệp HH tại đầu vào head P2

Cùng 100 ảnh seed 0; không sửa P3/P4/P5 đã tính. Identity qua Haar và phép nghịch đảo giữ nguyên predictions/metrics. Sai số feature tối đa 9.54e-07.

| Condition | AP | AP_small | FP/ảnh |
|---|---:|---:|---:|
| baseline | 0.382554 | 0.300297 | 1.790 |
| identity | 0.382554 | 0.300297 | 1.790 |
| HH_0.5 | 0.382970 | 0.299296 | 1.730 |
| HH_0 | 0.382546 | 0.295066 | 1.650 |

Chỉ có 18 GT nhỏ trong 100 ảnh; nhóm Hard Clutter có 13 ảnh và **0 GT nhỏ**, nên AP_small của nhóm đó không xác định. Giảm HH có đánh đổi FP/recall/AP_small; chưa đủ bằng chứng cho module P2→P3 có học hoặc lợi ích đặc thù Hard Clutter.

## H-A: assignment A/B

400 ảnh, checkpoint cố định, eval/BatchNorm cố định/FP32. Identity chạy forward độc lập; so assignment và score chính xác.

| Preset | GT small | Churn small | Churn medium | Churn large | B thiếu positive (small) |
|---|---:|---:|---:|---:|---:|
| identity | 42 | 0.0000 | 0.0000 | 0.0000 | 0.0238 |
| blur_mild | 42 | 0.0613 | 0.0375 | 0.0301 | 0.0238 |
| blur_moderate | 42 | 0.1375 | 0.0668 | 0.0535 | 0.0238 |
| contrast_moderate | 42 | 0.2267 | 0.1553 | 0.1559 | 0.0238 |
| color_cast_moderate | 42 | 0.2453 | 0.1776 | 0.1318 | 0.0238 |
| combined_mild | 42 | 0.2057 | 0.1464 | 0.1136 | 0.0238 |

Cả hai tập positive rỗng được báo coverage riêng, không gán churn=0. CSV có candidate hình học, cạnh tranh GT, score/IoU, positive counts và lớp. Chưa có phân tích kiểm soát các biến này hoặc liên hệ churn với lỗi detection trước/sau NMS; vì vậy chưa chốt prototype assignment chỉ từ bảng churn.

## Việc tiếp theo

1. Review 50 FP và nhãn nhóm; giữ `uncertain` khi ảnh không đủ rõ.
2. Phân tích H-A có kiểm soát candidate/positive count, size, class, confidence và liên hệ lỗi detection. Chỉ chọn H-A khi còn tín hiệu ngoài coverage đơn thuần.
3. Nếu tiếp tục khảo sát H-F, cần scene holdout đã review, đủ TP_small/FP và đối chứng control mạnh; kết quả hiện tại giới hạn ở bộ mô tả Haar/linear probe đã đo.
4. Chỉ mở thiết kế module sau khi quyết định D3 có bằng chứng phù hợp. Kết quả một seed, mẫu nhỏ và nhóm proxy chưa đủ khẳng định tính mới hoặc hiệu quả benchmark.

## Kiểm tra phần mềm

- Full suite: 64 passed với detector API Ultralytics 8.3.232 trên môi trường local.
- D3 regression cũng đã chạy trên API 8.4.120; các thay đổi cuối bổ sung test identity và metadata không đổi forward API.
- Có kiểm thử logger so với native loss assignments, A=B chạy độc lập, Haar round trip/energy, group holdout, sidecar mismatch, model hooks và can thiệp identity.
- Code cells notebook đã compile; mount Drive/cài GPU Colab cần chạy trong Colab.
