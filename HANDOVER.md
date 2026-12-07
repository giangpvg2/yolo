# Tài liệu tổng kết & Bàn giao dự án (cập nhật 08/12/2026)

Tài liệu này gom toàn bộ ngữ cảnh nghiên cứu, trạng thái mã nguồn, số liệu thực nghiệm 3 baseline, kết quả kiểm tra lỗi FP, kiến trúc định hướng và các bước làm tiếp để mang sang máy khác tiếp tục triển khai và viết paper.

---

## 1. Bối cảnh đề tài & Trạng thái hiện tại

- **Đề tài:** Phát hiện vật thể nhỏ dưới nước trên nền `YOLOv8n` (`URPC2020_dev`, 4 lớp: `0=holothurian, 1=echinus, 2=scallop, 3=starfish`).
- **Quyết định hướng nghiên cứu hiện hành ([PLAN.md](PLAN.md)):**
  - Sau kết quả screening D3 ([docs/research/d3-screening.md](docs/research/d3-screening.md)), workspace đã dọn bỏ nhánh `H-A` (2-view assignment) và `Haar wavelet` (lịch sử đầy đủ giữ tại Git commit `4c9bb7a`) để tập trung vào **Hướng B — Truyền chi tiết `P2 → P3` trên `YOLOv8n`**:
    - Giữ **3 detection head (`P3, P4, P5`)** như `B0` thay vì gắn head `P2` đắt đỏ như `B1`.
    - Khảo sát cặp đối chứng **`B2-Transfer`** (truyền/nén `P2 → P3` thông thường) và **`B3-Gated`** (cùng đường truyền + gate theo ngữ cảnh `P3` + đối chứng cùng capacity).
  - **Chưa triển khai** module `B2/B3` và chưa chạy train `B2/B3`.
- **Trạng thái Git tại máy cũ:**
  - Nhánh `main` ở commit `c36b066` (1 commit trên `origin/main` `f827aa8`, chưa `git push` commit `note.md` và file này nếu chưa đẩy lên remote).
  - `reports/` và `runs/` nằm trong `.gitignore`.

---

## 2. Mang sang máy khác: Cần chép gì & Cài đặt nhanh

### 2.1. Mã nguồn & Dữ liệu cần mang theo

1. **Mã nguồn:** `git clone` từ remote (hoặc copy thư mục dự án, **bỏ qua `.venv/`** nếu có). Đảm bảo mang theo file `HANDOVER.md` này (hoặc `git push` trước khi đổi máy).
2. **Dữ liệu & Artifacts nặng (bị `.gitignore` chặn, không nằm trên GitHub):**
   - `colab_output/URPC2020_dev_ready/` *(hoặc file nén `URPC2020_dev_ready.zip`)*: bộ dữ liệu dev đã tách rò rỉ train/val, có sẵn `data.yaml` portable bên trong (`content/datasets/URPC2020_dev/data.yaml`, fingerprint `0975d1994ea186973d8c51ce7a3493c1b5e5ceb0c8e4faedc268c8eacad163a9`).
   - `colab_output/reports/`: chứa đủ `eval-B0-s0/`, `eval-B1-s0/`, `eval-B0E-s0/`, `audit-dev/`, `data_decisions.md`, `urpc-colab-repair/`.
   - `colab_output/runs/detect/`: chứa `dev-B0-s0/`, `dev-B1-s0/`, `dev-B0E-s0/` (tối thiểu giữ `weights/best.pt`, `results.csv`, `training_telemetry.json`, `experiment.json`, `args.yaml`).
   - `reports/fp_review_B0_B1/`: chứa `fp_review_sample.csv` (đã điền đủ 50 `manual_verdict`), `new_fp_summary.json`, `new_fp_candidates.json` và thư mục `images/` (50 ảnh crop).

### 2.2. Khởi tạo môi trường Python trên máy mới

`train.py` khóa cứng phiên bản: `ultralytics==8.3.232`, `torch==2.9.1`, `torchvision==0.24.1`, `pycocotools==2.0.11`.

```bash
python3 -m venv .venv
source .venv/bin/activate

# Chọn 1 trong 2 backend (CPU để code/test, hoặc CUDA khớp driver GPU):
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
# python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128

python -m pip install -r requirements.txt -r requirements-dev.txt
python -m pytest -q
```

---

## 3. Toàn bộ số liệu thực nghiệm đã có (đủ dùng cho phần Baseline & Motivation)

### 3.1. Kết quả 3 Baseline (`val = 1200 ảnh, 9388 GT, 160 GT_small, 640 px, 100 epochs, batch 16, scratch, seed 0`)

| Baseline | AP50–95 | AP50 | AP75 | **AP_small** | AR_small | FN_small_rate *(conf 0.25)* | FP/ảnh *(conf 0.25)* | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **B0-Raw** (`YOLOv8n`) | 0.3671 | 0.6636 | 0.3643 | **0.1807** | 0.3117 | 34.38% (55/160) | 1.75 (2100) | 3839 MB |
| **B1-Raw** (`YOLOv8n-P2`) | **0.3744** | **0.6729** | **0.3796** | **0.1828** | **0.3243** | **28.75%** (46/160) | 1.88 (2257) | 7885 MB |
| **B0-Enhanced** (`Gray World + CLAHE`) | 0.3645 | 0.6690 | 0.3560 | **0.1610** | 0.3000 | 38.13% (61/160) | 1.84 (2213) | 4437 MB |

*(Nguồn: `colab_output/reports/eval-{B0,B1,B0E}-s0/metrics.csv` và `colab_output/runs/detect/dev-{B0,B1,B0E}-s0/training_telemetry.json`.)*

**Các điểm rút ra cốt lõi từ số liệu:**
1. **`B0-Enhanced` (`Gray World + CLAHE`) làm tệ hơn rõ rệt trên vật thể nhỏ:** `AP_small` rớt **-1.97 điểm** (`0.1807 → 0.1610`), `FN_small_rate` tăng lên `38.13%`, `FP/ảnh` tăng (`1.75 → 1.84`). Tụt nặng nhất ở nhóm `Severe` (`AP_small: 0.2600 → 0.2276`, -3.24 điểm) và lớp `echinus` (`0.4437 → 0.3709`). Đây là **đối chứng âm rất sạch** chứng minh tiền xử lý tăng tương phản cứng làm khuếch đại nhiễu dưới nước.
2. **`B1-Raw` (`YOLOv8n-P2`) đắt đỏ nhưng chuyển hóa kém sang `AP_small`:** Peak VRAM tăng hơn gấp đôi (`3839 → 7885 MB`), phát sinh thêm nhiều FP ở `conf=0.25` (`1.75 → 1.88`), trong khi `AP_small` chỉ tăng **+0.21 điểm** (`0.1807 → 0.1828`). Riêng `scallop` nhỏ vẫn sót `85.71%` (`24/28`), còn `starfish` nhỏ giảm `FN_small_rate` (`42.86% → 21.43%`) nhưng lại tụt `AP_small` (`0.2461 → 0.2243`).
3. **Đường cong FROC cho thấy tầng `P2` vẫn có tín hiệu thật ở recall cao:** Tại cùng `recall_small = 0.65625` (trên `froc.csv`), `B1-Raw` đạt `1.118 FP/ảnh` (`conf=0.36`), thấp hơn rõ rệt so với `B0-Raw` (`1.651 FP/ảnh`, `conf=0.26`) và `B0-Enhanced` (`2.474 FP/ảnh`, `conf=0.19`). Vấn đề nằm ở **cách dùng head `P2` thô**: tốn VRAM cho lưới `160×160` (`+25.600` điểm neo) và thiếu cơ chế lọc nhiễu/cân chỉnh trước khi xuất hộp.
4. **Lưu ý về cỡ mẫu `GT_small`:** Tập `val` chỉ có **160 hộp COCO `small`** ở tọa độ ảnh gốc (`117 echinus, 28 scallop, 14 starfish, 1 holothurian`). Khi làm paper cần bổ sung chẩn đoán theo kích thước sau resize `640×640` (diagnostic bins) và chạy thêm **ít nhất 1 dataset thứ 2**.

### 3.2. Kết quả Screening D3 ([docs/research/d3-screening.md](docs/research/d3-screening.md))

- **Probe phổ Haar trên `P2` (400 ảnh val):** `ΔAUC = -0.000346`, CI95% bootstrap `[-0.002635, +0.001920]` — năng lượng Haar không bổ sung tín hiệu phân biệt TP/FP ngoài nhóm kiểm soát `confidence_size_class`.
- **Can thiệp cắt `HH` tại đầu vào head `P2` (100 ảnh):** `HH=0` giảm `FP/ảnh` (`1.790 → 1.650`) nhưng giảm nhẹ `AP_small` (`0.3003 → 0.2951`). Không bắt buộc đưa wavelet vào prototype đầu tiên.

### 3.3. Phân tích 1.078 FP mới của `B1` vs `B0` & Review mắt 50 mẫu (`reports/fp_review_B0_B1/`)

- **Phân tích toàn bộ `1.078` FP mới (`conf ≥ 0.25, IoU = 0.5`):**
  - Theo lớp: `echinus = 542` (50,3%), `scallop = 260` (24,1%), `starfish = 189` (17,5%), `holothurian = 87` (8,1%).
  - Theo quan hệ hình học với GT trong ảnh: **`757` (70,2%) tách khỏi mọi GT (`IoU = 0`)**; `199` (18,5%) lệch/trùng trên GT cùng lớp (`0.1 ≤ IoU < 0.5`); `102` (9,5%) chạm mép GT; `20` (1,9%) chồng lấn GT khác lớp (`IoU ≥ 0.3`).
- **Kết quả chấm `manual_verdict` cho 50 mẫu (`25 Hard Clutter` + `25 Smooth Seabed`, đã lưu trong `reports/fp_review_B0_B1/fp_review_sample.csv`):**
  - **`clutter_noise`: 24/50 (48,0%)** — tập trung áp đảo ở `echinus` (`21/32` mẫu): hốc đá tối, khe bóng râm, rong rêu trên dây/đá bị `P2` (receptive field hẹp, thiếu ngữ cảnh bề mặt đá) nhận nhầm thành nhím biển.
  - **`missing_gt`: 11/50 (22,0%)** — vật thể thật bị bỏ sót nhãn trong URPC2020.
  - **`uncertain`: 9/50 (18,0%)** — đốm quá mờ, bị cắt biên hoặc vỏ rỗng không đủ rõ.
  - **`localization`: 6/50 (12,0%)** — hộp trùng hoặc lệch trên GT đã có (`IoU = 0.39–0.89`).
- **Lưu ý quan trọng khi viết paper:**
  - Không được quy toàn bộ `1.078` FP mới là nhiễu nền vì `22%` mẫu là `missing_gt`.
  - Nhãn nhóm `proposed` (`Smooth Seabed` vs `Hard Clutter`) chưa qua review thủ công toàn tập: nhiều ảnh gán `Smooth Seabed` thực tế vẫn có nền đá gồ ghề rất rối.

---

## 4. Kiến trúc kỹ thuật `B2-Transfer` / `B3-Gated` & Ranh giới tính mới cho Paper

### 4.1. Vị trí can thiệp trong `YOLOv8n` (`yolov8.yaml`, scale `n = [0.33, 0.25, 1024]`)

- `layer 2` (`P2/4` backbone): `160×160×32` (ở input `640×640`).
- `layer 3`: `Conv(k=3, s=2)` nén một lần duy nhất xuống `80×80×64` trước khi có ngữ cảnh `P4/P5`.
- `layer 15` (`P3/8` neck): `80×80×64` (đã hợp nhất `Upsample(P4)` + `layer 4`), đi ra `Detect([15, 18, 21])` (`8.400` điểm neo).
- **Thiết kế sạch (tránh vòng phụ thuộc `P2 ↔ P3`):**
  - **`B2-Transfer`:** Lấy `layer 2` (`160×160×32`) nén về `80×80` (ưu tiên phép bảo toàn pha kiểu `PixelUnshuffle(2)` + chiếu `1×1` về `64` kênh, thay vì `Conv s=2` dễ aliasing lặp lại `layer 3`), rồi hợp nhất với `layer 15` (`P3_fpn`) tạo `P3_out` (`80×80×64`) đi vào PAN (`layer 16`) và `Detect`. Giữ nguyên 3 head `[P3, P4, P5]`.
  - **`B3-Gated`:** Dùng đúng đường truyền nén `P2` như `B2`, nhưng dùng `P3_fpn` (đã có ngữ cảnh `P4/P5`) sinh gate kiểm duyệt trước khi cộng residual vào `P3_fpn` (khởi tạo residual gần 0 để ổn định đầu train).
  - **Đối chứng bắt buộc:** Phải kèm một cấu hình **`capacity-matched`** (số `Params/FLOPs` tương đương `B3` nhưng không dùng ngữ cảnh `P3` để điều khiển gate) và đối chứng `B0-Raw`, `B1-Raw`, `B2-Transfer`.

### 4.2. Ranh giới Novelty: Các công trình bắt buộc phải đọc full text & đối chứng

Chi tiết tóm tắt nằm trong [docs/research/literature-review.md](docs/research/literature-review.md) và [docs/research/sources.json](docs/research/sources.json). Trước khi chốt đóng góp viết paper, cần đọc kỹ full text các bài sát nhất để tránh trùng ý tưởng:

| Mã | Công trình | Điểm trùng / Cần vạch ranh giới |
|---|---|---|
| **R57** | **DSG-YOLO26** *(Signal Processing: Image Communication, 2026)* | Rất sát: can thiệp tầng nông giữ chi tiết + *Scale-Gated Cross-Level Fusion* (*semantic admission* trước khi trộn `P2/P3`). |
| **R56** | **ReDHF** *(arXiv, 2026)* | Đã dùng *Ellipse-Guided Shallow Supervision* giám sát foreground tầng nông lúc train, bỏ khi inference (trên DETR). |
| **R38** | **Bian et al.** *(CVPR, 2025)* | Dùng *Information Entropy* + *Position Gaussian Distribution Map* có giám sát cho tiny object lúc train. |
| **R55** | **CSCWD** *(arXiv, 2026)* | Đã làm ý tưởng giữ 3 head `P3/P4/P5` lúc inference nhưng đưa tri thức `P2` vào `P3` (qua Knowledge Distillation từ teacher `P2`). |
| **R51** | **SET** *(CVPR, 2025)* | Làm mượt cao tần nền (*Hierarchical Background Smoothing*) để tách foreground và clutter. |
| **R48** | **DM-EFS** *(ICCV, 2025)* | Dynamic multiplexing cho feature độ phân giải cao trên YOLO. |
| **R14, R17** | **ASFF** *(2019)*, **SPD-Conv** *(2022)* | Tiền lệ trực tiếp của spatial gate đa tỉ lệ và Space-to-Depth nén không stride. |
| **R66–R68** | **BCEA-YOLO**, **WDF-YOLO**, **MDP-YOLO** *(2026)* | Các đối chứng trực tiếp trên bài toán phát hiện vật thể nhỏ dưới nước (`URPC2020`). |

---

## 5. Checklist việc cần làm tiếp theo trên máy mới

- [ ] **Bước 1 — Dựng môi trường & đồng bộ artifacts:** Cài `.venv` theo mục 2.2, chép `colab_output/` và `reports/fp_review_B0_B1/` về đúng vị trí, chạy `python -m pytest -q`.
- [ ] **Bước 2 — Thiết kế & test `B2-Transfer` / `B3-Gated` + `capacity-matched`:**
  - Viết module tùy chỉnh (giữ nguyên 3 head `[P3, P4, P5]`) và đăng ký cấu hình thử nghiệm tách biệt, không phá baseline `B0/B1` trong `train.py`.
  - Viết unit test kiểm tra: shape từng tầng, forward/backward không `NaN`, khởi tạo residual gần `B0`, export sạch không dính nhánh phụ, và đo pilot `Params / FLOPs / Peak VRAM` so với `B0` (`3839 MB`) và `B1` (`7885 MB`).
- [ ] **Bước 3 — Chạy thực nghiệm đối chứng cùng protocol (`640 px, 100 epochs, batch 16, scratch`):**
  - Chạy `B2-Transfer`, `B3-Gated` và `capacity-matched` ở `seed 0` trên cùng `URPC2020_dev`.
  - Chốt cổng quyết định theo [PLAN.md](PLAN.md): `B3` phải vượt được **cả `B2` lẫn đối chứng `capacity-matched`** về `AP_small` và FROC (hoặc giảm rõ `clutter_noise` FP) mới giữ gate làm đóng góp.
  - Nếu có tín hiệu rõ: chạy bổ sung **`seed 1, 2`** cho toàn bộ các cấu hình chính (`B0-Raw, B1-Raw, B2, B3`) để báo `mean ± std`.
- [ ] **Bước 4 — Nâng cấp cho Paper (chỉ làm sau khi Bước 3 có tín hiệu thật):**
  - Đọc full text `DSG-YOLO26` (R57), `ReDHF` (R56), `CSCWD` (R55), `SET` (R51) để thiết kế/chốt điểm khác biệt cơ chế (ví dụ: giám sát gate lúc train bỏ lúc test, phân tích kích hoạt gate trên `clutter_noise` vs `TP_small`).
  - Đánh giá trên **dataset thứ 2** (ví dụ `DUO` sau khi loại trùng ảnh với `URPC2020`, hoặc `RUOD` / `VisDrone`).
  - Đo latency inference thực tế (có warm-up và `torch.cuda.synchronize()`, không suy FPS từ FLOPs).
  - Chỉ mở tập `test` **một lần cuối** sau khi đã khóa toàn bộ mô hình và siêu tham số trên `val`.

---

## 6. Prompt gợi ý khi làm việc với trợ lý AI trên máy mới

```text
Hãy đọc HANDOVER.md, PLAN.md, docs/research/d3-screening.md và docs/research/literature-review.md.
Hiện tại tôi đã có đủ số liệu 3 baseline (B0-Raw, B1-Raw, B0-Enhanced) ở colab_output/reports/ và kết quả chấm 50 FP mới ở reports/fp_review_B0_B1/fp_review_sample.csv.
Hãy giúp tôi triển khai Bước 2 trong HANDOVER.md: thiết kế cụ thể module B2-Transfer, B3-Gated (truyền P2 -> P3, giữ 3 head P3/P4/P5) và bản đối chứng capacity-matched trong Ultralytics 8.3.232, kèm unit test shape/gradient/VRAM pilot trước khi chạy train trên GPU.
```
