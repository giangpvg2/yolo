# Hướng B — Truyền chi tiết P2 → P3 trên YOLOv8n

## Mục tiêu và trạng thái

Khảo sát một module truyền/nén chi tiết từ feature P2 vào P3, giữ ba head phát
hiện P3/P4/P5 của B0. Mục tiêu là cải thiện AP_small với chi phí phù hợp, đồng
thời kiểm soát báo nhầm trên nền rối. Đây là giả thuyết cần kiểm chứng.

Đã có ba baseline seed 0 và screening D3. **Chưa có module B, cấu hình model B
hoặc kết quả train B.** D3 không cho thấy energy Haar bổ sung tín hiệu rõ ràng;
không bắt buộc wavelet trong prototype đầu tiên. Kết quả H-A/H-F trước khi chọn
hướng được giữ nguyên trong [báo cáo D3](docs/research/d3-screening.md).

## Ma trận tối thiểu

| ID | Cấu hình | Vai trò |
|---|---|---|
| B0-Raw | Raw + YOLOv8n, head P3/P4/P5 | Baseline kiến trúc |
| B1-Raw | Raw + YOLOv8n-P2 | Đối chứng thêm head P2 |
| B0-Enhanced | Gray World + CLAHE + YOLOv8n | Đối chứng tiền xử lý đã có |
| B2-Transfer | B0 + truyền/nén P2 → P3 thông thường | Đo lợi ích của đường truyền bổ sung |
| B3-Gated | Cùng đường truyền B2, thêm gate theo ngữ cảnh P3 | Đo tác động riêng của gate |

B2/B3 là tên thí nghiệm dự kiến, chưa phải lựa chọn mà `train.py` hỗ trợ.
B0 đã có P2 và downsampling lên P3. Thiết kế B phải nêu rõ phần thay đổi so với
đường truyền sẵn có, thay vì coi việc tồn tại P2 → P3 là đóng góp mới.

## Thứ tự triển khai

1. Review mẫu FP đã xuất: phân biệt nền nhiễu, nhãn thiếu, nhầm lớp và localization.
   Nhóm Hard Clutter chưa reviewed vẫn chỉ là proxy.
2. Xác định tensor P2/P3 và vị trí fusion. Dùng P3 đã tính làm context cho đường
   P2 bổ sung rồi tạo P3 mới; tránh vòng phụ thuộc giữa P2 và P3.
3. Viết B2/B3 với cùng phép downsampling/fusion; so gate với Conv/attention có
   capacity và compute gần tương đương. Giữ kích thước tensor và head đầu ra.
4. Kiểm tra shape, forward/backward, identity/residual initialization và VRAM
   bằng pilot ngắn trước khi chạy screening cùng ngân sách.
5. Full train cấu hình có tín hiệu và đối chứng liên quan theo cùng protocol;
   lặp seed 1/2 khi chênh lệch nhỏ hoặc thứ hạng chưa ổn định.

Không gộp thêm teacher, assignment hai view hoặc wavelet vào lượt đầu: cần cô
lập tác động của truyền chi tiết và gate.

## Protocol cố định

- Dùng cùng URPC2020 dev split, class mapping, manifest/fingerprint và ảnh raw
  cho B0/B1/B2/B3. Không sửa val/test hoặc nhãn để cải thiện điểm.
- Giữ recipe baseline khi so full training: 640 px, 100 epochs, batch 16,
  train từ đầu, seed tương ứng, augmentation và optimizer như `configs/train.yaml`.
- Nếu cần đổi batch/resolution/recipe do tài nguyên, chạy lại các đối chứng
  liên quan đồng nhất. Screening rút ngắn có bảng riêng.
- Khóa runtime theo requirements; ghi checkpoint, code fingerprint, phiên bản,
  thời gian, GPU và VRAM. Không so peak VRAM training với VRAM inference.
- Validation dùng chọn hướng/cấu hình. Chỉ mở test sau khi khóa lựa chọn.
- Severity/clutter cần review; lưu số ảnh và số GT nhỏ trong từng nhóm.

## Chỉ số và cổng quyết định

Đo AP50–95, AP_small/AR_small, AP từng lớp, FP/ảnh, FN_small và lỗi Hard Clutter
đã review. Báo Params/FLOPs, latency/throughput với cùng runtime và peak VRAM
training với cùng batch/resolution. Đối chiếu FROC tại cùng recall khi cần.

- B2 so B0: đường truyền chi tiết có lợi ích hay chỉ thêm compute?
- B3 so B2 và đối chứng capacity: gate có tác dụng ngoài đường truyền/độ lớn mạng?
- B2/B3 so B1: đánh đổi AP_small, FP, tốc độ và VRAM có phù hợp mục tiêu không?

Nếu B3 không hơn B2, chưa giữ gate làm đóng góp. Nếu gain không lặp lại hoặc
đến từ capacity/recipe, ghi nhận giới hạn và điều chỉnh giả thuyết. Chưa cam kết
AP tăng, giảm một nửa VRAM hoặc đủ tính mới trước kết quả đối chứng.

## File và bằng chứng giữ lại

- [README.md](README.md): cách chạy train/eval/audit và review FP.
- [docs/pipeline.md](docs/pipeline.md): protocol đọc dữ liệu và metric.
- [docs/research/literature-review.md](docs/research/literature-review.md) và
  `docs/research/sources.json`: đối chiếu nghiên cứu kiến trúc/fusion liên quan.
- `runs/detect/dev-B0-s0`, `dev-B1-s0`, `dev-B0E-s0`: toàn bộ run baseline đã có.
- `reports/eval-*`, `reports/audit-dev`, báo cáo sửa dữ liệu và
  `reports/diagnostics/d3-verified`: nguồn số liệu và lịch sử nghiên cứu.

Code/notebook D3 H-A/Haar được bỏ khỏi workspace để tập trung hướng B; bản đầy
đủ có thể đọc lại ở Git commit `4c9bb7a`. `note.md` đang có chỉnh sửa riêng của
người dùng nên được giữ nguyên; tài liệu triển khai hiện hành là PLAN và README.
