# Review FP khi thử module P2 → P3

`diagnose.py new-fp` nhận hai COCO prediction JSON: `--preds-b0` là baseline,
`--preds-b1` là candidate. Có thể dùng cho B0/B1 hoặc B0/B2/B3 sau khi đã train.
Dùng cùng split, class mapping, imgsz và NMS protocol. Sidecar GT/metrics được
kiểm tra nếu có để phát hiện predictions từ dataset khác.

```bash
python diagnose.py new-fp --data configs/data_dev.yaml --split val \
  --preds-b0 reports/eval-B0-s0/predictions.json \
  --preds-b1 reports/eval-B1-s0/predictions.json \
  --groups reports/audit-dev/groups_val.json \
  --output reports/fp_review_B0_B1 --sample-count 50
```

Matching GT theo score, cùng ảnh/lớp, một-một với toàn bộ GT; mặc định confidence
0.25, IoU 0.5. FP của candidate được ghép một-một với FP baseline để tìm FP mới.
Mẫu chia đều theo các nhóm clutter hiện có; không dùng mẫu này để ước lượng tỷ
lệ nhãn thiếu toàn dataset. Dùng output mới để không ghi đè phần review đã làm.

Đầu ra gồm ảnh toàn cảnh + crop (`images/`), `fp_review_sample.csv`,
`new_fp_candidates.json` và `new_fp_summary.json`. GT xanh, FP đỏ. Điền cột
`manual_verdict` trong CSV bằng một trong:

- `clutter_noise`: nền/texture bị nhận nhầm;
- `missing_gt`: vật thể thật nhưng thiếu GT;
- `class_confusion`: nhầm lớp;
- `localization`: hộp lệch hoặc trùng vật thể đã có GT;
- `uncertain`: không đủ rõ để kết luận.

Mẫu D3 đã có: `reports/diagnostics/d3-verified/fp_review/` (50 ca, chưa điền
verdict). Kiểm tra cả nhãn nhóm; `reviewed: false` chỉ là proxy đề xuất.
Không tự suy ra nguyên nhân nhiễu nền chỉ từ việc prediction bị tính là FP.
