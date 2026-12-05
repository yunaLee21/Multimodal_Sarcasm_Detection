# Benchmark đồng nhất và phân tích độ bất định trên ViMMSD

## 1. Benchmark theo giao thức

Mỗi bảng dùng official split, train 10.805 mẫu, validation 1.413 mẫu, private test 1.504 mẫu và ba seed 42, 1, 2. Các điểm có dấu ± là trung bình và độ lệch chuẩn mẫu qua seed. Các đối chiếu thực hiện trong từng bảng vì Phase 10 chọn checkpoint theo Macro-F1 bỏ lớp `text`, còn Phase 11 dùng Macro-F1 4 lớp. Public test là tập chọn checkpoint. Private test đã được xem ở các phase trước.

### Bảng 1A. So sánh họ mô hình trên validation, Phase 10 Experiment A

Encoder đóng băng, CE, 21 run, cùng ngân sách huấn luyện theo giao thức Experiment A. Bảng trích kết quả đã lưu. Validation cũng tham gia chọn checkpoint, nên đây là bảng sàng lọc.

| Họ mô hình | Đầu vào | Macro-F1 4 lớp | Macro-F1 3 lớp | Weighted-F1 | F1 image |
|---|---|---:|---:|---:|---:|
| Text-only | Caption | 0.381 ± 0.007 | 0.507 ± 0.009 | 0.738 | 0.070 |
| Image-only | CLIP | 0.346 ± 0.008 | 0.461 ± 0.010 | 0.711 | 0.000 |
| Feature fusion | Caption + CLIP, concat + MLP | **0.399 ± 0.008** | 0.532 ± 0.010 | 0.746 | 0.146 |
| Text-enriched | Caption + OCR | 0.383 ± 0.014 | 0.511 ± 0.018 | 0.768 | 0.035 |
| Text-enriched | Caption + mô tả | 0.373 ± 0.002 | 0.497 ± 0.002 | 0.760 | 0.000 |
| Text-enriched | Caption + OCR + mô tả | 0.387 ± 0.013 | 0.515 ± 0.017 | 0.737 | 0.113 |
| Multistream | Caption + OCR + mô tả + CLIP | 0.391 ± 0.011 | 0.521 ± 0.015 | 0.760 | 0.077 |

Nguồn và CI của sáu đối chiếu đã công bố trong [Experiment A](../main/10_2_exp_a_modality_contributions.md). Thêm CLIP qua concat so với caption cho Δ Macro-F1 4 lớp **+0.019 [−0.006, +0.042]**. VLM zero-shot và các run fine-tune lịch sử có giao thức riêng, xem [so sánh VLM](../main/11_1_llm_comparison.md).

### Bảng 1B. Benchmark finalist trên private test, Phase 10 Experiment E

Cùng tiêu chí chọn checkpoint của Phase 10. B1 là CE với trọng số lớp căn nghịch tần suất. Bốn cấu hình được chọn trước khi tính điểm private test trong đợt này.

| Mô hình | Macro-F1 4 lớp | Macro-F1 3 lớp | F1 not | F1 text | F1 image | F1 multi |
|---|---:|---:|---:|---:|---:|---:|
| Caption + CE | 0.359 ± 0.021 | 0.478 | 0.644 | 0.000 | 0.000 | 0.791 |
| Caption + B1 | 0.366 ± 0.014 | 0.487 | 0.642 | 0.000 | 0.017 | 0.803 |
| Concat + CE | 0.369 ± 0.011 | 0.492 | 0.641 | 0.000 | 0.027 | 0.809 |
| Concat + B1 | 0.380 ± 0.007 | 0.507 | 0.647 | 0.000 | 0.057 | 0.817 |

Concat − caption đạt **+0.010 [−0.001, +0.022]** dưới CE và **+0.015** dưới B1, với cận dưới CI của B1 xấp xỉ 0. Nguồn [Experiment E](../main/10_6_exp_e_targeted_improvement.md). Hai cột accuracy và weighted-F1 của bảng nguồn có điểm không nhất quán với cách gọi trong các chương khác, nên bảng này dùng các cột F1 đã đối chiếu được.

### Bảng 1C. Đối chứng trên private test, Phase 11

PhoBERT và CLIP đóng băng, batch 16, tối đa 20 epoch, learning rate của head 5e-4, weight decay 0.05, dropout 0.3, patience 5. Chọn checkpoint theo Macro-F1 4 lớp trên validation, chấm bằng logits gốc. Cặp LA giữ cùng thiết lập huấn luyện và thay mô hình caption bằng cross-attention hai chiều. Hai bên được ghi ở hai commit khác nhau. Nhánh caption chạy đánh giá test bằng lệnh riêng. Cặp cross-attention giữ kiến trúc và đổi CE sang LA (τ = 1).

| Mô hình | Macro-F1 4 lớp | Macro-F1 3 lớp | Accuracy | Weighted-F1 |
|---|---:|---:|---:|---:|
| Caption-only + LA | 0.390 ± 0.006 | 0.519 ± 0.008 | 0.722 ± 0.033 | 0.736 ± 0.018 |
| Cross-attention + CE | 0.390 ± 0.023 | 0.520 ± 0.031 | 0.733 ± 0.047 | 0.733 ± 0.033 |
| Cross-attention + LA | 0.404 ± 0.013 | 0.539 ± 0.018 | 0.755 ± 0.009 | 0.758 ± 0.004 |

[Thiết lập và nguồn Phase 11](../results/p11_controlled/REPORT.md) · [Điểm từng seed và số chưa làm tròn](tables/benchmark_p11.csv)

## 2. Khoảng tin cậy và phân tích từng lớp

### Bảng 2. Chênh lệch ghép cặp trên private test

Mỗi lần bootstrap lấy lại 1.504 test ID có hoàn lại và dùng **cùng các ID** cho cả ba mô hình và ba seed. Tính metric theo từng seed, lấy trung bình chênh lệch và dùng phân vị 2,5% và 97,5% của 10.000 lần lặp. Các CI này có điều kiện trên các checkpoint đã train. Chúng đo biến thiên theo mẫu test và chưa bao gồm biến thiên khi train thêm seed. CI là khoảng riêng cho từng metric. Các đối chiếu theo lớp mang tính thăm dò và chưa hiệu chỉnh đa so sánh.

| Metric | Thêm ảnh qua cross-attention, cùng LA | Đổi CE sang LA, cùng cross-attention |
|---|---:|---:|
| Macro-F1 4 lớp | +0.015 [−0.004, +0.032] | +0.014 [+0.001, +0.028] |
| Macro-F1 3 lớp | +0.020 [−0.005, +0.043] | +0.019 [+0.001, +0.038] |
| Accuracy | +0.033 [+0.019, +0.047] | +0.022 [+0.010, +0.034] |
| Weighted-F1 | +0.022 [+0.009, +0.035] | +0.026 [+0.015, +0.037] |

Accuracy khi thêm ảnh tăng **4,72 điểm phần trăm** ở seed 42, giảm **0,93 điểm** ở seed 1 và tăng **6,05 điểm** ở seed 2. Mức tăng trung bình có CI theo mẫu dương. Hiệu ứng vẫn thay đổi theo seed.

### Bảng 3. Precision / Recall / F1 theo lớp, trung bình ba seed

| Nhãn (số mẫu) | Caption-only + LA | Cross-attention + CE | Cross-attention + LA | Δ F1 khi thêm ảnh, cùng LA [95% CI] |
|---|---:|---:|---:|---:|
| not (458) | 0.644 / 0.673 / 0.658 | 0.600 / 0.697 / 0.640 | 0.703 / 0.617 / 0.654 | −0.004 [−0.028, +0.019] |
| text (7) | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 | 0.000, bootstrap suy biến |
| image (40) | 0.081 / 0.150 / 0.097 | 0.123 / 0.117 / 0.114 | 0.101 / 0.183 / 0.126 | +0.029 [−0.038, +0.089] |
| multi (999) | 0.838 / 0.772 / 0.803 | 0.839 / 0.779 / 0.805 | 0.830 / 0.846 / 0.837 | +0.034 [+0.023, +0.045] |

- **multi.** Thêm ảnh làm recall tăng **0.074 [+0.058, +0.090]**. F1 tăng ở cả ba seed. Gộp qua ba seed, mô hình có ảnh dự đoán đúng thêm **221** lượt ở lớp này. Đây là nguồn đóng góp lớn nhất vào mức tăng accuracy.
- **not.** Precision tăng **0.059 [+0.032, +0.086]**, recall giảm **0.056 [−0.085, −0.027]**. Mô hình đưa ra ít dự đoán `not` hơn, và phần dự đoán `not` còn lại chính xác hơn.
- **image.** Số dự đoán đúng trên 40 mẫu, theo thứ tự seed 42, 1, 2, là **8 / 3 / 7** cho caption-only và **11 / 8 / 3** cho cross-attention + LA. Chênh lệch F1 đổi dấu ở seed 2. Lớp này chưa có bằng chứng rõ về cải thiện.
- **text.** Cả chín run có 0 dự đoán đúng trên 7 mẫu. Việc tái lấy mẫu từ tập này luôn trả chênh lệch bằng 0, nên khoảng suy biến phản ánh dữ liệu quan sát được.

[CI đầy đủ cho mọi cặp, metric và lớp](tables/benchmark_p11_paired_ci.csv) · [Precision, recall, F1, SD và số mẫu đúng theo seed](tables/benchmark_p11_per_class.csv) · [Ma trận nhầm lẫn từng run](tables/benchmark_p11_confusion.csv)

### Tái lập

Từ thư mục gốc chạy `python3 scripts/analysis/p11/build_benchmark_intervals.py`. Script dùng NumPy, đọc ba prediction từ gói caption-only và sáu CSV cross-attention trong `results/`, kiểm tra ID, nhãn và support rồi dựng lại bốn CSV Phase 11. Phase 10 dùng số liệu từ báo cáo đã lưu vì workspace hiện thiếu prediction của các finalist Phase 10.
