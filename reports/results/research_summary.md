# Khi nào ảnh giúp phát hiện châm biếm tiếng Việt? Tổng hợp A–Z trên ViMMSD

## Mục lục

1. [Câu hỏi, dữ liệu và cách đọc kết quả](#1-câu-hỏi-nghiên-cứu-dữ-liệu-và-cách-đọc-kết-quả)
2. [Bản đồ thí nghiệm và các nhánh phụ](#2-bản-đồ-các-nhánh-thí-nghiệm-đã-chạy)
3. [Benchmark theo giao thức](#3-benchmark-theo-giao-thức)
4. [Đối chứng Phase 11, CI và từng lớp](#4-đối-chứng-phase-11-khoảng-tin-cậy-và-kết-quả-từng-lớp)
5. [Đổi ảnh, che ảnh và tuning τ](#5-thí-nghiệm-đổi-ảnh-che-ảnh-và-tuning-τ)
6. [Human audit 40 mẫu, hai AI và phân tích strict](#6-human-audit-40-mẫu-và-hai-lượt-ai)
7. [Định vị paper và giới hạn](#7-định-vị-paper-và-giới-hạn-của-bằng-chứng)

[Sổ từng run](#phụ-lục-a-kết-quả-lịch-sử-và-sổ-từng-run) · [CSV Phase 11 dạng bảng](#phụ-lục-b-kết-quả-chi-tiết-có-thể-tái-lập) · [Bảng chi tiết theo thí nghiệm](#phụ-lục-c-bảng-chi-tiết-theo-thí-nghiệm)

## Kết quả chính

**Macro-F1 bốn lớp là chỉ số chính** vì các nhãn mất cân bằng. **Điểm private test cao nhất tìm được trong các lượt Kaggle đã lưu là 0,4288 (0,428806), ở seed 42 sau hiệu chỉnh theo lớp.** Thiết lập Phase 11 Kaggle gốc dùng PhoBERT-base và CLIP ViT-B/32 đóng băng, cross-attention hai chiều (1 tầng, 8 head, hidden size 512) và Logit Adjustment (LA, τ = 1). Checkpoint epoch 6 được chọn theo Macro-F1 bốn lớp trên validation. Trên private test gồm 1.504 mẫu, điểm tăng từ **0,423650** lên **0,428806** sau khi nhân xác suất từng lớp với hệ số học trên validation của seed 42 (**1,000000 / 0,941013 / 0,682907 / 1,133100** theo thứ tự `not`, `text`, `image`, `multi`). Áp cùng bộ hệ số cho cả ba seed cho trung bình **0,412621**. [Bảng hiệu chỉnh theo seed](../paper_srw/tables/p11_kaggle_original_calibration.csv)

**Điểm trung bình ba seed cao nhất trên private test là 0,4193 ± 0,0107 trước hiệu chỉnh**, từ cross-attention + Logit Adjustment (LA) trong đợt Kaggle gốc, tính lại từ dự đoán đã lưu của ba seed. Chênh lệch so với bản chạy đối chứng (0,404) chủ yếu đến từ lớp `text`, có 7 mẫu. Các cấu hình Kaggle gốc khác nhau ở nhiều siêu tham số, nên điểm 0,419 được báo cáo như kết quả của cấu hình đó. [Kiểm tra run gốc](phase11_la_controlled.md#1-audit-of-the-original-phase-11-runs)

**Lợi ích của ảnh trên Macro-F1 còn bất định.** Trong đối chứng cùng LA, cross-attention có ảnh đạt **0,404** và caption-only đạt **0,390**. Chênh lệch tính trước khi làm tròn là **+0,015**, với CI 95% **[−0,004, +0,032]**. F1 lớp `multi` tăng **0,034** ở mức trung bình và tăng ở cả ba seed. F1 lớp `image` còn bất định và F1 lớp `text` bằng 0 ở cả hai mô hình đối chứng. Accuracy là chỉ số phụ, tăng từ 0,722 lên 0,755, phần lớn nhờ lớp `multi`. [Đối chứng Phase 11](p11_controlled/REPORT.md)

Khi giữ nguyên caption và đổi ảnh ngẫu nhiên, **15,9%** dự đoán của cross-attention + LA thay đổi, so với **0%** ở caption-only. Kết quả này đo độ nhạy của dự đoán với ảnh. Trong audit thăm dò, trên 11 mẫu hai người cùng xác định cần ảnh, cross-attention + LA nhận ra mỉa mai **30/33** lượt theo đánh giá nhị phân của người chấm, so với **17/33** ở caption-only + LA. Cả hai đạt **15/33** khi chấm theo bốn nhãn benchmark. Kết quả audit giới hạn trong tập mẫu được chọn có chủ đích.

**Cân bằng lại phía classifier không giúp lớp hiếm.** Huấn luyện lại riêng head bằng lấy mẫu cân bằng lớp (cRT) trên biểu diễn đóng băng của cross-attention không tăng Macro-F1. Trên OOF ba fold, cRT − CE là **−0,002 [−0,006, +0,003]** và cRT − LA là **−0,004 [−0,010, +0,002]**. Probe tuyến tính xếp hạng `text` gần mức ngẫu nhiên trên cả biểu diễn CE và LA (AP **0,009** so với tỷ lệ 0,007). Trên private test, CE hơn LA **+0,009 [−0,009, +0,026]** và F1 `text` bằng 0 ở cả sáu run. Ở đợt trước đó, thêm class weight vào LA làm giảm Macro-F1 OOF **−0,057 [−0,071, −0,044]**, còn LA + class weight + cRT hơn LA **+0,007 [−0,036, +0,044]** trên private test. [Mục 5.4](#54-thêm-class-weight-vào-la-rồi-crt-p13) · [Mục 5.5](#55-cân-bằng-lại-phía-classifier-crt-p14)

## 1. Câu hỏi nghiên cứu, dữ liệu và cách đọc kết quả

1. **RQ1 — So sánh mô hình.** Các họ mô hình caption-only, image-only, text trích từ ảnh và fusion hoạt động ra sao trong cùng giao thức?
2. **RQ2 — Lợi ích của ảnh.** Khi giữ cùng cách xử lý mất cân bằng, thêm nhánh ảnh thay đổi Macro-F1 bốn lớp và F1 từng lớp thế nào? Accuracy được báo cáo bổ sung.
3. **RQ3 — Mức phụ thuộc vào ảnh.** Giữ nguyên caption và thay ảnh làm dự đoán thay đổi ra sao? Audit pilot cho biết gì về các ca người chấm thấy cần ảnh?

| Split chính thức | Số mẫu | not | text | image | multi |
|---|---:|---:|---:|---:|---:|
| Train | 10.805 | 6.062 | 77 | 442 | 4.224 |
| Public test, dùng làm validation | 1.413 | 442 | 1 | 28 | 942 |
| Private test | 1.504 | 458 | 7 | 40 | 999 |

`not` là không mỉa mai. `text`, `image` và `multi` là mỉa mai từ chữ, ảnh hoặc cả hai. Các kiểm tra cấu trúc xác nhận 13.722 ảnh đọc được. EDA ghi nhận caption lặp và dấu hiệu nguồn. Tỷ lệ `multi` tăng từ 39,1% ở train lên 66,4% ở private test, còn `text` rất hiếm. Caption qua chuẩn hóa tiếng Việt, emoji và tách từ VnCoreNLP. Ảnh chuyển RGB, pad rồi resize 224 × 224 khi dùng thiết lập pad. Pipeline ảnh thành văn bản dùng PaddleOCR phát hiện vùng chữ, VietOCR nhận dạng và Vintern-1B sinh mô tả. OCR và mô tả được cache cho toàn bộ ảnh. [EDA](../main/2_1_eda.md) · [Tiền xử lý chữ](../main/2_2_text_preprocessing.md) · [Tiền xử lý ảnh](../main/2_3_image_preprocessing.md)

Macro-F1 lấy F1 trung bình với trọng số bằng nhau giữa các lớp. Macro-F1 3 lớp bỏ `text` khi lấy trung bình. Accuracy đo tỷ lệ đúng, Weighted-F1 lấy trọng số theo support. OOF ghép dự đoán trên phần giữ riêng của mỗi fold. SD qua seed và CI bootstrap qua mẫu test đo hai nguồn biến thiên khác nhau. Các đợt dùng public test để chọn checkpoint phải ghi rõ. Private test đã được xem ở các phase trước. [Giao thức](../plan/protocol.md)

## 2. Bản đồ các nhánh thí nghiệm đã chạy

| Nhánh | Thí nghiệm và kết quả |
|---|---|
| **Caption-only** | PhoBERT fine-tune đạt private-test macro-F1 **0,386 ± 0,009**. Trong đợt Kaggle, PhoBERT đóng băng đạt **0,365 ± 0,006**, bản thêm class weight đạt **0,381 ± 0,010**. [Báo cáo caption-only](../main/3_1_text_only_caption.md) |
| **Caption + text từ ảnh** | Đã thử OCR, mô tả ảnh và cả hai. Các cấu hình đa luồng với encoder đóng băng đạt **0,377–0,382** trên private test. Bản fine-tune ba luồng đạt **0,3893** ở một seed. Thí nghiệm Phase 10 chưa xác lập mức cải thiện ổn định nhờ OCR hoặc mô tả trong các cấu hình đã thử. [Báo cáo text nhiều luồng](../main/3_2_text_only_mix.md) · [Experiment A](../main/10_2_exp_a_modality_contributions.md) |
| **Image-only** | CLIP đóng băng + MLP đạt **0,370 ± 0,011**, CLIP fine-tune đạt **0,346 ± 0,009** và ViT fine-tune đạt **0,3313** ở một seed. Vintern zero-shot đạt **0,0453** trong cấu hình ảnh và **0,0151** khi thêm OCR/mô tả theo báo cáo. [Báo cáo image-only](../main/3_3_image_only.md) |
| **Concat fusion** | Phase 4 chạy **11 cấu hình × 3 seed**, gồm các baseline, concat PhoBERT + CLIP, mở block cuối, regularization và class weight. Concat đóng băng đạt **0,380 ± 0,033**. Concat regularized + class weight đạt **0,402 ± 0,015** trong giao thức Phase 4. [Báo cáo concat](../main/4_1_fusion_concat.md) |
| **Cross-attention dùng CE** | So sánh text → ảnh, ảnh → text và hai chiều. Macro-F1 private test lần lượt khoảng **0,372**, **0,367** và **0,380**. Bản hai chiều ngang concat CE về macro-F1 trung bình và đạt accuracy **0,778 so với 0,736**. F1 `image` của bản hai chiều bằng 0. [Báo cáo cross-attention](../main/5_1_cross_attention.md) |
| **CoT và VLM teacher** | Đã chạy baseline head phẳng, phân cấp mềm và cascade, cùng các pilot Gemini Pro, Gemini Flash Lite, Qwen2.5-VL và Qwen3-VL. Baseline phẳng tốt nhất đạt **0,391 ± 0,011** trên validation. Flash Lite v8 đạt **0,339** trên validation. Đã thử sinh giải thích khi cung cấp nhãn trên 100 mẫu. Nhóm dừng trước khi sinh rationale toàn tập và train student distillation do chất lượng giải thích và bất đồng nhãn. [Báo cáo teacher và baseline](../main/6_2_baseline_and_teacher.md) · [So sánh LLM](../main/11_1_llm_comparison.md) |
| **kNN, stacking và hiệu chỉnh prior** | Đã thử retrieval bằng kNN, trung bình xác suất, stacking và hiệu chỉnh prior lúc suy luận. Stacking đạt macro-F1 ba lớp **0,503** trên validation, so với **0,507** của mô hình đa phương thức trong cùng bảng. Hiệu chỉnh prior giảm khoảng **2–4 điểm macro-F1** trong nhánh baseline CoT. [Các thí nghiệm phụ](../main/6_2_baseline_and_teacher.md#4-các-hướng-phụ-đã-chạy) |
| **Lọc nhiễu** | Chạy **2 backbone × 3 phiên bản train × 3 seed**. Bản gốc, lọc cơ bản và lọc thêm mẫu nghi sai nhãn cho kết quả caption-only **0,386 / 0,376 / 0,380** và image-only **0,346 / 0,342 / 0,351** trên private test. Lợi ích chưa ổn định qua backbone và seed. [Báo cáo lọc nhiễu](../main/7_2_noise_filtering_results.md) |
| **Imbalance cơ bản** | Đã thử CE, class weight căn nghịch tần suất (B1), oversampling (B2), focal loss (B3), back-translation và back-translation + class weight. Kaggle validation một seed cho B1 **0,4141** và B2 **0,4151**. Trên dự đoán ngoài fold của ba fold theo nhóm, macro-F1 là **0,389** cho B1, **0,385** cho B2, **0,381** cho CE và **0,371** cho focal. B1 được chọn vào benchmark finalist. Back-translation chưa qua người duyệt cho kết quả thấp hơn đối chứng tương ứng trên validation. [Báo cáo imbalance](../main/8_1_imbalance.md) · [Experiment C](../main/10_4_exp_c_imbalance_augmentation.md) |
| **Can thiệp đầu vào và shortcut** | Đã thay pixel, OCR và mô tả, sửa caption khi suy luận, và train lại sau khi bỏ thẻ nguồn. Thay pixel làm concat đổi khoảng **20% dự đoán** trong Experiment B. Bỏ thẻ nguồn khi train lại làm giảm điểm validation trung bình ở caption và concat, với khoảng tin cậy chứa 0. Đã vẽ attention text → ảnh và chạy Integrated Gradients cho caption trên các mẫu định tính. [Experiment B](../main/10_3_exp_b_input_dependence.md) · [Experiment D](../main/10_5_exp_d_source_surface_cues.md) · [Shortcut](../main/9_1_shortcut_learning.md) · [Diễn giải](../main/9_2_interpretability.md) |
| **Benchmark finalist Phase 10** | Sau sàng lọc đầu vào và imbalance, bốn finalist đạt private-test macro-F1 **0,359** (caption CE), **0,366** (caption + B1), **0,369** (concat CE) và **0,380** (concat + B1). Chênh lệch giữa các finalist chưa đạt ngưỡng bằng chứng đã chốt. Phase 10 ghi nhận **60 lượt train**, bao gồm các thí nghiệm A–E. [Giao thức](../main/10_1_empirical_plan.md) · [Experiment E](../main/10_6_exp_e_targeted_improvement.md) |
| **Cross-attention + imbalance, đợt Kaggle** | Macro-F1 private test qua ba seed: **0,373** cho CE, **0,419** cho LA và **0,368** cho Manifold Mixup. Đã khôi phục output gốc và tính lại khớp từng số. Config đã resolve cho thấy CE khác LA ở lr, weight decay, dropout, patience và loss; CE chọn checkpoint ở epoch 1–2. So với CE gốc, LA tăng Macro-F1 **+0,047** nhưng giảm accuracy **−0,031 [−0,043, −0,018]**. Phần LA gốc hơn bản chạy lại (0,419 so với 0,404) đến từ lớp `text`; Macro-F1 3 lớp của hai bản gần nhau (0,535 / 0,539). Hiệu chỉnh theo lớp **0,4236 → 0,4288** học α trên validation cho riêng seed 42; áp cùng α cho seed 2 làm giảm **0,4071 → 0,3818**. [Kiểm tra run gốc Phase 11](phase11_la_controlled.md#1-audit-of-the-original-phase-11-runs) · [Output gốc](../../results/p11_kaggle_original/) |
| **Class weight + LA, rồi cRT (P13)** | Cùng kiến trúc, giai đoạn 1 chọn checkpoint trên public test như Phase 11. OOF Macro-F1 ba fold theo nhóm: LA **0,365**, LA + cRT **0,368**, LA + class weight **0,308**, LA + class weight + cRT **0,377**. Class weight làm hại khi đã dùng LA (**−0,057 [−0,071, −0,044]**). cRT tăng Macro-F1 chủ yếu qua lớp `image`. Trên private test, D − A = **+0,007 [−0,036, +0,044]**, chiều chênh lệch phụ thuộc seed. [Mục 5.4](#54-thêm-class-weight-vào-la-rồi-crt-p13) · [Báo cáo P13](p13_la_cw_crt/REPORT.md) |
| **cRT trên biểu diễn CE và LA (P14)** | Kiến trúc cross-attention của đối chứng Phase 11, 20 epoch cố định, giữ checkpoint cuối, không dùng public test để chọn. Bốn nhánh: LA (A), LA + cRT (B), CE (E), CE + cRT (F). OOF Macro-F1 ba fold theo nhóm: **0,350 / 0,346 / 0,359 / 0,357**. cRT không tăng Macro-F1 trên biểu diễn nào và làm giảm AP của `image`. E được chọn theo quy tắc đã đăng ký trước; trên private test, E − A = **+0,009 [−0,009, +0,026]**, F1 `text` bằng 0 ở cả sáu run. [Mục 5.5](#55-cân-bằng-lại-phía-classifier-crt-p14) · [Báo cáo P14](p14_ce_crt/REPORT.md) |

### Thiết kế và kết quả của các nhánh phụ

- **Kiến trúc baseline.** PhoBERT đọc caption. CLIP hoặc ViT xem ảnh. Concat + MLP ghép các vector rồi phân loại. Cross-attention cho biểu diễn của nguồn này truy vấn nguồn kia. Nhánh đơn phương thức, OCR/mô tả và fusion được thử trước khi chốt các cặp đối chứng. Phase 4 có 33 run (11 cấu hình × 3 seed), bảng đầy đủ ở phụ lục. [Kiến trúc concat](../main/4_1_fusion_concat.md) · [Kiến trúc cross-attention](../main/5_1_cross_attention.md)
- **Baseline cho CoT.** Thử phân loại thẳng bốn lớp, phân cấp mềm và cascade. Trên validation, hai bản phẳng đạt **0,391 / 0,389**, hai bản phân cấp **0,379 / 0,384**, cascade **0,380**. Hiệu chỉnh prior ở lúc suy luận đưa bản phẳng tốt nhất từ **0,391 xuống 0,373**. LA ở Phase 11 thay loss lúc huấn luyện. [Bảng baseline và prior](experiment_report.md)
- **Teacher và VLM.** Trên pilot cân bằng, Gemini Pro v5 đạt Macro-F1 **0,480**, Flash Lite v6 bỏ mô tả **0,474**, Qwen2.5-VL v1–v5 **0,160–0,190**. Trên natural-dev, Flash Lite v7 **0,346**, Qwen3-VL **0,231**. Trên validation, Flash Lite v6 **0,286**, v8 **0,339**. Vintern zero-shot trên private test đạt **0,0453** khi chỉ dùng ảnh và **0,0151** khi có OCR/mô tả. Trong thử nghiệm cung cấp nhãn cho Qwen3-VL rồi yêu cầu giải thích, **98/100** câu trả lời đọc được và **92/100** nhắc lại đúng nhãn; đọc tay cho thấy nhận nhầm ảnh, bỏ sót chơi chữ và bịa lý do. Nhánh dừng ở pilot trước khi train student. [Bảng prompt và split đánh giá](../main/11_1_llm_comparison.md) · [Chi tiết thử teacher và sinh giải thích](experiment_report.md)
- **kNN và stacking.** kNN dùng nhãn của các bài train gần nhất để bổ sung dự đoán; mức tăng khi dò trực tiếp trên validation biến mất khi chọn tham số ngoài phần đang chấm. Stacking học cách gộp xác suất mô hình chữ, ảnh và đa phương thức. Trên validation seed 42, Macro-F1 3 lớp của trung bình xác suất khoảng **0,500** và stacking kiểm định chéo **0,503**, so với **0,507** của mô hình đa phương thức riêng. [Kết quả kNN và stacking](experiment_report.md)
- **Lọc dữ liệu train.** So sánh train gốc (10.805), lọc cơ bản (10.780) và lọc thêm 540 mẫu nghi sai nhãn. Qua ba seed, caption-only đạt **0,386 ± 0,009 / 0,376 ± 0,015 / 0,380 ± 0,005**, image-only **0,346 ± 0,009 / 0,342 ± 0,020 / 0,351 ± 0,005** trên private test. [Kết quả từng seed](../main/7_2_noise_filtering_results.md)
- **Imbalance Kaggle và Phase 10 C.** CE là mốc. B1 tăng trọng số lớp hiếm, B2 lấy mẫu lớp hiếm thường xuyên hơn, B3 focal loss ưu tiên mẫu khó, B4 back-translation, B5 kết hợp B4 và B1. Kaggle validation seed 42 lần lượt cho **0,3969 / 0,4141 / 0,4151 / 0,3654 / 0,3702 / 0,3915**. Screening Phase 10 trên ba fold theo nhóm cho B0–B3 **0,381 / 0,389 / 0,385 / 0,371**. Nhóm đưa B1 vào benchmark cuối. B4/B5 của Phase 10 đã tạo dữ liệu và dừng trước khi train. [Screening Kaggle](../main/8_1_imbalance.md) · [Experiment C](../main/10_4_exp_c_imbalance_augmentation.md)
- **Experiment B và chẩn đoán D1.** Thay từng nguồn lúc suy luận để đo tỷ lệ đổi dự đoán. Concat đổi **19,9%** khi thay pixel. Bản nhiều luồng đổi **9,0% / 9,6% / 6,8%** khi thay riêng pixel/OCR/mô tả và **18,3%** khi thay cả ba. Concat + B1 đổi khoảng **22%**. D1 thay cả ba ở baseline phẳng, đổi **18,9%** dự đoán và làm Macro-F1 3 lớp trên validation giảm **0,521 → 0,476**. Nhóm cũng xem attention map và Integrated Gradients để minh họa token/vùng ảnh được mô hình chú ý. [Experiment B](../main/10_3_exp_b_input_dependence.md) · [D1](experiment_report.md) · [Diễn giải](../main/9_2_interpretability.md)
- **Experiment D.** Xóa thẻ nguồn, hashtag, chữ ký, emoji và dấu câu lặp. Bỏ thẻ nguồn khi dự đoán làm đổi **19–26%** dự đoán trên 193 caption bị sửa. Bỏ emoji và dấu câu lặp làm Macro-F1 toàn validation giảm **0,017–0,035**. Huấn luyện lại không thẻ cho chênh **−0,008** ở caption và **−0,014** ở concat, với CI chứa 0. OCR vẫn có thể chứa dấu hiệu nguồn. [Experiment D](../main/10_5_exp_d_source_surface_cues.md)
- **Experiment E.** Chuyển B1 sang caption-only và multistream. Trên validation, chênh Macro-F1 lần lượt **+0,031 [0,008; 0,056]** và **+0,009 [−0,016; 0,032]**. Chọn bốn finalist cho private test. Chương trình Phase 10 ghi 60 lượt huấn luyện. [Experiment E](../main/10_6_exp_e_targeted_improvement.md)
- **Phase 11 Kaggle lịch sử.** CE **0,373**, LA **0,419**, Manifold Mixup **0,368** trên private test qua ba seed, đã tính lại từ prediction gốc. Mixup nội suy biểu diễn của các mẫu trong lúc train. Config gốc xác nhận CE còn khác LA ở learning rate, weight decay, dropout và patience, nên +0,047 không phải đối chứng một yếu tố. Khi cùng thiết lập, mức tăng còn **+0,014**. LA gốc dự đoán `text` 41 / 105 / 28 lần và đúng 3 / 5 / 0 trên 7 mẫu; một phần tư F1 `text` trung bình (0,071) bằng khoảng +0,018, đủ giải thích chênh lệch 0,419 so với 0,404. Hiệu chỉnh theo lớp chỉ tăng ở seed 42 và không chuyển sang seed khác. [Kiểm tra run lịch sử](phase11_la_controlled.md#11-what-the-recovered-predictions-show) · [Bảng CI](../paper_srw/tables/p11_kaggle_original_paired_ci.csv) · [Bảng calibration](../paper_srw/tables/p11_kaggle_original_calibration.csv)

## 3. Benchmark theo giao thức


Mỗi bảng dùng official split, train 10.805 mẫu, validation 1.413 mẫu, private test 1.504 mẫu và ba seed 42, 1, 2. Các điểm có dấu ± là trung bình và độ lệch chuẩn mẫu qua seed. Các đối chiếu thực hiện trong từng bảng vì Phase 10 chọn checkpoint theo Macro-F1 bỏ lớp `text`, còn Phase 11 dùng Macro-F1 4 lớp. Public test là tập chọn checkpoint. Private test đã được xem ở các phase trước.

### Bảng 1A. So sánh họ mô hình trên validation, Phase 10 Experiment A

Encoder đóng băng, CE, sampler ngẫu nhiên, 21 run. Ngân sách theo Experiment A gồm batch 16, learning rate của head 1e-3, tối đa 20 epoch, patience 3 và warmup 10%. Bảng trích kết quả đã lưu. Validation cũng tham gia chọn checkpoint, nên đây là bảng sàng lọc.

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

Concat − caption đạt **+0.010 [−0.001, +0.022]** dưới CE và **+0.015** dưới B1, với cận dưới CI của B1 xấp xỉ 0. Nguồn [Experiment E](../main/10_6_exp_e_targeted_improvement.md). Bảng này trình bày các chỉ số F1 có thể đối chiếu giữa báo cáo finalist và báo cáo từng lớp.

### Bảng 1C. Đối chứng trên private test, Phase 11

PhoBERT và CLIP đóng băng, batch 16, tối đa 20 epoch, learning rate của head 5e-4, weight decay 0.05, dropout 0.3, patience 5. Chọn checkpoint theo Macro-F1 4 lớp trên validation, chấm bằng logits gốc. Cặp LA giữ cùng thiết lập huấn luyện và thay mô hình caption bằng cross-attention hai chiều. Hai bên được ghi ở hai commit khác nhau. Nhánh caption chạy đánh giá test bằng lệnh riêng. Cặp cross-attention giữ kiến trúc và đổi CE sang LA (τ = 1).

| Mô hình | Macro-F1 4 lớp | Macro-F1 3 lớp | Accuracy | Weighted-F1 |
|---|---:|---:|---:|---:|
| Caption-only + LA | 0.390 ± 0.006 | 0.519 ± 0.008 | 0.722 ± 0.033 | 0.736 ± 0.018 |
| Cross-attention + CE | 0.390 ± 0.023 | 0.520 ± 0.031 | 0.733 ± 0.047 | 0.733 ± 0.033 |
| Cross-attention + LA | 0.404 ± 0.013 | 0.539 ± 0.018 | 0.755 ± 0.009 | 0.758 ± 0.004 |

[Thiết lập và nguồn Phase 11](p11_controlled/REPORT.md) · [Điểm từng seed và số chưa làm tròn](../paper_srw/tables/benchmark_p11.csv)

## 4. Đối chứng Phase 11, khoảng tin cậy và kết quả từng lớp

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

[CI đầy đủ cho mọi cặp, metric và lớp](../paper_srw/tables/benchmark_p11_paired_ci.csv) · [Precision, recall, F1, SD và số mẫu đúng theo seed](../paper_srw/tables/benchmark_p11_per_class.csv) · [Ma trận nhầm lẫn từng run](../paper_srw/tables/benchmark_p11_confusion.csv)

### Tái lập

Từ thư mục gốc chạy `python3 scripts/analysis/p11/build_benchmark_intervals.py`. Script dùng NumPy, đọc ba prediction từ gói caption-only và sáu CSV cross-attention trong `results/`, kiểm tra ID, nhãn và support rồi dựng lại bốn CSV Phase 11. Phase 10 dùng số liệu từ báo cáo đã lưu vì workspace hiện thiếu prediction của các finalist Phase 10.

### Đối chiếu lỗi theo ID và theo seed

CE và LA được đối chiếu trên cùng test ID. Gộp ba seed, LA sửa đúng 413 lượt và làm sai thêm 313 lượt so với CE. Thay đổi ròng là +202 ở `multi`, −110 ở `not`, +8 ở `image` và 0 ở `text`. Có 520 ID đổi trạng thái đúng/sai ở ít nhất một seed. Group bootstrap của chênh Macro-F1 CE–LA nối theo caption chuẩn hóa trùng hoặc ảnh trùng byte và cho CI khoảng [+0,000, +0,028] trong báo cáo gốc. [Đối chứng và group bootstrap](p11_controlled/REPORT.md) · [ID đổi đúng/sai](phase11_la_error_flips.csv)

Bảng dưới liệt kê các run đối chứng có số epoch chọn và điểm validation. Ba run caption + LA có validation theo thứ tự seed 42 / 1 / 2 là 0,3958 / 0,3862 / 0,3926 và private test 0,3838 / 0,3956 / 0,3892. [Caption-only và cross-attention theo seed](p11_controlled/caption_vs_xattn_per_seed.csv)

| Arm | Seed | Selected epoch / run | Val macro-F1 | Macro-F1 (4) | Macro-F1 (3) | Accuracy | Weighted F1 |
|---|---|---|---|---|---|---|---|
| CE | 42 | 13 / 18 | 0.4026 | 0.3748 | 0.4997 | 0.6882 | 0.7014 |
| CE | 1 | 3 / 8 | 0.3724 | 0.3784 | 0.5045 | 0.7812 | 0.7663 |
| CE | 2 | 14 / 19 | 0.4004 | 0.4167 | 0.5556 | 0.7287 | 0.7305 |
| LA | 42 | 4 / 9 | 0.3908 | 0.4141 | 0.5521 | 0.7487 | 0.7578 |
| LA | 1 | 6 / 11 | 0.3815 | 0.4096 | 0.5462 | 0.7507 | 0.7620 |
| LA | 2 | 2 / 7 | 0.4042 | 0.3890 | 0.5187 | 0.7653 | 0.7551 |

## 5. Thí nghiệm đổi ảnh, che ảnh và tuning τ

### 5.1. Đổi ảnh trên private test

Giữ caption và checkpoint, thay đầu ra CLIP đóng băng. Với mỗi seed mô hình, tạo năm hoán vị mỗi kiểu ngẫu nhiên, cùng nhãn hoặc khác nhãn. Ngẫu nhiên và cùng nhãn tránh tự ghép. Che ảnh bằng đầu ra CLIP trung bình của train hoặc ảnh xám. Chạy trên chín checkpoint. Khi dùng ảnh gốc, 9/9 checkpoint tái tạo dự đoán đã lưu với 0 ID sai khác. Caption-only có 0 flip trong 16 điều kiện. Flip rate là tỷ lệ dự đoán đổi so với ảnh gốc, và Δp(gold) là thay đổi xác suất trung bình của nhãn gốc. CI theo test ID có điều kiện trên checkpoint và lượt đổi ảnh đã chạy. [Báo cáo thí nghiệm](ws_a_image_dependence.md)

| Arm | Condition | Flip rate [95% CI] | Δp(gold) [95% CI] | Macro-F1 (4) orig → cond | Accuracy orig → cond | # predicted sarcastic, orig → cond |
|---|---|---|---|---|---|---|
| X-attn + LA | random swap | 0.159 [0.149, 0.169] | −0.033 [−0.038, −0.028] | 0.404 → 0.370 | 0.755 → 0.720 | 1098 → 1132 |
| | same-label swap | 0.143 [0.132, 0.153] | +0.001 [−0.004, +0.006] | 0.404 → 0.412 | 0.755 → 0.773 | 1098 → 1106 |
| | diff-label swap | 0.180 [0.169, 0.191] | −0.061 [−0.066, −0.056] | 0.404 → 0.344 | 0.755 → 0.677 | 1098 → 1093 |
| | mean mask | 0.355 [0.341, 0.369] | −0.071 [−0.080, −0.062] | 0.404 → 0.290 | 0.755 → 0.572 | 1098 → 632 |
| | grey mask | 0.319 [0.304, 0.335] | −0.073 [−0.082, −0.063] | 0.404 → 0.313 | 0.755 → 0.609 | 1098 → 651 |
| X-attn + CE | random swap | 0.168 [0.159, 0.176] | −0.029 [−0.035, −0.023] | 0.390 → 0.363 | 0.733 → 0.702 | 963 → 955 |
| | same-label swap | 0.160 [0.151, 0.169] | +0.003 [−0.003, +0.009] | 0.390 → 0.393 | 0.733 → 0.741 | 963 → 958 |
| | diff-label swap | 0.194 [0.185, 0.203] | −0.064 [−0.070, −0.057] | 0.390 → 0.342 | 0.733 → 0.657 | 963 → 900 |
| | mean mask | 0.177 [0.165, 0.189] | −0.038 [−0.046, −0.030] | 0.390 → 0.345 | 0.733 → 0.685 | 963 → 766 |
| | grey mask | 0.155 [0.144, 0.166] | −0.002 [−0.010, +0.006] | 0.390 → 0.348 | 0.733 → 0.705 | 963 → 871 |
| Caption-only + LA | all 16 | 0.000 | 0.000 | 0.384–0.396 (unchanged) | unchanged | unchanged |

| Arm | Random swap | Mean mask |
|---|---|---|
| X-attn + LA | 0.177 / 0.159 / 0.140 | 0.367 / **0.625** / 0.073 |
| X-attn + CE | 0.205 / 0.070 / 0.228 | 0.199 / 0.078 / 0.253 |

Ở Cross-attention + LA, flip dưới đổi ngẫu nhiên theo seed là **17,7% / 15,9% / 14,0%**, còn che bằng trung bình là **36,7% / 62,5% / 7,3%**. Đổi ảnh chủ yếu làm đổi quyết định có mỉa mai hay không. Đổi giữa các loại mỉa mai hiếm hơn trong bảng hướng flip. Ảnh cùng nhãn giữ hoặc nhích điểm trung bình trong thiết lập đã chạy. [Bảng hướng flip](ws_a_image_dependence.md#flip-direction-by-gold-class-figure-1)

### 5.2. Kiểm tra out-of-fold trên train

Ba checkpoint LA τ = 1,0, seed 42. Mỗi checkpoint học trên hai fold, đánh giá và đổi ảnh trong fold giữ lại. Điều kiện ảnh gốc tái tạo prediction validation của cả ba fold. Ảnh trung bình sử dụng cả train gồm fold đang giữ lại, nên đánh giá mask OOF có hạn chế này. Kết quả đổi ảnh lặp lại thứ tự khác nhãn > ngẫu nhiên > cùng nhãn về flip rate và độ giảm xác suất nhãn gốc. [Thiết lập OOF](ws_a_image_dependence.md)

| Condition | Flip rate [95% CI] | Δp(gold) | Macro-F1 (4) orig → cond | Flip rate by gold: not / text / image / multi |
|---|---|---|---|---|
| random swap | 0.205 [0.199, 0.211] | −0.028 | 0.380 → 0.354 | 0.186 / 0.236 / 0.265 / 0.225 |
| same-label swap | 0.191 [0.185, 0.196] | −0.005 | 0.380 → 0.385 | 0.175 / 0.216 / 0.216 / 0.209 |
| diff-label swap | 0.217 [0.212, 0.223] | −0.051 | 0.380 → 0.334 | 0.200 / 0.210 / 0.256 / 0.238 |
| mean mask | 0.228 [0.220, 0.236] | +0.007 | 0.380 → 0.356 | 0.173 / 0.195 / 0.310 / 0.299 |
| grey mask | 0.209 [0.201, 0.217] | +0.019 | 0.380 → 0.348 | 0.161 / 0.208 / 0.303 / 0.266 |

### 5.3. Sàng lọc và đánh giá cuối τ

Sàng lọc bốn giá trị trên ba group fold, seed 42, tổng 12 run. `nan` ở private test của screening là đúng giao thức. Sau đó chạy τ = 0,75 và 1,00 trên ba seed mỗi bên, tổng 6 run đánh giá cuối. OOF chấm trên prediction ghép từ ba fold. τ = 0,75 đứng đầu OOF nhưng private test cho Δ Macro-F1 4 lớp **−0,006 [−0,022, +0,010]** so với τ = 1,00. Với Macro-F1 3 lớp, chênh lệch **−0,021 [−0,039, −0,004]**. Dữ liệu prediction gốc của tuning và đổi ảnh không có trong workspace, nên các số ở mục 5 trích từ bảng đã lưu. [Plan sàng lọc](../../configs/experiments/p12_tau_screen.yaml) · [Plan cuối](../../configs/experiments/p12_tau_final.yaml) · [Bảng tuning](../paper_srw/tables/tableA1_tau.csv)

| τ | OOF macro-F1 (4) | OOF fold SD | OOF − τ1.0 [95% CI] | Private macro-F1 (4) | Private macro-F1 (3) |
| --- | --- | --- | --- | --- | --- |
| 0.25 | 0.384 | 0.013 | +0.004 [-0.007, +0.014] | -- | -- |
| 0.50 | 0.388 | 0.004 | +0.008 [-0.005, +0.023] | -- | -- |
| 0.75 | 0.396 | 0.012 | +0.016 [-0.001, +0.037] | 0.398 ± 0.032 | 0.518 ± 0.020 |
| 1.00 | 0.380 | 0.009 | -- | 0.404 ± 0.013 | 0.539 ± 0.018 |

### 5.4. Thêm class weight vào LA, rồi cRT (P13)

**Câu hỏi.** Thêm class weight căn nghịch tần suất (w ∝ n_c^−1/2) vào LA τ = 1 có giúp không, và cRT sau đó có tăng F1 `text` không?

**Thiết kế.** Giao thức đăng ký trước. [Giao thức](p13_la_cw_crt/PROTOCOL.md)

- Giai đoạn 1 dùng kiến trúc và thiết lập `ca_la` của Phase 11, tối đa 20 epoch, patience 5, **chọn checkpoint theo Macro-F1 trên public test** như Phase 11.
- Bốn nhánh: A (LA), B (A + cRT), C (LA + class weight), D (C + cRT). A và C chỉ khác `loss.class_weight`.
- cRT giống hệt P14: đóng băng mọi phần ngoài head, lấy mẫu cân bằng lớp có hoàn lại, 2.255 bước mỗi fold. B và D dùng chung seed và chuỗi lấy mẫu.
- Đánh giá trên ba fold theo nhóm (`folds_k3_s42`), OOF ghép n = 10.805, CI bootstrap theo nhóm với B = 10.000.

| Nhánh | OOF Macro-F1 (4) | Macro-F1 (3) | Acc | `text` đúng / dự đoán | `image` P / R / F1 | `image` dự đoán |
|---|---|---|---|---|---|---|
| A: LA | 0.365 | 0.480 | 0.609 | 8 / 714 | 0.148 / 0.127 / 0.137 | 378 |
| B: LA + cRT | 0.368 | 0.482 | 0.567 | 9 / 602 | 0.119 / 0.491 / 0.191 | 1827 |
| C: LA + class weight | 0.308 | 0.403 | 0.436 | 24 / 1987 | 0.076 / 0.437 / 0.130 | 2535 |
| **D: LA + class weight + cRT** | **0.377** | **0.497** | 0.592 | 3 / 316 | 0.131 / 0.482 / 0.207 | 1620 |

| Đối chứng (OOF Macro-F1, CI 95% theo nhóm) | Chênh lệch |
|---|---|
| C − A (thêm class weight) | **−0.057 [−0.071, −0.044]** |
| B − A (cRT trên LA) | +0.004 [−0.012, +0.018] |
| D − C (cRT trên LA + class weight) | **+0.069 [+0.059, +0.078]** |
| D − A (toàn bộ quy trình so với LA) | +0.012 [−0.003, +0.026] |

- **Class weight làm hại.** LA đã hiệu chỉnh theo prior, class weight hiệu chỉnh thêm lần nữa. C dự đoán `text` 1.987 lần cho 77 mẫu thật, với độ chính xác khoảng 1%. C thấp hơn A ở cả ba fold.
- **cRT tăng Macro-F1 qua lớp `image`, không qua `text`.** cRT mở rộng vùng quyết định của `image` (1.620–1.827 dự đoán cho 442 mẫu thật). F1 `image` tăng từ 0,137 lên 0,19–0,21, đổi lại recall `multi` giảm. D chỉ đúng 3/77 mẫu `text`.
- D − C lớn vì cRT bỏ đi head lệch của C. Điều này không cho thấy class weight cộng cRT tốt hơn từng cách riêng.

**Private test.** D được chọn theo quy tắc và chấm cùng A trên split chính thức với seed 42 / 1 / 2. A dùng lại `p12_srw/final_tau100_s*`.

| Nhánh | Macro-F1 (4) theo seed | Trung bình | Macro-F1 (3) trung bình | `text` đúng theo seed (trên 7) |
|---|---|---|---|---|
| A | 0,414 / 0,410 / 0,389 | 0,404 | 0,539 | 0 / 0 / 0 |
| D | 0,458 / 0,386 / 0,388 | 0,411 | 0,509 | 4 / 2 / 0 |

- D − A = **+0,007 [−0,036, +0,044]**. Theo seed, D − A là +0,044, −0,023 và −0,001, nên chiều chênh lệch phụ thuộc seed.
- Phần hơn của D đến hoàn toàn từ 4 mẫu `text` đúng ở seed 42. Macro-F1 3 lớp của D thấp hơn A ở cả ba seed.

**Kết luận.** Không cách nào trong P13 tăng F1 `text` một cách đáng tin cậy. Class weight làm hại khi đã dùng LA. cRT chủ yếu dịch vùng quyết định sang `image`.

**Lưu ý so sánh với P14.** P13 chọn checkpoint giai đoạn 1 trên public test, nơi chỉ có 1 mẫu `text`; ở các fold, checkpoint được giữ ở epoch 1–6. P14 train 20 epoch cố định. Vì vậy số OOF của hai đợt không so trực tiếp với nhau, ví dụ A là 0,365 ở P13 và 0,350 ở P14. cRT tăng F1 `image` trên LA ở P13 nhưng không tăng ở P14. Giai đoạn 1 dài hơn có thể là nguyên nhân, nhưng chưa được kiểm tra.

[Báo cáo P13 đầy đủ](p13_la_cw_crt/REPORT.md)

### 5.5. Cân bằng lại phía classifier: cRT (P14)

**Câu hỏi.** Huấn luyện lại riêng classifier (cRT; Kang và cộng sự, ICLR 2020) có hiệu quả hơn trên biểu diễn học bằng CE thường so với biểu diễn học bằng LA τ = 1 không, và có tăng Macro-F1 bốn lớp và F1 `text` không?

**Thiết kế.** Giao thức đăng ký trước khi có kết quả. [Giao thức](p14_ce_crt/PROTOCOL.md)

- Giai đoạn 1 dùng kiến trúc và thiết lập của đối chứng Phase 11: PhoBERT và CLIP đóng băng, cross-attention hai chiều, lấy mẫu tự nhiên, không class weight, không augmentation.
  - A (LA) và E (CE) chỉ khác `loss.name`; điều này đã được kiểm tra trên config đã resolve.
  - Mỗi run train **20 epoch cố định** và giữ checkpoint cuối. Public test chỉ dùng để theo dõi.
- cRT (B trên A, F trên E) giữ nguyên checkpoint cuối, đóng băng mọi phần ngoài head, khởi tạo lại head với seed 42 và train riêng head bằng CE.
  - Lấy mẫu cân bằng lớp có hoàn lại, 2.255 bước mỗi fold; không LA, không class weight.
  - B và F dùng chung seed và chuỗi lấy mẫu.
  - Mọi kiểm tra toàn vẹn đều đạt: tham số và buffer ngoài head không đổi, chỉ head nhận gradient, logit tái tạo khớp tuyệt đối.
- Đánh giá trên ba fold theo nhóm (`folds_k3_s42`), OOF ghép n = 10.805. CI bootstrap theo nhóm trùng lặp, B = 10.000.
- Quy tắc chọn: Macro-F1 OOF cao nhất. Nếu cấu hình mới thắng thì train nó và A trên split chính thức với ba seed và chấm private test một lần.

| Nhánh | OOF Macro-F1 (4) | Acc | `text` đúng / dự đoán | `image` P / R / F1 | `image` dự đoán |
|---|---|---|---|---|---|
| A: LA | 0.350 | 0.577 | 9 / 709 | 0.132 / 0.192 / 0.157 | 642 |
| B: LA + cRT | 0.346 | 0.584 | 5 / 544 | 0.120 / 0.174 / 0.142 | 642 |
| **E: CE** | **0.359** | 0.632 | 0 / 24 | 0.209 / 0.129 / 0.159 | 273 |
| F: CE + cRT | 0.357 | 0.622 | 0 / 90 | 0.171 / 0.149 / 0.160 | 385 |

| Đối chứng (OOF, CI 95% theo nhóm) | Macro-F1 (4) | F1 `text` | F1 `image` |
|---|---|---|---|
| E − A (CE so với LA) | +0.009 [−0.004, +0.021] | **−0.023 [−0.040, −0.008]** | +0.003 [−0.041, +0.042] |
| B − A (cRT trên LA) | −0.004 [−0.010, +0.002] | −0.007 [−0.017, +0.002] | −0.015 [−0.033, +0.003] |
| F − E (cRT trên CE) | −0.002 [−0.006, +0.003] | 0.000 | +0.000 [−0.016, +0.018] |
| (F − E) − (B − A) | +0.002 [−0.005, +0.010] | +0.007 [−0.002, +0.017] | +0.015 [−0.008, +0.039] |

**Probe tuyến tính và AP.**

- Probe dùng hồi quy logistic one-vs-rest trên vector `z` đóng băng, fit trên phần train của fold và chấm trên fold giữ lại, với cùng thiết lập cho cả hai biểu diễn.
- AP gộp OOF:

  | Điểm từ | `text` | `image` |
  |---|---|---|
  | probe trên biểu diễn LA | 0,0086 | 0,092 |
  | probe trên biểu diễn CE | 0,0088 | 0,094 |
  | tỷ lệ lớp (mức ngẫu nhiên) | 0,0071 | 0,041 |

- Probe CE − LA không khác 0 với cả hai lớp.
- AP không phụ thuộc ngưỡng. cRT làm giảm AP `image` trên cả hai biểu diễn: B − A **−0,018 [−0,031, −0,007]** và F − E **−0,013 [−0,021, −0,004]**.

**Private test.** E được chọn theo quy tắc. Kết quả với seed 42 / 1 / 2:

| Nhánh | Macro-F1 (4) theo seed | Trung bình | F1 `text` |
|---|---|---|---|
| A | 0,358 / 0,358 / 0,341 | 0,352 | 0 ở cả ba run |
| E | 0,370 / 0,370 / 0,345 | 0,362 | 0 ở cả ba run |

- E − A = **+0,009 [−0,009, +0,026]**, tính bằng bootstrap theo nhóm và lấy trung bình seed trong mỗi lần lặp.
- E dự đoán `text` 1–4 lần mỗi seed; A dự đoán 46–119 lần mỗi seed.

**Kết luận.** Cân bằng lại phía classifier không đủ. Phần hơn của E đến từ việc dự đoán lớp hiếm ít hơn, không từ khả năng phân biệt tốt hơn.

- E chỉ thắng ở fold 0 (+0,044); ở fold 1 và 2, A hơn.
- cRT cho head thấy mỗi mẫu `text` khoảng 175 lần. Head khớp các mẫu này trên phần train (loss 0,03–0,10) nhưng không nhận ra mẫu `text` nào ngoài fold.
- Nút thắt nằm ở biểu diễn và số mẫu `text` quá ít (51–52 mỗi fold), không ở prior của classifier.
- Private test đã được xem ở các phase trước, chỉ có 7 mẫu `text`, và ba seed dùng chung dữ liệu.

[Báo cáo P14 đầy đủ](p14_ce_crt/REPORT.md)

## 6. Human audit 40 mẫu và hai lượt AI

### 6.1. Thiết kế và đồng thuận

Pilot lấy có chủ đích từ private test để bao gồm ca đổi đúng/sai, ca mất dự đoán đúng và ca đối chiếu. Hai người chấm độc lập qua ba lượt: caption riêng, ảnh riêng, rồi cặp. Hai AI chấm cùng biểu mẫu, lưu dưới tên `ai_rater_1` và `ai_rater_2`. Khi đọc dữ liệu, hoàn nguyên 39 dòng lệch cột ở phiếu caption người 2 và hai dòng có dấu phẩy trong ghi chú ở phiếu ảnh người 2. Một phán đoán cặp bỏ trống. Cohen’s κ không trọng số giữ `không chắc` thành một mức, bỏ ô trống theo tiêu chí. Hàng ma trận là người 1, cột là người 2, cùng thứ tự nhãn.

| Tiêu chí | Thứ tự | Ma trận đồng thuận theo hàng | Đồng thuận hai người | κ | Đồng thuận hai AI |
|---|---|---|---:|---:|---:|
| Caption mỉa mai | Có, Không, Không chắc | `[6,3,0] [0,23,2] [3,0,3]` | 32/40 | 0,619 | 35/40 |
| Ảnh mỉa mai | Có, Không, Không chắc | `[15,0,1] [3,17,0] [2,2,0]` | 32/40 | 0,643 | 28/40 |
| Cặp mỉa mai | Có, Không, Không chắc | `[23,4,1] [0,10,0] [0,1,0]` | 33/39 | 0,678 | 29/40 |
| Vai trò của ảnh | Cần, Bổ sung, Không, Không chắc | `[19,0,0,1] [2,1,4,0] [4,5,1,1] [1,0,0,0]` | 21/39 | 0,222 | 28/40 |
| Đạt quy tắc strict | Đạt, Không đạt | `[11,4] [1,23]` | 34/39 | 0,719 | — |

Khi giới hạn chỉ vào 23 cặp cả hai chấm có mỉa mai, mức đồng thuận vai trò ảnh là **18/23 (78,3%)**, κ **0,472**. Đây là mẫu số khác với hàng vai trò ảnh trên 39 cặp. [Phiếu gốc và thiết kế](phase11_label_audit/README.md) · [Kết quả audit đã lưu](p11_controlled/label_audit_analysis.json) · [Phân tích có điều kiện](../paper_srw/tables/table3_audit.csv)

### 6.2. Quy tắc cần ảnh và đối chiếu mô hình

Cả hai quy tắc yêu cầu cặp được chấm **có mỉa mai** và ảnh **cần thiết**. Quy tắc rộng trong script nhận caption chấm `không` hoặc `không chắc`. Strict yêu cầu caption chấm `không`. Kết quả sau đây tính từ phiếu gốc và prediction theo test ID.

| Quy tắc | Người 1 | Người 2 | AI 1 | AI 2 | Cả hai người | Cả hai AI | Cả bốn |
|---|---:|---:|---:|---:|---:|---:|---:|
| Rộng | 21 | 15 | 22 | 18 | 14 | 16 | 11 |
| Strict | 15 | 12 | 14 | 10 | 11 | 8 | 8 |

- **Human-strict (11 ID):** A008, A011, A013, A016, A017, A020, A027, A028, A036, A039, A040. Benchmark có 8 `image` và 3 `not`.
- **Four-rater-strict (8 ID):** A008, A013, A017, A020, A027, A028, A036, A040. Benchmark có 5 `image` và 3 `not`.

| Tập theo quy tắc rộng | Caption + LA | Cross-attention + LA | Cross-attention + CE |
|---|---:|---:|---:|
| Hai người, 14 mẫu | 18/42 | 17/42 | 17/42 |
| Bất kỳ một người, 22 mẫu | 28/66 | 25/66 | 27/66 |
| Cả bốn, 11 mẫu | 15/33 | 13/33 | 12/33 |

Các điểm trên là số lượt khớp benchmark bốn lớp. Kiểm định hoán vị phân tầng theo nhãn cho nhóm rộng, bỏ mẫu thiếu phán đoán cặp, cho Cross-attention + LA flip **33,8% so với 29,3%**, p = 0,533. Holm cho bốn phép kiểm là 1,000. Bản phân tích thăm dò ban đầu không phân tầng dùng 14 so với 26 và ghi p = 0,46. Pilot nhỏ và được chọn theo hành vi dự đoán, nên bằng chứng về mức phụ thuộc tập trung ở các mẫu cần ảnh còn hạn chế. [Kiểm định audit](../paper_srw/tables/table3_audit.csv) · [Báo cáo đổi ảnh](ws_a_image_dependence.md)

| Tập strict | Mô hình | Đúng benchmark 4 lớp, các seed 42 / 1 / 2 → tổng | Đúng nhị phân theo người chấm, các seed → tổng |
|---|---|---:|---:|
| Human-strict | Caption + LA | 8 / 2 / 5 → 15/33 | 8 / 4 / 5 → 17/33 |
| | Cross-attention + LA | 6 / 9 / 0 → 15/33 | 10 / 9 / 11 → 30/33 |
| | Cross-attention + CE | 8 / 1 / 8 → 17/33 | 5 / 5 / 7 → 17/33 |
| Four-rater-strict | Caption + LA | 6 / 2 / 4 → 12/24 | 5 / 2 / 3 → 10/24 |
| | Cross-attention + LA | 4 / 7 / 0 → 11/24 | 7 / 6 / 8 → 21/24 |
| | Cross-attention + CE | 5 / 1 / 6 → 12/24 | 2 / 4 / 4 → 10/24 |

Nhị phân gộp `text/image/multi` thành có mỉa mai. Toàn bộ các mẫu strict là dương tính theo người chấm, nên điểm nhị phân ở hai nhóm đo tỷ lệ nhận ra mỉa mai. Trên **33 mẫu cặp có đồng thuận rõ**, gồm 23 dương tính và 10 âm tính, số đúng theo người chấm là **72/99 (72,7%)** cho Caption + LA, **71/99 (71,7%)** cho Cross-attention + LA và **61/99 (61,6%)** cho Cross-attention + CE. Các lượt theo seed lặp lại trên cùng ID. [Prediction và nhãn đối chiếu](phase11_label_audit/image_needed_model_comparison.csv) · [Nhãn benchmark theo ID](phase11_label_audit/coordinator_key.csv)

### 6.3. Ba mẫu benchmark not mà cả bốn cùng chấm cần ảnh theo strict

| ID audit / test | Căn cứ trong ảnh | Caption + LA | Cross-attn + LA | Cross-attn + CE |
|---|---|---|---|---|
| [A013](phase11_label_audit/images/A013.jpg) / 872 | Caption đưa tin người say gọi 113 để trêu. Bình luận so 2,5 triệu với các thú vui khác rồi giễu lựa chọn trêu công an là “sở thích dị thật”. | image / multi / multi | multi / not / multi | not / multi / not |
| [A028](phase11_label_audit/images/A028.jpg) / 1246 | Caption đưa tin nới room tín dụng. Sau đoạn trích phát biểu chính thức, bình luận “Hy vọng là thế” kèm emoji được người chấm đọc như hoài nghi. Một cách đọc khác là lời hy vọng thật. | not / not / not | image / image / multi | not / not / not |
| [A036](phase11_label_audit/images/A036.jpg) / 349 | Caption nói về 996/007. Bình luận diễn giải 007 thành “0 ngày nghỉ – 0 tăng lương – 7 ngày làm”. Vế “0 tăng lương” biến mã giờ làm thành câu giễu điều kiện lao động. | not / not / not | multi / not / multi | not / multi / not |

A028 minh họa hệ quả của cách chấm: cả ba dự đoán Cross-attention + LA khớp phán đoán nhị phân của người chấm, nhưng cả ba sai theo nhãn benchmark. Các ví dụ mô tả cách người chấm đọc bài đăng và chưa xác lập rằng nhãn benchmark sai. [Ghi chú người 1](phase11_label_audit/03_pair_person_1.csv) · [Ghi chú người 2](phase11_label_audit/03_pair_person_2.csv)

## 7. Định vị paper và giới hạn của bằng chứng

**Tên làm việc:** *A Systematic Empirical Evaluation of Vietnamese Multimodal Sarcasm Detection: Do Images Really Help?*

- **RQ1:** báo cáo benchmark họ mô hình theo từng giao thức. Giữ VLM zero-shot, pilot teacher và cấu hình lịch sử ở các bảng theo split riêng. So sánh giai đoạn chọn checkpoint khác nhau chỉ có giá trị mô tả.
- **RQ2:** dùng Macro-F1 bốn lớp làm chỉ số chính trong hai đối chứng Phase 11. Khi thêm ảnh qua cross-attention, mức tăng Macro-F1 còn bất định và mức tăng F1 rõ nhất ở `multi`. Khi giữ cross-attention và đổi CE sang LA, Macro-F1 tăng 0,014 với CI 95% theo mẫu [+0,001, +0,028]. Báo cả kết quả từng seed và CI theo mẫu. Ở thiết lập 20 epoch cố định của P14, CE so với LA cho **+0,009** trên OOF và trên private test, với CI chứa 0; cRT không bù được lớp `text` (mục 5.4–5.5). Kaggle gốc ghi nhận điểm một seed cao nhất là 0,4288 sau hiệu chỉnh theo lớp và điểm trung bình ba seed cao nhất là 0,4193 trước hiệu chỉnh.
- **RQ3:** dùng swap ngẫu nhiên, cùng nhãn và khác nhãn để phân tích độ nhạy với ảnh. Caption-only là đối chứng âm và OOF là kiểm tra bổ sung. Đổi ảnh có thể làm thay đổi nhãn ngữ nghĩa thật của cặp, nên Macro-F1 sau swap đo mức khớp **nhãn của cặp gốc**. Kết quả cùng nhãn phù hợp với tín hiệu thị giác tương quan nhãn. Audit 40 mẫu đóng vai trò thăm dò, giữ hai bộ nhãn người độc lập khi tính đồng thuận.

MMSD2.0 là tài liệu gần về shortcut và độ tin cậy của đánh giá. Khi viết Related Work, cần đối chiếu trực tiếp ViMMSarc-Fine về nhãn theo phương thức, OCR và đánh giá giữa nền tảng trước khi khẳng định phần mới. Đóng góp của nghiên cứu này nằm ở các cặp đối chứng đồng bộ, phép can thiệp ảnh và phân tích sai khác theo lớp trên **ViMMSD**. [MMSD2.0](https://aclanthology.org/2023.findings-acl.689/)

Phạm vi phù hợp là bài thực nghiệm tập trung vào ViMMSD. **Archival short paper tại EACL SRW** là hướng đã khảo sát. Hướng full paper có thể triển khai theo ba RQ, mở rộng phần phân tích và trình bày các đối chứng theo giao thức. Việc chọn hội nghị full paper và xác minh Scopus phụ thuộc venue và kỳ cụ thể. Các giới hạn cần ghi rõ gồm private test đã được xem, ba seed, lớp `text` có bảy mẫu, audit chọn có chủ đích và chưa có kiểm tra độc lập trên nguồn khác. Audit vòng 2 đã chuẩn bị phiếu nhưng chưa có kết quả và không nằm trong phạm vi hiện tại. [Outline đang lưu](../paper_srw/outline.md) · [EACL 2027 SRW](https://2027.eacl.org/calls/srw/) · [Dữ liệu ngoài](../main/12_1_real_world_data.md) · [Audit vòng 2](phase11_label_audit_r2/README.md)

Các nhánh chưa có kết quả gồm student CoT, pretrain ngoài, đánh giá Gemini/Qwen toàn bộ private test, Grad-CAM theo kế hoạch và kiểm tra trên dữ liệu thực tế độc lập. Web demo là mốc triển khai và trình diễn. [Kế hoạch CoT](experiment_report.md) · [Diễn giải](../main/9_2_interpretability.md) · [Web demo](../main/14_1_web_demo.md)

## Phụ lục A. Kết quả lịch sử và sổ từng run

Sổ dưới đây giữ ngày chạy, tên cấu hình, commit, thiết bị, điểm validation/private test và thời gian theo sổ gốc. Các nhóm lịch sử dùng thiết lập khác nhau. Dùng các bảng trong phần chính để diễn giải cặp đối chứng. Sổ gốc còn được các script huấn luyện dùng để ghi run mới. [Sổ nguồn](results.md)

### A.1. Phase 4, đủ 11 cấu hình và 33 lượt

| 2026-11-02 | `text_only_frozen_s42` | `1c8a749` | kaggle | 0.3759 | 0.3712 | 3.9 | Phase 4 text_only_frozen seed 42 \| peak VRAM 0.89 GB |
| 2026-11-02 | `image_only_frozen_s42` | `1c8a749` | kaggle | 0.3481 | 0.3576 | 11.9 | Phase 4 image_only_frozen seed 42 \| peak VRAM 0.48 GB |
| 2026-11-02 | `fusion_concat_frozen_s42` | `1c8a749` | kaggle | 0.3665 | 0.3531 | 13.0 | Phase 4 fusion_concat_frozen seed 42 \| peak VRAM 1.26 GB |
| 2026-11-02 | `fusion_concat_ftlast_s42` | `1c8a749` | kaggle | 0.3781 | 0.3739 | 34.4 | Phase 4 fusion_concat_ftlast seed 42 \| peak VRAM 1.51 GB |
| 2026-11-02 | `text_only_frozen_cw_s42` | `1c8a749` | kaggle | 0.3739 | 0.3894 | 2.6 | Phase 4 text_only_frozen_cw seed 42 \| peak VRAM 0.89 GB |
| 2026-11-02 | `fusion_concat_frozen_reg_s42` | `1c8a749` | kaggle | 0.3959 | 0.3735 | 20.3 | Phase 4 fusion_concat_frozen_reg seed 42 \| peak VRAM 1.26 GB |
| 2026-11-02 | `fusion_concat_frozen_reg_cw_s42` | `1c8a749` | kaggle | 0.4065 | 0.4163 | 17.6 | Phase 4 fusion_concat_frozen_reg_cw seed 42 \| peak VRAM 1.26 GB |
| 2026-11-02 | `fusion_multistream_frozen_s42` | `1c8a749` | kaggle | 0.3684 | 0.3722 | 10.0 | Phase 4 fusion_multistream_frozen seed 42 \| peak VRAM 0.91 GB |
| 2026-11-02 | `fusion_multistream_clip_frozen_s42` | `1c8a749` | kaggle | 0.3701 | 0.3757 | 12.7 | Phase 4 fusion_multistream_clip_frozen seed 42 \| peak VRAM 1.27 GB |
| 2026-11-02 | `fusion_multistream_ocr_frozen_s42` | `1c8a749` | kaggle | 0.3773 | 0.3760 | 4.7 | Phase 4 fusion_multistream_ocr_frozen seed 42 \| peak VRAM 0.90 GB |
| 2026-11-02 | `fusion_multistream_desc_frozen_s42` | `1c8a749` | kaggle | 0.3779 | 0.3827 | 5.7 | Phase 4 fusion_multistream_desc_frozen seed 42 \| peak VRAM 0.90 GB |
| 2026-11-02 | `text_only_frozen_s1` | `1c8a749` | kaggle | 0.3760 | 0.3650 | 2.6 | Phase 4 text_only_frozen seed 1 \| peak VRAM 0.89 GB |
| 2026-11-02 | `image_only_frozen_s1` | `1c8a749` | kaggle | 0.3713 | 0.3758 | 23.1 | Phase 4 image_only_frozen seed 1 \| peak VRAM 0.48 GB |
| 2026-11-02 | `fusion_concat_frozen_s1` | `1c8a749` | kaggle | 0.3918 | 0.4169 | 25.4 | Phase 4 fusion_concat_frozen seed 1 \| peak VRAM 1.26 GB |
| 2026-11-02 | `fusion_concat_ftlast_s1` | `1c8a749` | kaggle | 0.3874 | 0.3629 | 13.2 | Phase 4 fusion_concat_ftlast seed 1 \| peak VRAM 1.51 GB |
| 2026-11-02 | `text_only_frozen_cw_s1` | `1c8a749` | kaggle | 0.4219 | 0.3831 | 4.6 | Phase 4 text_only_frozen_cw seed 1 \| peak VRAM 0.89 GB |
| 2026-11-02 | `fusion_concat_frozen_reg_s1` | `1c8a749` | kaggle | 0.3721 | 0.3556 | 21.3 | Phase 4 fusion_concat_frozen_reg seed 1 \| peak VRAM 1.26 GB |
| 2026-11-02 | `fusion_concat_frozen_reg_cw_s1` | `1c8a749` | kaggle | 0.3941 | 0.3869 | 11.5 | Phase 4 fusion_concat_frozen_reg_cw seed 1 \| peak VRAM 1.26 GB |
| 2026-11-02 | `fusion_multistream_frozen_s1` | `1c8a749` | kaggle | 0.3712 | 0.3917 | 8.9 | Phase 4 fusion_multistream_frozen seed 1 \| peak VRAM 0.91 GB |
| 2026-11-02 | `fusion_multistream_clip_frozen_s1` | `1c8a749` | kaggle | 0.3694 | 0.3763 | 9.9 | Phase 4 fusion_multistream_clip_frozen seed 1 \| peak VRAM 1.27 GB |
| 2026-11-02 | `fusion_multistream_ocr_frozen_s1` | `1c8a749` | kaggle | 0.3746 | 0.3795 | 9.1 | Phase 4 fusion_multistream_ocr_frozen seed 1 \| peak VRAM 0.90 GB |
| 2026-11-02 | `fusion_multistream_desc_frozen_s1` | `1c8a749` | kaggle | 0.3879 | 0.3760 | 8.1 | Phase 4 fusion_multistream_desc_frozen seed 1 \| peak VRAM 0.90 GB |
| 2026-11-02 | `text_only_frozen_s2` | `1c8a749` | kaggle | 0.3659 | 0.3588 | 2.5 | Phase 4 text_only_frozen seed 2 \| peak VRAM 0.89 GB |
| 2026-11-02 | `image_only_frozen_s2` | `1c8a749` | kaggle | 0.3791 | 0.3774 | 21.6 | Phase 4 image_only_frozen seed 2 \| peak VRAM 0.48 GB |
| 2026-11-02 | `fusion_concat_frozen_s2` | `1c8a749` | kaggle | 0.3763 | 0.3689 | 23.9 | Phase 4 fusion_concat_frozen seed 2 \| peak VRAM 1.26 GB |
| 2026-11-02 | `fusion_concat_ftlast_s2` | `1c8a749` | kaggle | 0.3700 | 0.3746 | 12.1 | Phase 4 fusion_concat_ftlast seed 2 \| peak VRAM 1.50 GB |
| 2026-11-02 | `text_only_frozen_cw_s2` | `1c8a749` | kaggle | 0.3739 | 0.3702 | 2.7 | Phase 4 text_only_frozen_cw seed 2 \| peak VRAM 0.89 GB |
| 2026-11-02 | `fusion_concat_frozen_reg_s2` | `1c8a749` | kaggle | 0.3741 | 0.3700 | 12.6 | Phase 4 fusion_concat_frozen_reg seed 2 \| peak VRAM 1.26 GB |
| 2026-11-02 | `fusion_concat_frozen_reg_cw_s2` | `1c8a749` | kaggle | 0.3951 | 0.4013 | 12.2 | Phase 4 fusion_concat_frozen_reg_cw seed 2 \| peak VRAM 1.26 GB |
| 2026-11-02 | `fusion_multistream_frozen_s2` | `1c8a749` | kaggle | 0.3698 | 0.3677 | 5.2 | Phase 4 fusion_multistream_frozen seed 2 \| peak VRAM 0.91 GB |
| 2026-11-02 | `fusion_multistream_clip_frozen_s2` | `1c8a749` | kaggle | 0.4088 | 0.3770 | 27.7 | Phase 4 fusion_multistream_clip_frozen seed 2 \| peak VRAM 1.27 GB |
| 2026-11-02 | `fusion_multistream_ocr_frozen_s2` | `1c8a749` | kaggle | 0.4017 | 0.3883 | 12.3 | Phase 4 fusion_multistream_ocr_frozen seed 2 \| peak VRAM 0.90 GB |
| 2026-11-02 | `fusion_multistream_desc_frozen_s2` | `1c8a749` | kaggle | 0.3844 | 0.3868 | 8.5 | Phase 4 fusion_multistream_desc_frozen seed 2 \| peak VRAM 0.90 GB |

| Config                           | Val macro-F1  | Test macro-F1     | Test macro-F1 3 lớp | Weighted-F1   | Accuracy      | F1 not | F1 text | F1 image | F1 multi | Phút  | VRAM (GB) |
| -------------------------------- | ------------- | ----------------- | ------------------- | ------------- | ------------- | ------ | ------- | -------- | -------- | ----- | --------- |
| `text_only_frozen`               | 0.373 ± 0.006 | 0.365 ± 0.006     | 0.487 ± 0.008       | 0.736 ± 0.012 | 0.741 ± 0.013 | 0.651  | 0.000   | 0.000    | 0.809    | 3.00  | 0.89      |
| `image_only_frozen`              | 0.366 ± 0.011 | 0.370 ± 0.011     | 0.494 ± 0.015       | 0.714 ± 0.013 | 0.715 ± 0.021 | 0.608  | 0.000   | 0.080    | 0.793    | 18.87 | 0.48      |
| `fusion_concat_frozen`           | 0.378 ± 0.013 | 0.380 ± 0.033     | 0.506 ± 0.044       | 0.733 ± 0.019 | 0.736 ± 0.024 | 0.637  | 0.000   | 0.073    | 0.809    | 20.77 | 1.26      |
| `fusion_concat_ftlast`           | 0.379 ± 0.009 | 0.370 ± 0.007     | 0.494 ± 0.009       | 0.732 ± 0.023 | 0.734 ± 0.030 | 0.646  | 0.000   | 0.032    | 0.804    | 19.90 | 1.51      |
| `text_only_frozen_cw`            | 0.390 ± 0.028 | 0.381 ± 0.010     | 0.508 ± 0.013       | 0.746 ± 0.002 | 0.752 ± 0.004 | 0.650  | 0.000   | 0.050    | 0.824    | 3.30  | 0.89      |
| `fusion_concat_frozen_reg`       | 0.381 ± 0.013 | 0.366 ± 0.009     | 0.488 ± 0.013       | 0.741 ± 0.024 | 0.750 ± 0.032 | 0.647  | 0.000   | 0.000    | 0.819    | 18.07 | 1.26      |
| `fusion_concat_frozen_reg_cw`    | 0.399 ± 0.007 | **0.402 ± 0.015** | **0.535 ± 0.020**   | 0.753 ± 0.008 | 0.755 ± 0.013 | 0.644  | 0.000   | 0.128    | 0.834    | 13.77 | 1.26      |
| `fusion_multistream_frozen`      | 0.370 ± 0.001 | 0.377 ± 0.013     | 0.503 ± 0.017       | 0.743 ± 0.010 | 0.750 ± 0.014 | 0.650  | 0.000   | 0.039    | 0.820    | 8.03  | 0.91      |
| `fusion_multistream_clip_frozen` | 0.383 ± 0.023 | 0.376 ± 0.001     | 0.502 ± 0.001       | 0.755 ± 0.014 | 0.768 ± 0.020 | 0.653  | 0.000   | 0.016    | 0.836    | 16.77 | 1.27      |
| `fusion_multistream_ocr_frozen`  | 0.385 ± 0.015 | 0.381 ± 0.006     | 0.508 ± 0.008       | 0.745 ± 0.012 | 0.748 ± 0.017 | 0.650  | 0.000   | 0.053    | 0.822    | 8.70  | 0.90      |
| `fusion_multistream_desc_frozen` | 0.383 ± 0.005 | 0.382 ± 0.005     | 0.509 ± 0.007       | 0.753 ± 0.017 | 0.761 ± 0.023 | 0.659  | 0.000   | 0.038    | 0.830    | 7.43  | 0.90      |

### A.2. Nhật ký các lượt còn lại

| Ngày | Config | Commit | Môi trường | Val macro-F1 | Test macro-F1 | Thời gian train (phút) | Ghi chú |
|---|---|---|---|---|---|---|---|
| 2026-10-30 | `image_only` | `646475c` | kaggle | 0.3323 | 0.3422 | 8.5 | Task 5: CLIP Image-only \| peak VRAM 1.67 GB |
| 2026-10-30 | `image_only_vit` | `646475c` | kaggle | 0.3267 | 0.3313 | 10.5 | Task 6: ViT Image-only \| peak VRAM 2.33 GB |
| 2026-10-30 | `vlm_image_centric` (Vintern, không metadata) | `646475c` | kaggle | n/a | 0.0453 | ~7.0 | Task 7: zero-shot inference 1.504 mẫu \| invalid rate 0.0000 |
| 2026-10-30 | `vlm_image_centric` (Vintern, có OCR + mô tả) | `646475c` | kaggle | n/a | 0.0151 | ~7.3 | Task 7: zero-shot inference 1.504 mẫu \| invalid rate 0.0000 |
| 2026-10-30 | `distill_flat_a_s42` | `e082390` | server | 0.3802 | nan | 5.3 | plan cot_distill_stage0 \| peak VRAM 1.24 GB |
| 2026-10-30 | `distill_flat_b_s42` | `e082390` | server | 0.4041 | nan | 8.1 | plan cot_distill_stage0 \| peak VRAM 1.25 GB |
| 2026-10-30 | `distill_hier_a_s42` | `e082390` | server | 0.3818 | nan | 9.3 | plan cot_distill_stage0 \| peak VRAM 1.25 GB |
| 2026-10-30 | `distill_hier_b_s42` | `e082390` | server | 0.3778 | nan | 5.4 | plan cot_distill_stage0 \| peak VRAM 1.27 GB |
| 2026-10-30 | `hier_cascade_s42` | `e082390` | server | 0.3800 | nan | 5.4 | plan cot_distill_stage0 \| peak VRAM 1.25 GB |
| 2026-10-30 | `distill_flat_a_s1` | `e082390` | server | 0.4030 | nan | 8.0 | plan cot_distill_stage0 \| peak VRAM 1.24 GB |
| 2026-10-30 | `distill_flat_b_s1` | `e082390` | server | 0.3764 | nan | 6.7 | plan cot_distill_stage0 \| peak VRAM 1.25 GB |
| 2026-10-30 | `distill_hier_a_s1` | `e082390` | server | 0.3759 | nan | 5.4 | plan cot_distill_stage0 \| peak VRAM 1.25 GB |
| 2026-10-30 | `distill_hier_b_s1` | `e082390` | server | 0.3836 | nan | 10.8 | plan cot_distill_stage0 \| peak VRAM 1.27 GB |
| 2026-10-30 | `hier_cascade_s1` | `e082390` | server | 0.3741 | nan | 5.4 | plan cot_distill_stage0 \| peak VRAM 1.25 GB |
| 2026-10-30 | `distill_flat_a_s2` | `e082390` | server | 0.3900 | nan | 16.0 | plan cot_distill_stage0 \| peak VRAM 1.24 GB |
| 2026-10-30 | `distill_flat_b_s2` | `e082390` | server | 0.3855 | nan | 5.4 | plan cot_distill_stage0 \| peak VRAM 1.25 GB |
| 2026-10-30 | `distill_hier_a_s2` | `e082390` | server | 0.3804 | nan | 10.7 | plan cot_distill_stage0 \| peak VRAM 1.25 GB |
| 2026-10-30 | `distill_hier_b_s2` | `e082390` | server | 0.3896 | nan | 10.8 | plan cot_distill_stage0 \| peak VRAM 1.27 GB |
| 2026-10-30 | `hier_cascade_s2` | `e082390` | server | 0.3857 | nan | 8.0 | plan cot_distill_stage0 \| peak VRAM 1.25 GB |
| 2026-11-02 | `distill_flat_a_notags_s42` | `423c79f` | server | 0.3700 | nan | 5.4 | plan no_source_tags \| peak VRAM 1.24 GB |
| 2026-11-02 | `distill_flat_a_notags_s1` | `423c79f` | server | 0.3919 | nan | 7.9 | plan no_source_tags \| peak VRAM 1.24 GB |
| 2026-11-02 | `distill_flat_a_notags_s2` | `423c79f` | server | 0.3649 | nan | 5.4 | plan no_source_tags \| peak VRAM 1.24 GB |
| 2026-11-03 | `b2_text_f0_s42` | `2e34aa4` | server | 0.3813 | nan | 1.5 | plan b2_stacking \| peak VRAM 0.87 GB |
| 2026-11-03 | `b2_text_f1_s42` | `2e34aa4` | server | 0.3744 | nan | 0.9 | plan b2_stacking \| peak VRAM 0.87 GB |
| 2026-11-03 | `b2_text_f2_s42` | `2e34aa4` | server | 0.3739 | nan | 0.9 | plan b2_stacking \| peak VRAM 0.87 GB |
| 2026-11-03 | `b2_text_f3_s42` | `2e34aa4` | server | 0.3805 | nan | 0.7 | plan b2_stacking \| peak VRAM 0.87 GB |
| 2026-11-03 | `b2_text_f4_s42` | `2e34aa4` | server | 0.3755 | nan | 1.1 | plan b2_stacking \| peak VRAM 0.87 GB |
| 2026-11-03 | `b2_text_full_s42` | `2e34aa4` | server | 0.3778 | nan | 1.6 | plan b2_stacking \| peak VRAM 0.87 GB |
| 2026-11-03 | `b2_image_f0_s42` | `2e34aa4` | server | 0.3586 | nan | 5.8 | plan b2_stacking \| peak VRAM 1.06 GB |
| 2026-11-03 | `b2_image_f1_s42` | `2e34aa4` | server | 0.3510 | nan | 3.9 | plan b2_stacking \| peak VRAM 1.06 GB |
| 2026-11-03 | `b2_image_f2_s42` | `2e34aa4` | server | 0.3555 | nan | 4.8 | plan b2_stacking \| peak VRAM 1.06 GB |
| 2026-11-03 | `b2_image_f3_s42` | `2e34aa4` | server | 0.3572 | nan | 6.7 | plan b2_stacking \| peak VRAM 1.06 GB |
| 2026-11-03 | `b2_image_f4_s42` | `2e34aa4` | server | 0.3590 | nan | 3.9 | plan b2_stacking \| peak VRAM 1.06 GB |
| 2026-11-03 | `b2_image_full_s42` | `2e34aa4` | server | 0.3500 | nan | 4.7 | plan b2_stacking \| peak VRAM 1.06 GB |
| 2026-11-03 | `b2_multi_f0_s42` | `2e34aa4` | server | 0.3689 | nan | 9.9 | plan b2_stacking \| peak VRAM 1.24 GB |
| 2026-11-03 | `b2_multi_f1_s42` | `2e34aa4` | server | 0.3866 | nan | 11.1 | plan b2_stacking \| peak VRAM 1.24 GB |
| 2026-11-03 | `b2_multi_f2_s42` | `2e34aa4` | server | 0.3717 | nan | 5.5 | plan b2_stacking \| peak VRAM 1.24 GB |
| 2026-11-03 | `b2_multi_f3_s42` | `2e34aa4` | server | 0.3928 | nan | 8.8 | plan b2_stacking \| peak VRAM 1.24 GB |
| 2026-11-03 | `b2_multi_f4_s42` | `2e34aa4` | server | 0.3912 | nan | 9.9 | plan b2_stacking \| peak VRAM 1.24 GB |
| 2026-11-03 | `b2_multi_full_s42` | `2e34aa4` | server | 0.3802 | nan | 5.3 | plan b2_stacking \| peak VRAM 1.24 GB |
| 2026-11-10 | `text_only_orig_s42` | `b25b4e1` | server | 0.3894 | 0.3893 | 4.5 | plan denoise_compare \| peak VRAM 3.31 GB |
| 2026-11-10 | `text_only_clean_s42` | `b25b4e1` | server | 0.4075 | 0.3917 | 8.0 | plan denoise_compare \| peak VRAM 3.31 GB |
| 2026-11-10 | `image_only_orig_s42` | `b25b4e1` | server | 0.3490 | 0.3544 | 6.7 | plan denoise_compare \| peak VRAM 1.65 GB |
| 2026-11-10 | `image_only_clean_s42` | `b25b4e1` | server | 0.3450 | 0.3194 | 13.4 | plan denoise_compare \| peak VRAM 1.65 GB |
| 2026-11-10 | `text_only_orig_s1` | `b25b4e1` | server | 0.4066 | 0.3926 | 8.0 | plan denoise_compare \| peak VRAM 3.34 GB |
| 2026-11-10 | `text_only_clean_s1` | `b25b4e1` | server | 0.3913 | 0.3616 | 8.0 | plan denoise_compare \| peak VRAM 3.31 GB |
| 2026-11-10 | `image_only_orig_s1` | `b25b4e1` | server | 0.3366 | 0.3375 | 6.7 | plan denoise_compare \| peak VRAM 1.65 GB |
| 2026-11-10 | `image_only_clean_s1` | `b25b4e1` | server | 0.3471 | 0.3515 | 6.7 | plan denoise_compare \| peak VRAM 1.65 GB |
| 2026-11-10 | `text_only_orig_s2` | `b25b4e1` | server | 0.3806 | 0.3759 | 4.5 | plan denoise_compare \| peak VRAM 3.31 GB |
| 2026-11-10 | `text_only_clean_s2` | `b25b4e1` | server | 0.3808 | 0.3754 | 4.5 | plan denoise_compare \| peak VRAM 3.31 GB |
| 2026-11-10 | `image_only_orig_s2` | `b25b4e1` | server | 0.3443 | 0.3469 | 5.3 | plan denoise_compare \| peak VRAM 1.65 GB |
| 2026-11-10 | `image_only_clean_s2` | `b25b4e1` | server | 0.3549 | 0.3546 | 5.3 | plan denoise_compare \| peak VRAM 1.65 GB |
| 2026-11-10 | `text_only_cleancl_s42` | `d239906` | server | 0.3890 | 0.3781 | 6.6 | plan denoise_compare_oof \| peak VRAM 3.31 GB |
| 2026-11-10 | `image_only_cleancl_s42` | `d239906` | server | 0.3497 | 0.3512 | 5.1 | plan denoise_compare_oof \| peak VRAM 1.65 GB |
| 2026-11-10 | `text_only_cleancl_s1` | `d239906` | server | 0.4204 | 0.3855 | 8.8 | plan denoise_compare_oof \| peak VRAM 3.34 GB |
| 2026-11-10 | `image_only_cleancl_s1` | `d239906` | server | 0.3487 | 0.3557 | 5.1 | plan denoise_compare_oof \| peak VRAM 1.65 GB |
| 2026-11-10 | `text_only_cleancl_s2` | `d239906` | server | 0.4003 | 0.3775 | 7.6 | plan denoise_compare_oof \| peak VRAM 3.31 GB |
| 2026-11-10 | `image_only_cleancl_s2` | `d239906` | server | 0.3482 | 0.3464 | 7.7 | plan denoise_compare_oof \| peak VRAM 1.65 GB |
| 2026-11-12 | `empirical_p0_timing_C_s42` | `b6d294e` | server | 0.3908 | nan | 6.5 | empirical phase 0 runtime check (C, protocol settings) \| peak VRAM 1.23 GB |
| 2026-11-12 | `empA_T_s1` | `ef3dcfc` | server | 0.3883 | nan | 1.3 | plan empirical_A \| peak VRAM 0.87 GB |
| 2026-11-12 | `empA_I_s1` | `ef3dcfc` | server | 0.3515 | nan | 7.0 | plan empirical_A \| peak VRAM 0.46 GB |
| 2026-11-12 | `empA_C_s1` | `ef3dcfc` | server | 0.4010 | nan | 8.8 | plan empirical_A \| peak VRAM 1.23 GB |
| 2026-11-12 | `empA_O_s1` | `ef3dcfc` | server | 0.3990 | nan | 3.4 | plan empirical_A \| peak VRAM 0.87 GB |
| 2026-11-12 | `empA_D_s1` | `ef3dcfc` | server | 0.3707 | nan | 1.9 | plan empirical_A \| peak VRAM 0.87 GB |
| 2026-11-12 | `empA_OD_s1` | `ef3dcfc` | server | 0.4012 | nan | 2.2 | plan empirical_A \| peak VRAM 0.88 GB |
| 2026-11-12 | `empA_M_s1` | `ef3dcfc` | server | 0.4030 | nan | 8.0 | plan empirical_A \| peak VRAM 1.24 GB |
| 2026-11-12 | `empA_T_s2` | `ef3dcfc` | server | 0.3757 | nan | 0.9 | plan empirical_A \| peak VRAM 0.87 GB |
| 2026-11-12 | `empA_I_s2` | `ef3dcfc` | server | 0.3370 | nan | 3.5 | plan empirical_A \| peak VRAM 0.46 GB |
| 2026-11-12 | `empA_C_s2` | `ef3dcfc` | server | 0.4062 | nan | 18.6 | plan empirical_A \| peak VRAM 1.23 GB |
| 2026-11-12 | `empA_O_s2` | `ef3dcfc` | server | 0.3741 | nan | 1.9 | plan empirical_A \| peak VRAM 0.87 GB |
| 2026-11-12 | `empA_D_s2` | `ef3dcfc` | server | 0.3743 | nan | 1.5 | plan empirical_A \| peak VRAM 0.87 GB |
| 2026-11-12 | `empA_OD_s2` | `ef3dcfc` | server | 0.3771 | nan | 3.1 | plan empirical_A \| peak VRAM 0.88 GB |
| 2026-11-12 | `empA_M_s2` | `ef3dcfc` | server | 0.3900 | nan | 15.8 | plan empirical_A \| peak VRAM 1.24 GB |
| 2026-11-12 | `empA_T_s42` | `ef3dcfc` | server | 0.3778 | nan | 1.6 | plan empirical_A \| peak VRAM 0.87 GB |
| 2026-11-12 | `empA_I_s42` | `ef3dcfc` | server | 0.3488 | nan | 3.5 | plan empirical_A \| peak VRAM 0.46 GB |
| 2026-11-12 | `empA_C_s42` | `ef3dcfc` | server | 0.3908 | nan | 6.6 | plan empirical_A \| peak VRAM 1.23 GB |
| 2026-11-12 | `empA_O_s42` | `ef3dcfc` | server | 0.3765 | nan | 2.7 | plan empirical_A \| peak VRAM 0.87 GB |
| 2026-11-12 | `empA_D_s42` | `ef3dcfc` | server | 0.3727 | nan | 1.5 | plan empirical_A \| peak VRAM 0.87 GB |
| 2026-11-12 | `empA_OD_s42` | `ef3dcfc` | server | 0.3813 | nan | 2.6 | plan empirical_A \| peak VRAM 0.88 GB |
| 2026-11-12 | `empA_M_s42` | `ef3dcfc` | server | 0.3802 | nan | 5.3 | plan empirical_A \| peak VRAM 1.24 GB |
| 2026-11-12 | `empC_B0_f0_s42` | `ef3dcfc` | server | 0.3458 | nan | 5.9 | plan empirical_C_screen \| peak VRAM 1.23 GB |
| 2026-11-12 | `empC_B0_f1_s42` | `ef3dcfc` | server | 0.3867 | nan | 8.8 | plan empirical_C_screen \| peak VRAM 1.23 GB |
| 2026-11-12 | `empC_B0_f2_s42` | `ef3dcfc` | server | 0.3996 | nan | 13.7 | plan empirical_C_screen \| peak VRAM 1.23 GB |
| 2026-11-12 | `empC_B1_f0_s42` | `ef3dcfc` | server | 0.3746 | nan | 5.8 | plan empirical_C_screen \| peak VRAM 1.23 GB |
| 2026-11-12 | `empC_B1_f1_s42` | `ef3dcfc` | server | 0.3903 | nan | 7.8 | plan empirical_C_screen \| peak VRAM 1.23 GB |
| 2026-11-12 | `empC_B1_f2_s42` | `ef3dcfc` | server | 0.4012 | nan | 5.9 | plan empirical_C_screen \| peak VRAM 1.23 GB |
| 2026-11-12 | `empC_B2_f0_s42` | `ef3dcfc` | server | 0.3855 | nan | 6.8 | plan empirical_C_screen \| peak VRAM 1.23 GB |
| 2026-11-12 | `empC_B2_f1_s42` | `ef3dcfc` | server | 0.3796 | nan | 5.9 | plan empirical_C_screen \| peak VRAM 1.23 GB |
| 2026-11-12 | `empC_B2_f2_s42` | `ef3dcfc` | server | 0.3917 | nan | 5.9 | plan empirical_C_screen \| peak VRAM 1.23 GB |
| 2026-11-12 | `empC_B3_f0_s42` | `ef3dcfc` | server | 0.3756 | nan | 11.7 | plan empirical_C_screen \| peak VRAM 1.23 GB |
| 2026-11-12 | `empC_B3_f1_s42` | `ef3dcfc` | server | 0.3652 | nan | 6.9 | plan empirical_C_screen \| peak VRAM 1.23 GB |
| 2026-11-12 | `empC_B3_f2_s42` | `ef3dcfc` | server | 0.3599 | nan | 4.9 | plan empirical_C_screen \| peak VRAM 1.23 GB |
| 2026-11-13 | `empB1_C_s1` | `829018e` | server | 0.4379 | nan | 13.1 | plan empirical_phase3 \| peak VRAM 1.23 GB |
| 2026-11-13 | `empD_T_notags_s1` | `829018e` | server | 0.3655 | nan | 1.6 | plan empirical_phase3 \| peak VRAM 0.87 GB |
| 2026-11-13 | `empD_C_notags_s1` | `829018e` | server | 0.3798 | nan | 8.8 | plan empirical_phase3 \| peak VRAM 1.23 GB |
| 2026-11-13 | `empE_T_B1_s1` | `829018e` | server | 0.4024 | nan | 1.3 | plan empirical_phase3 \| peak VRAM 0.87 GB |
| 2026-11-13 | `empE_M_B1_s1` | `829018e` | server | 0.4054 | nan | 9.2 | plan empirical_phase3 \| peak VRAM 1.24 GB |
| 2026-11-13 | `empB1_C_s2` | `829018e` | server | 0.4046 | nan | 8.8 | plan empirical_phase3 \| peak VRAM 1.23 GB |
| 2026-11-13 | `empD_T_notags_s2` | `829018e` | server | 0.3717 | nan | 0.9 | plan empirical_phase3 \| peak VRAM 0.87 GB |
| 2026-11-13 | `empD_C_notags_s2` | `829018e` | server | 0.3709 | nan | 7.7 | plan empirical_phase3 \| peak VRAM 1.23 GB |
| 2026-11-13 | `empE_T_B1_s2` | `829018e` | server | 0.4267 | nan | 1.3 | plan empirical_phase3 \| peak VRAM 0.87 GB |
| 2026-11-13 | `empE_M_B1_s2` | `829018e` | server | 0.3915 | nan | 13.2 | plan empirical_phase3 \| peak VRAM 1.24 GB |
| 2026-11-13 | `empB1_C_s42` | `829018e` | server | 0.4057 | nan | 7.6 | plan empirical_phase3 \| peak VRAM 1.23 GB |
| 2026-11-13 | `empD_T_notags_s42` | `829018e` | server | 0.3819 | nan | 1.3 | plan empirical_phase3 \| peak VRAM 0.87 GB |
| 2026-11-13 | `empD_C_notags_s42` | `829018e` | server | 0.4049 | nan | 8.8 | plan empirical_phase3 \| peak VRAM 1.23 GB |
| 2026-11-13 | `empE_T_B1_s42` | `829018e` | server | 0.4057 | nan | 1.8 | plan empirical_phase3 \| peak VRAM 0.87 GB |
| 2026-11-13 | `empE_M_B1_s42` | `829018e` | server | 0.4019 | nan | 8.0 | plan empirical_phase3 \| peak VRAM 1.24 GB |
| 2026-11-13 | `emp_c_ce_s42` | `7a04f25` | kaggle | 0.3969 | nan | 30.5 | plan empirical_imbalance_screen \| peak VRAM 1.25 GB |
| 2026-11-13 | `emp_c_cw_s42` | `7a04f25` | kaggle | 0.4141 | nan | 30.0 | plan empirical_imbalance_screen \| peak VRAM 1.25 GB |
| 2026-11-13 | `emp_c_focal_s42` | `7a04f25` | kaggle | 0.3654 | nan | 8.7 | plan empirical_imbalance_screen \| peak VRAM 1.25 GB |
| 2026-11-14 | `emp_c_oversample_s42` | `1e86ff3` | kaggle | 0.4151 | nan | 21.6 | plan empirical_imbalance_screen \| peak VRAM 1.25 GB |
| 2026-11-14 | `emp_c_aug_s42` | `1e86ff3` | kaggle | 0.3702 | nan | 11.9 | plan empirical_imbalance_screen \| peak VRAM 1.25 GB |
| 2026-11-14 | `emp_c_aug_cw_s42` | `1e86ff3` | kaggle | 0.3915 | nan | 10.8 | plan empirical_imbalance_screen \| peak VRAM 1.25 GB |
| 2026-11-22 | `ca_la_s42` | `de71102` | server | 0.3908 | 0.4141 | 14.6 | Phase11 controlled la seed 42 \| peak VRAM 1.32 GB |
| 2026-11-22 | `ca_ce_s42` | `de71102` | server | 0.4026 | 0.3748 | 27.8 | Phase11 controlled ce seed 42 \| peak VRAM 1.32 GB |
| 2026-11-22 | `ca_la_s1` | `de71102` | server | 0.3815 | 0.4096 | 16.0 | Phase11 controlled la seed 1 \| peak VRAM 1.33 GB |
| 2026-11-22 | `ca_ce_s1` | `de71102` | server | 0.3724 | 0.3784 | 11.7 | Phase11 controlled ce seed 1 \| peak VRAM 1.33 GB |
| 2026-11-22 | `ca_la_s2` | `de71102` | server | 0.4042 | 0.3890 | 10.2 | Phase11 controlled la seed 2 \| peak VRAM 1.32 GB |
| 2026-11-22 | `ca_ce_s2` | `de71102` | server | 0.4004 | 0.4167 | 22.6 | Phase11 controlled ce seed 2 \| peak VRAM 1.32 GB |
| 2026-11-22 | `p11_caption_la_s42` | `f8f25ab` | server | 0.3958 | 0.3838 | 1.3 | plan phase11_image_contribution \| peak VRAM 0.87 GB |
| 2026-11-22 | `p11_caption_la_s1` | `f8f25ab` | server | 0.3862 | 0.3956 | 1.3 | plan phase11_image_contribution \| peak VRAM 0.87 GB |
| 2026-11-22 | `p11_caption_la_s2` | `f8f25ab` | server | 0.3926 | 0.3892 | 2.2 | plan phase11_image_contribution \| peak VRAM 0.87 GB |
| 2026-11-23 | `tau025_f0_s42` | `b0a772c` | server | 0.3691 | nan | 27.4 | plan p12_tau_screen \| peak VRAM 1.33 GB |
| 2026-11-23 | `tau025_f1_s42` | `b0a772c` | server | 0.3869 | nan | 14.7 | plan p12_tau_screen \| peak VRAM 1.32 GB |
| 2026-11-23 | `tau025_f2_s42` | `b0a772c` | server | 0.3955 | nan | 12.5 | plan p12_tau_screen \| peak VRAM 1.32 GB |
| 2026-11-23 | `tau050_f0_s42` | `b0a772c` | server | 0.3834 | nan | 20.9 | plan p12_tau_screen \| peak VRAM 1.33 GB |
| 2026-11-23 | `tau050_f1_s42` | `b0a772c` | server | 0.3854 | nan | 8.4 | plan p12_tau_screen \| peak VRAM 1.32 GB |
| 2026-11-23 | `tau050_f2_s42` | `b0a772c` | server | 0.3904 | nan | 7.3 | plan p12_tau_screen \| peak VRAM 1.32 GB |
| 2026-11-23 | `tau075_f0_s42` | `b0a772c` | server | 0.4012 | nan | 19.7 | plan p12_tau_screen \| peak VRAM 1.33 GB |
| 2026-11-23 | `tau075_f1_s42` | `b0a772c` | server | 0.3785 | nan | 9.4 | plan p12_tau_screen \| peak VRAM 1.32 GB |
| 2026-11-23 | `tau075_f2_s42` | `b0a772c` | server | 0.3975 | nan | 8.5 | plan p12_tau_screen \| peak VRAM 1.32 GB |
| 2026-11-23 | `tau100_f0_s42` | `b0a772c` | server | 0.3851 | nan | 10.2 | plan p12_tau_screen \| peak VRAM 1.33 GB |
| 2026-11-23 | `tau100_f1_s42` | `b0a772c` | server | 0.3678 | nan | 10.5 | plan p12_tau_screen \| peak VRAM 1.32 GB |
| 2026-11-23 | `tau100_f2_s42` | `b0a772c` | server | 0.3756 | nan | 10.5 | plan p12_tau_screen \| peak VRAM 1.32 GB |
| 2026-11-23 | `final_tau075_s42` | `b0a772c` | server | 0.4080 | 0.4342 | 16.2 | plan p12_tau_final \| peak VRAM 1.32 GB |
| 2026-11-23 | `final_tau100_s42` | `b0a772c` | server | 0.3908 | 0.4141 | 10.5 | plan p12_tau_final \| peak VRAM 1.32 GB |
| 2026-11-23 | `final_tau075_s1` | `b0a772c` | server | 0.3849 | 0.3850 | 15.2 | plan p12_tau_final \| peak VRAM 1.33 GB |
| 2026-11-23 | `final_tau100_s1` | `b0a772c` | server | 0.3815 | 0.4096 | 12.7 | plan p12_tau_final \| peak VRAM 1.33 GB |
| 2026-11-23 | `final_tau075_s2` | `b0a772c` | server | 0.3914 | 0.3753 | 7.0 | plan p12_tau_final \| peak VRAM 1.32 GB |
| 2026-11-23 | `final_tau100_s2` | `b0a772c` | server | 0.4042 | 0.3890 | 8.1 | plan p12_tau_final \| peak VRAM 1.32 GB |

## Phụ lục B. Kết quả chi tiết có thể tái lập

Từ thư mục gốc, chạy `python3 scripts/analysis/p11/build_benchmark_intervals.py` để dựng bốn CSV Phase 11 từ chín run. Script khớp ID, nhãn và support giữa mọi run, giữ cặp seed tương ứng và tái lấy cùng ID cho mọi mô hình/seed. Sáu khoảng tin cậy đã công bố được đối chiếu và khớp khi làm tròn đến sáu chữ số. Phase 10 dùng số trong báo cáo đã lưu vì workspace thiếu prediction để tính lại độc lập. Gói ba run caption-only có checksum đã xác minh. [Script](../../scripts/analysis/p11/build_benchmark_intervals.py) · [Prediction thô](../../results/) · [Gói caption-only](../../results/phase11_caption_la.20261122T154548Z.tar.gz)

### B.1. Điểm Phase 11 từng seed

| model | metric | mean | seed_sd | 42 | 1 | 2 |
| --- | --- | --- | --- | --- | --- | --- |
| caption_la | macro_f1_4 | 0.389541 | 0.005868 | 0.3838426143919116 | 0.39556514482655336 | 0.3892138577403188 |
| caption_la | macro_f1_3 | 0.519387 | 0.007824 | 0.5117901525225488 | 0.5274201931020711 | 0.518951810320425 |
| caption_la | accuracy | 0.722074 | 0.032864 | 0.7014627659574468 | 0.7599734042553191 | 0.7047872340425532 |
| caption_la | weighted_f1 | 0.736335 | 0.017746 | 0.727316054240379 | 0.7567799820764891 | 0.7249097189011651 |
| ca_ce | macro_f1_4 | 0.389954 | 0.023227 | 0.3748095718446215 | 0.37835637736144245 | 0.4166966157965766 |
| ca_ce | macro_f1_3 | 0.519939 | 0.030970 | 0.49974609579282864 | 0.5044751698152566 | 0.5555954877287688 |
| ca_ce | accuracy | 0.732713 | 0.046671 | 0.6881648936170213 | 0.78125 | 0.7287234042553191 |
| ca_ce | weighted_f1 | 0.732707 | 0.032498 | 0.7013860627061328 | 0.7662658814748178 | 0.7304698740158287 |
| ca_la | macro_f1_4 | 0.404243 | 0.013373 | 0.41407566863680234 | 0.4096371187281106 | 0.38901523924231435 |
| ca_la | macro_f1_3 | 0.538990 | 0.017830 | 0.5521008915157365 | 0.5461828249708142 | 0.5186869856564191 |
| ca_la | accuracy | 0.754876 | 0.009076 | 0.7486702127659575 | 0.7506648936170213 | 0.7652925531914894 |
| ca_la | weighted_f1 | 0.758296 | 0.003507 | 0.7577841167999216 | 0.7620318086887933 | 0.755073165284451 |

### B.2. Precision, recall, F1, số dự đoán đúng và số dự đoán từng lớp

| model | class | support | precision_mean | precision_seed_sd | recall_mean | recall_seed_sd | f1_mean | f1_seed_sd | correct_s42 | correct_s1 | correct_s2 | predicted_s42 | predicted_s1 | predicted_s2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| caption_la | not | 458 | 0.643714 | 0.018826 | 0.673217 | 0.012025 | 0.657962 | 0.009495 | 302 | 312 | 311 | 462 | 476 | 500 |
| caption_la | text | 7 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0 | 0 | 0 | 15 | 0 | 44 |
| caption_la | image | 40 | 0.081085 | 0.021377 | 0.150000 | 0.066144 | 0.097183 | 0.018687 | 8 | 3 | 7 | 141 | 31 | 78 |
| caption_la | multi | 999 | 0.837540 | 0.006107 | 0.772439 | 0.048858 | 0.803017 | 0.023085 | 745 | 828 | 742 | 886 | 997 | 882 |
| ca_ce | not | 458 | 0.599508 | 0.076624 | 0.697234 | 0.051407 | 0.640464 | 0.020799 | 342 | 295 | 321 | 633 | 430 | 561 |
| ca_ce | text | 7 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0 | 0 | 0 | 1 | 0 | 0 |
| ca_ce | image | 40 | 0.123407 | 0.146776 | 0.116667 | 0.104083 | 0.114467 | 0.117776 | 6 | 0 | 8 | 71 | 0 | 28 |
| ca_ce | multi | 999 | 0.839148 | 0.020244 | 0.778779 | 0.097066 | 0.804885 | 0.042518 | 687 | 880 | 767 | 799 | 1074 | 915 |
| ca_la | not | 458 | 0.702596 | 0.052686 | 0.617176 | 0.061807 | 0.653805 | 0.016534 | 298 | 300 | 250 | 450 | 439 | 328 |
| ca_la | text | 7 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0 | 0 | 0 | 0 | 19 | 5 |
| ca_la | image | 40 | 0.100637 | 0.019250 | 0.183333 | 0.101036 | 0.126348 | 0.044924 | 11 | 8 | 3 | 92 | 79 | 37 |
| ca_la | multi | 999 | 0.830059 | 0.033058 | 0.846180 | 0.045700 | 0.836818 | 0.004598 | 817 | 821 | 898 | 962 | 967 | 1134 |

### B.3. Khoảng tin cậy ghép cặp đầy đủ

| model | reference | class | metric | delta | ci95_low | ci95_high | delta_s42 | delta_s1 | delta_s2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ca_la | caption_la | all | macro_f1_4 | 0.014702 | -0.004027 | 0.032377 | 0.030233 | 0.014072 | -0.000199 |
| ca_la | caption_la | all | macro_f1_3 | 0.019603 | -0.005369 | 0.043169 | 0.040311 | 0.018763 | -0.000265 |
| ca_la | caption_la | all | accuracy | 0.032801 | 0.018839 | 0.046764 | 0.047207 | -0.009309 | 0.060505 |
| ca_la | caption_la | all | weighted_f1 | 0.021961 | 0.008891 | 0.034997 | 0.030468 | 0.005252 | 0.030163 |
| ca_la | caption_la | not | precision | 0.058882 | 0.032211 | 0.086125 | 0.008543 | 0.027909 | 0.140195 |
| ca_la | caption_la | not | recall | -0.056041 | -0.084633 | -0.027458 | -0.008734 | -0.026201 | -0.133188 |
| ca_la | caption_la | not | f1 | -0.004156 | -0.027512 | 0.018879 | -0.000134 | 0.000802 | -0.013137 |
| ca_la | caption_la | text | precision | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| ca_la | caption_la | text | recall | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| ca_la | caption_la | text | f1 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| ca_la | caption_la | image | precision | 0.019552 | -0.040457 | 0.074933 | 0.062828 | 0.004492 | -0.008663 |
| ca_la | caption_la | image | recall | 0.033333 | -0.058333 | 0.117117 | 0.075000 | 0.125000 | -0.100000 |
| ca_la | caption_la | image | f1 | 0.029165 | -0.038018 | 0.089244 | 0.078269 | 0.049947 | -0.040722 |
| ca_la | caption_la | multi | precision | -0.007481 | -0.017834 | 0.002580 | 0.008415 | 0.018526 | -0.049383 |
| ca_la | caption_la | multi | recall | 0.073740 | 0.057928 | 0.090118 | 0.072072 | -0.007007 | 0.156156 |
| ca_la | caption_la | multi | f1 | 0.033800 | 0.023072 | 0.044809 | 0.042797 | 0.005539 | 0.053065 |
| ca_la | ca_ce | all | macro_f1_4 | 0.014288 | 0.000768 | 0.028269 | 0.039266 | 0.031281 | -0.027681 |
| ca_la | ca_ce | all | macro_f1_3 | 0.019051 | 0.001025 | 0.037692 | 0.052355 | 0.041708 | -0.036909 |
| ca_la | ca_ce | all | accuracy | 0.022163 | 0.010417 | 0.034353 | 0.060505 | -0.030585 | 0.036569 |
| ca_la | ca_ce | all | weighted_f1 | 0.025589 | 0.014686 | 0.036828 | 0.056398 | -0.004234 | 0.024603 |
| ca_la | ca_ce | not | precision | 0.103088 | 0.081456 | 0.125462 | 0.121938 | -0.002675 | 0.190003 |
| ca_la | ca_ce | not | recall | -0.080058 | -0.102890 | -0.057649 | -0.096070 | 0.010917 | -0.155022 |
| ca_la | ca_ce | not | f1 | 0.013342 | -0.006482 | 0.032974 | 0.029440 | 0.004482 | 0.006103 |
| ca_la | ca_ce | text | precision | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| ca_la | ca_ce | text | recall | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| ca_la | ca_ce | text | f1 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| ca_la | ca_ce | image | precision | -0.022770 | -0.075485 | 0.027079 | 0.035058 | 0.101266 | -0.204633 |
| ca_la | ca_ce | image | recall | 0.066667 | 0.009259 | 0.126984 | 0.125000 | 0.200000 | -0.125000 |
| ca_la | ca_ce | image | f1 | 0.011880 | -0.034725 | 0.059547 | 0.058559 | 0.134454 | -0.157372 |
| ca_la | ca_ce | multi | precision | -0.009089 | -0.017815 | -0.000301 | -0.010552 | 0.029651 | -0.046364 |
| ca_la | ca_ce | multi | recall | 0.067401 | 0.054380 | 0.081381 | 0.130130 | -0.059059 | 0.131131 |
| ca_la | ca_ce | multi | f1 | 0.031932 | 0.022685 | 0.041523 | 0.069066 | -0.013813 | 0.040544 |
| ca_ce | caption_la | all | macro_f1_4 | 0.000414 | -0.019534 | 0.019647 | -0.009033 | -0.017209 | 0.027483 |
| ca_ce | caption_la | all | macro_f1_3 | 0.000552 | -0.026045 | 0.026197 | -0.012044 | -0.022945 | 0.036644 |
| ca_ce | caption_la | all | accuracy | 0.010638 | -0.003546 | 0.025044 | -0.013298 | 0.021277 | 0.023936 |
| ca_ce | caption_la | all | weighted_f1 | -0.003628 | -0.016584 | 0.009494 | -0.025930 | 0.009486 | 0.005560 |
| ca_ce | caption_la | not | precision | -0.044206 | -0.066223 | -0.022323 | -0.113395 | 0.030584 | -0.049807 |
| ca_ce | caption_la | not | recall | 0.024017 | -0.001574 | 0.049720 | 0.087336 | -0.037118 | 0.021834 |
| ca_ce | caption_la | not | f1 | -0.017498 | -0.037611 | 0.002370 | -0.029574 | -0.003680 | -0.019240 |
| ca_ce | caption_la | text | precision | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| ca_ce | caption_la | text | recall | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| ca_ce | caption_la | text | f1 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| ca_ce | caption_la | image | precision | 0.042322 | -0.029194 | 0.114961 | 0.027769 | -0.096774 | 0.195971 |
| ca_ce | caption_la | image | recall | -0.033333 | -0.119658 | 0.047619 | -0.050000 | -0.075000 | 0.025000 |
| ca_ce | caption_la | image | f1 | 0.017284 | -0.053964 | 0.084780 | 0.019710 | -0.084507 | 0.116650 |
| ca_ce | caption_la | multi | precision | 0.001608 | -0.010166 | 0.013222 | 0.018967 | -0.011125 | -0.003018 |
| ca_ce | caption_la | multi | recall | 0.006340 | -0.011405 | 0.023879 | -0.058058 | 0.052052 | 0.025025 |
| ca_ce | caption_la | multi | f1 | 0.001868 | -0.010305 | 0.013963 | -0.026269 | 0.019352 | 0.012521 |

### B.4. Ma trận nhầm lẫn Phase 11, mỗi hàng là nhãn benchmark

| model | seed | gold | not | text | image | multi |
| --- | --- | --- | --- | --- | --- | --- |
| caption_la | 42 | not | 302 | 5 | 33 | 118 |
| caption_la | 42 | text | 2 | 0 | 0 | 5 |
| caption_la | 42 | image | 14 | 0 | 8 | 18 |
| caption_la | 42 | multi | 144 | 10 | 100 | 745 |
| caption_la | 1 | not | 312 | 0 | 3 | 143 |
| caption_la | 1 | text | 2 | 0 | 0 | 5 |
| caption_la | 1 | image | 16 | 0 | 3 | 21 |
| caption_la | 1 | multi | 146 | 0 | 25 | 828 |
| caption_la | 2 | not | 311 | 12 | 15 | 120 |
| caption_la | 2 | text | 2 | 0 | 0 | 5 |
| caption_la | 2 | image | 18 | 0 | 7 | 15 |
| caption_la | 2 | multi | 169 | 32 | 56 | 742 |
| ca_ce | 42 | not | 342 | 1 | 18 | 97 |
| ca_ce | 42 | text | 6 | 0 | 0 | 1 |
| ca_ce | 42 | image | 20 | 0 | 6 | 14 |
| ca_ce | 42 | multi | 265 | 0 | 47 | 687 |
| ca_ce | 1 | not | 295 | 0 | 0 | 163 |
| ca_ce | 1 | text | 3 | 0 | 0 | 4 |
| ca_ce | 1 | image | 13 | 0 | 0 | 27 |
| ca_ce | 1 | multi | 119 | 0 | 0 | 880 |
| ca_ce | 2 | not | 321 | 0 | 8 | 129 |
| ca_ce | 2 | text | 6 | 0 | 0 | 1 |
| ca_ce | 2 | image | 14 | 0 | 8 | 18 |
| ca_ce | 2 | multi | 220 | 0 | 12 | 767 |
| ca_la | 42 | not | 298 | 0 | 34 | 126 |
| ca_la | 42 | text | 7 | 0 | 0 | 0 |
| ca_la | 42 | image | 10 | 0 | 11 | 19 |
| ca_la | 42 | multi | 135 | 0 | 47 | 817 |
| ca_la | 1 | not | 300 | 9 | 30 | 119 |
| ca_la | 1 | text | 2 | 0 | 0 | 5 |
| ca_la | 1 | image | 10 | 0 | 8 | 22 |
| ca_la | 1 | multi | 127 | 10 | 41 | 821 |
| ca_la | 2 | not | 250 | 5 | 4 | 199 |
| ca_la | 2 | text | 2 | 0 | 0 | 5 |
| ca_la | 2 | image | 5 | 0 | 3 | 32 |
| ca_la | 2 | multi | 71 | 0 | 30 | 898 |

### B.5. Báo cáo và artifact theo nhánh

| Nội dung | Báo cáo và artifact |
|---|---|
| Baseline và teacher CoT, các biến thể prompt, kNN, stacking, hiệu chỉnh prior | [Báo cáo thí nghiệm đầy đủ](experiment_report.md) · [Tiến độ và kết quả lịch sử](progress_report.md) |
| Thiết lập Phase 10, sanity checks, OOF, sàng lọc và finalist | [Giao thức và split](empirical_phase0.md) · [Kiểm tra hạ tầng](empirical_phase1.md) · [A/B/C](empirical_phase2.md) · [Xác nhận B1 và thẻ nguồn](empirical_phase3.md) · [Chốt finalist](empirical_phase4_freeze.md) · [Tổng hợp](empirical_analysis.md) |
| Phase 11 configs, từng seed và đổi đúng/sai | [Config đã resolve](p11_controlled/resolved_configs/) · [Per seed](p11_controlled/caption_vs_xattn_per_seed.csv) · [Paired stats](p11_controlled/paired_analysis.json) · [Flip theo lớp](p11_controlled/caption_vs_xattn_flips_by_class.csv) |
| Đổi ảnh, audit, pilot và số liệu paper | [Đổi ảnh](ws_a_image_dependence.md) · [Phiếu gốc](phase11_label_audit/) · [Manifest bảng paper](../paper_srw/MANIFEST.json) · [Bảng paper](../paper_srw/tables/) |
| Class weight + LA, rồi cRT (P13) | [Báo cáo](p13_la_cw_crt/REPORT.md) · [Giao thức](p13_la_cw_crt/PROTOCOL.md) · Output: `data/server/outputs/p13_la_cw_crt/` (`analysis_folds/`, `analysis_final/`, `_provenance/`) |
| cRT trên CE và LA (P14) | [Báo cáo](p14_ce_crt/REPORT.md) · [Giao thức](p14_ce_crt/PROTOCOL.md) · Output: `data/server/outputs/p14_ce_crt/` (`analysis_folds/`, `analysis_probe/`, `analysis_final/`, `_provenance/`) |
| Phân tích lỗi và khả năng mở rộng | [Phân tích lỗi theo lớp và OOF](../main/13_1_error_analysis.md) · [Kế hoạch dữ liệu thật](../main/12_1_real_world_data.md) |

## Phụ lục C. Bảng chi tiết theo thí nghiệm

Các bảng giữ đơn vị, tập đánh giá và cách làm tròn của nguồn ghi cạnh từng mục. Macro-F1 3 lớp bỏ `text`.

### C.1. Các baseline CoT và hiệu chỉnh prior trên validation

[Nguồn chi tiết](experiment_report.md)

| Cấu hình | Số seed | Macro-F1 | Macro-F1 bỏ text | Weighted-F1 | Accuracy | F1 `not-sarcasm` | F1 `text-sarcasm` | F1 `image-sarcasm` | F1 `multi-sarcasm` |
|---|---|---|---|---|---|---|---|---|---|
| `distill_flat_a` | 3 | 0.391 ± 0.011 | 0.521 ± 0.015 | 0.760 ± 0.022 | 0.758 ± 0.027 | 0.657 ± 0.030 | 0.000 ± 0.000 | 0.077 ± 0.069 | 0.830 ± 0.022 |
| `distill_flat_b` | 3 | 0.389 ± 0.014 | 0.518 ± 0.019 | 0.763 ± 0.010 | 0.771 ± 0.016 | 0.654 ± 0.017 | 0.000 ± 0.000 | 0.064 ± 0.061 | 0.836 ± 0.015 |
| `distill_hier_a` | 3 | 0.379 ± 0.003 | 0.506 ± 0.004 | 0.757 ± 0.016 | 0.766 ± 0.023 | 0.648 ± 0.006 | 0.000 ± 0.000 | 0.040 ± 0.035 | 0.830 ± 0.025 |
| `distill_hier_b` | 3 | 0.384 ± 0.006 | 0.512 ± 0.008 | 0.754 ± 0.011 | 0.758 ± 0.013 | 0.655 ± 0.025 | 0.000 ± 0.000 | 0.058 ± 0.053 | 0.821 ± 0.008 |
| `hier_cascade` | 3 | 0.380 ± 0.006 | 0.507 ± 0.008 | 0.764 ± 0.009 | 0.771 ± 0.016 | 0.671 ± 0.019 | 0.000 ± 0.000 | 0.018 ± 0.030 | 0.832 ± 0.019 |

| Cấu hình | Số seed | Macro-F1 | Macro-F1 bỏ text | Weighted-F1 | Accuracy | F1 `not-sarcasm` | F1 `text-sarcasm` | F1 `image-sarcasm` | F1 `multi-sarcasm` |
|---|---|---|---|---|---|---|---|---|---|
| `distill_flat_a` | 3 | 0.373 ± 0.006 | 0.498 ± 0.008 | 0.755 ± 0.010 | 0.773 ± 0.011 | 0.603 ± 0.019 | 0.000 ± 0.000 | 0.042 ± 0.043 | 0.848 ± 0.007 |
| `distill_flat_b` | 3 | 0.366 ± 0.008 | 0.488 ± 0.011 | 0.760 ± 0.011 | 0.783 ± 0.008 | 0.612 ± 0.030 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.853 ± 0.004 |
| `distill_hier_a` | 3 | 0.354 ± 0.013 | 0.472 ± 0.017 | 0.742 ± 0.016 | 0.769 ± 0.008 | 0.572 ± 0.048 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.845 ± 0.002 |
| `distill_hier_b` | 3 | 0.353 ± 0.010 | 0.471 ± 0.014 | 0.741 ± 0.014 | 0.769 ± 0.010 | 0.565 ± 0.038 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.847 ± 0.005 |
| `hier_cascade` | 3 | 0.358 ± 0.004 | 0.477 ± 0.005 | 0.748 ± 0.003 | 0.774 ± 0.005 | 0.584 ± 0.023 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.848 ± 0.007 |

### C.2. kNN với và không hiệu chỉnh prior, Macro-F1 3 lớp trên validation

[Nguồn chi tiết](experiment_report.md)

| Run | Chưa hiệu chỉnh prior | Prior, không kNN (λ = 1) | kNN tốt nhất | kNN, kiểm định chéo | Tham số | F1 `image`, λ = 1 | F1 `image`, kNN | sim láng giềng gần nhất | Tỉ lệ sim ≥ 0,9 | Trùng nhãn láng giềng |
|---|---|---|---|---|---|---|---|---|---|---|
| `distill_flat_a_s1` | 0.537 | 0.502 | 0.504 | 0.488 | k=50, τ=0.1, λ=0.9 | 0.040 | 0.044 | 0.790 | 0.013 | 0.616 |
| `distill_flat_a_s2` | 0.520 | 0.502 | 0.511 | 0.504 | k=5, τ=0.2, λ=0.5 | 0.085 | 0.057 | 0.604 | 0.001 | 0.632 |
| `distill_flat_a_s42` | 0.507 | 0.489 | 0.489 | 0.481 | k=20, τ=0.1, λ=0.7 | 0.000 | 0.000 | 0.832 | 0.035 | 0.621 |
| `distill_hier_b_s1` | 0.512 | 0.460 | 0.482 | 0.480 | k=5, τ=0.1, λ=0.5 | 0.000 | 0.000 | 0.722 | 0.003 | 0.630 |
| `distill_hier_b_s2` | 0.519 | 0.466 | 0.501 | 0.501 | k=5, τ=0.2, λ=0.5 | 0.000 | 0.062 | 0.725 | 0.003 | 0.636 |
| `distill_hier_b_s42` | 0.504 | 0.486 | 0.493 | 0.482 | k=10, τ=0.1, λ=0.7 | 0.000 | 0.000 | 0.808 | 0.017 | 0.616 |
| `hier_cascade_s1` | 0.499 | 0.477 | 0.488 | 0.480 | k=5, τ=0.05, λ=0.5 | 0.000 | 0.000 | 0.817 | 0.018 | 0.604 |
| `hier_cascade_s2` | 0.514 | 0.483 | 0.492 | 0.490 | k=5, τ=0.05, λ=0.5 | 0.000 | 0.000 | 0.802 | 0.019 | 0.633 |
| `hier_cascade_s42` | 0.507 | 0.472 | 0.484 | 0.480 | k=5, τ=0.1, λ=0.5 | 0.000 | 0.000 | 0.814 | 0.020 | 0.607 |

| Run | Chưa hiệu chỉnh prior | Prior, không kNN (λ = 1) | kNN tốt nhất | kNN, kiểm định chéo | Tham số | F1 `image`, λ = 1 | F1 `image`, kNN | sim láng giềng gần nhất | Tỉ lệ sim ≥ 0,9 | Trùng nhãn láng giềng |
|---|---|---|---|---|---|---|---|---|---|---|
| `distill_flat_a_s1` | 0.537 | 0.537 | 0.540 | 0.529 | k=20, τ=0.05, λ=0.9 | 0.102 | 0.106 | 0.790 | 0.013 | 0.616 |
| `distill_flat_a_s2` | 0.520 | 0.520 | 0.528 | 0.500 | k=50, τ=0.2, λ=0.5 | 0.130 | 0.120 | 0.604 | 0.001 | 0.632 |
| `distill_flat_a_s42` | 0.507 | 0.507 | 0.509 | 0.503 | k=50, τ=0.05, λ=0.9 | 0.000 | 0.000 | 0.832 | 0.035 | 0.621 |
| `distill_hier_b_s1` | 0.512 | 0.512 | 0.539 | 0.516 | k=10, τ=0.05, λ=0.9 | 0.069 | 0.133 | 0.722 | 0.003 | 0.630 |
| `distill_hier_b_s2` | 0.519 | 0.519 | 0.534 | 0.512 | k=50, τ=0.05, λ=0.5 | 0.105 | 0.118 | 0.725 | 0.003 | 0.636 |
| `distill_hier_b_s42` | 0.504 | 0.504 | 0.507 | 0.505 | k=10, τ=0.1, λ=0.9 | 0.000 | 0.000 | 0.808 | 0.017 | 0.616 |
| `hier_cascade_s1` | 0.499 | 0.499 | 0.504 | 0.499 | k=10, τ=0.2, λ=0.5 | 0.000 | 0.000 | 0.817 | 0.018 | 0.604 |
| `hier_cascade_s2` | 0.514 | 0.514 | 0.517 | 0.493 | k=50, τ=0.1, λ=0.5 | 0.053 | 0.065 | 0.802 | 0.019 | 0.633 |
| `hier_cascade_s42` | 0.507 | 0.507 | 0.509 | 0.507 | k=10, τ=0.05, λ=0.9 | 0.000 | 0.000 | 0.814 | 0.020 | 0.607 |

### C.3. Stacking, Macro-F1 3 lớp, seed 42

[Nguồn chi tiết](experiment_report.md)

| Cách | Out-of-fold trên train | Val | Val, hiệu chỉnh prior | F1 `image`, val |
|---|---|---|---|---|
| Model `text` riêng | 0.496 | 0.504 | 0.479 | 0.000 |
| Model `image` riêng | 0.435 | 0.467 | 0.476 | 0.000 |
| Model `multi` riêng | 0.526 | 0.507 | 0.489 | 0.000 |
| Trung bình xác suất 3 model |  | 0.500 | 0.484 | 0.000 |
| Stacking, tốt nhất trên val (0.01, none, False) |  | 0.505 |  | 0.000 |
| Stacking, kiểm định chéo trong val |  | 0.503 |  | 0.000 |

### C.4. Toàn bộ lượt teacher trên pilot cân bằng 160 mẫu

[Nguồn chi tiết](experiment_report.md)

| Lần chạy | Teacher | Prompt | Số mẫu | Accuracy | Macro-F1 | F1 `not-sarcasm` | F1 `text-sarcasm` | F1 `image-sarcasm` | F1 `multi-sarcasm` | Parse lỗi | Giây/lần sinh |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `pilot_dev_v1_4bit` | Qwen/Qwen2.5-VL-7B-Instruct | v1 | 160 | 0.269 | 0.190 | 0.393 | 0.115 | 0.000 | 0.250 | 0.0% | 1.6 |
| `pilot_dev_v2_4bit` | Qwen/Qwen2.5-VL-7B-Instruct | v2 | 160 | 0.256 | 0.161 | 0.384 | 0.047 | 0.000 | 0.215 | 0.6% | 1.7 |
| `pilot_dev_v3_4bit` | Qwen/Qwen2.5-VL-7B-Instruct | v3 | 160 | 0.263 | 0.160 | 0.405 | 0.048 | 0.000 | 0.188 | 0.0% | 1.8 |
| `pilot_dev_v4_4bit` | Qwen/Qwen2.5-VL-7B-Instruct | v4 | 160 | 0.256 | 0.165 | 0.369 | 0.000 | 0.000 | 0.289 | 0.6% | 2.2 |
| `pilot_dev_v5_4bit` | Qwen/Qwen2.5-VL-7B-Instruct | v5 | 160 | 0.256 | 0.180 | 0.347 | 0.047 | 0.000 | 0.326 | 2.5% | 3.4 |
| `pilot_dev_v5_gemini` | gemini-pro-latest | v5 | 160 | 0.487 | 0.480 | 0.442 | 0.411 | 0.637 | 0.430 | 0.0% | 12.8 |
| `pilot_dev_v6_gemini-3.5-flash-lite` | gemini-3.5-flash-lite | v6 | 160 | 0.438 | 0.434 | 0.390 | 0.426 | 0.565 | 0.353 | 2.5% | 1.7 |
| `pilot_dev_v6nodesc_gemini-3.5-flash-lite` | gemini-3.5-flash-lite | v6_nodesc | 160 | 0.487 | 0.474 | 0.463 | 0.375 | 0.660 | 0.400 | 1.9% | 1.9 |

### C.5. Toàn bộ lượt teacher trên natural-dev 500 mẫu

[Nguồn chi tiết](experiment_report.md)

| Lần chạy | Teacher | Prompt | Số mẫu | Accuracy | Macro-F1 | F1 `not-sarcasm` | F1 `text-sarcasm` | F1 `image-sarcasm` | F1 `multi-sarcasm` | Parse lỗi | Giây/lần sinh |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `natural_dev_v6_gemini-3.5-flash-lite` | gemini-3.5-flash-lite | v6 | 500 | 0.500 | 0.318 | 0.677 | 0.000 | 0.096 | 0.500 | 2.6% | 2.3 |
| `natural_dev_v6nodesc_gemini-3.5-flash-lite` | gemini-3.5-flash-lite | v6_nodesc | 500 | 0.496 | 0.317 | 0.678 | 0.000 | 0.095 | 0.494 | 1.6% | 1.7 |
| `natural_dev_v7_gemini-3.5-flash-lite` | gemini-3.5-flash-lite | v7 | 500 | 0.588 | 0.346 | 0.677 | 0.000 | 0.098 | 0.609 | 2.0% | 1.8 |
| `natural_dev_v7_qwen3-vl-8b` | Qwen/Qwen3-VL-8B-Instruct | v7 | 500 | 0.468 | 0.204 | 0.208 | 0.000 | 0.000 | 0.606 | 1.8% | 8.5 |
| `natural_dev_v8_gemini-3.5-flash-lite` | gemini-3.5-flash-lite | v8 | 500 | 0.568 | 0.326 | 0.655 | 0.000 | 0.047 | 0.602 | 2.6% | 2.4 |
| `natural_dev_v9_qwen3-vl-8b` | Qwen/Qwen3-VL-8B-Instruct | v9 | 500 | 0.506 | 0.231 | 0.302 | 0.000 | 0.000 | 0.623 | 0.2% | 7.7 |

### C.6. Teacher trên public test 1.413 mẫu

[Nguồn chi tiết](experiment_report.md)

| Lần chạy | Teacher | Prompt | Số mẫu | Accuracy | Macro-F1 | F1 `not-sarcasm` | F1 `text-sarcasm` | F1 `image-sarcasm` | F1 `multi-sarcasm` | Parse lỗi | Giây/lần sinh |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `val_v8_gemini-3.5-flash-lite` | gemini-3.5-flash-lite | v8 | 1413 | 0.589 | 0.339 | 0.561 | 0.000 | 0.097 | 0.699 | 3.4% | 2.4 |
| `val_zero_shot_v6_gemini-3.5-flash-lite` | gemini-3.5-flash-lite | v6 | 1413 | 0.420 | 0.286 | 0.565 | 0.000 | 0.075 | 0.501 | 3.0% | 2.2 |

### C.7. Lọc dữ liệu, từng seed và chênh lệch qua seed

[Nguồn chi tiết](../main/7_2_noise_filtering_results.md)

| Mô hình | Bản train | Val macro-F1 | **Test macro-F1** | VRAM |
|---|---|---|---|---|
| Text-only | orig | 0.392 ± 0.013 | **0.386 ± 0.009** | 3,31 GB |
| Text-only | clean | 0.393 ± 0.014 | 0.376 ± 0.015 | 3,31 GB |
| Text-only | cleancl | 0.403 ± 0.016 | 0.380 ± 0.005 | 3,31 GB |
| Image-only | orig | 0.343 ± 0.006 | 0.346 ± 0.009 | 1,65 GB |
| Image-only | clean | 0.349 ± 0.005 | 0.342 ± 0.020 | 1,65 GB |
| Image-only | cleancl | 0.349 ± 0.001 | **0.351 ± 0.005** | 1,65 GB |

| Mô hình | Bản | s42 | s1 | s2 |
|---|---|---|---|---|
| Text-only | orig | 0.3893 | 0.3926 | 0.3759 |
| Text-only | clean | 0.3917 | 0.3616 | 0.3754 |
| Text-only | cleancl | 0.3781 | 0.3855 | 0.3775 |
| Image-only | orig | 0.3544 | 0.3375 | 0.3469 |
| Image-only | clean | 0.3194 | 0.3515 | 0.3546 |
| Image-only | cleancl | 0.3512 | 0.3557 | 0.3464 |

| Mô hình | Bản | s42 | s1 | s2 | Trung bình |
|---|---|---|---|---|---|
| Text-only | clean | +0.002 | −0.031 | −0.001 | −0.010 |
| Text-only | cleancl | −0.011 | −0.007 | +0.002 | −0.005 |
| Image-only | clean | −0.035 | +0.014 | +0.008 | −0.005 |
| Image-only | cleancl | −0.003 | +0.018 | −0.001 | +0.005 |

### C.8. Kaggle imbalance, seed 42 trên validation

[Nguồn chi tiết](../main/8_1_imbalance.md)

| ID | Kỹ thuật | **Val macro-F1 (4 lớp)** | Val 3 lớp | Weighted-F1 | Accuracy | Δ so với B0 |
|---|---|---|---|---|---|---|
| B0 | CE | 0.3969 | 0.5292 | 0.7184 | 0.7113 | 0 |
| B1 | Class weight | 0.4141 | 0.5521 | 0.7581 | 0.7551 | +0.0172 |
| **B2** | Oversampling √ | **0.4151** | **0.5535** | 0.7396 | 0.7353 | **+0.0182** |
| B3 | Focal γ = 2 | 0.3654 | 0.4872 | 0.7546 | 0.7714 | −0.0315 |
| B4 | Augmentation | 0.3702 | 0.4935 | 0.7475 | 0.7488 | −0.0268 |
| B5 | Augmentation + class weight | 0.3915 | 0.5220 | 0.7218 | 0.7098 | −0.0054 |

| ID | P not | R not | F1 not | P image | R image | F1 image | P multi | R multi | F1 multi |
|---|---|---|---|---|---|---|---|---|---|
| B0 | 0.554 | 0.742 | 0.634 | 0.179 | 0.179 | 0.179 | 0.847 | 0.713 | 0.775 |
| B1 | 0.720 | 0.575 | 0.639 | 0.130 | **0.321** | 0.186 | 0.811 | **0.854** | **0.832** |
| B2 | 0.594 | 0.692 | 0.640 | **0.222** | 0.214 | **0.218** | 0.837 | 0.772 | 0.803 |
| B3 | 0.718 | 0.548 | 0.621 | 0.000 | 0.000 | 0.000 | 0.788 | 0.900 | 0.840 |
| B4 | 0.591 | 0.792 | 0.677 | 0.000 | 0.000 | 0.000 | 0.863 | 0.752 | 0.804 |
| B5 | 0.592 | 0.679 | 0.632 | 0.109 | 0.250 | 0.152 | 0.830 | 0.739 | 0.782 |

### C.9. Phase 10 A, các cặp đối chiếu có khai báo

[Nguồn chi tiết](../main/10_2_exp_a_modality_contributions.md)

| Contrast | Δ (TB seed) | Từng seed (1, 2, 42) | 95% CI | p | p Holm | Group 95% CI |
|---|---|---|---|---|---|---|
| C − T | **+0.019** | +0.013 +0.030 +0.013 | [−0.006, +0.042] | 0.13 | 0.79 | [−0.000, +0.043] |
| O − T | +0.003 | +0.011 −0.002 −0.001 | [−0.012, +0.015] | 0.63 | 1.00 | [−0.009, +0.018] |
| D − T | −0.008 | −0.018 −0.001 −0.005 | [−0.023, +0.007] | 0.36 | 1.00 | [−0.030, +0.014] |
| OD − O | +0.003 | +0.002 +0.003 +0.005 | [−0.011, +0.019] | 0.70 | 1.00 | [−0.016, +0.024] |
| OD − D | +0.014 | +0.030 +0.003 +0.009 | [−0.008, +0.039] | 0.25 | 1.00 | [−0.015, +0.048] |
| M − OD | +0.005 | +0.002 +0.013 −0.001 | [−0.013, +0.023] | 0.56 | 1.00 | [−0.019, +0.027] |

### C.10. Phase 10 B, đầy đủ phép thay đầu vào

[Nguồn chi tiết](../main/10_3_exp_b_input_dependence.md)

| Mô hình | Can thiệp | Flip rate | TV | Flip theo lớp gốc: not / image / multi |
|---|---|---|---|---|
| C | thay pixel | **0.199** [0.173–0.229] | 0.191 | 0.229 / **0.362** / 0.180 |
| M | thay riêng pixel | 0.090 [0.073–0.121] | 0.085 | 0.115 / 0.148 / 0.077 |
| M | thay riêng OCR | 0.096 [0.042–0.172] | 0.097 | 0.115 / 0.160 / 0.085 |
| M | thay riêng mô tả | 0.068 [0.031–0.130] | 0.064 | 0.083 / 0.079 / 0.060 |
| M | thay pixel + OCR + mô tả | 0.183 [0.140–0.269] | 0.172 | 0.230 / 0.276 / 0.158 |
| M | bỏ OCR | 0.086 [0.064–0.126] | 0.096 | 0.099 / 0.143 / 0.079 |
| M | bỏ mô tả | 0.067 [0.038–0.115] | 0.070 | 0.079 / 0.083 / 0.062 |
| C + B1 | thay pixel | 0.22 [0.18–0.28] | – | image 0.31 |

### C.11. Phase 10 C, OOF và xác nhận B1

[Nguồn chi tiết](../main/10_4_exp_c_imbalance_augmentation.md)

| ID | Pooled OOF macro-F1 | Từng fold | F1 not | F1 text (77) | F1 image (442) | P / R image | F1 multi |
|---|---|---|---|---|---|---|---|
| B0 | 0.381 | 0.346 0.387 0.400 | 0.722 | 0.000 | 0.171 | 0.30 / 0.12 | 0.633 |
| **B1** | **0.389** | 0.375 0.390 0.401 | 0.713 | 0.000 | 0.199 | 0.22 / 0.18 | 0.646 |
| B2 | 0.385 | 0.386 0.380 0.392 | 0.707 | 0.000 | 0.204 | 0.17 / 0.25 | 0.629 |
| B3 | 0.371 | 0.376 0.365 0.360 | 0.719 | 0.000 | 0.145 | 0.23 / 0.11 | 0.619 |

| Contrast | Δ | 95% CI | Group 95% CI |
|---|---|---|---|
| B1 − B0 | +0.008 | [−0.004, +0.019] | [−0.007, +0.024] |
| B2 − B0 | +0.004 | [−0.008, +0.016] | [−0.014, +0.023] |
| B3 − B0 | −0.011 | [−0.023, +0.001] | [−0.032, +0.015] |

| Mô hình | Macro-F1 (4 lớp) | Weighted-F1 | Accuracy | F1 not | F1 image (28) | Recall image | F1 multi |
|---|---|---|---|---|---|---|---|
| C (CE) | 0.399 ± 0.008 | 0.746 | 0.749 | 0.635 | 0.146 | 0.12 | 0.816 |
| **C + B1** | **0.416 ± 0.019** | 0.751 | 0.754 | 0.636 | 0.206 | 0.18 | 0.822 |

| Contrast | Δ | Từng seed (1, 2, 42) | 95% CI | p Holm | Group 95% CI |
|---|---|---|---|---|---|
| C + B1 − C | +0.017 | +0.037 −0.002 +0.015 | [−0.006, +0.041] | 0.16 | [−0.012, +0.040] |

| Mô hình | Macro-F1 | 3 lớp | F1 image (40) | Recall image |
|---|---|---|---|---|
| C | 0.369 ± 0.011 | 0.492 | 0.027 | – |
| C + B1 | 0.380 ± 0.007 | 0.507 | 0.057 | 0.04 |

### C.12. Phase 10 D, thẻ nguồn và tín hiệu bề mặt

[Nguồn chi tiết](../main/10_5_exp_d_source_surface_cues.md)

| Thẻ | Train | Val |
|---|---|---|
| `interpool` | 468 bài, 59% `multi` (toàn tập 39%) | 90 bài, 80% `multi` (toàn tập 67%) |
| `voz` | 222 bài, 12% `image` (toàn tập 4%) | 105 bài, 60% `not` (toàn tập 31%) |

| Mô hình | Xoá thẻ nguồn (193) | Xoá hashtag + chữ ký (313) | Xoá emoji + dấu câu lặp (831) |
|---|---|---|---|
| T | đổi 24%, ΔF1 −0.009 | 20%, −0.010 | 12%, **−0.035** |
| C | 23%, −0.008 | 17%, −0.008 | 12%, −0.020 |
| M | 26%, −0.008 | 20%, −0.008 | 12%, −0.017 |
| C + B1 | 19%, −0.010 | 15%, −0.008 | 10%, −0.021 |

| Mô hình | Có thẻ | Không thẻ | Weighted-F1 (không thẻ) | F1 image (không thẻ) |
|---|---|---|---|---|
| T | 0.381 ± 0.007 | 0.373 ± 0.008 | 0.754 | 0.017 |
| C | 0.399 ± 0.008 | 0.385 ± 0.018 | 0.741 | 0.098 |

| Contrast | Δ | Từng seed (1, 2, 42) | 95% CI | p Holm | Group 95% CI |
|---|---|---|---|---|---|
| T không thẻ − T | −0.008 | −0.023 −0.004 +0.004 | [−0.025, +0.010] | 0.55 | [−0.031, +0.020] |
| C không thẻ − C | −0.014 | −0.021 −0.035 +0.014 | [−0.039, +0.007] | 0.55 | [−0.036, +0.008] |

### C.13. Phase 10 E, chuyển giao B1 và CI finalist

[Nguồn chi tiết](../main/10_6_exp_e_targeted_improvement.md)

| Contrast | Δ | Từng seed (1, 2, 42) | 95% CI | p Holm | Group 95% CI |
|---|---|---|---|---|---|
| T + B1 − T | **+0.031** | +0.014 +0.051 +0.028 | **[+0.008, +0.056]** | **0.002** | [−0.001, +0.069] |
| M + B1 − M | +0.009 | +0.002 +0.001 +0.022 | [−0.016, +0.032] | 0.51 | [−0.026, +0.041] |
| *thăm dò:* C + B1 − T + B1 | +0.005 | +0.036 −0.022 +0.000 | [−0.021, +0.030] | 0.72 | [−0.025, +0.046] |

| Mô hình (val) | Macro-F1 | F1 image | Recall image |
|---|---|---|---|
| T | 0.381 ± 0.007 | 0.070 | 0.05 |
| T + B1 | 0.412 ± 0.013 | 0.180 | 0.14 |
| M | 0.391 ± 0.011 | 0.077 | 0.13 |
| M + B1 | 0.400 ± 0.007 | 0.152 | 0.15 |

| Contrast | Δ | Từng seed (1, 2, 42) | 95% CI | p Holm | Group 95% CI | Kết luận |
|---|---|---|---|---|---|---|
| C + B1 − C | +0.011 | +0.012 +0.015 +0.007 | [−0.002, +0.025] | 0.16 | [−0.003, +0.027] | chưa kết luận được; cùng chiều mọi seed, đạt mục tiêu +1 điểm |
| C − T | +0.010 | +0.034 −0.013 +0.010 | [−0.001, +0.022] | 0.16 | [−0.001, +0.023] | chưa kết luận được |
| T + B1 − T | +0.007 | +0.015 +0.001 +0.004 | [+0.000, +0.014] | 0.14 | [−0.000, +0.016] | chưa kết luận được; dưới mục tiêu +1 điểm |
| C + B1 − T + B1 | +0.015 | +0.031 +0.001 +0.012 | [−0.000, +0.030] | 0.16 | [−0.000, +0.031] | chưa kết luận được; **không ủng hộ** giả thuyết ở mục 3 |

### C.14. Hướng lật dự đoán khi đổi và che ảnh Phase 11

[Nguồn chi tiết](ws_a_image_dependence.md)

| Arm | Gold | Random swap: sarc→not / not→sarc / between sarc | Mean mask: sarc→not / not→sarc / between sarc |
|---|---|---|---|
| X-attn + LA | not (458) | 0.053 / 0.151 / 0.013 | 0.205 / 0.023 / 0.009 |
| | image (40) | 0.160 / 0.078 / 0.025 | 0.383 / 0.008 / 0.017 |
| | multi (999) | 0.062 / 0.053 / 0.012 | 0.377 / 0.010 / 0.021 |
| X-attn + CE | not (458) | 0.055 / 0.099 / 0.008 | 0.120 / 0.011 / 0.003 |
| | image (40) | 0.137 / 0.050 / 0.035 | 0.267 / 0.008 / 0.017 |
| | multi (999) | 0.090 / 0.064 / 0.009 | 0.160 / 0.024 / 0.019 |

## Công cụ biên tập

Bản tổng hợp sử dụng hướng dẫn scientific-writing trong Scientific Agent Skills để kiểm tra nguồn, mẫu số và giới hạn diễn giải. [Kassis, Agarwal, He, Patel và Brueckner (2026)](https://arxiv.org/abs/2609.00065)
