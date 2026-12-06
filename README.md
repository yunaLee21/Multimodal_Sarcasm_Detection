# Multimodal Sarcasm Detection trên mạng xã hội Việt Nam (ViMMSD)

### Tổng quan

- Đồ án nghiên cứu về bài toán phát hiện mỉa mai trong bài đăng mạng xã hội tiếng Việt gồm **ảnh và caption** (multimodal), sử dụng bộ dữ liệu ViMMSD (Vietnamese Multimodal Sarcasm Detection) của UIT Data Science Challenge năm 2024.
- Trong những thực nghiệm đầu tiên, mô hình chỉ đọc caption đã đạt khoảng **0,390 Macro-F1** trên private test. Từ kết quả này, đồ án tập trung tìm hiểu ảnh bổ sung được thông tin gì cho mô hình và vì sao lớp `text-sarcasm` vẫn khó phát hiện.
- Dataset: [ViMMSD trên Kaggle](https://www.kaggle.com/datasets/hhhoang/vimmsd-dataset).

### Người thực hiện

- **Môn học:** IE403 - Khai thác dữ liệu truyền thông xã hội
- **Sinh viên thực hiện:**
    - Lê Thị Thanh Trúc 23521667
    - Vũ Thị Ngọc Mai 23520913
    - Lê Nguyễn Hồng Phúc 23521199
    - Nguyễn Thị Yến Nhi 23521112
- **Giảng viên hướng dẫn:** TS. Nguyễn Văn Kiệt

## 1. Câu hỏi nghiên cứu và kết quả chính

### RQ1: Ảnh bổ sung được thông tin gì cho mô hình và giúp cải thiện những lớp nào?

- Khi giữ nguyên caption và thay ảnh bằng một ảnh ngẫu nhiên, **15,9%** dự đoán của mô hình cross-attention thay đổi.
- Trong thí nghiệm đối chứng giữa caption-only và cross-attention, khi cả hai mô hình cùng sử dụng Logit Adjustment (LA), việc bổ sung ảnh giúp tăng **0,015 Macro-F1**, với khoảng tin cậy (Confidence Interval – CI) 95% là **[−0,004; +0,032]**.
- `multi-sarcasm` là lớp có mức cải thiện rõ nhất khi bổ sung ảnh, với **+0,034 F1** và kết quả tăng ở cả ba seed.

Thí nghiệm thay ảnh cho thấy dự đoán của mô hình có phụ thuộc vào đầu vào ảnh, nhưng chưa xác định được những chi tiết cụ thể nào trong ảnh được sử dụng để nhận diện mỉa mai.

Tham khảo: [Cross-attention](https://arxiv.org/abs/1706.03762), [Logit Adjustment](https://research.google/pubs/long-tail-learning-via-logit-adjustment/).

### RQ2: Các phương pháp xử lý mất cân bằng dữ liệu giúp cải thiện Macro-F1 đến đâu?

- Khi giữ nguyên kiến trúc cross-attention và thay Cross-Entropy (CE) bằng LA, Macro-F1 tăng **0,014**, với CI 95% tính theo mẫu là **[+0,001; +0,028]**.
- Kết quả cao nhất trên private test là **0,4288 Macro-F1** (seed 42, checkpoint epoch 6). Cấu hình này sử dụng PhoBERT-base và CLIP ViT-B/32 đóng băng, cross-attention hai chiều, LA với τ = 1 và hiệu chỉnh xác suất theo từng lớp trên validation.
- Trước khi hiệu chỉnh xác suất, Macro-F1 trung bình trên ba seed là **0,4193 ± 0,0107**. Khi áp dụng bộ hệ số hiệu chỉnh của seed 42 cho cả ba seed, kết quả trung bình là **0,4126**.

Tham khảo: [Cross-Entropy](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html), [PhoBERT](https://aclanthology.org/2020.findings-emnlp.92/), [CLIP (Contrastive Language–Image Pre-training)](https://proceedings.mlr.press/v139/radford21a.html), [ViT (Vision Transformer)](https://arxiv.org/abs/2010.11929).

### RQ3: Vì sao lớp `text-sarcasm` vẫn khó nhận diện sau khi áp dụng các phương pháp cân bằng lớp?

- Trong P14, Classifier Retraining (cRT) được dùng để kiểm tra liệu việc huấn luyện lại classification head trên các đặc trưng cố định có giúp nhận diện lớp hiếm tốt hơn không. Với mô hình CE, số dự đoán `text-sarcasm` tăng từ **24 lên 90** trên OOF (Out-of-Fold), nhưng cả trước và sau cRT đều không có dự đoán đúng nào trong số 77 mẫu thuộc lớp này (**0/77**).
- Linear probe trên các đặc trưng học bằng CE và LA lần lượt đạt AP (Average Precision) **0,0088** và **0,0086**, khá gần với tỷ lệ xuất hiện của lớp `text-sarcasm` trong dữ liệu (**0,0071**).

Kết quả cho thấy khả năng phân biệt lớp `text-sarcasm` trên những biểu diễn đã thử còn hạn chế và việc huấn luyện lại classifier chưa đủ để giải quyết vấn đề. Ảnh hưởng riêng của số lượng mẫu, độ nhất quán của nhãn và cách học biểu diễn vẫn cần được kiểm tra thêm.

Tham khảo: [Classifier Retraining](https://openreview.net/forum?id=r1gRTCVFvB), [Out-of-Fold predictions](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.cross_val_predict.html), [Average Precision](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html).

## 2. Dataset và Evaluation

### Phân bố dữ liệu

| Split | Mục đích sử dụng | `not-sarcasm` | `text-sarcasm` | `image-sarcasm` | `multi-sarcasm` | Tổng |
|---|---|---:|---:|---:|---:|---:|
| Train | Huấn luyện | 6.062 | 77 | 442 | 4.224 | 10.805 |
| Public test | Validation hoặc theo dõi kết quả, tùy thực nghiệm | 442 | 1 | 28 | 942 | 1.413 |
| Private test | Đánh giá trên tập test chính thức | 458 | 7 | 40 | 999 | 1.504 |

ViMMSD có sự chênh lệch lớn về số lượng mẫu giữa các lớp. Đặc biệt, `text-sarcasm` chỉ có 77 mẫu trong tập train, trong khi `not-sarcasm` có tới 6.062 mẫu.

### Cách đánh giá

- **Metric chính:** Macro-F1 (Macro-averaged F1-score), được tính bằng cách lấy trung bình F1-score của cả bốn lớp với trọng số bằng nhau, không phụ thuộc vào số lượng mẫu của từng lớp.
- **Metric bổ sung:** precision, recall, F1-score, support (số mẫu) của từng lớp và confusion matrix.
- **Grouped cross-validation:** trong các thực nghiệm sử dụng OOF, mỗi mẫu được đánh giá bởi mô hình huấn luyện trên các fold còn lại. Những mẫu có caption hoặc ảnh trùng nhau được xếp theo nhóm khi chia fold.

Private test đã được sử dụng để xem kết quả trong quá trình nghiên cứu và chỉ có **7 mẫu `text-sarcasm`**. Vì vậy, kết quả của lớp này có thể thay đổi đáng kể chỉ với một dự đoán đúng hoặc sai thêm.

Tham khảo: [Evaluation metrics](https://scikit-learn.org/stable/modules/model_evaluation.html).

## 3. Kỹ thuật sử dụng

Các mô hình được thử nghiệm theo ba hướng chính: phân loại từ một modality (caption hoặc ảnh), kết hợp đặc trưng từ cả hai modality (multimodal fusion), và sử dụng các mô hình đa phương thức có sẵn thông qua prompting. Ngoài kiến trúc mô hình, các thực nghiệm còn tập trung vào xử lý mất cân bằng dữ liệu và phân tích vai trò của từng modality đối với dự đoán.

### Data Preprocessing & Feature Extraction

| Kỹ thuật / Mô hình | Cách sử dụng |
|---|---|
| [EDA (Exploratory Data Analysis)](https://www.itl.nist.gov/div898/handbook/eda/eda.htm) | Khảo sát dữ liệu, kiểm tra ảnh và phân bố các lớp trước khi huấn luyện. |
| Text preprocessing & VnCoreNLP | Chuẩn hóa caption, xử lý emoji và tách từ tiếng Việt. |
| Image preprocessing | Chuẩn hóa ảnh đầu vào cho các mô hình thị giác. |
| [OCR (Optical Character Recognition)](https://www.paddleocr.ai/) | Trích xuất chữ xuất hiện trong ảnh bằng PaddleOCR và VietOCR để bổ sung thông tin cho nhánh text. |
| Image captioning – Vintern-1B | Sinh mô tả nội dung ảnh dưới dạng văn bản để thử nghiệm cùng caption và OCR. |
| [PhoBERT-base](https://aclanthology.org/2020.findings-emnlp.92/) | Trích xuất đặc trưng từ văn bản tiếng Việt; thử cả frozen encoder và fine-tuning. |
| [CLIP ViT-B/32](https://proceedings.mlr.press/v139/radford21a.html), [ViT](https://arxiv.org/abs/2010.11929) & Vintern | Các mô hình được thử nghiệm ở nhánh ảnh. CLIP ViT-B/32 cũng được sử dụng làm image encoder trong các mô hình fusion với PhoBERT-base. |

### Model Architecture & Multimodal Fusion

| Kỹ thuật | Cách sử dụng |
|---|---|
| Unimodal classification | Phân loại chỉ từ caption hoặc ảnh để làm baseline cho các mô hình đa phương thức. Nhánh text cũng có các cấu hình mở rộng với OCR và mô tả ảnh. |
| Concatenation (Concat) + [MLP (Multilayer Perceptron)](https://scikit-learn.org/stable/modules/neural_networks_supervised.html) | Nối feature vector của caption và ảnh thành một vector chung, sau đó đưa qua MLP để dự đoán nhãn. Đây là cách fusion trực tiếp, không sử dụng attention giữa hai modality. |
| [Cross-Attention](https://arxiv.org/abs/1706.03762) | Cho phép đặc trưng của một modality truy vấn thông tin từ modality còn lại. Trong cơ chế attention, query (Q) đến từ một modality, còn key (K) và value (V) đến từ modality kia. |
| Bidirectional Cross-Attention | Sử dụng cross-attention theo cả hai chiều (text truy vấn ảnh và ảnh truy vấn text), sau đó kết hợp đặc trưng để phân loại. Đây là hướng fusion được sử dụng trong cấu hình đạt Macro-F1 cao nhất trên private test. |
| Frozen encoders & Fine-tuning | So sánh việc giữ nguyên trọng số encoder với việc mở block cuối hoặc fine-tune encoder ở các cấu hình tương ứng. |
| Flat, Soft Hierarchical & Cascade Classification | So sánh phân loại trực tiếp theo bốn nhãn với cách tổ chức dự đoán qua các cấp hoặc các bước phân loại liên tiếp. |

Cấu hình đạt kết quả cao nhất sử dụng PhoBERT-base và CLIP ViT-B/32 đóng băng để lấy đặc trưng từ caption và ảnh. Hai nhánh đặc trưng được kết hợp thông qua bidirectional cross-attention trước khi đưa vào classification head. Mô hình sử dụng Logit Adjustment với τ = 1 khi huấn luyện và hiệu chỉnh xác suất theo từng lớp trên validation.

### Training & Class Imbalance

| Kỹ thuật | Cách sử dụng |
|---|---|
| [Cross-Entropy (CE)](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html) | Loss function cơ sở cho bài toán phân loại bốn lớp, dùng làm đối chứng khi thử các phương pháp cân bằng lớp. |
| Class weighting | Gán trọng số cho loss theo lớp để tăng mức đóng góp của các mẫu thuộc lớp thiểu số trong quá trình huấn luyện. |
| Oversampling / Class-balanced sampling | Tăng tần suất lấy mẫu từ các lớp hiếm; class-balanced sampling cũng được sử dụng khi huấn luyện lại classifier trong cRT. |
| Focal Loss | Giảm mức đóng góp vào loss của các mẫu mà mô hình đã dự đoán dễ dàng, tập trung hơn vào các mẫu khó. |
| [Logit Adjustment (LA)](https://research.google/pubs/long-tail-learning-via-logit-adjustment/) | Điều chỉnh logits trong quá trình huấn luyện dựa trên tần suất xuất hiện của từng lớp. Thử các giá trị τ khác nhau để khảo sát mức độ hiệu chỉnh. |
| Back-translation | Tạo thêm caption cho `text-sarcasm` và `image-sarcasm` bằng cách dịch từ tiếng Việt sang tiếng Anh rồi dịch ngược lại. |
| Manifold Mixup | Kỹ thuật augmentation thực hiện phép trộn ở không gian đặc trưng của mô hình thay vì trực tiếp trên dữ liệu đầu vào; được thử trên cross-attention. |
| Regularization | Thử các cấu hình regularization trong Concat + MLP để hạn chế overfitting. |
| [Classifier Retraining (cRT)](https://openreview.net/forum?id=r1gRTCVFvB) | Tách quá trình học đặc trưng và học classifier thành hai giai đoạn. Sau khi huấn luyện với CE, LA hoặc LA kết hợp class weighting (tùy thực nghiệm), đóng băng phần tạo đặc trưng, khởi tạo lại classification head và huấn luyện head bằng CE với class-balanced sampling. |
| Hiệu chỉnh xác suất theo lớp | Sử dụng các hệ số hiệu chỉnh theo từng lớp được xác định trên validation để điều chỉnh dự đoán của mô hình. |

### Multimodal LLMs & Prompting

| Kỹ thuật | Cách sử dụng |
|---|---|
| Multimodal [LLM (Large Language Model)](https://huggingface.co/learn/llm-course/chapter1/1) / [VLM (Vision–Language Model)](https://huggingface.co/blog/vlms) | Sử dụng các mô hình có khả năng xử lý ảnh và văn bản để thực hiện phân loại qua prompt, hoặc sinh mô tả và lời giải thích cho dữ liệu. |
| [Chain-of-Thought (CoT)](https://arxiv.org/abs/2201.11903) | Sử dụng Gemini và Qwen để sinh các bước giải thích cho dự đoán trong pilot ở Phase 6. |
| Model Distillation (pilot) | Khảo sát việc sinh lời giải thích để phục vụ hướng chưng cất mô hình; dừng ở pilot, chưa huấn luyện mô hình student. |

### Interpretability & Error Analysis

| Kỹ thuật | Cách sử dụng |
|---|---|
| Image replacement & masking | Giữ nguyên caption, thay ảnh bằng ảnh cùng nhãn, khác nhãn hoặc ảnh ngẫu nhiên, hoặc che ảnh để kiểm tra mức độ dự đoán phụ thuộc vào đầu vào ảnh. |
| Input ablation & Surface cue analysis | So sánh các nguồn đầu vào (caption, ảnh, OCR, mô tả ảnh), kiểm tra ảnh hưởng của thẻ nguồn và các tín hiệu bề mặt trong dữ liệu. |
| Attention map & Integrated Gradients | Minh họa vùng hoặc thành phần đầu vào có liên quan đến dự đoán thông qua attention weights và gradient attribution. |
| Linear probing | Huấn luyện bộ phân loại tuyến tính trên các đặc trưng cố định để khảo sát khả năng phân biệt lớp `text-sarcasm`, sử dụng Average Precision (AP) làm chỉ số đánh giá. |
| Human & AI annotation audit | Đối chiếu đánh giá của người chấm và mô hình chấm tự động, tập trung vào những mẫu cần thông tin từ ảnh để nhận diện mỉa mai. |

Các kỹ thuật trên bao gồm cả những phương pháp đem lại kết quả tốt và những phương pháp đã được thử nhưng chưa cho thấy lợi ích ổn định. Chúng không phải tất cả các thành phần của một mô hình duy nhất. Cấu hình và kết quả tương ứng được trình bày ở các phần Experiments bên dưới.

## 4. Experiments

Các thực nghiệm được chia thành nhiều phase, từ xây dựng unimodal baseline đến các mô hình kết hợp ảnh và caption, xử lý mất cân bằng dữ liệu và phân tích lỗi. Kết quả dưới đây thuộc giao thức đánh giá của từng phase, không phải tất cả đều được thực hiện trên cùng một thiết lập.

### Phase 1 – Thiết lập môi trường và cấu hình thực nghiệm

Xác định đầu vào ảnh–caption, bốn nhãn phân loại và các tập dữ liệu chính thức. Thiết lập môi trường chạy trên Kaggle, máy cá nhân và máy chủ, cùng cấu hình và quy ước báo cáo kết quả dùng chung.

### Phase 2 – Khám phá và tiền xử lý dữ liệu

- Chuẩn hóa caption, xử lý emoji, tách từ với VnCoreNLP và chuẩn hóa ảnh.
- Sử dụng PaddleOCR và VietOCR để trích xuất chữ trong ảnh, Vintern-1B để sinh mô tả ảnh.
- Kiểm tra đọc được **13.722 ảnh**, xác định sự mất cân bằng giữa các lớp và lưu kết quả OCR, mô tả ảnh để sử dụng lại trong quá trình huấn luyện.

### Phase 3 – Unimodal baselines

So sánh các mô hình chỉ sử dụng caption hoặc ảnh để xác định kết quả có thể đạt được trước khi kết hợp hai modality. Nhánh text sử dụng PhoBERT và thử bổ sung OCR, mô tả ảnh; nhánh ảnh sử dụng CLIP, ViT và Vintern.

| Cấu hình | Macro-F1 trên private test |
|---|---:|
| PhoBERT (fine-tune) | 0,386 ± 0,009 |
| CLIP (frozen encoder) | 0,370 ± 0,011 |
| Text nhiều luồng đầu vào (frozen encoder) | 0,377–0,382 |

### Phase 4 – Concat + MLP

Kết hợp đặc trưng từ PhoBERT và CLIP bằng cách nối hai feature vector rồi đưa qua MLP để phân loại. Các thực nghiệm bao gồm đóng băng encoder, mở block cuối, regularization và class weighting, với tổng cộng **11 cấu hình × 3 seed**.

| Cấu hình | Macro-F1 trên private test (Phase 4) |
|---|---:|
| Concat (frozen encoders) | 0,380 ± 0,033 |
| Concat + regularization + class weighting | 0,402 ± 0,015 |

### Phase 5 – Cross-Attention

Thay vì chỉ nối đặc trưng của hai modality, cross-attention cho phép đặc trưng caption truy vấn thông tin từ ảnh hoặc ngược lại. Ba hướng cross-attention được so sánh với cùng loss function CE trong đợt thử kiến trúc:

| Hướng cross-attention | Macro-F1 trên private test (xấp xỉ) |
|---|---:|
| Text → Image (text truy vấn ảnh) | 0,372 |
| Image → Text (ảnh truy vấn text) | 0,367 |
| Bidirectional | 0,380 |

### Phase 6 – Chain-of-Thought và Model Distillation

Sử dụng CoT với Gemini và Qwen để sinh lời giải thích, đồng thời so sánh phân loại phẳng (dự đoán trực tiếp nhãn), phân cấp mềm và cascade.

- Cấu hình phân loại phẳng tốt nhất đạt **0,391 ± 0,011** trên validation.
- Các lời giải thích trong pilot vẫn có lỗi đọc ảnh và bỏ sót hiện tượng chơi chữ. Hướng model distillation dừng ở pilot, chưa huấn luyện mô hình student.

### Phase 7 – Lọc dữ liệu nhiễu

So sánh ba phiên bản của tập train: dữ liệu gốc, lọc cơ bản và lọc thêm các mẫu nghi ngờ sai nhãn. Mỗi phiên bản được đánh giá với hai kiến trúc và ba seed.

| Mô hình | Train gốc | Lọc cơ bản | Lọc thêm mẫu nghi sai nhãn |
|---|---:|---:|---:|
| Caption-only | 0,386 | 0,376 | 0,380 |
| Image-only | 0,346 | 0,342 | 0,351 |

Kết quả Macro-F1 trên private test cho thấy việc lọc dữ liệu chưa đem lại lợi ích ổn định.

### Phase 8 – Xử lý mất cân bằng dữ liệu

So sánh class weighting, oversampling, focal loss và CE trên OOF với các fold được chia theo nhóm. Ngoài ra, back-translation (Việt → Anh → Việt) được sử dụng để tạo thêm dữ liệu cho `text-sarcasm` và `image-sarcasm`.

| Phương pháp | OOF Macro-F1 |
|---|---:|
| Class weighting | 0,389 |
| Oversampling | 0,385 |
| CE | 0,381 |
| Focal loss | 0,371 |

Back-translation làm số mẫu train của `text-sarcasm` tăng từ **77 lên 124**, nhưng việc bổ sung dữ liệu dịch chưa qua người duyệt làm giảm kết quả trên Kaggle validation.

### Phase 9 – Surface Cues và Interpretability

Kiểm tra mức độ ảnh hưởng của đầu vào ảnh và thẻ nguồn đối với dự đoán, sử dụng attention map và Integrated Gradients để minh họa. Kết quả ban đầu cho thấy mô hình nhạy với một số thẻ nguồn và tín hiệu bề mặt. Phân tích định lượng được thực hiện tiếp ở Phase 10.

### Phase 10 – Controlled Experiments

Tổng cộng **60 lượt huấn luyện** để so sánh các nguồn đầu vào, ảnh hưởng của việc thay ảnh, OCR và mô tả ảnh, các phương pháp xử lý mất cân bằng, thẻ nguồn và các cấu hình finalist.

- Trên validation, concat đạt **0,399 Macro-F1**, so với **0,381** của caption-only.
- Trên private test, concat + class weighting đạt **0,380**, cao nhất trong nhóm finalist.
- Thí nghiệm thay pixel làm thay đổi khoảng **20%** dự đoán của concat.
- Khi loại bỏ thẻ nguồn rồi huấn luyện lại, khoảng tin cậy của mức chênh lệch Macro-F1 chứa 0.

### Phase 11 – Multimodal LLMs và Cross-Attention

So sánh cách sử dụng multimodal LLM qua prompting với hướng huấn luyện cross-attention. Các thực nghiệm trên cross-attention bao gồm CE, LA và Manifold Mixup, sau đó được kiểm tra lại trong thiết lập đối chứng.

- Gemini Flash Lite đạt **0,339 Macro-F1** trên validation.
- Trên Kaggle, cross-attention với LA đạt trung bình **0,4193** trên private test qua ba seed trước khi hiệu chỉnh xác suất. Kết quả cao nhất sau hiệu chỉnh là **0,4288** ở seed 42.
- Trong thí nghiệm đối chứng giữ nguyên kiến trúc cross-attention, LA giúp tăng **0,014 Macro-F1** so với CE.

### Phase 12 – Đánh giá ngoài ViMMSD

Hướng đánh giá trên các bài đăng từ nguồn khác với nhãn được chấm độc lập. Hiện có kế hoạch thu thập dữ liệu và quy trình inference, chưa có kết quả trên bộ dữ liệu ngoài ViMMSD.

### Phase 13 – Error Analysis

Phân tích confusion matrix, đối chiếu các mẫu có dự đoán thay đổi và khảo sát 40 mẫu với hai người chấm và hai mô hình chấm tự động.

Trên **11 mẫu** mà cả hai người chấm đều xác định cần có ảnh:

| Cách đánh giá | Mô hình có ảnh | Mô hình đối chứng |
|---|---:|---:|
| Nhận diện mỉa mai theo nhãn nhị phân của người chấm | 30/33 | 17/33 |
| Phân loại theo bốn nhãn benchmark | 15/33 | 15/33 |

33 lượt dự đoán tương ứng với các lượt đánh giá trên cùng 11 mẫu qua nhiều seed, không phải 33 mẫu độc lập.

## 5. Các thực nghiệm bổ sung

### P12 – Vai trò của ảnh và hệ số τ trong Logit Adjustment

Kiểm tra độ nhạy của dự đoán bằng cách thay ảnh ngẫu nhiên, thay bằng ảnh từ mẫu cùng nhãn hoặc khác nhãn, và che ảnh. Đồng thời, sàng lọc bốn giá trị τ của LA trên các fold được chia theo nhóm.

| Cách thay ảnh | Tỷ lệ đổi dự đoán (Cross-Attention + LA) | Caption-only |
|---|---:|---:|
| Ảnh từ mẫu cùng nhãn | 14,3% | 0% |
| Ảnh ngẫu nhiên | 15,9% | 0% |
| Ảnh từ mẫu khác nhãn | 18,0% | 0% |

τ = 0,75 đạt kết quả cao nhất trên OOF, nhưng trên private test chỉ đạt **0,398 Macro-F1**, so với **0,404** của τ = 1.

### P13 – Logit Adjustment + Class Weighting + cRT

Kiểm tra liệu việc kết hợp class weighting với LA và Classifier Retraining (cRT) có giúp cải thiện F1-score của `text-sarcasm` hay không.

Quy trình gồm hai giai đoạn: học đặc trưng với LA hoặc LA + class weighting, sau đó so sánh classification head ban đầu với head được khởi tạo và huấn luyện lại bằng cách lấy mẫu cân bằng giữa các lớp.

- LA + class weighting làm giảm **0,057 Macro-F1** trên OOF so với LA.
- cRT sau LA chỉ làm F1 của `text-sarcasm` tăng từ **0,020 lên 0,027** trong thiết lập thực nghiệm này.

### P14 – Classifier Retraining trên CE và LA

So sánh cRT trên đặc trưng học bằng CE thông thường và LA để kiểm tra ảnh hưởng của loss function ở giai đoạn học đặc trưng. Các mô hình sử dụng ba fold được chia theo nhóm và số epoch cố định là 20. Khi thực hiện cRT, toàn bộ phần tạo đặc trưng được đóng băng và chỉ huấn luyện lại classification head. Linear probing được sử dụng thêm để đánh giá khả năng phân biệt lớp trên các đặc trưng cố định.

| Loss ở giai đoạn 1 | OOF Macro-F1 trước cRT | OOF Macro-F1 sau cRT | Text F1 trước cRT | Text F1 sau cRT |
|---|---:|---:|---:|---:|
| CE | 0,3587 | 0,3571 | 0 | 0 |
| LA | 0,3496 | 0,3458 | 0,0229 | 0,0161 |

cRT chưa giúp cải thiện F1 của `text-sarcasm` trên cả hai loại đặc trưng. Với CE, F1 của lớp này vẫn bằng 0; với LA, F1 giảm sau khi huấn luyện lại head. Private test trong P14 chỉ đánh giá CE và LA với classification head ban đầu.

## 6. Repository Structure

| Đường dẫn | Nội dung |
|---|---|
| [`src/vimmsd/`](src/vimmsd/) | Tiền xử lý, xây dựng mô hình, huấn luyện và đánh giá |
| [`configs/`](configs/) | Cấu hình mô hình, dữ liệu và kế hoạch thực nghiệm |
| [`notebooks/`](notebooks/) | Kiểm tra dữ liệu và chạy thực nghiệm trên Kaggle |
| [`scripts/`](scripts/) | Huấn luyện, đánh giá, phân tích kết quả và chạy demo |

## 7. Getting Started

### Cài đặt môi trường

Yêu cầu Python 3.10 trở lên. Chạy các lệnh sau từ thư mục gốc của repo:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
```

### Chuẩn bị dữ liệu

1. Đặt các file JSON chứa thông tin mẫu và các thư mục ảnh vào thư mục dữ liệu của repo.
2. Chỉnh tên file và đường dẫn tương ứng với môi trường chạy trong [configs/base.yaml](configs/base.yaml).
3. Sử dụng [notebook kiểm tra dữ liệu](notebooks/00_dataset_check.ipynb) để xác nhận các file cần thiết trước khi huấn luyện hoặc đánh giá.

Để chạy theo cách chia tập chính thức, cần có cả **file nhãn tham chiếu của public test và private test**. Gói dữ liệu sử dụng trong các thực nghiệm có giới hạn truy cập.

### Reproduce Results

Sau khi cài đặt môi trường và chuẩn bị các file dự đoán theo yêu cầu của script, có thể tính lại các bảng kết quả Kaggle của Phase 11 bằng lệnh:

```bash
python scripts/analysis/p11/audit_kaggle_original.py
```

Các thực nghiệm trên máy chủ cần dữ liệu và checkpoint tương ứng để chạy lại.
