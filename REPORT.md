# Nguyễn Công Huy · 2A202604086 · Lab N20

## 1. Bài toán và dữ liệu

Bài toán là nhận dạng một chữ số viết tay từ 0 đến 9 bằng MLP nhỏ, huấn luyện từ đầu. Người dùng giả định là nhân viên số hóa biểu mẫu. Một chữ số sai có thể làm sai cả mã hồ sơ, nên chi phí của lỗi nhập nhầm cao hơn chi phí kiểm tra lại một trường. Accuracy đo tỷ lệ chữ số đúng. Macro-F1 tính trung bình F1 của 10 lớp với trọng số bằng nhau để theo dõi hiệu năng giữa các lớp.

Dữ liệu dùng bản đã xử lý của bộ *Optical Recognition of Handwritten Digits* do E. Alpaydin và C. Kaynak công bố năm 1998. Mỗi ảnh là ma trận 8×8 có giá trị nguyên 0–16. Dữ liệu và ba mẫu validation hiển thị ở mục 3 được sử dụng theo giấy phép CC BY 4.0. [Bộ dữ liệu, tài liệu và giấy phép trên UCI](https://doi.org/10.24432/C50P49).

Từ 3.823 ảnh trong `optdigits.tra`, chia phân tầng theo nhãn với seed dữ liệu 2020 thành **3.058 train** và **765 validation**. Giữ **1.797 test** từ `optdigits.tes` chính thức. Theo UCI, tập phát triển lấy từ 30 người viết, còn tập test lấy từ 13 người khác. Hai tệp đã xử lý thiếu mã người viết theo từng ảnh, vì vậy train và validation có thể chứa chữ của cùng người. Kiểm tra trùng khớp toàn bộ 64 pixel trước khi chia tập phát triển và kiểm tra với test khi đánh giá cuối đều cho **0 ảnh trùng**. Mọi ảnh được chia cho 16 để đưa giá trị vào [0, 1].

## 2. Baseline

MLP `64 → 64 → ReLU → 10` có **4.810 tham số**, dùng cross-entropy và SGD với momentum 0,9. Baseline có batch 64 và chạy 16 epoch trên Windows, CPU Intel Core i7-12650H, một luồng PyTorch. LR thực dùng là **0,010 cố định** từ đầu đến cuối theo cột `lr` trong log. Mỗi run lấy checkpoint sau epoch 16 theo ngân sách chung. `base_s0` mất **0,0087 phút** (0,52 giây, gồm vòng train và tính metric mỗi epoch), đạt **95,95% accuracy** (734/765) và **95,96% macro-F1** trên validation.

```powershell
python tools/digits_lab.py train base_s0
```

[Log từng epoch](runs/base_s0/results.csv) · [Thông số](runs/base_s0/run.json) · [Kết quả validation](runs/base_s0/eval_val.json).

## 3. Chẩn đoán

Cross-entropy train/validation cùng giảm từ **2,060/2,063** ở epoch 1 xuống **0,139/0,160** ở epoch 16. Accuracy validation tăng từ **75,95%** lên **95,95%**, thấp hơn train **0,62 điểm phần trăm** ở epoch cuối. Validation loss vẫn giảm đến cuối, trong khi accuracy validation dao động từ 95,69% đến 96,08% ở epoch 12–16. Đường cong phù hợp với quá trình tối ưu vẫn còn tiến triển trong ngân sách 16 epoch, với dấu hiệu overfit yếu.

![Cross-entropy, accuracy train và validation, và LR của baseline](runs/base_s0/n20_curves.png)

Ba lỗi có softmax cao nhất cho thấy một số nét rất dễ lẫn ở độ phân giải 8×8. Dòng 1415 (`9 → 4`, 94,5%) có nét dọc đậm bên phải và nét ngang giữa. Dòng 1709 (`6 → 1`, 93,2%) có nét trên gần thẳng đứng và vòng dưới khó nhận ra. Dòng 1808 (`5 → 3`, 86,8%) có nét trên rõ nhưng nét nối bên trái mờ, khiến phần dưới cong sang phải nổi bật.

![Ba lỗi validation của baseline, ghi dòng dữ liệu, nhãn thật và nhãn dự đoán](figures/optdigits_val_errors.png)

Từ đó kiểm ba giả thuyết:

1. **LR cao hơn** giúp học nhanh hơn trong cùng 16 epoch. Kiểm tra loss ở các epoch đầu và accuracy/macro-F1 ở epoch 16.
2. **Cosine decay** thu nhỏ bước cập nhật ở cuối và có thể cải thiện validation khi accuracy baseline dao động. Kiểm tra loss và hai metric ở epoch 16.
3. **Dịch ảnh một pixel** có thể giúp mô hình bớt phụ thuộc vị trí nét chữ. Kiểm tra hai metric trên validation gốc sau khi chỉ dịch ảnh train, với các hướng lên, xuống, trái, phải chọn đều và phần trống điền 0.

## 4. Thí nghiệm

Cố định MLP, split, batch, SGD, số epoch, tiền xử lý và quy tắc lấy checkpoint. Trong cùng seed, khởi tạo model và thứ tự minibatch giống nhau. Augmentation dùng bộ sinh số riêng để giữ nguyên thứ tự lấy minibatch. Thời gian trong bảng là phút CPU, tính cả đánh giá train và validation sau mỗi epoch.

| Run | Thay đổi so với baseline | Giả thuyết | Accuracy val | Macro-F1 val | Phút | Kết quả |
|---|---|---|---:|---:|---:|---|
| `base_s0` | LR cố định 0,010 | Mốc seed 0 | 95,95% | 95,96% | 0,0087 | 734/765 đúng |
| `lr_s0` | LR cố định 0,030 | Hội tụ nhanh hơn | 97,39% | 97,39% | 0,0099 | Accuracy +1,44 điểm |
| `cosine_s0` | Lịch cosine từ 0,010 xuống 0,001 | Thu nhỏ bước ở cuối | 94,77% | 94,80% | 0,0074 | Accuracy −1,18 điểm |
| `shift_s0` | Dịch 1 pixel, xác suất 25% | Bớt nhạy vị trí nét | 95,03% | 95,01% | 0,0123 | Accuracy −0,92 điểm |
| `base_s1` | LR cố định 0,010 | Mốc seed 1 | 96,47% | 96,48% | 0,0072 | 738/765 đúng |
| `lr_s1` | LR cố định 0,030 | Lặp lại hiệu quả LR | 96,86% | 96,88% | 0,0082 | Accuracy +0,39 điểm |
| `base_s2` | LR cố định 0,010 | Mốc seed 2 | 96,34% | 96,36% | 0,0074 | 737/765 đúng |
| `lr_s2` | LR cố định 0,030 | Lặp lại hiệu quả LR | 97,25% | 97,27% | 0,0076 | Accuracy +0,92 điểm |

Ở seed 0, LR 0,030 đã đưa loss validation xuống **0,1870 ở epoch 4** so với **0,5171** của baseline, phù hợp với giả thuyết học nhanh hơn. Cosine giảm LR còn khoảng **0,00249 ở epoch 12** và kết thúc với loss **0,2244**, cao hơn **0,1600** của baseline. Kết quả này phù hợp với khả năng LR giảm khi model vẫn cần bước cập nhật lớn hơn. Dịch một pixel trên ảnh đã căn giữa 8×8 có thể cắt nét ở rìa và làm bài học khó hơn. Run này có loss validation cuối **0,2026** và tốn thêm **0,0036 phút** so với baseline ở seed 0.

## 5. So sánh công bằng

Baseline: base

Cấu hình chốt: lr

Trong vòng sàng lọc seed 0, chọn theo accuracy validation ở epoch 16, dùng macro-F1 để phân hạng nếu hòa. `lr_s0` đứng đầu cả hai metric. Sau đó dùng seed 1 và 2 để lặp lại cặp `base` và `lr`. Giữ checkpoint của seed sàng lọc (seed 0) cho đánh giá cuối, theo quyết định trước khi đọc test.

| Metric val | Seed 0 | Seed 1 | Seed 2 | Trung bình | Min–max | p sign-flip |
|---|---:|---:|---:|---:|---:|---:|
| Accuracy | +1,438 | +0,392 | +0,915 | +0,915 | [+0,392, +1,438] | 0,25 |
| Macro-F1 | +1,435 | +0,399 | +0,915 | +0,916 | [+0,399, +1,435] | 0,25 |

Các hiệu trong bảng là `lr − base` theo điểm phần trăm và được tính từ các giá trị chưa làm tròn. Hai khoảng min–max đều nằm trên 0, tức là cả ba cặp seed tăng đồng thời accuracy và macro-F1 trên cùng validation. Min–max mô tả độ dao động đã quan sát, còn p = 0,25 là mức nhỏ nhất với ba cặp. Bằng chứng đủ để chọn ứng viên cho lượt test của lab, còn độ ổn định trên các split và seed khác vẫn chưa rõ.

[Kết quả ghép cặp accuracy](runs/compare_base_vs_lr_val_acc.json) · [Kết quả ghép cặp macro-F1](runs/compare_base_vs_lr_val_macro_f1.json).

## 6. Ngưỡng

Mỗi ảnh đã được cắt sẵn và có đúng một chữ số, nên quy tắc của lab là `argmax` trên 10 logit. Không có ngưỡng từ chối dự đoán hoặc ngưỡng phát hiện cần hiệu chỉnh. Softmax trong hình lỗi dùng để xếp hạng các lỗi của baseline. Với biểu mẫu thực tế, các trường quan trọng vẫn cần người kiểm lại vì có những dự đoán sai dù softmax cao.

## 7. Test (một lần)

Sau khi chốt `lr_s0` ở epoch 16 và quy tắc `argmax`, đã đánh giá test **1 lần** lúc **11:17:41 ngày 04/12/2026 (UTC+7)**. Accuracy test là **94,94%** (1.706/1.797), macro-F1 **94,94%**, cross-entropy **0,1556**. So với validation của cùng checkpoint, accuracy giảm **2,45 điểm phần trăm** và macro-F1 giảm **2,45 điểm phần trăm**. Tập test gồm người viết khác và validation đã được dùng để chọn cấu hình. Cả hai có thể góp phần tạo chênh lệch, nhưng một lượt đo chưa đủ để quy mức giảm cho từng nguyên nhân.

[Số đo test](runs/lr_s0/eval_test.json) · [Nhật ký lượt test](runs/TEST_LOG.txt).

## 8. Hạn chế và bước tiếp

Ba seed chia sẻ một validation nên phép ghép cặp chỉ đo biến động do huấn luyện. Cosine và dịch ảnh mới được chạy ở một seed, do đó đánh giá hai kỹ thuật này giới hạn ở cấu hình và ngân sách đã thử. Mẫu 8×8 được tách từ biểu mẫu chuẩn và chưa thể hiện chữ số dính nhau hay ảnh quét nhiễu ngoài thực tế. Nếu có thêm 20 giờ GPU, ưu tiên xác nhận với ít nhất 10 cặp seed và tập validation tách theo người viết để đo bất định rộng hơn. Nếu có thêm 500 ảnh gán nhãn, ưu tiên thu từ người viết và nguồn quét mới để đánh giá theo nhóm, đồng thời giữ nguyên test của lab.

## 9. Cách chạy lại

Dùng PowerShell và Python **3.11.0**. Từ thư mục repo, tạo thư mục tái lập riêng để giữ nguyên log và checkpoint đã có. Script tự tải ZIP từ UCI và kiểm SHA-256; máy chạy ban đầu dùng PyTorch **2.13.0+cpu**, NumPy **2.4.6**, scikit-learn **1.6.1** và Matplotlib **3.10.1**. Mỗi thư mục thực nghiệm giữ `results.csv`, `run.json` và `eval_val.json`. Dữ liệu tải về và trọng số được git bỏ qua.

```powershell
$replay = Join-Path ([System.IO.Path]::GetTempPath()) ("n20-replay-" + [guid]::NewGuid())
New-Item -ItemType Directory -Path (Join-Path $replay 'tools') | Out-Null
Copy-Item tools/digits_lab.py,tools/common.py,tools/compare.py (Join-Path $replay 'tools')
Copy-Item REPORT.md,verify.py $replay
Set-Location $replay
py -3.11 -m venv .venv
$labPython = '.\.venv\Scripts\python.exe'
& $labPython -m pip install torch==2.13.0+cpu --index-url https://download.pytorch.org/whl/cpu
& $labPython -m pip install numpy==2.4.6 scikit-learn==1.6.1 matplotlib==3.10.1 PyYAML==6.0.3

& $labPython tools/digits_lab.py train base_s0
& $labPython tools/digits_lab.py train lr_s0 cosine_s0 shift_s0
& $labPython tools/digits_lab.py train base_s1 lr_s1 base_s2 lr_s2
& $labPython tools/compare.py --a "runs/base_s*" --b "runs/lr_s*" --metric acc
& $labPython tools/compare.py --a "runs/base_s*" --b "runs/lr_s*" --metric macro_f1
& $labPython tools/digits_lab.py test lr_s0
& $labPython verify.py
```

[Mã huấn luyện và đánh giá](tools/digits_lab.py) · [Mã so sánh ghép cặp](tools/compare.py).
