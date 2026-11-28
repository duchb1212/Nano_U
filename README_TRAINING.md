# Nano-U: Kết quả huấn luyện QAD trên GPU (TinyAgri)

Đã huấn luyện từ đầu **BU-Net Teacher** và **Nano-U Student** (distillation + quantization-aware training), export INT8 và đánh giá trên TinyAgri Test (181 ảnh). Chạy ngày 28/11/2026, mã nguồn tại commit `92908a3`.

| Ký hiệu | Nội dung | Preset |
|---|---|---|
| E1 | Model INT8 pretrained của tác giả (đánh giá trên Mac, xem [README.md](README.md)) | `tinyagri` |
| E2 | Full QAD theo preset Paper, bản **low-memory** | `team-gpu-paper-lowmem` |
| E3 | Full QAD theo preset Updated, bản **low-memory** | `team-gpu-updated-lowmem` |

> E2 và E3 dùng batch size nhỏ hơn bản gốc (Teacher 4, Student 8 thay vì 32 và 16), nên **không phải tái hiện chính xác** cấu hình gốc.

## 1. Kết quả chính (Test, 181 ảnh, threshold 0,5)

### Nano-U Student INT8

| Chỉ số | E1 pretrained | E2 Paper | E3 Updated |
|---|---:|---:|---:|
| **mIoU** | 89,30% | **89,86%** | 88,83% |
| F1 / Dice | 94,27% | 94,61% | 93,99% |
| Precision | 93,38% | 93,27% | 93,31% |
| Recall | 95,18% | 95,98% | 94,68% |
| F0.5 | 93,73% | 93,80% | 93,58% |
| F2 | 94,81% | 95,43% | 94,40% |
| BCE | 0,1573 | 0,1558 | 0,1676 |
| Focal loss | 0,0624 | 0,0709 | 0,0697 |

### Teacher và Student FP32

| Run | Model | mIoU | F1 / Dice | Precision | Recall |
|---|---|---:|---:|---:|---:|
| E2 | BU-Net Teacher FP32 | 91,67% | 95,60% | 94,63% | 96,59% |
| E2 | Nano-U Student FP32 | 89,86% | 94,61% | 93,27% | 96,00% |
| E2 | Nano-U Student INT8 (33 KB) | 89,86% | 94,61% | 93,27% | 95,98% |
| E3 | BU-Net Teacher FP32 | 91,54% | 95,54% | 94,23% | 96,90% |
| E3 | Nano-U Student FP32 | 88,82% | 93,98% | 93,30% | 94,68% |
| E3 | Nano-U Student INT8 (33 KB) | 88,83% | 93,99% | 93,31% | 94,68% |

### Theo từng chuỗi cảnh (Student INT8)

| Chuỗi | mIoU E1 | mIoU E2 | mIoU E3 | F0.5 E1 | F0.5 E2 | F0.5 E3 |
|---|---:|---:|---:|---:|---:|---:|
| `Crops_scene1` | 82,88% | 83,02% | 81,74% | 86,31% | 85,85% | 84,93% |
| `Crops_scene2` | 81,44% | 81,87% | 79,29% | 86,93% | 87,24% | 86,53% |
| `Tomatoes_scene1` | 93,29% | 93,76% | 93,36% | 97,19% | 97,14% | 97,18% |
| `Tomatoes_scene2` | 92,85% | 93,96% | 93,32% | 95,77% | 96,23% | 96,08% |

## 2. Nhận xét

- **E2 cao nhất về mIoU của Student INT8:** hơn E1 0,55 điểm phần trăm và hơn E3 1,03 điểm. E3 thấp hơn E1 0,48 điểm.
- **Lượng tử hóa gần như không làm giảm chất lượng:** chênh lệch mIoU giữa FP32 và INT8 dưới 0,01 điểm ở cả E2 và E3.
- **Student kém Teacher** khoảng 1,8 điểm mIoU (E2) và 2,7 điểm (E3).
- **Cảnh Crops khó hơn Tomatoes** ở cả ba mô hình. Chỉ từ chỉ số chưa kết luận được nguyên nhân.
- **Mỗi preset chỉ chạy một lần.** Hai Teacher có cùng cấu hình nhưng đạt 91,54% và 91,67%, tức vẫn có dao động giữa các lần chạy. Không nên kết luận preset Paper tốt hơn nói chung.

## 3. Cấu hình huấn luyện

Chung cho cả hai: AdamW, learning rate 0,001, giảm LR khi plateau (patience 10, hệ số 0,2), tối đa 200 epoch, early stopping patience 20, seed 98, đầu vào 60×80×3.

**Teacher BU-Net** (giống nhau ở E2 và E3): filters 64–1024, batch 4, weight decay 0,005, loss BCE.

**Student Nano-U** (filters 4/8/16, bottleneck 16, batch 8, weight decay 0,0001, bật KD và QAT):

| Siêu tham số | E2 Paper | E3 Updated |
|---|---|---|
| Alpha (trọng số distillation) | 0,5 | 0,3 |
| Temperature | 4,0 | 0,7 |
| Tversky weight | 0,5 | 0,7 |
| Tversky alpha / beta | 0,7 / 0,3 | 0,8 / 0,2 |
| Augmentation | Mặc định (flip, xoay, đổi màu) | Không flip/xoay; brightness, contrast, saturation 0,2; hue 0,05 |

### Số epoch

| Run | Teacher (epoch tốt nhất) | Student (epoch tốt nhất) |
|---|---:|---:|
| E2 | 103 (83) | **200 (195)** |
| E3 | 83 (63) | 148 (128) |

Student của E2 chạy hết giới hạn 200 epoch và epoch tốt nhất là 195, nên có thể vẫn còn cải thiện nếu train thêm.

## 4. Môi trường

| Thành phần | Phiên bản |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 Laptop, 8 GB, driver 621.24 |
| Hệ điều hành | Ubuntu trên WSL2 (Windows 11) |
| Python | 3.12.16 |
| TensorFlow | `tf-nightly` 2.23.0.dev20261124 |
| Keras | `tf-keras-nightly` 2.23.0.dev2026112409 |
| NumPy | 2.2.6 |
| TF Model Optimization | 0.8.0 |

Danh sách đầy đủ: [installed_packages.txt](reports/gpu_lowmem/installed_packages.txt).

Thời gian mỗi run khoảng 2 giờ 16 phút. CPU boost bị tắt trong phần lớn thời gian để giảm nhiệt, nên **không dùng thời gian này để so sánh tốc độ**.

### Các chỉnh sửa môi trường so với hướng dẫn

Các thay đổi này chỉ áp dụng trên máy train, **chưa sửa vào `pyproject.toml`**:

| Lỗi gặp phải | Cách xử lý |
|---|---|
| TensorFlow không thấy GPU | Cài `tf-nightly[and-cuda]` |
| `run.sh: set: pipefail: invalid option name` | Đổi line ending CRLF sang LF cho `team_gpu/run.sh` |
| `No module named 'distutils'` (Python 3.12) | Cài `setuptools` |
| Segmentation fault khi dùng NumPy 1.26.4 | Nâng lên NumPy 2.2.6 |

NumPy 2.2.6 **trái với phiên bản khai báo** của dự án (`numpy~=1.26.4`) và của `tensorflow-model-optimization` (`numpy~=1.23`). Train, export INT8 và đánh giá vẫn chạy hoàn tất.

### Cách chạy lại

Trong môi trường đã cài như trên:

```bash
python scripts/get_data.py --verify      # train 1267, val 362, test 181
source .venv/bin/activate
bash team_gpu/run.sh updated-lowmem      # E3
bash team_gpu/run.sh paper-lowmem        # E2
```

## 5. Hạn chế cần ghi trong báo cáo

- Batch size giảm so với bản gốc.
- Mỗi preset chỉ một lần chạy, một seed.
- TinyAgri được chia theo thứ tự frame trong từng chuỗi, nên ảnh test thuộc cùng cảnh với ảnh train. Kết quả chưa phản ánh khả năng tổng quát hóa sang cảnh mới.
- Calibration INT8 dùng tập Validation (mặc định trong `config/base.yaml`), cũng là tập dùng để chọn checkpoint.
- Preset Paper hiện tại dùng `tversky_weight: 0.5`, trong khi hướng dẫn nhóm ghi README upstream mô tả bản công bố chỉ dùng BCE. Nên gọi là "preset Paper hiện tại".
- Threshold giữ ở 0,5. Không chọn threshold dựa trên tập Test.
- Chưa chạy ablation QAD và calibration.
- Chưa đo trên ESP32-S3.

## 6. File kết quả

```text
reports/gpu_lowmem/
├── installed_packages.txt, gpu.txt
├── team_gpu_paper_lowmem/          # E2
│   ├── summary.json
│   ├── model/                      # nanou.tflite (INT8) + tham số lượng tử hóa
│   ├── bu_net/                     # config, history, eval_*.json, hình PNG
│   └── nanou/                      # config, history, metrics.csv, eval_*.json, hình PNG
└── team_gpu_updated_lowmem/        # E3 (cấu trúc tương tự)
```

File `.h5` (Teacher khoảng 151 MB) không đưa lên Git, sẽ chia sẻ qua Drive khi cần. Đường dẫn máy cá nhân trong các file JSON/YAML đã được đổi thành đường dẫn tương đối.

### Hình minh họa (Student INT8, Test)

**E2 Paper**

![Phân đoạn E2](reports/gpu_lowmem/team_gpu_paper_lowmem/nanou/eval_int8_test.png)

![Biểu đồ E2](reports/gpu_lowmem/team_gpu_paper_lowmem/nanou/eval_int8_test_metrics.png)

**E3 Updated**

![Phân đoạn E3](reports/gpu_lowmem/team_gpu_updated_lowmem/nanou/eval_int8_test.png)

![Biểu đồ E3](reports/gpu_lowmem/team_gpu_updated_lowmem/nanou/eval_int8_test_metrics.png)

## 7. Tài liệu tham khảo

- [Nano-U (upstream)](https://github.com/federico-pizz/Nano-U)
- [Dataset TinyAgri](https://huggingface.co/datasets/federico-pizz/TinyAgri)
- [Bài báo Nano-U](https://arxiv.org/abs/2605.10210)
