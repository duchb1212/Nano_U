# Nano-U GPU Training Kit — Hướng dẫn cho nhóm 2 người (RTX 5070)

**Mục tiêu:** chạy các thực nghiệm còn thiếu với TinyAgri trên máy có RTX 5070 mà KHÔNG sửa thuật toán tác giả, KHÔNG ghi đè model pretrained hoặc No-KD của bạn. Người thực hiện chỉ cần cài môi trường và nhập từng lệnh.

> **Quan trọng:** Kit này chứa preset và script điều phối, KHÔNG chứa dataset, mô hình hay CUDA/TensorFlow. Các preset được đối chiếu với `main` của [federico-pizz/Nano-U](https://github.com/federico-pizz/Nano-U), ngày 18/11/2026. Repository nhóm có thể dùng commit khác; phải chạy preflight trước khi train. Không bảo đảm RTX 5070 hoạt động với bản TensorFlow mặc định; phải thấy GPU từ TensorFlow trước khi chạy.

## 1. Các thực nghiệm, đơn giản nhất để hiểu

| Tên thực nghiệm | Công việc | Cần Teacher đã có? | Lệnh ngắn | Kết quả chính |
|---|---|---|---|---|
| **Smoke** | Thử 1 epoch Teacher + 1 epoch Student | Không | `bash team_gpu/run.sh smoke` | Xác minh pipeline, KHÔNG dùng số liệu khoa học |
| **E3 Updated QAD** | Train Teacher, Student KD+QAT, export INT8, Test | Không | `bash team_gpu/run.sh updated` | `models/team_gpu_updated/`, `results/team_gpu_updated/` |
| **E2 Paper-preset QAD** | Cùng pipeline, cấu hình submission | Không | `bash team_gpu/run.sh paper` | `models/team_gpu_paper/`, `results/team_gpu_paper/` |
| **Ablation QAD** (tùy chọn) | 4 kiểu QAD/QAT-only/KD-only/PTQ | **Có** (từ Updated) | `bash team_gpu/run.sh ablation-1` hoặc `ablation-3` | `results/experiments/ablation_qad/` |
| **Ablation calibration** (tùy chọn) | Export lại model ablation bằng ảnh thật và nhiễu | Có kết quả Ablation QAD | `bash team_gpu/run.sh calibration` | `results/experiments/ablation_calibration/` |

**Không cần train BU-Net riêng trước E2/E3**: `scripts/train.py --preset ...` mặc định tự train BU-Net Teacher rồi Nano-U Student với KD + QAT, export và evaluate. Chỉ chạy `teacher-only` nếu muốn đo BU-Net độc lập; nó không tự được tái sử dụng trong full pipeline.

**Thuật ngữ:** Teacher = BU-Net lớn; Student = Nano-U nhỏ; KD = chưng cất tri thức từ Teacher sang Student; QAT = mô phỏng sai số lượng tử hóa khi train; QAD = KD + QAT; INT8 = mô hình lượng tử hóa 8-bit; ablation = tắt từng thành phần để xem đóng góp; calibration = dùng ảnh đại diện để xác định thang lượng tử hóa.

## 2. Người phụ trách Mac: đưa file vào repo của nhóm rồi push

**Nguồn bàn giao** là repo có lịch sử của nhóm `https://github.com/duchb1212/Nano_U.git` (đã được kiểm toán ở `PROJECT_AUDIT.md`). Trên Mac, KHÔNG dùng repo tác giả `~/VSCode/Nano-U` làm nơi commit các thí nghiệm nhóm nếu vẫn muốn giữ bản gốc sạch.

1. Giải nén ZIP kit vào thư mục dự án nhóm (nếu ZIP ở Downloads):

```bash
cd ~/VScode/Nano_U_upload
unzip -n ~/Downloads/NanoU_GPU_5070_Kit.zip -d .
```

`-n` không ghi đè file đã tồn tại. Kiểm tra:

```bash
ls config/presets/team-gpu*.yaml
ls team_gpu/run.sh TEAM_GPU_GUIDE.md
```

2. Nếu bản repo nhóm thiếu `README.md` (kiểm toán ghi nhận điều này), khôi phục README từ bản gốc **chỉ khi hiện không có**:

```bash
cd ~/VScode/Nano_U_upload
test -f README.md || cp ~/VSCode/Nano-U/README.md README.md
```

3. Xem remote/branch và trạng thái trước khi commit:

```bash
git remote -v
git branch --show-current
git status --short
```

Chỉ push nếu `origin` đúng repo của nhóm và bạn có quyền. Nếu branch dùng chung là `main`, chọn đúng file cần commit:

```bash
git add config/presets/team-gpu*.yaml team_gpu/run.sh team_gpu/check_setup.py team_gpu/logs/.gitignore TEAM_GPU_GUIDE.md
git diff --cached --stat
git commit -m "Add safe RTX 5070 training presets and runbook"
git push origin main
```

**Đừng push** `.venv`, dữ liệu TinyAgri, logs training, các model H5 nhầm vào Git. Đừng `git add .` nếu chưa kiểm tra. Người cùng nhóm phải có quyền đọc repo nhóm.

## 3. Người phụ trách RTX 5070: chuẩn bị máy

Đề xuất dùng **Ubuntu Linux** hoặc **Ubuntu trong WSL2 trên Windows**, không chạy TensorFlow GPU trên Windows native. Cài Python 3.12, Git và driver NVIDIA hỗ trợ RTX 5070 theo hệ điều hành, kiểm tra `nvidia-smi`. Nếu chỉ có Windows, mở Terminal **Ubuntu/WSL2** để chạy các lệnh Linux bên dưới.

### Bước A: Clone repo chung (chỉ làm lần đầu)

```bash
git clone https://github.com/duchb1212/Nano_U.git
cd Nano_U
ls config/presets/team-gpu*.yaml
```

Nếu không thấy preset, người phụ trách Mac chưa push hoặc người này clone nhầm branch/repo. Không sửa `train.py` để xử lý tình huống này.

### Bước B: Tạo môi trường (chỉ làm lần đầu)

```bash
python3.12 --version
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

Nếu `pip install` báo thiếu `README.md`, yêu cầu người phụ trách Mac khôi phục và push README. Không tùy tiện sửa `pyproject.toml`.

### Bước C: Cấu hình TensorFlow dùng RTX 5070 (BẮT BUỘC)

```bash
nvidia-smi
python -c 'import tensorflow as tf; print("TensorFlow:", tf.__version__); print("GPU:", tf.config.list_physical_devices("GPU"))'
```

Nếu kết quả `GPU: []`, **KHÔNG chạy lệnh training**. RTX 5070 là Blackwell (`sm_120`), README tác giả cảnh báo có thể cần CUDA 12.8+ và TensorFlow nightly, môi trường mới tương thích. **Không cài chồng bừa CUDA/TensorFlow** trên `.venv` đã hoạt động. Tạo môi trường GPU riêng theo hướng dẫn NVIDIA/TensorFlow hiện hành hoặc nhờ người phụ trách kỹ thuật hỗ trợ. Chỉ tiếp tục khi TensorFlow thực sự thấy GPU và smoke test chạy trên GPU. Nên chạy một bước train thử và xem log placement, vì chỉ thấy GPU trong danh sách chưa đủ bảo đảm toàn bộ phép toán tương thích.

### Bước D: Tải TinyAgri (chỉ làm lần đầu)

```bash
python scripts/get_data.py --dry-run
python scripts/get_data.py --workers 4
python scripts/get_data.py --verify
```

Kết quả mong đợi: train 1267, val 362, test 181 cặp ảnh-mask. Đây là **cùng một bộ TinyAgri** cho Paper và Updated; không có hai dataset `tinyagri-paper` và `tinyagri`.

### Bước E: Kiểm tra preset trước khi train

```bash
python team_gpu/check_setup.py --preset team-gpu-updated --require-gpu --require-data
```

Nếu in `PASS`, repo, YAML, số ảnh và TF GPU đã qua các kiểm tra cơ bản.

## 4. Thứ tự lệnh train, chỉ chạy TỪNG lệnh

### 4.1. Kiểm tra thử 1 epoch (khuyên chạy trước)

```bash
bash team_gpu/run.sh smoke
```

Tự chạy Teacher 1 epoch, Student 1 epoch, export INT8, evaluate, lưu log `team_gpu/logs/`. Bộ model smoke nằm trong `models/team_gpu_smoke`, kết quả trong `results/team_gpu_smoke`. **Không sử dụng số liệu smoke làm kết quả cuối.**

### 4.2. E3: Full QAD theo bản Updated (ưu tiên)

```bash
bash team_gpu/run.sh updated
```

Preset có `epochs: 200`, early stopping patience 20; có thể dừng trước 200. Teacher batch 32, Student batch 16 như bản tác giả, có nguy cơ hết VRAM trên RTX 5070. Nếu xảy ra OOM, **không xóa/ghi đè model**; đổi sang preset giảm bộ nhớ, có thư mục riêng:

```bash
bash team_gpu/run.sh updated-lowmem
```

Bản lowmem dùng Teacher batch 4, Student batch 8. **Đây không phải chạy với đúng batch size gốc**, phải nêu rõ trong báo cáo. Thư mục đầu ra tên `team_gpu_updated_lowmem`.

### 4.3. E2: Full QAD theo preset Paper

```bash
bash team_gpu/run.sh paper
```

Nếu OOM:

```bash
bash team_gpu/run.sh paper-lowmem
```

Cả E2 và E3 đều dùng TinyAgri, cùng kiến trúc Teacher/Student, khác siêu tham số Student (T/alpha/loss/augmentation). File `tinyagri-paper.yaml` trong repo hiện có `tversky_weight: 0.5` dù README mô tả bản công bố BCE-only: đây là điểm bất nhất **giữa README và YAML**, không tự sửa vì sẽ thay đổi thí nghiệm. Ghi rõ trong báo cáo kết quả là **chạy theo preset Paper hiện tại**, không mặc định tái hiện bit-by-bit bản nộp ban đầu.

### 4.4. Optional: Train BU-Net một mình, KHÔNG dùng để thay E2/E3

```bash
bash team_gpu/run.sh teacher-only
```

Chế độ này **chỉ tạo/evaluate BU-Net Teacher**, không train Student, không export INT8; không bắt buộc nếu E2/E3 đã chạy được.

## 5. Ablation QAD và Calibration (chỉ nếu các run chính đã hoàn thành)

`ablation_qad.py` cần **Teacher H5** từ E3. Kit tự nhận Teacher từ `models/team_gpu_updated/bu_net.h5`; nếu E3 chuẩn không chạy được nhưng E3 lowmem hoàn thành, kit tự chọn Teacher lowmem.

**Ablation QAD — bốn kiểu:**

| Kiểu | KD | QAT | Xuất INT8 |
|---|---|---|---|
| `qad` | Có | Có | QAT model |
| `qat_only` | Không | Có | QAT model |
| `kd_only` | Có | Không | PTQ sau train |
| `ptq` | Không | Không | PTQ sau train |

Chạy **một seed thăm dò** (4 lần Student, KHÔNG phải kết luận chắc chắn):

```bash
bash team_gpu/run.sh ablation-1
```

Hoặc chạy **3 seed** (12 lần Student, phục vụ thống kê tốt hơn):

```bash
bash team_gpu/run.sh ablation-3
```

**Chỉ chọn một trong hai lệnh ban đầu**. Script tác giả ghi ra đường dẫn cố định `results/experiments/ablation_qad/`. Kit CHẶN nếu thư mục đã tồn tại để bảo vệ kết quả trước. Nếu đã chạy 1 seed mà muốn chạy 3 seed, phải sao lưu thư mục cũ ra nơi riêng trước, xác nhận bản sao thành công rồi mới khởi chạy lại; không chạy đè.

Sau ablation QAD, chạy calibration:

```bash
bash team_gpu/run.sh calibration
```

**Calibration không train thêm Student**, chỉ dùng các H5 do ablation tạo để xuất INT8 hai kiểu hiệu chuẩn: ảnh thật và nhiễu, rồi so sánh. Kết quả nằm ở `results/experiments/ablation_calibration/summary.json`.

Nếu Teacher lấy từ Updated lowmem, preset ablation sẽ mang tên `team-gpu-ablation-lowmem`, nhưng thư mục kết quả experiment vẫn dùng đường dẫn cố định như trên.

## 6. Tìm kết quả sau mỗi lần train

Ví dụ E3 Updated:

```text
models/team_gpu_updated/
  bu_net.h5             # Teacher FP32
  nanou.h5              # Student (checkpoint Keras sau QAT)
  nanou.tflite          # Student INT8
  nanou_quant_params.json

results/team_gpu_updated/
  summary.json
  bu_net/               # history, results.json, eval_fp32_test.*
  nanou/                # history, results.json, eval_fp32_test.*, eval_int8_test.*

team_gpu/logs/
  updated_YYYYMMDD_HHMMSS.log
```

Cấu trúc paper / lowmem tương tự với tên thư mục thay đổi. Các file ảnh đánh giá thường gồm PNG panel và biểu đồ metrics. Sau train, người cùng nhóm chụp màn hình `DONE` và **gửi đầy đủ** cho người phụ trách Mac: preset, `summary.json`, `history.json`, `eval_*.json`, PNG và log. Model H5 cần chia sẻ qua Drive hoặc kho artifact (không tự giả định Git đã theo dõi).

**Lệnh kiểm tra kết quả:**

```bash
ls -lh models/team_gpu_updated
ls -lh results/team_gpu_updated
python -m json.tool results/team_gpu_updated/summary.json | head -100
```

**Không chạy `--overwrite`** để khởi động lại hay thay kết quả, không đổi tên model gốc `models/TinyAgri/nanou.tflite`. Nếu muốn huấn luyện thêm một cấu hình, hãy tạo preset mới có `models_dir/output_dir` mới.

## 7. Nếu có lỗi, xử lý theo loại

| Lỗi | Cần làm |
|---|---|
| `GPU: []` | Dừng, xử lý bản TensorFlow/CUDA hỗ trợ RTX 5070 trước |
| `CUDA_ERROR_UNSUPPORTED_PTX_VERSION` / no kernel image | Không train tiếp; kiểm tra driver, bản CUDA và TensorFlow Blackwell |
| `ResourceExhaustedError`, OOM | Dùng `updated-lowmem` hoặc `paper-lowmem` vào thư mục khác |
| `No module named nanou` | Đang dùng sai env/repo; kiểm tra `source .venv/bin/activate`, `pwd`, `PYTHONPATH` |
| `No dataset`, số ảnh không đủ | Chạy `get_data.py --verify`, kiểm tra download đã xong |
| `Output exists` | Không ghi đè; kiểm tra run đã có hoặc đổi tên preset/output |
| Ablation báo thiếu Teacher | Train E3 thành công trước; kiểm tra `models/team_gpu_updated/bu_net.h5` hoặc lowmem |
| `README.md` missing khi pip | Khôi phục README ở repo nhóm rồi cài lại |

## 8. Nhóm đưa vào báo cáo như thế nào?

- **E2:** pipeline Full QAD theo Paper preset ở repository **hiện tại**. Ghi đúng số epoch, model, seed, batch, metric từ JSON; không tự điền giá trị bài báo vào ô chạy nhóm.
- **E3:** pipeline Full QAD theo Updated preset, so sánh với E2 và pretrained của tác giả, lưu ý một seed không đủ để khẳng định lợi ích nhỏ.
- **Ablation:** nếu chỉ một seed, trình bày như exploratory; ba seed mới có số trung bình và độ lệch chuẩn.
- **Calibration:** phân tích độ nhạy khi hiệu chuẩn trên ảnh thực so với nhiễu; không coi nhiễu là cách export nên dùng.
- **Cả hai:** Teacher/Student được tự train trên TinyAgri, không phải dataset mới. Không tuyên bố đo ESP32-S3 nếu không có thiết bị.

**Nguồn kiểm chứng:**
- https://github.com/federico-pizz/Nano-U
- https://arxiv.org/abs/2605.10210
- https://huggingface.co/datasets/federico-pizz/TinyAgri
