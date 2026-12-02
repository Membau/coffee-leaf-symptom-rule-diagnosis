# Coffee Leaf Symptom Detection & Rule-Based Diagnosis (Central Highlands)

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.6%20CUDA-ee4c2c?logo=pytorch&logoColor=white)
![timm](https://img.shields.io/badge/Backbone-EfficientNet--B0-green)
![Data Mining](https://img.shields.io/badge/Data%20Mining-Apriori%20%2B%20Fuzzy%20Rules-orange)
![Django](https://img.shields.io/badge/Web%20Demo-Django%205.2-092e20?logo=django&logoColor=white)

Hệ thống **Hybrid Neuro-Symbolic AI (Concept Bottleneck)** phục vụ nhận diện **triệu chứng thị giác sơ cấp trên lá cà phê** và **khai phá luật kết hợp (Apriori)** kết hợp **luật chuyên gia nông học** để chẩn đoán bệnh hại & thiếu dinh dưỡng cây cà phê Tây Nguyên.

---

## Kiến Trúc Hệ Thống (3 Tầng)

```mermaid
flowchart LR
    A["Ảnh lá cà phê"] --> B["Tầng 1: Vision (EfficientNet-B0 Multi-label)\nTrích xuất 9 triệu chứng thị giác V_*"]
    B --> C["Tầng 2: Apriori + Fuzzy Rule Scoring\n50 luật kết hợp (Support, Confidence, Lift)"]
    C --> D["Tầng 3: Expert Disambiguation (E01–E08)\nLuật AR01–AR16 & CR01–CR05 (16 bệnh & dinh dưỡng)"]
    D --> E["Chẩn đoán cuối cùng + Giải thích minh bạch"]
```

- **Tầng 1 (Thị giác máy đa nhãn):** Không đoán thẳng tên bệnh; chỉ trích xuất **9 triệu chứng thị giác độc lập** (`V_rust_powder`, `V_yellow_chlorosis`, `V_large_necrotic_blight`, `V_eyespot_halo`, `V_white_tunnels`, `V_brown_black_spots`, `V_margin_yellow_scorch`, `V_holes_torn`, `V_healthy_green`).
- **Tầng 2 (Khai phá Luật Kết Hợp Apriori + Fuzzy Scoring):** Tự động khai phá luật `{Tập triệu chứng} ⇒ {Bệnh lý}`, tính độ tin cậy hiệu dụng $\text{Effective Conf} = \text{Rule\_Conf} \times \min_{s} P(s \mid \text{image})$, ưu tiên xếp hạng theo $\text{Effective Conf} \times \log_2(1 + \text{Lift})$ và áp dụng kiểm tra ưu thế triệu chứng (*chặn chốt nhầm Bệnh gỉ sắt khi không có bột gỉ cam `V_rust_powder`*).
- **Tầng 3 (Hệ chuyên gia hỏi đáp phân giải):** 8 luật tương tác (`E01–E08`) xây dựng từ tài liệu nông học `benh&dinhduong.docx` (phủ đủ 16 bệnh & thiếu dinh dưỡng đa–trung–vi lượng qua 5 luật phân giải xung đột `CR01–CR05`).

---

## Kết Quả Thực Nghiệm (Tiến Hóa V0 → V1 → V2)

Huấn luyện và đánh giá trên **2.979 mẫu** (từ **RoCoLe** + **BRACOL** + ảnh thực địa **Tây Nguyên**, chia phân tầng 70% Train / 15% Val / 15% Test):

| Chỉ số đánh giá (Tập Test) | V0 (VLM thô) | V1 (Hybrid Fusion) | **V2 (Tách bạch nhãn gốc)** |
| :--- | :-: | :-: | :-: |
| **Tầng 1 — Vision `Macro F1`** | `0.3806` | `0.6472` | **`0.7266`** *(Weighted: `0.7922`, Samples: `0.8247`)* |
| ↳ `V_healthy_green` | `0.8047` | `0.8544` | **`0.9742`** |
| ↳ `V_rust_powder` *(Ổ bột gỉ cam)* | — | — | **`0.9393`** (Precision `94.2%`, Recall `93.7%`) |
| ↳ `V_large_necrotic_blight` *(Thán thư/Phoma)* | — | — | **`0.9123`** (Precision `91.2%`, Recall `91.2%`) |
| ↳ `V_white_tunnels` *(Sâu vẽ bùa)* | `0.0000` | `0.8515` | **`0.8283`** |
| **Tầng 2 — Luật Apriori `Macro F1`** | `0.4160` (10 luật) | `0.8167` (33 luật) | **`0.9432`** (**50 luật**, Micro F1: **`0.9156`**) |
| ↳ `Bệnh khô cành / Thán thư (Phoma)` | `0.4557` | `0.4368` | **`0.8769`** *(Recall `100%`)* |
| ↳ `Đốm mắt cua` / `Sâu vẽ bùa` / `Khỏe mạnh` | `0.00 / 0.00 / 0.85` | `1.00 / 1.00 / 0.88` | **`1.0000 / 1.0000 / 1.0000`** |

### Biểu Đồ Đánh Giá

<p align="center">
  <img src="outputs/training_curves.png" alt="Training Curves" width="90%" />
</p>
<p align="center">
  <img src="outputs/confusion_matrix.png" alt="Confusion Matrix" width="95%" />
</p>
<p align="center">
  <img src="outputs/symptom_disease_heatmap.png" alt="Symptom-Disease Heatmap" width="85%" />
</p>

---

## Kỹ Thuật Cốt Lõi Đã Áp Dụng

- **VLM Teacher–Student Auto-Labeling (`auto_label_symptoms.py`):** Gán nhãn đa triệu chứng sơ cấp bằng Ollama (`qwen2.5vl:7b` / `gemma4:12b`) với Structured JSON Output và cơ chế checkpoint/auto-resume từng ảnh.
- **Disentangled Symptom Labeling (V2):** Tách rạch ròi `V_rust_powder` (bột gỉ cam) khỏi `V_yellow_chlorosis` (mảng lá úa vàng) và bổ sung `V_large_necrotic_blight` để loại bỏ nhầm lẫn giữa lá vàng quanh vết Thán thư/Đốm mắt cua với Bệnh gỉ sắt.
- **Tối ưu huấn luyện GPU (`train.py` & `dataset.py`):** `EfficientNet-B0` (`timm`) + Mixed Precision (`torch.amp.autocast` + `GradScaler`) + `AdamW` + `CosineAnnealingLR` + Dampened `pos_weight = clip(sqrt(neg/pos), 1.0, 3.0)` + `RandomResizedCrop` + `RandomErasing` chống Domain Shift nền trắng và logo góc.
- **Khai phá Luật Kết Hợp (`mine_rules.py` & `diagnose.py`):** Apriori trên giao dịch đa nhãn (Support, Confidence, Lift, Conviction), suy diễn Fuzzy Weighted Confidence xếp hạng theo `Lift`, và hệ câu hỏi phân giải xung đột `CR01–CR05`.
- **Web Demo & Debug (`webapp/` — Django 5.2):** 4 tab chuyên biệt gồm *Chẩn đoán 3 tầng & tinh chỉnh ngưỡng*, *Tra cứu bảng luật*, *Xem biểu đồ đánh giá*, và *Debug Logs JSONL*.

---

## Cài Đặt & Sử Dụng

### 1. Cài đặt môi trường
```bash
git clone https://github.com/<your-username>/coffee-leaf-symptom-rule-diagnosis.git
cd coffee-leaf-symptom-rule-diagnosis

python -m venv venv
# Windows PowerShell:
.\venv\Scripts\Activate.ps1
# Linux / macOS:
# source venv/bin/activate

# Cài PyTorch CUDA 12.4 (hoặc bản CPU nếu không có GPU NVIDIA)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
pip install django
```

### 2. Dữ liệu (không commit lên GitHub do dung lượng lớn)
Tải bộ dữ liệu công khai và đặt vào thư mục gốc dự án:
- **RoCoLe:** Đặt ảnh vào `Photos/` và nhãn vào `Annotations/`.
- **BRACOL:** Giải nén vào `BRACOL/leaf/` (`dataset.csv` và `images/`).
- *(Tùy chọn)* Đặt ảnh thực địa vào `dataset_caphe_taynguyen/`.

### 3. Huấn luyện, Đánh giá & Khai phá luật
```bash
# Chuẩn bị dữ liệu & huấn luyện EfficientNet-B0 (Multi-label)
python prepare_data.py
python train.py --splits-csv visual_dataset_splits_v2.csv --epochs 25
python evaluate.py --splits-csv visual_dataset_splits_v2.csv

# Khai phá luật kết hợp Apriori & kiểm chứng trên tập Test
python mine_rules.py --splits-csv visual_dataset_splits_v2.csv
```

### 4. Chẩn đoán qua CLI hoặc Web Demo Django
```bash
# Chẩn đoán 1 ảnh qua CLI (trả về JSON 3 tầng)
python diagnose.py --image test_img/1.jpg --threshold 0.5

# Khởi chạy ứng dụng web demo Django tại http://127.0.0.1:8000/
python webapp/manage.py runserver 8000
```

> **Chạy trên Google Colab:** Mở [colab_coffee_symptoms_pipeline.ipynb](colab_coffee_symptoms_pipeline.ipynb) để thực hiện gán nhãn VLM (Ollama `qwen2.5vl:7b`) và huấn luyện trực tiếp trên GPU T4.

---

## Cấu Trúc Repository

```text
.
├── config.py                              # Cấu hình đường dẫn & siêu tham số
├── prepare_data.py                        # Parse RoCoLe + BRACOL, cache 256x256, chia 70/15/15
├── auto_label_symptoms.py                 # Gán nhãn đa triệu chứng qua Ollama VLM (auto-resume)
├── dataset.py                             # PyTorch Multi-label Dataset, Augmentation, pos_weight
├── model.py                               # Khởi tạo EfficientNet-B0 (timm / efficientnet_pytorch)
├── train.py                               # Huấn luyện AMP + AdamW + CosineAnnealingLR
├── evaluate.py                            # Đánh giá Test Set & xuất biểu đồ
├── predict.py                             # API dự đoán triệu chứng (JSON)
├── mine_rules.py                          # Khai phá luật Apriori + vẽ Heatmap + đánh giá Test
├── diagnose.py                            # Suy diễn Fuzzy Apriori + Dominance Check + E01–E08
├── colab_coffee_symptoms_pipeline.ipynb   # Notebook Google Colab
├── webapp/                                # Ứng dụng Web Demo Django 5.2 (4 tab)
├── visual_symptoms.csv                    # Danh mục nhãn triệu chứng thị giác (V2)
├── labels.csv & rules.csv                 # Hệ thống 35 nhãn & 24 luật chẩn đoán tổng thể
├── mined_association_rules.csv            # 50 luật kết hợp Apriori khai phá từ dữ liệu
├── luat_ket_hop_benh_dinhduong.md         # Đặc tả luật AR01–AR16 & CR01–CR05
├── nhan_trieu_chung_va_luat_chan_doan.md  # Đặc tả kiến trúc 3 tầng
├── models/label_map.json                  # Bản đồ nhãn model đã huấn luyện
├── outputs/                               # Biểu đồ đánh giá & báo cáo thực nghiệm
└── test_img/                              # Ảnh mẫu kiểm thử nhanh
```
