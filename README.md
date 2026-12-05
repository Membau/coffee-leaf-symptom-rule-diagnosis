<div align="center">

<h1>☕ CoffeeGPT — Coffee Leaf Symptom & Rule Diagnosis</h1>

<p>
  <strong>Hệ thống Hybrid Neuro-Symbolic AI chẩn đoán bệnh hại &amp; thiếu dinh dưỡng cây cà phê Tây Nguyên</strong><br/>
  Kết hợp <strong>EfficientNet-B0 Multi-label Vision</strong> · <strong>Apriori Association Rule Mining</strong> · <strong>Local LLM (Qwen3:8b)</strong>
</p>

<p>
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?style=flat&logo=python&logoColor=white" alt="Python 3.11" />
  <img src="https://img.shields.io/badge/PyTorch-2.6%20CUDA-EE4C2C?style=flat&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/Backbone-EfficientNet--B0-10A37F?style=flat" alt="EfficientNet-B0" />
  <img src="https://img.shields.io/badge/Data%20Mining-Apriori%20%2B%20Fuzzy-FF6F00?style=flat" alt="Apriori" />
  <img src="https://img.shields.io/badge/LLM-Ollama%20Qwen3%3A8b-000000?style=flat" alt="Ollama" />
  <img src="https://img.shields.io/badge/Web-Django%205.2-092E20?style=flat&logo=django&logoColor=white" alt="Django" />
</p>

<p>
  <a href="#️-installation">Installation</a> •
  <a href="#️-quickstart">Quickstart</a> •
  <a href="#-architecture">Architecture</a> •
  <a href="#-features">Features</a> •
  <a href="#-benchmarks">Benchmarks</a> •
  <a href="#-examples">Examples</a> •
  <a href="#-project-structure">Structure</a>
</p>

</div>

---

**CoffeeGPT** là một hệ thống **Concept Bottleneck AI** thiết kế cho bài toán nông nghiệp thực địa tại Tây Nguyên. Thay vì ép mô hình thị giác máy đoán thẳng tên bệnh (dễ nhầm lẫn khi gặp đa bệnh hoặc lệch nền rẫy), hệ thống tách thành **3 tầng minh bạch**: nhận diện **triệu chứng thị giác sơ cấp** → suy diễn bằng **luật kết hợp Apriori có trọng số mờ (Fuzzy)** → hỏi đáp xác minh bằng **Trợ lý AI (Qwen3:8b)** bám sát tri thức nông học.

---

### ⚙️ Installation

Yêu cầu **Python 3.11+**, GPU NVIDIA (khuyến nghị 8GB VRAM trở lên) và [Ollama](https://ollama.com/) nếu chạy Trợ lý AI local.

```bash
# 1. Clone repository
git clone https://github.com/<your-username>/coffee-leaf-symptom-rule-diagnosis.git
cd coffee-leaf-symptom-rule-diagnosis

# 2. Tạo & kích hoạt môi trường ảo
python -m venv venv
.\venv\Scripts\Activate.ps1       # Windows PowerShell
# source venv/bin/activate        # Linux / macOS

# 3. Cài đặt PyTorch CUDA 12.4 và các thư viện cần thiết
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
pip install django

# 4. (Tùy chọn) Kéo model LLM chạy local cho Trợ lý AI
ollama pull qwen3:8b
```

---

### ⚡️ Quickstart

Khởi chạy nhanh 2 cổng web độc lập (dùng chung lõi AI & đồng bộ lịch sử chat):

```powershell
# Cổng 1 — Web dành riêng cho User / Bà con nông dân (giao diện kiểu ChatGPT)
python user_webapp\manage.py runserver 8001
# -> Mở http://127.0.0.1:8001/

# Cổng 2 — Web dành riêng cho Dev / Kỹ sư (chẩn đoán 3 tầng, luật, biểu đồ, debug & xuất JSONL)
python webapp\manage.py runserver 8000
# -> Mở http://127.0.0.1:8000/
```

Hoặc chạy chẩn đoán trực tiếp qua CLI cho 1 ảnh bất kỳ:

```powershell
python diagnose.py --image test_img\1.jpg --threshold 0.5
```

---

### 🤖 Architecture

```mermaid
flowchart LR
    A["📷 Ảnh lá cà phê"] --> B["Tầng 1: EfficientNet-B0\n9 triệu chứng thị giác (V_*)"]
    B --> C["Tầng 2: Apriori + Fuzzy Scoring\n50 luật kết hợp (Support · Conf · Lift)"]
    C --> D["Tầng 3: Expert Rules (E01–E08)\n& Trợ lý AI Qwen3:8b (Hỏi trước → Chốt sau)"]
    D --> E["✅ Chẩn đoán bệnh, dinh dưỡng\n& Lưu JSONL Fine-tune"]
```

---

### 🎯 Features

* **Multi-label Symptom Vision (`EfficientNet-B0`)** — Trích xuất đồng thời 9 triệu chứng sơ cấp (`V_rust_powder`, `V_yellow_chlorosis`, `V_large_necrotic_blight`, `V_eyespot_halo`, `V_white_tunnels`, `V_brown_black_spots`, `V_margin_yellow_scorch`, `V_holes_torn`, `V_healthy_green`).
* **Disentangled V2 Labeling** — Tách rạch ròi *"ổ bột gỉ cam"* (`V_rust_powder`) khỏi *"mảng lá úa vàng"* (`V_yellow_chlorosis`) và *"mảng cháy hoại tử lớn"* (`V_large_necrotic_blight`), loại bỏ nhầm lẫn giữa Thán thư / Đốm mắt cua với Bệnh gỉ sắt.
* **VLM Teacher–Student Distillation** — Tự động gán nhãn đa triệu chứng qua Ollama (`qwen2.5vl:7b` / `gemma4:12b`) với cơ chế checkpoint & auto-resume sau từng ảnh.
* **Apriori Association Rule Mining** — Khai phá tự động 50 luật `{Triệu chứng} ⇒ {Bệnh lý}` với đầy đủ độ đo `Support`, `Confidence`, `Lift`, `Conviction`.
* **Fuzzy Weighted Scoring & Dominance Check** — Xếp hạng luật theo $\text{Effective Conf} \times \log_2(1 + \text{Lift})$ và chặn kết luận Gỉ sắt khi không có bột gỉ cam (`V_rust_powder < 0.30`).
* **Grounded Local LLM Assistant (`qwen3:8b`)** — Luồng tư vấn 2 bước *Hỏi trước (kèm nút chọn nhanh Có/Không) → Chốt sau* bám sát tài liệu nông học Tây Nguyên (16 bệnh & thiếu dinh dưỡng `AR01–AR16`, `CR01–CR05`).
* **Dual Django Web Portals** — Tách biệt hoàn toàn **User Portal (`user_webapp/`, cổng 8001)** chuẩn giao diện ChatGPT và **Dev/Admin Console (`webapp/`, cổng 8000)** để debug ngưỡng, xem luật, xem biểu đồ và theo dõi logs.
* **Fine-tune Dataset Pipeline** — Tự động lưu toàn bộ lịch sử trò chuyện kèm đánh giá `👍/👎` và xuất file `.jsonl` chuẩn OpenAI/ChatML sẵn sàng cho Unsloth / LoRA.
* **GPU & Domain-Shift Optimization** — Mixed Precision (`AMP`), Dampened `pos_weight`, `RandomResizedCrop`, `RandomErasing`, và cache ảnh `256×256` tăng tốc huấn luyện 5–8 lần.

---

### 📊 Benchmarks

Huấn luyện và đánh giá trên **2.979 mẫu** kết hợp từ **RoCoLe**, **BRACOL** và ảnh thực địa **Tây Nguyên** (chia phân tầng `70% Train / 15% Val / 15% Test`, `seed=42`):

| Metric (Test Set) | V0 (Raw VLM) | V1 (Hybrid Fusion) | **V2 (Disentangled Labels)** |
| :--- | :---: | :---: | :---: |
| **Tier 1 — Vision `Macro F1`** | `0.3806` | `0.6472` | **`0.7266`** *(Weighted: `0.7922`)* |
| ↳ `V_healthy_green` | `0.8047` | `0.8544` | **`0.9742`** |
| ↳ `V_rust_powder` *(Ổ bột gỉ cam)* | — | — | **`0.9393`** |
| ↳ `V_large_necrotic_blight` *(Thán thư/Phoma)* | — | — | **`0.9123`** |
| ↳ `V_white_tunnels` *(Sâu vẽ bùa)* | `0.0000` | `0.8515` | **`0.8283`** |
| **Tier 2 — Apriori Rules `Macro F1`** | `0.4160` *(10 rules)* | `0.8167` *(33 rules)* | **`0.9432`** *(**50 rules**, Micro: `0.9156`)* |
| ↳ `Khô cành / Thán thư (Phoma)` | `0.4557` | `0.4368` | **`0.8769`** *(Recall `100%`)* |
| ↳ `Đốm mắt cua` / `Sâu vẽ bùa` / `Khỏe` | `0.00 / 0.00 / 0.85` | `1.00 / 1.00 / 0.88` | **`1.0000 / 1.0000 / 1.0000`** |

<details>
<summary>📈 Xem chi tiết biểu đồ huấn luyện, Ma trận nhầm lẫn &amp; Heatmap Triệu chứng × Bệnh</summary>
<br/>
<p align="center">
  <img src="outputs/training_curves.png" alt="Training Curves" width="90%" />
</p>
<p align="center">
  <img src="outputs/confusion_matrix.png" alt="Confusion Matrix" width="95%" />
</p>
<p align="center">
  <img src="outputs/symptom_disease_heatmap.png" alt="Symptom-Disease Heatmap" width="85%" />
</p>
</details>

---

### 👀 Examples

#### Huấn luyện lại mô hình & khai phá luật từ đầu

```bash
# 1. Chuẩn bị dữ liệu RoCoLe + BRACOL (đặt dữ liệu vào Photos/, Annotations/, BRACOL/)
python prepare_data.py

# 2. Huấn luyện EfficientNet-B0 (25 epochs, Mixed Precision AMP)
python train.py --splits-csv visual_dataset_splits_v2.csv --epochs 25

# 3. Đánh giá trên tập Test & vẽ biểu đồ
python evaluate.py --splits-csv visual_dataset_splits_v2.csv

# 4. Khai phá luật kết hợp Apriori & kiểm chứng trên tập Test
python mine_rules.py --splits-csv visual_dataset_splits_v2.csv
```

#### Kết quả JSON mẫu từ `diagnose.py`

```json
{
  "input_symptoms": ["V_large_necrotic_blight", "V_margin_yellow_scorch", "V_yellow_chlorosis"],
  "data_mined_diagnoses": [
    {
      "diagnosis_id": "D_phoma",
      "diagnosis_vi": "Bệnh khô cành / Thán thư (Phoma/Colletotrichum)",
      "rule_id": "M23",
      "effective_confidence": 0.9893,
      "lift": 7.346
    }
  ],
  "expert_advisories_and_questions": [
    {
      "rule_id": "E08",
      "diagnosis_vi": "[AR02] Nghi ngờ Bệnh khô cành, khô quả / Thán thư",
      "disambiguation_question": "Mảng cháy nâu đen lan rộng có kèm cành khô từ ngọn hoặc quả bị đen rụng sớm không?"
    }
  ]
}
```

> **Google Colab:** Mở [colab_coffee_symptoms_pipeline.ipynb](colab_coffee_symptoms_pipeline.ipynb) để chạy trọn gói gán nhãn VLM và huấn luyện trực tiếp trên GPU T4.

---

### 📁 Project Structure

```text
.
├── config.py                              # Cấu hình đường dẫn & siêu tham số
├── prepare_data.py                        # Parse RoCoLe + BRACOL, cache 256x256, chia 70/15/15
├── auto_label_symptoms.py                 # VLM Auto-Labeling qua Ollama (auto-resume)
├── dataset.py                             # Multi-label Dataset, Augmentation, Dampened pos_weight
├── model.py                               # Khởi tạo EfficientNet-B0 (timm)
├── train.py                               # Huấn luyện AMP + AdamW + CosineAnnealingLR
├── evaluate.py                            # Đánh giá Test Set & xuất biểu đồ
├── predict.py                             # API nhận diện triệu chứng (JSON)
├── mine_rules.py                          # Khai phá luật Apriori + vẽ Heatmap + kiểm chứng Test
├── diagnose.py                            # Suy diễn Fuzzy Apriori + Dominance Check + E01–E08
├── llm_chat.py                            # Backend Trợ lý AI (Ollama qwen3:8b) + Xuất Fine-tune JSONL
├── user_webapp/                           # 🌐 Web User độc lập (CoffeeGPT — cổng 8001)
├── webapp/                                # 🛠️ Web Dev/Admin độc lập (Debug & Logs — cổng 8000)
├── visual_symptoms.csv                    # Danh mục nhãn triệu chứng thị giác (V2)
├── mined_association_rules.csv            # 50 luật kết hợp Apriori khai phá từ dữ liệu
├── luat_ket_hop_benh_dinhduong.md         # Tri thức nông học & bộ luật AR01–AR16, CR01–CR05
├── docs/                                  # Tài liệu gốc (benh&dinhduong.docx) & các bản CSV trung gian
├── models/label_map.json                  # Bản đồ nhãn model đã huấn luyện
├── outputs/                               # Biểu đồ PNG & báo cáo thực nghiệm
└── test_img/                              # Ảnh mẫu kiểm thử nhanh
```

---

### ⚠️ Limitations & Roadmap

* Dữ liệu công khai (RoCoLe, BRACOL) chủ yếu tập trung vào bệnh nấm/sâu hại trên lá; các triệu chứng **thiếu vi lượng / bệnh rễ** hiện được xử lý kết hợp qua tầng hỏi đáp chuyên gia (`E01–E08`) và sẽ được mở rộng khi thu thập thêm ảnh thực địa Tây Nguyên.
* Khi thu thập đủ 500+ hội thoại được chấm `👍` từ `user_webapp/`, có thể dùng trực tiếp file `finetune_chat_dataset_good.jsonl` để fine-tune LoRA cho mô hình LLM nhỏ (3B–8B) nói chuẩn giọng kỹ sư nông nghiệp địa phương.

---

### 📄 License

Dự án phục vụ mục đích nghiên cứu & học thuật (Data Mining / Computer Vision). Dữ liệu công khai tuân theo giấy phép gốc của tác giả **RoCoLe** và **BRACOL**.
