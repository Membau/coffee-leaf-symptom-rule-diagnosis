# Hệ Thống Nhận Diện Triệu Chứng Lá Cà Phê & Khai Phá Luật Chẩn Đoán Bệnh Lý (Tây Nguyên)

Hệ thống AI lai (**Hybrid Neuro-Symbolic AI / Concept Bottleneck**) kết hợp **Thị giác máy đa nhãn (Multi-label Computer Vision)**, **Khai phá Luật Kết Hợp (Association Rule Mining — Apriori)** và **Hệ chuyên gia hỏi đáp phân giải nhập nhằng (Expert Disambiguation)** phục vụ chẩn đoán bệnh hại & thiếu dinh dưỡng cây cà phê Tây Nguyên.

---

## 1. Kiến Trúc Tổng Thể (3 Tầng)

```text
[Ảnh chụp lá cà phê]
        │
        ▼
┌────────────────────────────────────────────────────────────────────┐
│ TẦNG 1: THỊ GIÁC MÁY ĐA NHÃN (EfficientNet-B0 — PyTorch / timm)   │
│ Không đoán thẳng tên bệnh; chỉ trích xuất tập triệu chứng thị giác │
│ sơ cấp (V_*) kèm xác suất liên tục [0.0 – 1.0].                    │
└────────────────────────────────────────────────────────────────────┘
        │  (Tập triệu chứng + xác suất thật all_scores)
        ▼
┌────────────────────────────────────────────────────────────────────┐
│ TẦNG 2: KHAI PHÁ & SUY DIỄN LUẬT KẾT HỢP (Apriori + Fuzzy Scoring) │
│ • Luật Apriori khai phá tự động: {Triệu chứng} ⇒ {Bệnh lý}         │
│   với các độ đo Support, Confidence, Lift, Conviction.             │
│ • Fuzzy Weighted Confidence + Dominance Check (chống chốt nhầm).   │
└────────────────────────────────────────────────────────────────────┘
        │  (Khi còn nhập nhằng hoặc gặp triệu chứng dinh dưỡng/rễ)
        ▼
┌────────────────────────────────────────────────────────────────────┐
│ TẦNG 3: LUẬT CHUYÊN GIA & HỎI ĐÁP PHÂN GIẢI (E01–E08 / AR01–AR16)  │
│ Áp dụng 5 luật phân giải xung đột (CR01–CR05) từ tài liệu nông học │
│ benh&dinhduong.docx để hỏi xác minh ngữ cảnh (lá già/lá non,       │
│ mặt dưới lá, rễ) và chốt chẩn đoán cuối cùng.                      │
└────────────────────────────────────────────────────────────────────┘
```

---

## 2. Các Kỹ Thuật Đã Sử Dụng

### 2.1. Chuẩn Hóa Tri Thức & Dữ Liệu Đa Nguồn
- **Nguồn tri thức nông học:** Trích xuất 16 bệnh lý & thiếu dinh dưỡng từ `benh&dinhduong.docx` (5 bệnh lá/cành/quả, 2 bệnh rễ/cổ rễ, 9 nguyên tố đa–trung–vi lượng) + bổ sung 5 tác nhân thực địa Tây Nguyên (rệp sáp, sâu vẽ bùa, mọt đục cành, nấm bồ hóng, cháy nắng).
- **Tách bạch `modality` (`labels.csv`):** Phân tách rõ nhãn cho **Vision** (`vision`), nhãn kết hợp (`both`), và nhãn chỉ hỏi qua **Chatbot** (`chat_only`: triệu chứng dưới lòng đất như rễ thối/u sưng, mùa vụ) để không gây nhiễu mô hình ảnh 2D.
- **Tập dữ liệu huấn luyện (2.891 ảnh):**
  - **RoCoLe (1.393 ảnh):** Parse tự động từ `RoCoLE-json.json` (hỗ trợ đa định dạng JSON/CSV/COCO/VOC XML), lọc bỏ `red_spider_mite`, kiểm tra toàn vẹn ảnh bằng Pillow.
  - **BRACOL (1.401 ảnh đa nhãn):** Khôi phục trực tiếp từ local ZIP headers (`PK\x03\x04`) đối với file Mendeley thiếu EOCD; chứa 332 ảnh đa triệu chứng trên cùng 1 lá (`rust`, `cercospora`, `miner`, `phoma`, `healthy`).
  - **Ảnh thực địa Tây Nguyên (`dataset_caphe_taynguyen/`, 97 ảnh sạch):** Tự động cắt 8% viền ngoài loại bỏ logo/watermark góc, chia **70% Train (`×4` oversample) / 30% Real-world Test Set**.
- **Pre-cached Resizing (`.cache/images_256/`):** Lưu sẵn bản `256×256` JPEG (`quality=95`) giúp loại bỏ nghẽn cổ chai CPU decode ảnh 4K, tăng tốc huấn luyện gấp 5–8 lần mà giữ nguyên 100% ảnh gốc.

### 2.2. Gán Nhãn Triệu Chứng Tự Động (Teacher–Student VLM Distillation)
- **VLM Auto-Labeling (`auto_label_symptoms.py`):** Sử dụng mô hình đa phương thức local qua **Ollama** (`gemma4:12b` / `qwen2.5vl:7b`) với Structured JSON Output (`format="json"`, `temperature=0.1`) để tự động gán đa triệu chứng thị giác thuần túy (`visual_symptoms.csv`), hỗ trợ **checkpoint & auto-resume sau từng ảnh**.
- **Hybrid Ground-Truth Fusion:** Kết hợp nhãn triệu chứng thị giác từ VLM với nhãn ground-truth đặc hiệu từ BRACOL (`miner → V_white_tunnels`, `cercospora → V_eyespot_halo`) và lọc lớp siêu hiếm `< 50` mẫu để cân bằng tập huấn luyện (8 lớp triệu chứng, từ 129 đến 1.239 mẫu/lớp).
- **Chia dữ liệu phân tầng (`StratifiedShuffleSplit`):** Tỷ lệ **70% Train / 15% Val / 15% Test** (`random_state=42`) có cơ chế gộp khóa phân tầng an toàn cho các tổ hợp multi-label hiếm.

### 2.3. Huấn Luyện Thị Giác Máy (`EfficientNet-B0` Multi-label)
- **Backbone:** `efficientnet_b0` pretrained ImageNet (`timm`), đầu ra multi-label với `BCEWithLogitsLoss` (hỗ trợ chuyển đổi linh hoạt sang single-label `CrossEntropyLoss`).
- **Xử lý mất cân bằng dữ liệu (Dampened `pos_weight`):** Dùng công thức kẹp trần $\text{pos\_weight} = \text{clip}(\sqrt{N_{\text{neg}} / N_{\text{pos}}},\ 1.0,\ 3.0)$ thay vì `neg/pos` thuần nhằm cân bằng Precision và Recall (kéo Test Macro F1 tăng từ `0.3806` lên `0.6472`, Best Val F1 `0.6729`).
- **Augmentation chống Domain Shift & Logo:** `RandomResizedCrop(224, scale=(0.65, 1.0))` + `RandomHorizontalFlip` + `RandomVerticalFlip` + `RandomRotation(30°)` + `ColorJitter` + `RandomErasing(p=0.25)` + ImageNet Normalize.
- **Tối ưu phần cứng GPU (RTX 4060 8GB / Colab T4 16GB):** Mixed Precision Training (`torch.amp.autocast` + `GradScaler`), `AdamW` (`lr=3e-4`, `weight_decay=1e-4`), `CosineAnnealingLR`, `persistent_workers=True`, `pin_memory=True`.

### 2.4. Khai Phá Luật Kết Hợp & Suy Diễn (Data Mining)
- **Thuật toán Apriori (`mine_rules.py`):** Khai phá luật kết hợp `{Tập triệu chứng thị giác (1–3 nhãn)} ⇒ {Bệnh lý}` trên tập Train, tính đầy đủ `Support`, `Confidence`, `Lift`, `Conviction` (khai phá 33 luật mạnh, đạt Test Macro F1 **`0.8167 – 0.8216`**, Micro F1 **`0.8234`**).
- **Fuzzy Weighted Rule Scoring (`diagnose.py`):** Thay vì cắt nhị phân cứng `0/1`, tính độ chắc chắn thực tế:
  $$\text{Effective Confidence} = \text{Rule\_Conf} \times \min_{s \in \text{Antecedent}} P(s \mid \text{image})$$
- **Dominance Check & Expert Rules (`E01–E08`, `AR01–AR16`, `CR01–CR05`):**
  - `DOM_BROWN`: Hạ chẩn đoán Gỉ sắt khi `V_brown_black_spots > V_yellow_orange_spots` và `V_yellow_orange_spots < 0.75`.
  - `AR02_BLIGHT` / `E08`: Phát hiện Bệnh Thán thư (*Colletotrichum*) khi cháy mép nặng (`>= 85%`) kết hợp mảng hoại tử nâu đen (`>= 80%`).
  - Hệ thống câu hỏi tương tác 1-click phân giải xung đột `CR01–CR05` cho toàn bộ 16 bệnh & thiếu dinh dưỡng.

### 2.5. Giao Diện Web Demo & Debug (`webapp/` — Django 5.2)
- **4 Tab chuyên biệt:**
  1. **Chẩn đoán ảnh (`/`):** Upload ảnh hoặc chọn ảnh mẫu, thanh trượt chỉnh trực tiếp `Vision Threshold` & `Rule Confidence`, xem xác suất 8 triệu chứng, luật Apriori, nút bấm xác minh `E01–E08` và Raw JSON.
  2. **Bảng luật (`/rules/`):** Tra cứu & lọc toàn bộ luật Apriori + 8 luật chuyên gia.
  3. **Biểu đồ & Đánh giá (`/metrics/`):** Hiển thị `training_curves.png`, `confusion_matrix.png`, `symptom_disease_heatmap.png`, báo cáo tập Test và `label_map.json`.
  4. **Debug Logs (`/logs/`):** Ghi nhật ký JSONL tự động (`outputs/inference_logs.jsonl`) gồm thời gian suy diễn (`ms`), ngưỡng đã thử và `all_scores`.

---

## 3. Cấu Trúc Thư Mục Dự Án

```text
prj/
├── config.py                              # Cấu hình đường dẫn, siêu tham số, cờ mapping
├── prepare_data.py                        # Parse RoCoLe + BRACOL, kiểm tra ảnh, cache 256x256, chia 70/15/15
├── auto_label_symptoms.py                 # Gán nhãn đa triệu chứng tự động qua Ollama VLM (hỗ trợ resume)
├── dataset.py                             # Dataset PyTorch Multi-label/Single-label, Augmentation, pos_weight
├── model.py                               # Khởi tạo EfficientNet-B0 (timm / efficientnet_pytorch)
├── train.py                               # Huấn luyện AMP + AdamW + CosineAnnealingLR
├── evaluate.py                            # Đánh giá tập Test, vẽ training_curves.png & confusion_matrix.png
├── predict.py                             # Hàm predict_symptoms() trả về JSON cho Rule Engine / LLM
├── mine_rules.py                          # Thuật toán Apriori khai phá luật + vẽ heatmap + đánh giá Test
├── diagnose.py                            # Suy diễn Fuzzy Apriori + Dominance Check + Luật chuyên gia E01-E08
├── colab_coffee_symptoms_pipeline.ipynb   # Notebook chạy trọn gói trên Google Colab GPU
├── webapp/                                # Ứng dụng web demo Django 5.2 (4 tab)
├── labels.csv                             # Danh mục 35 nhãn đầy đủ (Vision + Chatbot + Context)
├── visual_symptoms.csv                    # Danh mục 12 nhãn triệu chứng thị giác sơ cấp (V_*)
├── rules.csv                              # Bộ 24 luật chẩn đoán tổng thể (R00-R21, R99)
├── mined_association_rules.csv            # 33 luật kết hợp Apriori đã khai phá từ dữ liệu
├── nhan_trieu_chung_va_luat_chan_doan.md  # Đặc tả kiến trúc 3 tầng & quy trình 3 bước gán nhãn
├── luat_ket_hop_benh_dinhduong.md         # Bộ luật kết hợp AR01-AR16 & CR01-CR05 từ benh&dinhduong.docx
├── models/                                # best_efficientnet_b0.pth & label_map.json
├── outputs/                               # Biểu đồ PNG, báo cáo đánh giá, inference_logs.jsonl
├── Photos/ & Annotations/                 # Tập dữ liệu RoCoLe gốc
├── BRACOL/                                # Tập dữ liệu BRACOL (1.401 ảnh đa nhãn)
└── dataset_caphe_taynguyen/               # Tập ảnh thực địa cà phê Tây Nguyên
```

---

## 4. Hướng Dẫn Chạy Nhanh

```powershell
# 1. Kích hoạt môi trường ảo
.\venv\Scripts\Activate.ps1

# 2. Chuẩn bị dữ liệu & huấn luyện EfficientNet-B0
python prepare_data.py
python train.py --splits-csv visual_dataset_splits_hybrid.csv --epochs 25
python evaluate.py --splits-csv visual_dataset_splits_hybrid.csv

# 3. Khai phá luật kết hợp Apriori
python mine_rules.py --splits-csv visual_dataset_splits_hybrid.csv

# 4. Chẩn đoán qua CLI hoặc chạy giao diện Web Django
python diagnose.py --image test_img\1.jpg --threshold 0.5
python webapp\manage.py runserver 8000
```

---

## 5. Hạn Chế Hiện Tại & Hướng Cải Tiến V2 (Sửa Tận Gốc)
- **Hiện tượng nhầm "lá vàng" thành "gỉ sắt":** Do nhãn `V_yellow_orange_spots` hiện gộp chung *mảng/đốm vàng mặt trên* với *bột gỉ cam mặt dưới*, mô hình có xu hướng kích hoạt mạnh `V_yellow_orange_spots` khi gặp vùng lá úa vàng quanh mảng đen của Thán thư hoặc quầng vàng của Đốm mắt cua.
- **Kế hoạch nâng cấp V2:**
  1. Tách đôi nhãn `V_yellow_orange_spots` thành **`V_rust_powder`** *(chỉ gán cho ảnh thấy rõ ổ bột gỉ màu cam)* và **`V_yellow_chlorosis_halo`** *(mảng vàng / quầng vàng quanh vết bệnh)*.
  2. Bổ sung nhãn **`V_large_necrotic_blight`** (mảng cháy hoại tử nâu đen lớn đặc trưng của Thán thư) tách khỏi đốm nâu nhỏ.
  3. Ưu tiên xếp hạng Tầng 2 theo **`Effective Confidence × Lift`** để bệnh đặc hiệu có `Lift` cao (Đốm mắt cua, Sâu vẽ bùa, Phoma/Thán thư) không bị lấn át bởi lớp phổ biến (Gỉ sắt).
#   c o f f e e - l e a f - s y m p t o m - r u l e - d i a g n o s i s  
 #   c o f f e e - l e a f - s y m p t o m - r u l e - d i a g n o s i s  
 