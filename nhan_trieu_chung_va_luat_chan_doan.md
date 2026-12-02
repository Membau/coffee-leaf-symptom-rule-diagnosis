# Thiết Kế Hệ Thống Nhãn Triệu Chứng (Vision + Chatbot) & Bộ Luật Chẩn Đoán Bệnh Cà Phê Tây Nguyên

> **Nguồn dữ liệu tri thức:** `benh&dinhduong.docx` + Tri thức thực địa Tây Nguyên (Sâu hại, Nấm bồ hóng, Cháy nắng)  
> **Kiến trúc:** **Hybrid AI (Vision + Rule Engine + Chatbot phân giải nhập nhằng)**  
> **File dữ liệu đồng bộ:** [labels.csv](file:///d:/Hoc_Tap/261/Data_Mining/huit/prj/labels.csv) (35 nhãn) · [rules.csv](file:///d:/Hoc_Tap/261/Data_Mining/huit/prj/rules.csv) (24 luật)

---

## 1. Kiến Trúc Tổng Quan (3 Thành Phần Phối Hợp)

```text
[Ảnh chụp ngoài rẫy]
        │
        ▼
┌──────────────────────────────────────────────────────────────┐
│ TẦNG 1: AI THỊ GIÁC MÁY (chỉ train trên modality = vision/both)│
│ Quét ảnh → Trích xuất nhãn triệu chứng (S_*) & bộ phận rõ    │
│ (Cành/Quả/Lá) — KHÔNG ép đoán rễ dưới đất hay lá già/lá non  │
└──────────────────────────────────────────────────────────────┘
        │
        ▼
┌──────────────────────────────────────────────────────────────┐
│ TẦNG 2: BỘ LUẬT SUY DIỄN (Rule Engine - rules.csv)           │
│ • Nếu đủ điều kiện 1 hoặc nhiều luật → Chốt chẩn đoán ngay   │
│ • Nếu triệu chứng trùng >= 2 luật (VD: S_margin_tip_scorching│
│   khớp cả R10 Kali & R13 Canxi) → Kích hoạt TẦNG 3           │
└──────────────────────────────────────────────────────────────┘
        │ (khi nhập nhằng hoặc nghi ngờ bệnh rễ R06b)
        ▼
┌──────────────────────────────────────────────────────────────┐
│ TẦNG 3: CHATBOT HỎI NGƯỢC PHÂN GIẢI (modality = chat_only/both)│
│ Dùng cột `disambiguation_question` hỏi 1 câu ngắn xác minh:  │
│ • Vị trí lá (lá già vs lá non, mặt dưới lá)                  │
│ • Triệu chứng dưới đất (rễ thối/u sưng, cổ rễ cây con)       │
│ • Ngữ cảnh mùa vụ (C_rainy_season, C_dry_season...)          │
└──────────────────────────────────────────────────────────────┘
        │
        ▼
[Kết quả chẩn đoán chính xác (hỗ trợ đa bệnh) + Giải thích]
```

---

## 2. Phân Loại Kênh Thu Thập (`modality`)

Để tránh gây nhiễu cho mô hình Thị giác máy (2D) khi nông dân chụp cận cảnh 1 chiếc lá, toàn bộ 35 nhãn trong [labels.csv](file:///d:/Hoc_Tap/261/Data_Mining/huit/prj/labels.csv) được gắn rõ cột `modality`:

- **`vision` (20 nhãn):** Nhãn thị giác sắc nét dùng trực tiếp để **gán nhãn 100 ảnh & huấn luyện model CV** (đốm bệnh, lớp phấn, sâu hại, nấm bồ hóng, cháy nắng, đổi màu/biến dạng lá, cành, quả).
- **`both` (8 nhãn):** Vừa có thể nhận diện từ ảnh (nếu chụp đủ rộng/rõ) vừa được **Chatbot hỏi xác nhận lại** nếu độ tin cậy ảnh thấp (`P_leaf_old`, `P_leaf_young`, `P_leaf_underside`, `P_leaf_upperside`, `S_branch_fruit_dieback`, `S_edge_to_vein_yellowing`, `S_branch_bore_holes`).
- **`chat_only` (7 nhãn):** **Không đưa vào tập train Vision** (tránh nhiễu). Chỉ dùng trong luồng Chatbot hỏi ngược nông dân để kích hoạt luật bệnh rễ và cộng điểm ngữ cảnh mùa vụ (`P_root_collar`, `S_root_rot_galls`, `S_collar_rot_constriction`, `C_rainy_season`, `C_dry_season`, `C_transition_season`, `C_nursery_young_tree`).

---

## 3. Danh Mục 35 Nhãn Chuẩn Hóa (Khớp `labels.csv`)

### 3.1. Nhóm Bộ phận & Vị trí (`P_*` — 7 nhãn)

| Mã nhãn | `modality` | Tên tiếng Việt | Vai trò & Câu hỏi phân biệt (`disambiguation_question`) |
| :--- | :---: | :--- | :--- |
| `P_leaf_old` | `both` | Lá già | Phân biệt R08 (N), R09 (P), R10 (K), R11 (Mg), R06b. *"Xuất hiện ở lá già trong tán hay lá non đầu cành?"* |
| `P_leaf_young` | `both` | Lá non / Đỉnh sinh trưởng | Phân biệt R12 (S), R13 (Ca), R14 (Zn), R15 (B), R16 (Fe). |
| `P_leaf_underside` | `both` | Mặt dưới lá | Xác nhận ổ bột vàng cam R01 (Gỉ sắt). *"Lật mặt dưới lá có thấy bột vàng cam không?"* |
| `P_leaf_upperside` | `both` | Mặt trên lá | Nhận diện R01, R04 (Mắt cua), R05 (Tảo đỏ), R18 (Vẽ bùa), R20 (Bồ hóng), R21 (Cháy nắng). |
| `P_branch_stem` | `vision` | Cành / Vỏ thân | Nhận diện R02 (Thán thư), R03 (Nấm hồng), R19 (Mọt đục cành). |
| `P_fruit` | `vision` | Quả cà phê | Nhận diện R02, R04, R15 (Bo), R17 (Rệp sáp), R20, R21. |
| `P_root_collar` | `chat_only` | Rễ / Cổ rễ | Xác nhận R06a (Vàng lá thối rễ) và R07 (Lở cổ rễ). |

### 3.2. Nhóm Triệu chứng Thị giác (`S_*` — 24 nhãn)

| STT | Mã nhãn | `modality` | Nhóm | Mô tả ngắn | Luật liên quan |
| :-: | :--- | :---: | :--- | :--- | :--- |
| 0 | `S_healthy` | `vision` | Khỏe mạnh | Lá xanh bóng, cành/quả nguyên vẹn, không dấu hiệu bệnh | `R00` |
| 1 | `S_orange_powder_spots` | `vision` | Bệnh nấm | Đốm tròn phủ bột mịn màu vàng cam (giống gỉ sắt) | `R01` |
| 2 | `S_pale_yellow_spots` | `vision` | Bệnh nấm | Đốm nhỏ màu vàng nhạt trên phiến lá | `R01;R11` |
| 3 | `S_eyespot_lesion` | `vision` | Bệnh nấm | Đốm tròn nâu đỏ, tâm xám trắng, viền quầng vàng (mắt cua) | `R04` |
| 4 | `S_dark_sunken_lesion` | `vision` | Bệnh nấm | Vết nâu đen hơi lõm trên cành/quả hoặc thối khô nâu đen trên quả | `R02;R04` |
| 5 | `S_pink_spore_crust` | `vision` | Bệnh nấm | Lớp phấn / ổ bào tử màu hồng nhạt hoặc trắng hồng | `R02;R03` |
| 6 | `S_velvet_raised_spots` | `vision` | Bệnh tảo | Đốm tròn hơi nhô lên như nhung mịn, xanh xám → đỏ gạch | `R05` |
| 7 | `S_branch_fruit_dieback` | `both` | Khô héo | Cành khô từ ngọn/đốt giữa, héo lá, quả đen khô/rụng sớm | `R02;R03;R19` |
| 8 | `S_uniform_yellowing` | `vision` | Dinh dưỡng | Toàn bộ phiến lá chuyển xanh nhạt → vàng đều / vàng chanh | `R08;R12` |
| 9 | `S_edge_to_vein_yellowing` | `both` | Bệnh rễ | Vàng từ mép vào gân lá, rụng dần từ dưới lên, cây còi cọc | `R06b` |
| 10 | `S_interveinal_chlorosis` | `vision` | Dinh dưỡng | Thịt lá giữa các gân vàng, gân vẫn xanh (hình xương cá) | `R11;R14` |
| 11 | `S_white_yellow_pale_vein` | `vision` | Dinh dưỡng | Phiến lá non vàng nhạt đến trắng bệch, chỉ còn gân chính xanh nhạt | `R16` |
| 12 | `S_margin_tip_scorching` | `vision` | Dinh dưỡng | Mép và chóp lá cháy khô nâu sẫm như táp lửa | `R10;R13` |
| 13 | `S_purple_bronze_margin` | `vision` | Dinh dưỡng | Lá xanh đậm xỉn, mép và chóp lá tím đỏ hoặc nâu đồng | `R09` |
| 14 | `S_leaf_curl_deformation` | `vision` | Dinh dưỡng | Lá non dày giòn, biến dạng, mép quăn queo, chóp xoăn | `R13;R15` |
| 15 | `S_lanceolate_rosette` | `vision` | Dinh dưỡng | Lá nhỏ hẹp mũi mác, đốt ngắn mọc chụm hoa thị (bó chổi) | `R14` |
| 16 | `S_fruit_cracking_deform` | `vision` | Dinh dưỡng | Quả non biến dạng, nứt vỏ, hoa dễ rụng | `R15` |
| 17 | `S_root_rot_galls` | `chat_only` | Bệnh rễ | Rễ tơ thối đen, tuột vỏ, rễ cái loét hoặc u sưng tuyến trùng | `R06a` |
| 18 | `S_collar_rot_constriction` | `chat_only` | Bệnh cổ rễ | Vỏ sát mặt đất thối nâu, teo tóp (thắt cổ rễ), cây con gãy gục | `R07` |
| 19 | `S_white_cottony_clusters` | `vision` | **Sâu hại** | Lớp bông trắng như sáp bám dày chùm quả non, cuống quả, nách lá | `R17` |
| 20 | `S_leaf_miner_tunnels` | `vision` | **Sâu hại** | Đường ngoằn ngoèo trắng bạc đục dưới biểu bì mặt trên lá | `R18` |
| 21 | `S_branch_bore_holes` | `both` | **Sâu hại** | Lỗ đục tròn nhỏ trên cành/thân kèm mùn cưa đùn ra, cành héo đột ngột | `R19` |
| 22 | `S_black_sooty_coating` | `vision` | **Nấm bồ hóng** | Lớp muội đen như nhọ nồi phủ trên mặt trên lá hoặc quả | `R20` |
| 23 | `S_sunscald_bleaching` | `vision` | **Sinh lý / Thời tiết** | Vết cháy trắng bạc hoặc nâu khô loang lổ ở giữa phiến lá / mặt quả hướng nắng | `R21` |

### 3.3. Nhóm Ngữ cảnh Mùa vụ & Giai đoạn cây (`C_*` — 4 nhãn, `chat_only`)

| Mã nhãn | Ý nghĩa | Các luật được cộng điểm tin cậy |
| :--- | :--- | :--- |
| `C_rainy_season` | Mùa mưa (tháng 7–11), ẩm cao, đất úng | `R02`, `R03`, `R04`, `R05`, `R06a`, `R07` |
| `C_dry_season` | Mùa khô, thiếu nước, nắng hạn | `R01`, `R04`, `R06b`, `R17`, `R21` |
| `C_transition_season` | Chuyển mùa khô – mưa / nắng gắt xen mưa | `R01`, `R21` |
| `C_nursery_young_tree` | Vườn ươm / cây kiến thiết cơ bản | `R04`, `R07` |

---

## 4. Bộ Luật Chẩn Đoán & Cơ Chế Phân Giải Nhập Nhằng (Khớp `rules.csv`)

Chi tiết đầy đủ 24 luật (`R00` – `R21`, `R99`) nằm trong [rules.csv](file:///d:/Hoc_Tap/261/Data_Mining/huit/prj/rules.csv). Dưới đây là các luật bổ sung thực địa (`R17` – `R21`) và cơ chế Chatbot phân giải các cặp nhập nhằng phổ biến nhất:

### 4.1. Các luật bổ sung thực địa (`R17` – `R21`)
- **R17 — Rệp sáp hại cà phê:** `S_white_cottony_clusters` AND (`P_fruit` OR `P_branch_stem`) *(tăng tin cậy vào `C_dry_season`)*
- **R18 — Sâu vẽ bùa:** `S_leaf_miner_tunnels` AND `P_leaf_upperside`
- **R19 — Mọt đục cành / Sâu đục thân:** `S_branch_bore_holes` AND `P_branch_stem` *(thường kèm `S_branch_fruit_dieback`)*
- **R20 — Bệnh nấm bồ hóng (Sooty mold):** `S_black_sooty_coating` AND (`P_leaf_upperside` OR `P_fruit`) → *Chatbot tự động hỏi thêm về rệp sáp/rầy mềm để trị tận gốc.*
- **R21 — Cháy nắng / Táp nắng (Sinh lý):** `S_sunscald_bleaching` AND (`P_leaf_upperside` OR `P_fruit`) *(tăng tin cậy vào `C_transition_season`, `C_dry_season` — tránh chẩn đoán nhầm sang nấm).*

### 4.2. Cơ chế Chatbot phân giải nhập nhằng (`disambiguation_question`)

| Triệu chứng Vision bắt được | Các luật ứng viên | Câu hỏi phân biệt Chatbot hỏi nông dân | Kết quả chốt |
| :--- | :--- | :--- | :--- |
| `S_margin_tip_scorching` | `R10` (Kali) vs `R13` (Canxi) | *"Vết cháy mép xuất hiện trên **lá già** hay trên **lá non bị quăn biến dạng**?"* | `P_leaf_old` → **R10** · `P_leaf_young` → **R13** |
| `S_uniform_yellowing` | `R08` (Đạm) vs `R12` (Lưu huỳnh) | *"Lá vàng đều nằm ở **lá già trong tán** hay **lá non đầu ngọn**?"* | `P_leaf_old` → **R08** · `P_leaf_young` → **R12** |
| `S_interveinal_chlorosis` | `R11` (Magie) vs `R14` (Kẽm) | *"Vàng xương cá trên **lá già bình thường** hay **lá non nhỏ hẹp mũi mác**?"* | `P_leaf_old` → **R11** · `P_leaf_young` → **R14** |
| `S_dark_sunken_lesion` | `R02` (Thán thư) vs `R04` (Mắt cua) | *"Trên lá gần đó có **đốm mắt cua** không, hay cành đang **khô từ ngọn / có phấn hồng trên vết lõm**?"* | Có mắt cua → **R04** · Khô cành/phấn hồng → **R02** |
| `S_pink_spore_crust` | `R03` (Nấm hồng) vs `R02` (Thán thư) | *"Phấn hồng **phủ quanh vỏ cành/chỗ phân cành** hay chỉ nằm **chấm nhỏ trên vết lõm nâu đen**?"* | Phủ vỏ cành → **R03** · Trên vết lõm → **R02** |
| `S_edge_to_vein_yellowing` | `R06b` (Nghi thối rễ) | *"Đào kiểm tra **rễ tơ** có bị thối đen, tuột vỏ hay u sưng không?"* | Có `S_root_rot_galls` → chốt **R06a** |

---

## 5. Quy Trình 3 Bước Gán Nhãn 100 Ảnh (Cập Nhật Theo `modality`)

1. **Bước 1 (Pre-labeling bằng Ollama Gemma 4 / Qwen2.5-VL):**
   - Chỉ nạp danh sách nhãn có `modality ∈ {vision, both}` từ `labels.csv` vào prompt (loại bỏ các nhãn `chat_only` để VLM không đoán mò chuyện dưới lòng đất).
   - Xuất `symptoms_draft.csv` gồm: `file_name | vision_parts | vision_symptoms | draft_rules | need_chat_disambiguation | ai_explanation` và tự động copy ảnh vào thư mục nháp.
2. **Bước 2 (Hậu kiểm chéo với chuyên gia / đại lý):**
   - Kiểm tra từng thư mục nháp, sửa trực tiếp trên `symptoms_draft.csv` (multi-label) hoặc khoanh bounding box các vết triệu chứng trên CVAT/Roboflow.
3. **Bước 3 (Phân bổ 100 ảnh & Đánh giá 2 tầng):**
   - **30–40 ảnh làm Real-world Test Set** (đánh giá riêng F1/mAP nhận diện triệu chứng Vision và độ chính xác chẩn đoán cuối sau khi qua `rules.csv`).
   - **60–70 ảnh còn lại** fine-tune kết hợp RoCoLe, BRACOL, JMuBEN (đặc biệt map thêm nhãn `Miner` của dataset công khai vào `S_leaf_miner_tunnels` mới bổ sung!).
