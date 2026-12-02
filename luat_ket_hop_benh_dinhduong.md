# Bộ Luật Kết Hợp Chẩn Đoán Bệnh & Thiếu Dinh Dưỡng Cây Cà Phê Tây Nguyên

> **Nguồn tri thức:** [benh&dinhduong.docx](file:///d:/Hoc_Tap/261/Data_Mining/huit/prj/benh&dinhduong.docx)  
> **Dạng luật kết hợp:** $\{ \text{Triệu chứng thị giác } (V_*) \cup \text{Vị trí/Bộ phận } (P_*) \cup \text{Bối cảnh/Thời điểm } (C_*) \} \implies \{ \text{Bệnh lý / Thiếu dinh dưỡng} \}$

---

## 1. Nhóm 1: Bệnh Hại Trên Lá, Cành, Quả (5 Bệnh)

### `AR01` — Bệnh gỉ sắt (*Hemileia vastatrix*)
- **Luật chính (độ tin cậy cao):**
  $$\{ V\_yellow\_orange\_spots,\ P\_leaf\_underside \} \implies \text{Bệnh gỉ sắt}$$
- **Luật mở rộng (kèm mặt trên & mùa vụ):**
  $$\{ V\_yellow\_orange\_spots,\ P\_leaf\_upperside,\ C\_cuoi\_mua\_mua\_dau\_mua\_kho\ (T9\text{–}12) \} \implies \text{Bệnh gỉ sắt}$$
- **Điều kiện phân biệt:** Mặt dưới lá có lớp **bột mịn màu vàng cam** (đặc hiệu 100%), mặt trên tương ứng có đốm vàng nhạt; nặng gây rụng lá hàng loạt, khô cành.

### `AR02` — Bệnh khô cành, khô quả / Thán thư (*Colletotrichum gloeosporioides*)
- **Luật chính (trên cành & quả):**
  $$\{ V\_brown\_black\_spots\ (\text{vết lõm nâu đen}),\ P\_branch\_stem \lor P\_fruit,\ C\_mua\_mua\ (T7\text{–}10) \} \implies \text{Bệnh khô cành, khô quả (Thán thư)}$$
- **Luật kết hợp khi ẩm độ cao:**
  $$\{ V\_brown\_black\_spots,\ V\_surface\_coating\ (\text{ổ bào tử hồng nhạt}),\ P\_branch\_stem \lor P\_fruit \} \implies \text{Bệnh khô cành, khô quả (Thán thư)}$$
- **Luật biểu hiện trên lá (thực địa):**
  $$\{ V\_margin\_yellow\_scorch\ (\ge 0.7),\ V\_brown\_black\_spots\ (\ge 0.7),\ \neg V\_eyespot\_halo,\ C\_mua\_mua \} \implies \text{Nghi ngờ Bệnh Thán thư (kiểm tra thêm khô cành/đen quả)}$$

### `AR03` — Bệnh nấm hồng (*Corticium salmonicolor*)
- **Luật chính:**
  $$\{ V\_surface\_coating\ (\text{lớp phấn hồng nhạt / trắng hồng}),\ P\_branch\_stem\ (\text{chỗ phân cành, mặt dưới cành}) \} \implies \text{Bệnh nấm hồng}$$
- **Luật mở rộng (giai đoạn nặng & mùa vụ):**
  $$\{ V\_surface\_coating\ (\text{phấn hồng}),\ V\_dry\_withered\ (\text{cành phía trên héo lá, rụng quả, chết khô}),\ C\_mua\_mua\ (T7\text{–}11) \} \implies \text{Bệnh nấm hồng}$$

### `AR04` — Bệnh đốm mắt cua / Đốm nâu (*Cercospora coffeicola*)
- **Luật chính (trên lá):**
  $$\{ V\_eyespot\_halo\ (\text{đốm tròn nâu đỏ, tâm xám trắng, quầng vàng}),\ P\_leaf\_upperside \} \implies \text{Bệnh đốm mắt cua}$$
- **Luật trên quả & bối cảnh:**
  $$\{ V\_brown\_black\_spots\ (\text{thối khô nâu đen, vỏ dính nhân}),\ P\_fruit,\ C\_vuon\_uom\_hoac\_thieu\_nuoc\_che\_bong \} \implies \text{Bệnh đốm mắt cua}$$
- **Luật phân giải khi ảnh nền rẫy mờ tâm xám:**
  $$\{ V\_brown\_black\_spots > V\_yellow\_orange\_spots,\ P\_leaf\_upperside,\ \neg \text{bột vàng cam mặt dưới} \} \implies \text{Ưu tiên Bệnh đốm mắt cua (loại trừ Gỉ sắt)}$$

### `AR05` — Bệnh tảo đỏ (*Cephaleuros virescens*)
- **Luật chính:**
  $$\{ V\_surface\_coating\ (\text{đốm tròn nhô lên như nhung mịn, xanh xám} \to \text{đỏ gạch}),\ P\_leaf\_upperside,\ C\_mua\_mua \} \implies \text{Bệnh tảo đỏ}$$

---

## 2. Nhóm 2: Bệnh Hại Vùng Rễ & Cổ Rễ (2 Bệnh)

### `AR06` — Bệnh vàng lá thối rễ (Nấm *Fusarium, Rhizoctonia, Pythium* + Tuyến trùng *Pratylenchus, Meloidogyne*)
- **Luật xác nhận (có kiểm tra rễ):**
  $$\{ V\_yellow\_leaf\ (\text{vàng từ mép vào gân, rụng từ dưới lên}),\ P\_leaf\_old,\ S\_root\_rot\_galls\ (\text{rễ tơ thối đen, tuột vỏ, loét/u sưng}) \} \implies \text{Bệnh vàng lá thối rễ}$$
- **Luật cảnh báo sớm (chỉ có ảnh lá, chưa đào rễ):**
  $$\{ V\_yellow\_leaf,\ V\_margin\_yellow\_scorch,\ P\_leaf\_old,\ C\_dau\_mua\_kho\ (\text{hoặc đất chua úng}) \} \implies \text{Nghi ngờ Vàng lá thối rễ (yêu cầu đào kiểm tra rễ tơ)}$$

### `AR07` — Bệnh lở cổ rễ (*Rhizoctonia solani*)
- **Luật chính:**
  $$\{ S\_collar\_rot\_constriction\ (\text{vỏ sát mặt đất thối nâu, teo tóp thắt cổ rễ}),\ V\_dry\_withered\ (\text{cây con héo rũ, gãy gục}),\ C\_vuon\_uom\_mua\_mua \} \implies \text{Bệnh lở cổ rễ}$$

---

## 3. Nhóm 3: Thiếu Dinh Dưỡng (9 Nguyên Tố)

### 3.1. Nhóm Đa Lượng (Xuất hiện đầu tiên trên **Lá già `P_leaf_old`**)

| Mã luật | Luật kết hợp (`Antecedent ⇒ Consequent`) | Dấu hiệu phân biệt cốt lõi |
| :--- | :--- | :--- |
| **`AR08`** | $\{ V\_yellow\_leaf\ (\text{xanh nhạt} \to \text{vàng đều toàn phiến}),\ P\_leaf\_old,\ \neg S\_root\_rot\_galls \} \implies \textbf{Thiếu Đạm (N)}$ | Lá nhỏ, cành ngắn, rụng sớm; vàng đều cả phiến (khác vàng từ mép vào gân của thối rễ) |
| **`AR09`** | $\{ V\_margin\_yellow\_scorch\ (\text{mép/chóp tím đỏ hoặc nâu đồng}),\ \text{lá xanh đậm xỉn},\ P\_leaf\_old \} \implies \textbf{Thiếu Lân (P)}$ | Phiến lá vẫn xanh đậm xỉn, mép và chóp ngả tím đỏ / nâu đồng, hoa ít |
| **`AR10`** | $\{ V\_margin\_yellow\_scorch\ (\text{mép & chóp cháy khô nâu sẫm như táp lửa}),\ P\_leaf\_old \} \implies \textbf{Thiếu Kali (K)}$ | Cháy khô nâu sẫm từ mép/chóp lan dần vào trong; quả nhỏ, nhân lép, rụng quả non |

### 3.2. Nhóm Trung Lượng

| Mã luật | Luật kết hợp (`Antecedent ⇒ Consequent`) | Dấu hiệu phân biệt cốt lõi |
| :--- | :--- | :--- |
| **`AR11`** | $\{ V\_yellow\_interveinal\ (\text{thịt lá vàng, gân xanh hình xương cá}),\ P\_leaf\_old,\ \neg V\_yellow\_orange\_spots \} \implies \textbf{Thiếu Magie (Mg)}$ | Xảy ra trên **lá già**; dễ nhầm gỉ sắt sớm (cần kiểm tra mặt dưới không có bột vàng cam) |
| **`AR12`** | $\{ V\_yellow\_leaf\ (\text{vàng chanh đồng đều toàn phiến}),\ P\_leaf\_young \} \implies \textbf{Thiếu Lưu huỳnh (S)}$ | Giống Thiếu Đạm nhưng xuất hiện đầu tiên trên **lá non (ngọn cành)** |
| **`AR13`** | $\{ V\_curled\_deformed\ (\text{lá non biến dạng, mép quăn queo}),\ V\_margin\_yellow\_scorch\ (\text{chóp cháy nâu}),\ P\_leaf\_young \} \implies \textbf{Thiếu Canxi (Ca)}$ | Đỉnh sinh trưởng chùn lại hoặc chết khô, rễ tơ ngắn và chùn đầu |

### 3.3. Nhóm Vi Lượng (Xuất hiện đầu tiên trên **Lá non `P_leaf_young`**)

| Mã luật | Luật kết hợp (`Antecedent ⇒ Consequent`) | Dấu hiệu phân biệt cốt lõi |
| :--- | :--- | :--- |
| **`AR14`** | $\{ V\_curled\_deformed\ (\text{lá nhỏ hẹp hình mũi mác, mọc chụm hoa thị/bó chổi}),\ V\_yellow\_interveinal,\ P\_leaf\_young \} \implies \textbf{Thiếu Kẽm (Zn)}$ | Đốt cành ngắn lại thành dạng hoa thị (bó chổi) kèm vàng giữa gân xanh trên lá non |
| **`AR15`** | $\{ V\_curled\_deformed\ (\text{lá non dày giòn, chóp xoăn lại}),\ P\_leaf\_young \lor P\_fruit\ (\text{quả biến dạng/nứt vỏ}) \} \implies \textbf{Thiếu Bo (B)}$ | Hoa dễ rụng, đậu quả kém, quả non biến dạng hoặc nứt vỏ, chết đỉnh sinh trưởng |
| **`AR16`** | $\{ V\_yellow\_leaf\ (\text{phiến lá vàng nhạt} \to \text{trắng bệch, chỉ còn gân chính xanh nhạt}),\ P\_leaf\_young \} \implies \textbf{Thiếu Sắt (Fe)}$ | Bạc màu nặng hơn Lưu huỳnh; thường gặp khi bón quá nhiều vôi làm pH đất tăng cao |

---

## 4. Nhóm 4: Luật Phân Giải Xung Đột (Conflict Resolution Rules)

Dùng để tránh chẩn đoán nhầm giữa các cặp bệnh/thiếu dinh dưỡng có triệu chứng thị giác gần giống nhau:

1. **`CR01` (Đạm `N` vs Lưu huỳnh `S` vs Vàng lá thối rễ):**
   - Cùng có `V_yellow_leaf`:
     - Nếu `P_leaf_young` $\implies$ **Thiếu Lưu huỳnh (S)** (`AR12`)
     - Nếu `P_leaf_old` + vàng từ mép vào gân + rễ thối/u sưng $\implies$ **Vàng lá thối rễ** (`AR06`)
     - Nếu `P_leaf_old` + vàng đều + rễ khỏe $\implies$ **Thiếu Đạm (N)** (`AR08`)
2. **`CR02` (Gỉ sắt vs Đốm mắt cua vs Thán thư):**
   - Có bột mịn vàng cam mặt dưới lá $\implies$ **Bệnh gỉ sắt** (`AR01`)
   - Có đốm tròn tâm xám trắng viền quầng vàng mặt trên $\implies$ **Bệnh đốm mắt cua** (`AR04`)
   - Có mảng cháy nâu đen lớn lan từ mép/chóp + vết lõm trên cành/quả, khô cành từ ngọn $\implies$ **Bệnh Thán thư** (`AR02`)
3. **`CR03` (Magie `Mg` vs Gỉ sắt sớm vs Kẽm `Zn`):**
   - `V_yellow_interveinal` + `P_leaf_old` + không có bột vàng cam mặt dưới $\implies$ **Thiếu Magie (Mg)** (`AR11`)
   - `V_yellow_interveinal` + `P_leaf_young` + lá nhỏ mũi mác/bó chổi $\implies$ **Thiếu Kẽm (Zn)** (`AR14`)
4. **`CR04` (Kali `K` vs Canxi `Ca` vs Bo `B`):**
   - Cháy khô mép/chóp trên `P_leaf_old` $\implies$ **Thiếu Kali (K)** (`AR10`)
   - Quăn mép + cháy nâu chóp trên `P_leaf_young` $\implies$ **Thiếu Canxi (Ca)** (`AR13`)
   - Lá non dày giòn xoăn chóp + rụng hoa/nứt vỏ quả non $\implies$ **Thiếu Bo (B)** (`AR15`)
5. **`CR05` (Nấm hồng vs Thán thư cùng có phấn hồng):**
   - Phấn hồng phủ lan quanh vỏ cành / chỗ phân cành, không có vết lõm đen $\implies$ **Bệnh nấm hồng** (`AR03`)
   - Ổ bào tử hồng chỉ mọc trên vết bệnh nâu đen hơi lõm ở cành/quả khi ẩm cao $\implies$ **Bệnh Thán thư** (`AR02`)
