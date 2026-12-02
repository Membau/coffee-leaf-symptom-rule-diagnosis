# Báo Cáo Khai Phá Luật Kết Hợp (Association Rule Mining): Triệu Chứng Thị Giác → Bệnh Lý Lá Cà Phê

- **Tập khai phá luật (Train):** 2123 ảnh (giao dịch)
- **Tập kiểm chứng luật (Test):** 437 ảnh
- **Tổng số luật thỏa ngưỡng khai phá được:** 50 luật
- **Biểu đồ tương quan:** `outputs/symptom_disease_heatmap.png`
- **File luật đầy đủ:** `mined_association_rules.csv`

## 1. Top 25 Luật Kết Hợp Mạnh Nhất (Sắp theo Confidence & Lift)

| Mã luật | Vế trái — Tổ hợp Triệu chứng (`Antecedent`) | Vế phải — Bệnh lý (`Consequent`) | Support Count | Support | Confidence | Lift |
| :--- | :--- | :--- | :-: | :-: | :-: | :-: |
| **M01** | `V_white_tunnels` | **Sâu vẽ bùa** (`D_miner`) | 238 | 0.1121 | **1.0000** | 8.9202 |
| **M02** | `V_rust_powder + V_white_tunnels` | **Sâu vẽ bùa** (`D_miner`) | 82 | 0.0386 | **1.0000** | 8.9202 |
| **M03** | `V_brown_black_spots + V_white_tunnels` | **Sâu vẽ bùa** (`D_miner`) | 81 | 0.0382 | **1.0000** | 8.9202 |
| **M04** | `V_margin_yellow_scorch + V_white_tunnels` | **Sâu vẽ bùa** (`D_miner`) | 72 | 0.0339 | **1.0000** | 8.9202 |
| **M05** | `V_white_tunnels + V_yellow_chlorosis` | **Sâu vẽ bùa** (`D_miner`) | 72 | 0.0339 | **1.0000** | 8.9202 |
| **M06** | `V_brown_black_spots + V_rust_powder + V_white_tunnels` | **Sâu vẽ bùa** (`D_miner`) | 36 | 0.0170 | **1.0000** | 8.9202 |
| **M07** | `V_margin_yellow_scorch + V_rust_powder + V_white_tunnels` | **Sâu vẽ bùa** (`D_miner`) | 29 | 0.0137 | **1.0000** | 8.9202 |
| **M08** | `V_margin_yellow_scorch + V_white_tunnels + V_yellow_chlorosis` | **Sâu vẽ bùa** (`D_miner`) | 26 | 0.0122 | **1.0000** | 8.9202 |
| **M09** | `V_eyespot_halo` | **Bệnh đốm mắt cua** (`D_cercospora`) | 259 | 0.1220 | **1.0000** | 8.1969 |
| **M10** | `V_eyespot_halo + V_rust_powder` | **Bệnh đốm mắt cua** (`D_cercospora`) | 139 | 0.0655 | **1.0000** | 8.1969 |
| **M11** | `V_brown_black_spots + V_eyespot_halo` | **Bệnh đốm mắt cua** (`D_cercospora`) | 109 | 0.0513 | **1.0000** | 8.1969 |
| **M12** | `V_brown_black_spots + V_eyespot_halo + V_rust_powder` | **Bệnh đốm mắt cua** (`D_cercospora`) | 58 | 0.0273 | **1.0000** | 8.1969 |
| **M13** | `V_eyespot_halo + V_margin_yellow_scorch` | **Bệnh đốm mắt cua** (`D_cercospora`) | 54 | 0.0254 | **1.0000** | 8.1969 |
| **M14** | `V_eyespot_halo + V_yellow_chlorosis` | **Bệnh đốm mắt cua** (`D_cercospora`) | 40 | 0.0188 | **1.0000** | 8.1969 |
| **M15** | `V_brown_black_spots + V_eyespot_halo + V_yellow_chlorosis` | **Bệnh đốm mắt cua** (`D_cercospora`) | 28 | 0.0132 | **1.0000** | 8.1969 |
| **M16** | `V_eyespot_halo + V_margin_yellow_scorch + V_rust_powder` | **Bệnh đốm mắt cua** (`D_cercospora`) | 26 | 0.0122 | **1.0000** | 8.1969 |
| **M17** | `V_large_necrotic_blight` | **Bệnh khô cành / Thán thư (Phoma/Colletotrichum)** (`D_phoma`) | 289 | 0.1361 | **1.0000** | 7.3460 |
| **M18** | `V_brown_black_spots + V_large_necrotic_blight` | **Bệnh khô cành / Thán thư (Phoma/Colletotrichum)** (`D_phoma`) | 98 | 0.0462 | **1.0000** | 7.3460 |
| **M19** | `V_holes_torn + V_large_necrotic_blight` | **Bệnh khô cành / Thán thư (Phoma/Colletotrichum)** (`D_phoma`) | 98 | 0.0462 | **1.0000** | 7.3460 |
| **M20** | `V_large_necrotic_blight + V_margin_yellow_scorch` | **Bệnh khô cành / Thán thư (Phoma/Colletotrichum)** (`D_phoma`) | 94 | 0.0443 | **1.0000** | 7.3460 |
| **M21** | `V_large_necrotic_blight + V_yellow_chlorosis` | **Bệnh khô cành / Thán thư (Phoma/Colletotrichum)** (`D_phoma`) | 71 | 0.0334 | **1.0000** | 7.3460 |
| **M22** | `V_holes_torn + V_large_necrotic_blight + V_margin_yellow_scorch` | **Bệnh khô cành / Thán thư (Phoma/Colletotrichum)** (`D_phoma`) | 51 | 0.0240 | **1.0000** | 7.3460 |
| **M23** | `V_large_necrotic_blight + V_margin_yellow_scorch + V_yellow_chlorosis` | **Bệnh khô cành / Thán thư (Phoma/Colletotrichum)** (`D_phoma`) | 46 | 0.0217 | **1.0000** | 7.3460 |
| **M24** | `V_brown_black_spots + V_large_necrotic_blight + V_yellow_chlorosis` | **Bệnh khô cành / Thán thư (Phoma/Colletotrichum)** (`D_phoma`) | 32 | 0.0151 | **1.0000** | 7.3460 |
| **M25** | `V_holes_torn + V_large_necrotic_blight + V_yellow_chlorosis` | **Bệnh khô cành / Thán thư (Phoma/Colletotrichum)** (`D_phoma`) | 24 | 0.0113 | **1.0000** | 7.3460 |

## 2. Đánh Giá Độ Chính Xác Suy Diễn Bệnh Bằng Bộ Luật Trên Tập Test

```text
precision    recall  f1-score   support

                          D_cercospora (Bệnh đốm mắt cua)     1.0000    1.0000    1.0000        52
                                    D_healthy (Khỏe mạnh)     1.0000    1.0000    1.0000       136
                                     D_miner (Sâu vẽ bùa)     1.0000    1.0000    1.0000        48
D_phoma (Bệnh khô cành / Thán thư (Phoma/Colletotrichum))     0.7808    1.0000    0.8769        57
                                     D_rust (Bệnh gỉ sắt)     0.7224    1.0000    0.8389       190

                                                micro avg     0.8444    1.0000    0.9156       483
                                                macro avg     0.9007    1.0000    0.9432       483
                                             weighted avg     0.8649    1.0000    0.9221       483
                                              samples avg     0.9081    1.0000    0.9375       483
```
