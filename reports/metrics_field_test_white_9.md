## Laporan Metrik Evaluasi Model (Data Uji Terpisah: field_test_white_9)
- **Folder Uji:** `C:\Users\MyBook Hype AMD\Documents\AIOTbinus\dataset\field_test_white`
- **Waktu Evaluasi:** `2026-12-08 19:55:13` | **Total Sampel:** `9` citra

### 1. Metrik Klasifikasi 4 Kelas
- **Overall Accuracy:** **100.00%**
- **Macro-F1 Score:** **100.00%** | **Weighted-F1 Score:** **100.00%**

| Kelas Target | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `0_Healthy_Leaf` | 100.00% | 100.00% | 100.00% | 2 |
| `1_Yellow_Leaf_Chlorosis` | 100.00% | 100.00% | 100.00% | 4 |
| `2_White_Blister_Brontok` | 100.00% | 100.00% | 100.00% | 2 |
| `3_Brown_Rust_Necrosis` | 100.00% | 100.00% | 100.00% | 1 |

### 2. Confusion Matrix 4x4 (Baris = Aktual, Kolom = Prediksi)
| Aktual \ Prediksi | 0_Healthy | 1_Chlorosis | 2_White_Blister | 3_Brown_Rust |
| :--- | :---: | :---: | :---: | :---: |
| `0_Healthy_Leaf` | 2 | 0 | 0 | 0 |
| `1_Yellow_Leaf_Chlorosis` | 0 | 4 | 0 | 0 |
| `2_White_Blister_Brontok` | 0 | 0 | 2 | 0 |
| `3_Brown_Rust_Necrosis` | 0 | 0 | 0 | 1 |

### 3. Metrik Deteksi Biner (Sehat vs Terindikasi Penyakit)
- **Confusion Matrix 2x2:** `TN=2`, `FP=0` (daun sehat dikira sakit), `FN=0`, `TP=7`
- **Binary Accuracy:** **100.00%** | **Disease Recall (Sensitivity):** **100.00%**
- **Healthy Specificity:** **100.00%** | **Healthy False Positive Rate (FPR):** **0.00%**

### 4. Diagnostik Operasional Pipeline
- **Latensi Rata-rata:** `286.34 ms/citra` (P95: `560.38 ms`)
- **Rata-rata Severity pada Daun Sehat:** `0.0%`
- **Rata-rata Severity pada Daun Sakit:** `2.01%`