## Laporan Metrik Evaluasi Model (Data Uji Terpisah: cleaned_test_94)
- **Folder Uji:** `C:\Users\MyBook Hype AMD\Documents\AIOTbinus\dataset\cleaned_kangkung_dataset\test`
- **Waktu Evaluasi:** `2026-12-13 23:18:24` | **Total Sampel:** `94` citra

### 1. Metrik Klasifikasi 4 Kelas
- **Overall Accuracy:** **100.00%**
- **Macro-F1 Score:** **100.00%** | **Weighted-F1 Score:** **100.00%**

| Kelas Target | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `0_Healthy_Leaf` | 100.00% | 100.00% | 100.00% | 36 |
| `1_Yellow_Leaf_Chlorosis` | 100.00% | 100.00% | 100.00% | 19 |
| `2_White_Blister_Brontok` | 100.00% | 100.00% | 100.00% | 21 |
| `3_Brown_Rust_Necrosis` | 100.00% | 100.00% | 100.00% | 18 |

### 2. Confusion Matrix 4x4 (Baris = Aktual, Kolom = Prediksi)
| Aktual \ Prediksi | 0_Healthy | 1_Chlorosis | 2_White_Blister | 3_Brown_Rust |
| :--- | :---: | :---: | :---: | :---: |
| `0_Healthy_Leaf` | 36 | 0 | 0 | 0 |
| `1_Yellow_Leaf_Chlorosis` | 0 | 19 | 0 | 0 |
| `2_White_Blister_Brontok` | 0 | 0 | 21 | 0 |
| `3_Brown_Rust_Necrosis` | 0 | 0 | 0 | 18 |

### 3. Metrik Deteksi Biner (Sehat vs Terindikasi Penyakit)
- **Confusion Matrix 2x2:** `TN=36`, `FP=0` (daun sehat dikira sakit), `FN=0`, `TP=58`
- **Binary Accuracy:** **100.00%** | **Disease Recall (Sensitivity):** **100.00%**
- **Healthy Specificity:** **100.00%** | **Healthy False Positive Rate (FPR):** **0.00%**

### 4. Diagnostik Operasional Pipeline
- **Latensi Rata-rata:** `205.01 ms/citra` (P95: `356.37 ms`)
- **Rata-rata Severity pada Daun Sehat:** `0.0%`
- **Rata-rata Severity pada Daun Sakit:** `27.48%`