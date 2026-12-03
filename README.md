# Phân loại khối u lành tính và ác tính trên bộ dữ liệu Breast Cancer Wisconsin

**Bài tập lớn học phần Kỹ thuật phần mềm và ứng dụng**  
**Trường Đại học Giao thông Vận tải TP. Hồ Chí Minh (UTH)** — Viện Điện - Điện tử - Viễn thông

---

## 1. Giới thiệu đề tài

Đề tài xây dựng và đánh giá quy trình học máy phân loại nhị phân khối u vú thành hai nhóm **Lành tính (Benign - 0)** và **Ác tính (Malignant - 1)** dựa trên 30 đặc trưng hình thái nhân tế bào từ bộ dữ liệu **Breast Cancer Wisconsin (Diagnostic)** (569 mẫu, 0 giá trị thiếu).

- **Mô hình triển khai:** `LogisticRegression` (L-BFGS) và `SGDClassifier` (`loss="log_loss"`, `learning_rate="constant"`).
- **Khảo sát tốc độ học (Learning Rate):** So sánh 3 mức `eta0` ∈ `{0.001, 0.01, 0.1}` bằng kiểm định chéo phân tầng 5 phần (`StratifiedKFold`) trên tập huấn luyện.
- **Chống rò rỉ dữ liệu (Data Leakage):** Bọc `StandardScaler` trong `Pipeline` để chỉ fit thống kê trên từng fold huấn luyện.
- **Tính tái lập:** Cố định `random_state = 42` xuyên suốt toàn bộ quy trình.

---

## 2. Cấu trúc kho lưu trữ (Đáp ứng đủ 3 hạng mục kiểm tra)

```text
breast-cancer-wisconsin-ml/
├── breast_cancer_experiment.py       # [1. Source code] Mã nguồn chính tái lập toàn bộ thực nghiệm
├── requirements.txt                  # [1. Source code] Danh sách thư viện Python cần thiết
├── README.md                         # Tài liệu mô tả và hướng dẫn chạy
├── data/                             # [2. Số liệu đầu vào]
│   ├── breast_cancer_wisconsin.csv   # Bộ dữ liệu đầy đủ (569 mẫu × 30 đặc trưng + nhãn)
│   ├── train_split_80.csv            # Tập huấn luyện 80% phân tầng (455 mẫu)
│   └── test_split_20.csv             # Tập kiểm tra độc lập 20% (114 mẫu)
├── results/                          # [2. Số liệu kết quả]
│   ├── cv_5fold_results.csv          # Bảng 4.1 - Kết quả kiểm định chéo 5 phần
│   ├── test_evaluation_results.csv   # Bảng 4.2 - Kết quả đánh giá trên tập kiểm tra
│   ├── confusion_matrices.csv        # Bảng 4.3 - Ma trận nhầm lẫn (TN, FP, FN, TP)
│   └── summary_results.json          # Tổng hợp kết quả kèm phiên bản thư viện
└── figures/                          # [3. Hình ảnh biểu đồ - 300 DPI]
    ├── hinh_2_1_phan_bo_nhan.png     # Hình 2.1 - Phân bố số lượng mẫu theo nhãn
    ├── hinh_3_1_quy_trinh.png        # Hình 3.1 - Sơ đồ quy trình tổng quát
    ├── hinh_4_1_so_sanh_chi_so.png   # Hình 4.1 - So sánh các chỉ số trên tập kiểm tra
    ├── hinh_4_2_ma_tran_nham_lan.png # Hình 4.2 - Ma trận nhầm lẫn trên tập kiểm tra
    └── hinh_4_3_learning_rate_cv.png # Hình 4.3 - Ảnh hưởng của Learning Rate (5-Fold CV)
```

---

## 3. Hướng dẫn cài đặt và chạy lại thực nghiệm

```bash
# 1. Cài đặt các thư viện cần thiết
pip install -r requirements.txt

# 2. Chạy chương trình (tự động tái tạo toàn bộ data/, results/ và figures/)
python breast_cancer_experiment.py
```

---

## 4. Tóm tắt kết quả thực nghiệm

### 4.1. Kiểm định chéo 5 phần trên tập huấn luyện (455 mẫu)

| Mô hình | Accuracy (%) | Precision (%) | Recall (%) | F1-score (%) | ROC-AUC (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 97,36 | 97,71 | 95,29 | 96,40 | 99,58 |
| SGD - LR 0,001 | 97,14 | 98,27 | 94,12 | 96,08 | 99,50 |
| **SGD - LR 0,01 (Chọn theo CV)** | **97,14** | **97,05** | **95,29** | **96,11** | **99,56** |
| SGD - LR 0,1 | 96,92 | 97,13 | 94,71 | 95,82 | 99,39 |

### 4.2. Đánh giá trên tập kiểm tra độc lập (114 mẫu: 72 lành tính / 42 ác tính)

| Mô hình | Accuracy (%) | Precision (%) | Recall (%) | F1-score (%) | ROC-AUC (%) | TN | FP | FN | TP |
| :--- | :---: | :---: | :---: | :---: | :---: | :-: | :-: | :-: | :-: |
| Logistic Regression | 96,49 | 97,50 | 92,86 | 95,12 | 99,60 | 71 | 1 | 3 | 39 |
| SGD - LR 0,001 | 98,25 | 100,00 | 95,24 | 97,56 | 99,74 | 72 | 0 | 2 | 40 |
| **SGD - LR 0,01 (Đại diện)** | **97,37** | **97,56** | **95,24** | **96,39** | **99,34** | **71** | **1** | **2** | **40** |
| SGD - LR 0,1 | 97,37 | 97,56 | 95,24 | 96,39 | 98,58 | 71 | 1 | 2 | 40 |

*(Lưu ý: Giá trị ROC-AUC của SGD 0,01 có thể chênh ~0,10% giữa các phiên bản Scikit-learn khác nhau; toàn bộ các chỉ số phân loại Accuracy, Precision, Recall, F1 và Ma trận nhầm lẫn khớp 100%.)*

### 4.3. Minh họa biểu đồ chính

![So sánh chỉ số trên tập kiểm tra](figures/hinh_4_1_so_sanh_chi_so.png)
![Ma trận nhầm lẫn trên tập kiểm tra](figures/hinh_4_2_ma_tran_nham_lan.png)
![Ảnh hưởng của Learning Rate theo 5-Fold CV](figures/hinh_4_3_learning_rate_cv.png)

---

## 5. Nhóm thực hiện (05 thành viên)

1. **[Họ và tên thành viên 1]** – MSSV: `067206003217` *(Nhóm trưởng – Tổng quan & Dữ liệu)*
2. **[Họ và tên thành viên 2]** – MSSV: `...` *(Pipeline & Logistic Regression)*
3. **[Họ và tên thành viên 3]** – MSSV: `...` *(SGD & Khảo sát Learning Rate)*
4. **[Họ và tên thành viên 4]** – MSSV: `...` *(Đánh giá mô hình & Biểu đồ)*
5. **[Họ và tên thành viên 5]** – MSSV: `...` *(Kết luận, Tích hợp & Quản lý GitHub)*

---

## 6. Giới hạn học thuật

Mô hình và mã nguồn chỉ phục vụ mục đích học tập, thực nghiệm thuật toán học máy trên bộ dữ liệu công khai UCI/Scikit-learn; **không phải hệ thống chẩn đoán lâm sàng và không thay thế đánh giá của bác sĩ**.
