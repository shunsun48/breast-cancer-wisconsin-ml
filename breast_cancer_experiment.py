"""Breast Cancer Wisconsin (Diagnostic) - Logistic Regression & SGDClassifier.

Bài tập lớn học phần Kỹ thuật phần mềm và ứng dụng
Trường Đại học Giao thông Vận tải TP. Hồ Chí Minh (UTH)

Chức năng chính:
  1. Tải và lưu bộ dữ liệu Breast Cancer Wisconsin (569 mẫu, 30 đặc trưng) vào data/.
  2. Quy ước nhãn y khoa: 0 = Lành tính (Benign), 1 = Ác tính (Malignant).
  3. Chia tập dữ liệu phân tầng 80% Train (455 mẫu) / 20% Test (114 mẫu), random_state=42.
  4. Chuẩn hóa StandardScaler trong Pipeline để chống rò rỉ dữ liệu (Data Leakage).
  5. Kiểm định chéo 5 phần (StratifiedKFold) để so sánh Logistic Regression và SGD
     với 3 mức Learning Rate eta0 in {0.001, 0.01, 0.1}.
  6. Đánh giá trên tập kiểm tra độc lập (114 mẫu) và tự động xuất toàn bộ số liệu
     (results/) cùng 5 biểu đồ độ phân giải 300 DPI (figures/).

Hướng dẫn chạy:
    pip install -r requirements.txt
    python breast_cancer_experiment.py

Lưu ý: Chương trình phục vụ mục đích học tập và nghiên cứu, không thay thế chẩn đoán y tế.
"""

import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import sklearn
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

# Cấu hình font hiển thị tiếng Việt sắc nét
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Noto Sans", "DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False

RANDOM_STATE = 42
DATA_DIR = "data"
RESULTS_DIR = "results"
FIGURES_DIR = "figures"

for folder in (DATA_DIR, RESULTS_DIR, FIGURES_DIR):
    os.makedirs(folder, exist_ok=True)


def build_model(model_type: str, learning_rate: float = None):
    """Tạo Pipeline (StandardScaler + Classifier) để fit scaler riêng trên từng fold huấn luyện."""
    if model_type == "logistic":
        classifier = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    elif model_type == "sgd":
        if learning_rate is None:
            raise ValueError("SGDClassifier yêu cầu truyền giá trị learning_rate (eta0).")
        classifier = SGDClassifier(
            loss="log_loss",
            learning_rate="constant",
            eta0=learning_rate,
            max_iter=3000,
            tol=1e-4,
            random_state=RANDOM_STATE,
        )
    else:
        raise ValueError("model_type phải là 'logistic' hoặc 'sgd'.")
    return make_pipeline(StandardScaler(), classifier)


def evaluate(model, X_test, y_test) -> dict:
    """Tính 5 chỉ số đánh giá phân loại và ma trận nhầm lẫn trên tập kiểm tra."""
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, predictions, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "confusion_matrix": cm,
    }


def plot_class_distribution(y: np.ndarray):
    """Hình 2.1: Phân bố số lượng mẫu theo nhãn."""
    n_benign = int((y == 0).sum())
    n_malignant = int((y == 1).sum())
    total = len(y)

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    labels = ["Lành tính (Benign - 0)", "Ác tính (Malignant - 1)"]
    counts = [n_benign, n_malignant]
    colors = ["#1F618D", "#C0392B"]

    bars = ax.bar(labels, counts, color=colors, width=0.52, edgecolor="#1C2833", linewidth=0.9)
    ax.set_title("Phân bố số lượng mẫu theo nhãn", fontsize=12.5, fontweight="bold", pad=12)
    ax.set_ylabel("Số lượng mẫu", fontsize=11)
    ax.set_ylim(0, 425)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for bar, cnt in zip(bars, counts):
        pct = cnt / total * 100
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 8,
            f"{cnt} ({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
            color="#1C2833",
        )

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "hinh_2_1_phan_bo_nhan.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_pipeline_diagram():
    """Hình 3.1: Quy trình tổng quát của đề tài."""
    fig, ax = plt.subplots(figsize=(11.2, 2.9))
    ax.set_xlim(0, 11.2)
    ax.set_ylim(0, 2.9)
    ax.axis("off")

    steps = [
        (0.2, 0.85, 1.85, 1.25, "1. Nạp dữ liệu\n569 mẫu, 30 đặc trưng\nĐổi nhãn 0/1", "#EBF5FB", "#1F618D"),
        (2.4, 0.85, 1.85, 1.25, "2. Chia tập 80/20\nStratify = y\n455 Train / 114 Test", "#E8F8F5", "#0E7C7B"),
        (4.6, 0.85, 1.95, 1.25, "3. Chuẩn hóa\nStandardScaler\ntrong Pipeline", "#FEF9E7", "#B7950B"),
        (6.9, 0.85, 1.95, 1.25, "4. Huấn luyện & CV\nLogistic Regression\nvà SGD (3 mức η)", "#F4ECF7", "#7D3C98"),
        (9.2, 0.85, 1.80, 1.25, "5. Đánh giá\nAccuracy, Precision,\nRecall, F1, ROC-AUC", "#FDEDEC", "#C0392B"),
    ]

    for x, y, w, h, text, fc, ec in steps:
        box = patches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.06,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=1.6,
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9.2, color="#1C2833", linespacing=1.32)

    arrows = [(2.12, 2.34), (4.32, 4.54), (6.62, 6.84), (8.92, 9.14)]
    for x1, x2 in arrows:
        ax.annotate(
            "",
            xy=(x2, 1.475),
            xytext=(x1, 1.475),
            arrowprops=dict(arrowstyle="-|>,head_width=0.3,head_length=0.4", color="#12355B", lw=1.8),
        )

    ax.set_title("Quy trình tổng quát của đề tài phân loại khối u Breast Cancer Wisconsin", fontsize=11.5, fontweight="bold", y=0.92)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "hinh_3_1_quy_trinh.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_test_metrics_comparison(test_df: pd.DataFrame):
    """Hình 4.1: So sánh các chỉ số trên tập kiểm tra."""
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    labels = ["Logistic\nRegression", "SGD\n0.001", "SGD\n0.01", "SGD\n0.1"]
    x = np.arange(len(labels))
    width = 0.19

    ax.bar(x - 1.5 * width, test_df["Accuracy (%)"], width, label="Accuracy", color="#12355B")
    ax.bar(x - 0.5 * width, test_df["Precision (%)"], width, label="Precision", color="#0E7C7B")
    ax.bar(x + 0.5 * width, test_df["Recall (%)"], width, label="Recall", color="#C0392B")
    ax.bar(x + 1.5 * width, test_df["F1-score (%)"], width, label="F1-score", color="#D68910")

    ax.set_title("So sánh các chỉ số đánh giá trên tập kiểm tra (114 mẫu)", fontsize=12, fontweight="bold", pad=12)
    ax.set_ylabel("Tỷ lệ (%)", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10.5)
    ax.set_ylim(85, 102)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.22), ncol=4, frameon=False, fontsize=10)

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "hinh_4_1_so_sanh_chi_so.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices(cm_lr: np.ndarray, cm_sgd_001: np.ndarray):
    """Hình 4.2: Ma trận nhầm lẫn trên tập kiểm tra (Logistic Regression vs SGD - LR 0.01)."""
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.4))
    configs = [
        (axes[0], cm_lr, "Logistic Regression"),
        (axes[1], cm_sgd_001, "SGD - LR 0.01"),
    ]
    tags = [["TN", "FP"], ["FN", "TP"]]

    for ax, cm, title in configs:
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=75)
        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Lành tính (0)", "Ác tính (1)"], fontsize=10)
        ax.set_yticklabels(["Lành tính (0)", "Ác tính (1)"], fontsize=10)
        ax.set_xlabel("Dự đoán", fontsize=10.5, fontweight="bold")
        ax.set_ylabel("Thực tế", fontsize=10.5, fontweight="bold")

        for r in range(2):
            for c in range(2):
                val = cm[r, c]
                color = "#FFFFFF" if val > 38 else "#12355B"
                if r == 1 and c == 0:
                    ax.add_patch(
                        patches.Rectangle((c - 0.48, r - 0.48), 0.96, 0.96, fill=False, edgecolor="#C0392B", linewidth=2.2)
                    )
                    color = "#C0392B"
                ax.text(c, r - 0.08, f"{val}", ha="center", va="center", fontsize=16, fontweight="bold", color=color)
                ax.text(c, r + 0.25, f"({tags[r][c]})", ha="center", va="center", fontsize=9, fontweight="bold", color=color)

    fig.suptitle("Ma trận nhầm lẫn trên tập kiểm tra (114 mẫu)", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "hinh_4_2_ma_tran_nham_lan.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_learning_rate_cv(cv_df: pd.DataFrame):
    """Hình 4.3: Ảnh hưởng của Learning Rate theo kiểm định chéo 5 phần."""
    sgd_df = cv_df[cv_df["Mô hình"].str.startswith("SGD")].copy()
    lr_labels = ["0.001", "0.01", "0.1"]
    f1_vals = sgd_df["F1-score (%)"].values
    x = np.arange(len(lr_labels))

    fig, ax = plt.subplots(figsize=(7.6, 4.5))
    ax.plot(x, f1_vals, color="#1F618D", linewidth=2.5, marker="o", markersize=8.5, zorder=3)
    best_idx = int(np.argmax(f1_vals))
    ax.scatter([best_idx], [f1_vals[best_idx]], color="#C0392B", s=120, zorder=5, edgecolor="#FFFFFF", linewidth=1.5)

    offsets = [(0, 10), (0, 11), (10, 11)]
    for xi, yi, (ox, oy) in zip(x, f1_vals, offsets):
        ax.annotate(
            f"{yi:.2f}%",
            xy=(xi, yi),
            xytext=(ox, oy),
            textcoords="offset points",
            ha="center",
            fontsize=10.5,
            fontweight="bold",
            color="#C0392B" if xi == best_idx else "#12355B",
        )
    ax.set_xlim(-0.28, 2.35)

    ax.set_title("Ảnh hưởng của Learning Rate theo kiểm định chéo 5 phần", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Learning Rate (eta0)", fontsize=11)
    ax.set_ylabel("F1-score trung bình (%)", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(lr_labels, fontsize=10.5)
    ax.set_ylim(min(f1_vals) - 0.08, max(f1_vals) + 0.09)
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "hinh_4_3_learning_rate_cv.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    # 1. Tải dữ liệu và quy ước nhãn: 0 = Benign (Lành tính), 1 = Malignant (Ác tính)
    dataset = load_breast_cancer()
    X = dataset.data
    y = (dataset.target == 0).astype(int)
    feature_names = list(dataset.feature_names)

    # Xuất dữ liệu gốc + tập chia ra CSV trong thư mục data/
    df_full = pd.DataFrame(X, columns=feature_names)
    df_full["label_malignant"] = y
    df_full["label_name"] = np.where(y == 1, "Malignant", "Benign")
    df_full.to_csv(os.path.join(DATA_DIR, "breast_cancer_wisconsin.csv"), index=False, encoding="utf-8-sig")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    df_train = pd.DataFrame(X_train, columns=feature_names)
    df_train["label_malignant"] = y_train
    df_train.to_csv(os.path.join(DATA_DIR, "train_split_80.csv"), index=False, encoding="utf-8-sig")

    df_test = pd.DataFrame(X_test, columns=feature_names)
    df_test["label_malignant"] = y_test
    df_test.to_csv(os.path.join(DATA_DIR, "test_split_20.csv"), index=False, encoding="utf-8-sig")

    print("=== THỐNG KÊ TẬP DỮ LIỆU BREAST CANCER WISCONSIN ===")
    print(f"Tổng số mẫu: {len(y)} | Số đặc trưng: {X.shape[1]} | Giá trị thiếu: {int(np.isnan(X).sum())}")
    print(f"Lành tính (0): {int((y == 0).sum())} ({(y == 0).mean()*100:.2f}%)")
    print(f"Ác tính   (1): {int((y == 1).sum())} ({(y == 1).mean()*100:.2f}%)")
    print(f"Train (80%): {len(y_train)} (Lành: {int((y_train==0).sum())}, Ác: {int((y_train==1).sum())})")
    print(f"Test  (20%): {len(y_test)} (Lành: {int((y_test==0).sum())}, Ác: {int((y_test==1).sum())})")

    # 2. Vẽ hình tổng quan & quy trình
    plot_class_distribution(y)
    plot_pipeline_diagram()

    # 3. Kiểm định chéo 5 phần & đánh giá trên tập kiểm tra độc lập
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }

    candidates = [("Logistic Regression", "logistic", None)]
    candidates += [(f"SGD - LR {rate}", "sgd", rate) for rate in (0.001, 0.01, 0.1)]

    cv_rows = []
    test_rows = []
    cm_rows = []
    cm_store = {}

    for name, kind, rate in candidates:
        model = build_model(kind, rate)

        # Kiểm định chéo 5 phần trên tập huấn luyện
        cv_result = cross_validate(model, X_train, y_train, cv=cv, scoring=scoring, n_jobs=None)
        cv_rows.append(
            {
                "Mô hình": name,
                "Accuracy (%)": round(float(np.mean(cv_result["test_accuracy"]) * 100), 2),
                "Precision (%)": round(float(np.mean(cv_result["test_precision"]) * 100), 2),
                "Recall (%)": round(float(np.mean(cv_result["test_recall"]) * 100), 2),
                "F1-score (%)": round(float(np.mean(cv_result["test_f1"]) * 100), 2),
                "ROC-AUC (%)": round(float(np.mean(cv_result["test_roc_auc"]) * 100), 2),
            }
        )

        # Huấn luyện trên toàn bộ tập huấn luyện (455 mẫu) và đánh giá trên tập kiểm tra (114 mẫu)
        model.fit(X_train, y_train)
        res = evaluate(model, X_test, y_test)
        cm_store[name] = res["confusion_matrix"]

        test_rows.append(
            {
                "Mô hình": name,
                "Accuracy (%)": round(res["accuracy"] * 100, 2),
                "Precision (%)": round(res["precision"] * 100, 2),
                "Recall (%)": round(res["recall"] * 100, 2),
                "F1-score (%)": round(res["f1"] * 100, 2),
                "ROC-AUC (%)": round(res["roc_auc"] * 100, 2),
            }
        )
        cm_rows.append(
            {
                "Mô hình": name,
                "TN": res["tn"],
                "FP": res["fp"],
                "FN": res["fn"],
                "TP": res["tp"],
            }
        )

    cv_df = pd.DataFrame(cv_rows)
    test_df = pd.DataFrame(test_rows)
    cm_df = pd.DataFrame(cm_rows)

    # 4. Xuất toàn bộ bảng số liệu ra thư mục results/
    cv_df.to_csv(os.path.join(RESULTS_DIR, "cv_5fold_results.csv"), index=False, encoding="utf-8-sig")
    test_df.to_csv(os.path.join(RESULTS_DIR, "test_evaluation_results.csv"), index=False, encoding="utf-8-sig")
    cm_df.to_csv(os.path.join(RESULTS_DIR, "confusion_matrices.csv"), index=False, encoding="utf-8-sig")

    summary = {
        "dataset": "Breast Cancer Wisconsin (Diagnostic)",
        "total_samples": int(len(y)),
        "num_features": int(X.shape[1]),
        "missing_values": int(np.isnan(X).sum()),
        "benign_count": int((y == 0).sum()),
        "malignant_count": int((y == 1).sum()),
        "train_size": int(len(y_train)),
        "test_size": int(len(y_test)),
        "random_state": RANDOM_STATE,
        "versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "cv_5fold_results": cv_rows,
        "test_evaluation_results": test_rows,
        "confusion_matrices": cm_rows,
    }
    with open(os.path.join(RESULTS_DIR, "summary_results.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # 5. Vẽ các biểu đồ Chương 4
    plot_test_metrics_comparison(test_df)
    plot_confusion_matrices(cm_store["Logistic Regression"], cm_store["SGD - LR 0.01"])
    plot_learning_rate_cv(cv_df)

    print("\n=== BẢNG 4.1: KẾT QUẢ KIỂM ĐỊNH CHÉO 5 PHẦN (TRAIN) ===")
    print(cv_df.to_string(index=False))

    print("\n=== BẢNG 4.2: KẾT QUẢ ĐÁNH GIÁ TRÊN TẬP KIỂM TRA (TEST) ===")
    print(test_df.to_string(index=False))

    print("\n=== BẢNG 4.3: MA TRẬN NHẦM LẪN TRÊN TẬP KIỂM TRA ===")
    print(cm_df.to_string(index=False))

    print("\nHoàn tất! Đã xuất đầy đủ số liệu vào 'data/', 'results/' và 5 hình ảnh vào 'figures/'.")


if __name__ == "__main__":
    main()
