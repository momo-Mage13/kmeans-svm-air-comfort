# -*- coding: utf-8 -*-
"""
实验七  K-Means 与 SVM 结合：智能空调舒适度判断
课程：Python 机器学习（第 9 章 SVM、K-Means、分类评价指标）

方法（ClusterSVM 简化版）：
    1. 训练集按标签分成 0 类和 1 类，各自用 K-Means 聚成 k 群
    2. 得到 2k 个簇中心，每个簇中心的标签就是所在类的标签
    3. 用这 2k 个簇中心训练高斯核 SVM（第一次训练，很快）
    4. 由 svc.support_ 找出是支持向量的簇中心，这些簇靠近分类线
    5. 中心是支持向量的簇整簇取回原始样本，其余簇只保留簇中心
    6. 用“取回的原始样本 + 其余簇中心”再训练一次 SVM，得到最终模型
"""

import os
import time

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "air_comfort.csv")
FIG_DIR = os.path.join(BASE_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

K_LIST = [10, 20, 50, 100, 200]      # 任务 4 要试的 k
K_MAIN = 100                         # 任务 3 使用的 k


# ---------------------------------------------------------------- 基本工具
def evaluate(y_true, y_pred):
    """计算 4 个分类评价指标，正类为 1（舒适）"""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
    }


def print_metrics(name, m):
    print(f"{name:<28s}"
          f"准确率={m['accuracy']:.4f}  精确率={m['precision']:.4f}  "
          f"召回率={m['recall']:.4f}  F1={m['f1']:.4f}")


# ---------------------------------------------------------------- 任务 1
def load_and_split():
    """读取数据 → 划分训练/测试集 → 标准化"""
    df = pd.read_csv(DATA_PATH)
    print("=" * 70)
    print("任务 1  读取、划分、标准化")
    print("=" * 70)
    print(f"总条数：{len(df)}")
    print(f"舒适的条数（comfort=1）：{int((df['comfort'] == 1).sum())}")

    X = df[["temperature", "humidity"]].values
    y = df["comfort"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=0)

    print(f"训练集条数：{len(X_train)}　测试集条数：{len(X_test)}")
    print(f"训练集中 0 类（不舒适）：{int((y_train == 0).sum())} 条")
    print(f"训练集中 1 类（舒适）　：{int((y_train == 1).sum())} 条")

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)   # 只用训练集 fit
    X_test_s = scaler.transform(X_test)         # 测试集用同样的均值、标准差

    return X_train, X_test, y_train, y_test, X_train_s, X_test_s, scaler


# ---------------------------------------------------------------- 任务 2
def train_full_svm(X_train_s, y_train, X_test_s, y_test):
    """全部训练集直接训练 SVM（对比模型）"""
    print("\n" + "=" * 70)
    print("任务 2  对比模型：全部训练集直接训练 SVM")
    print("=" * 70)

    t0 = time.time()
    model = SVC(kernel="rbf", C=1).fit(X_train_s, y_train)
    train_time = time.time() - t0

    y_pred = model.predict(X_test_s)
    m = evaluate(y_test, y_pred)

    print(f"训练样本数：{len(X_train_s)}")
    print(f"训练时间：{train_time:.2f} 秒")
    print(f"支持向量个数：{model.support_.size}　"
          f"（0 类 {model.n_support_[0]} 个，1 类 {model.n_support_[1]} 个）")
    print_metrics("全部数据直接训练的 SVM", m)

    return model, train_time, m


# ---------------------------------------------------------------- 任务 3
def cluster_svm(X_train_s, y_train, k):
    """
    K-Means + SVM 的完整流程，返回模型、时间、样本统计信息
    """
    info = {"k": k}
    t_start = time.time()

    # 步骤 1：按标签分成两类，各自聚类
    t0 = time.time()
    centers_list, center_labels_list, clusters = [], [], []
    for label in (0, 1):
        X_part = X_train_s[y_train == label]
        km = KMeans(n_clusters=k, n_init=1, random_state=0).fit(X_part)
        centers_list.append(km.cluster_centers_)
        center_labels_list.append(np.full(k, label))
        # 记录每个簇包含的原始样本下标（在 X_train_s 中的位置）
        idx_part = np.where(y_train == label)[0]
        for c in range(k):
            clusters.append(idx_part[km.labels_ == c])
    centers = np.vstack(centers_list)
    center_labels = np.concatenate(center_labels_list)
    info["cluster_time"] = time.time() - t0
    info["n_centers"] = len(centers)

    # 步骤 2：第一次训练 SVM（只用 2k 个簇中心）
    t0 = time.time()
    svm1 = SVC(kernel="rbf", C=1).fit(centers, center_labels)
    info["train1_time"] = time.time() - t0

    # 步骤 3：找出是支持向量的簇中心
    support_mask = np.zeros(len(centers), dtype=bool)
    support_mask[svm1.support_] = True
    info["n_support_centers"] = int(support_mask.sum())
    info["n_support_centers_0"] = int(support_mask[center_labels == 0].sum())
    info["n_support_centers_1"] = int(support_mask[center_labels == 1].sum())

    # 步骤 4：取回样本
    t0 = time.time()
    keep_idx = [clusters[i] for i in range(len(centers)) if support_mask[i]]
    n_retrieved = sum(len(c) for c in keep_idx)
    X_keep = X_train_s[np.concatenate(keep_idx)] if keep_idx else np.empty((0, 2))
    y_keep = y_train[np.concatenate(keep_idx)] if keep_idx else np.empty(0)

    rest = ~support_mask          # 其余簇只保留簇中心这 1 个点
    X_rest = centers[rest]
    y_rest = center_labels[rest]

    X_second = np.vstack([X_keep, X_rest])
    y_second = np.concatenate([y_keep, y_rest])
    info["n_retrieved"] = int(n_retrieved)
    info["n_rest_centers"] = int(rest.sum())
    info["n_second_samples"] = len(X_second)

    # 步骤 5：第二次训练 SVM
    svm2 = SVC(kernel="rbf", C=1).fit(X_second, y_second)
    info["train2_time"] = time.time() - t0
    info["total_time"] = time.time() - t_start

    info["svm1"] = svm1
    info["svm2"] = svm2
    info["support_mask"] = support_mask
    info["center_labels"] = center_labels
    info["centers"] = centers
    return info


def print_task3(info, m1, m2):
    print("\n" + "=" * 70)
    print(f"任务 3  K-Means + SVM（k = {info['k']}）")
    print("=" * 70)
    print(f"簇中心总数：{info['n_centers']}")
    print(f"第一次训练后是支持向量的簇中心：{info['n_support_centers']} 个"
          f"（0 类 {info['n_support_centers_0']} 个，"
          f"1 类 {info['n_support_centers_1']} 个）")
    print(f"取回的原始样本：{info['n_retrieved']} 条；"
          f"只留中心的簇：{info['n_rest_centers']} 个")
    print(f"第二次训练一共用了 {info['n_second_samples']} 个样本")
    print(f"时间：聚类 {info['cluster_time']:.2f}s　"
          f"第一次训练 {info['train1_time']:.2f}s　"
          f"取回+第二次训练 {info['train2_time']:.2f}s　"
          f"总时间 {info['total_time']:.2f}s")
    print("-" * 70)
    print_metrics("全部数据直接训练的 SVM", m2)
    print_metrics("第一次训练的 SVM（仅簇中心）", m1)
    print_metrics("第二次训练的 SVM（最终模型）", info["metrics"])


# ---------------------------------------------------------------- 任务 5 画图
def plot_fig1(info, X_train, y_train, scaler):
    """图 1：簇中心和支持向量"""
    rng = np.random.RandomState(0)
    sample = rng.choice(len(X_train), size=3000, replace=False)

    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.scatter(X_train[y_train == 0, 0], X_train[y_train == 0, 1],
               s=4, c="#B0C4DE", alpha=0.5, label="不舒适样本(抽样)")
    ax.scatter(X_train[y_train == 1, 0], X_train[y_train == 1, 1],
               s=4, c="#FFB6C1", alpha=0.5, label="舒适样本(抽样)")

    centers_raw = scaler.inverse_transform(info["centers"])
    labels = info["center_labels"]
    sv = info["support_mask"]
    for lab, color, marker, name in [(0, "tab:blue", "s", "0 类簇中心"),
                                     (1, "tab:red", "^", "1 类簇中心")]:
        sel = labels == lab
        ax.scatter(centers_raw[sel, 0], centers_raw[sel, 1],
                   s=45, c=color, marker=marker, edgecolors="k",
                   linewidths=0.5, label=name, zorder=3)
    # 圈出是支持向量的簇中心
    ax.scatter(centers_raw[sv, 0], centers_raw[sv, 1],
               s=260, facecolors="none", edgecolors="k",
               linewidths=1.6, label="支持向量簇中心", zorder=4)

    ax.set_xlabel("室内温度（℃）")
    ax.set_ylabel("相对湿度（%）")
    ax.set_title(f"图1  簇中心与支持向量（k = {info['k']}，"
                 f"支持向量中心 {info['n_support_centers']}/{info['n_centers']}）")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = os.path.join(FIG_DIR, "fig1_簇中心与支持向量.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"\n图 1 已保存：{path}")


def plot_fig2(svm_full, info, X_test, y_test, scaler, t_full, m_full):
    """图 2：分类区域对比"""
    x_min, x_max = X_test[:, 0].min() - 0.5, X_test[:, 0].max() + 0.5
    y_min, y_max = X_test[:, 1].min() - 1, X_test[:, 1].max() + 1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 400),
                         np.linspace(y_min, y_max, 400))
    grid = scaler.transform(np.c_[xx.ravel(), yy.ravel()])

    rng = np.random.RandomState(1)
    sample = rng.choice(len(X_test), size=1500, replace=False)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    models = [(svm_full, f"全部数据直接训练的 SVM\n训练时间 {t_full:.2f}s，F1 {m_full['f1']:.4f}"),
              (info["svm2"], f"K-Means+SVM 第二次训练（k={info['k']}）\n"
                             f"训练时间 {info['total_time']:.2f}s，"
                             f"F1 {info['metrics']['f1']:.4f}")]
    for ax, (model, title) in zip(axes, models):
        pred = model.predict(grid).reshape(xx.shape)
        ax.contourf(xx, yy, pred, levels=[-0.5, 0.5, 1.5],
                    colors=["#A6CEE3", "#FDBF6F"], alpha=0.55)
        ax.scatter(X_test[sample][y_test[sample] == 0, 0],
                   X_test[sample][y_test[sample] == 0, 1],
                   s=5, c="tab:blue", alpha=0.6, label="不舒适")
        ax.scatter(X_test[sample][y_test[sample] == 1, 0],
                   X_test[sample][y_test[sample] == 1, 1],
                   s=5, c="tab:red", alpha=0.6, label="舒适")
        ax.set_xlabel("室内温度（℃）")
        ax.set_ylabel("相对湿度（%）")
        ax.set_title(title, fontsize=10)
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(alpha=0.3)
    fig.suptitle("图2  分类区域对比（测试集抽样）", fontsize=13)
    fig.tight_layout()
    path = os.path.join(FIG_DIR, "fig2_分类区域对比.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"图 2 已保存：{path}")


def plot_fig3(k_results, t_full, f1_full):
    """图 3：k 对总时间和 F1 的影响"""
    ks = [r["k"] for r in k_results]
    times = [r["total_time"] for r in k_results]
    f1s = [r["metrics"]["f1"] for r in k_results]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    axes[0].plot(ks, times, "o-", color="tab:blue", label="K-Means+SVM")
    axes[0].axhline(t_full, ls="--", color="tab:red",
                    label=f"全部数据直接训练 {t_full:.2f}s")
    axes[0].set_xlabel("k（每类簇数）")
    axes[0].set_ylabel("总时间（秒）")
    axes[0].set_title("k 对总时间的影响")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    axes[1].plot(ks, f1s, "s-", color="tab:green", label="K-Means+SVM")
    axes[1].axhline(f1_full, ls="--", color="tab:red",
                    label=f"全部数据直接训练 F1={f1_full:.4f}")
    axes[1].set_xlabel("k（每类簇数）")
    axes[1].set_ylabel("F1")
    axes[1].set_title("k 对 F1 的影响")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)

    fig.suptitle("图3  参数 k 的影响", fontsize=13)
    fig.tight_layout()
    path = os.path.join(FIG_DIR, "fig3_k的影响.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"图 3 已保存：{path}")


# ---------------------------------------------------------------- 主程序
def main():
    X_train, X_test, y_train, y_test, X_train_s, X_test_s, scaler = load_and_split()

    # 任务 2：对比模型
    svm_full, t_full, m_full = train_full_svm(X_train_s, y_train, X_test_s, y_test)

    # 任务 3：k = 100 的完整过程
    info100 = cluster_svm(X_train_s, y_train, K_MAIN)
    m1 = evaluate(y_test, info100["svm1"].predict(X_test_s))
    m2 = m_full
    info100["metrics"] = evaluate(y_test, info100["svm2"].predict(X_test_s))
    print_task3(info100, m1, m2)

    # 任务 4：k 取不同值
    print("\n" + "=" * 70)
    print("任务 4  k 取不同的值")
    print("=" * 70)
    header = (f"{'k':>5}{'支持向量中心/总中心':>20}"
              f"{'第二次训练样本数':>18}{'总时间(s)':>12}{'F1':>10}")
    print(header)
    print("-" * len(header))
    k_results = []
    for k in K_LIST:
        r = cluster_svm(X_train_s, y_train, k)
        r["metrics"] = evaluate(y_test, r["svm2"].predict(X_test_s))
        k_results.append(r)
        print(f"{k:>5}{r['n_support_centers']:>12}/{r['n_centers']:<7}"
              f"{r['n_second_samples']:>18}{r['total_time']:>12.2f}"
              f"{r['metrics']['f1']:>10.4f}")
    print(f"{'全部数据':>5}{'—':>20}{len(X_train_s):>18}"
          f"{t_full:>12.2f}{m_full['f1']:>10.4f}")

    # 任务 5：画图
    print("\n" + "=" * 70)
    print("任务 5  画图")
    print("=" * 70)
    plot_fig1(info100, X_train, y_train, scaler)
    plot_fig2(svm_full, info100, X_test, y_test, scaler, t_full, m_full)
    plot_fig3(k_results, t_full, m_full["f1"])
    print("\n全部完成。")


if __name__ == "__main__":
    main()
