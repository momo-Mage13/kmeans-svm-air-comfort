# K-Means + SVM：智能空调舒适度判断

Python 机器学习 实验七。参照 Boley & Cao (SDM 2004) 的 ClusterSVM 思路做简化实现：
先用 K-Means 把 7 万条训练样本压缩成 2k 个簇中心，用簇中心粗训练一次高斯核 SVM，
再根据 `support_` 找出靠近分类线的簇，把这些簇的原始样本取回来，与其余簇中心一起精确训练第二次 SVM。

## 文件说明

| 文件 | 说明 |
|---|---|
| `main.py` | 完整代码（任务 1~5：读取划分标准化、对比模型、K-Means+SVM、k 调参、画图） |
| `data/air_comfort.csv` | 10 万条模拟反馈数据（temperature、humidity、comfort） |
| `figures/fig1_簇中心与支持向量.png` | 图1：k=100 的 200 个簇中心，圈出是支持向量的中心 |
| `figures/fig2_分类区域对比.png` | 图2：全部数据训练 vs K-Means+SVM 的分类区域 |
| `figures/fig3_k的影响.png` | 图3：k 对总时间、F1 的影响 |
| `思考题答案.txt` | 三道思考题的简答 |

## 运行

```bash
pip install numpy pandas matplotlib scikit-learn
python main.py
```

## 主要结果（本机）

| 模型 | 训练样本数 | 训练时间 | 准确率 | F1 |
|---|---|---|---|---|
| 全部数据直接训练 | 70000 | 11.78 s | 0.9622 | 0.9544 |
| K-Means+SVM（k=100） | 26795 | 5.24 s | 0.9621 | 0.9542 |
| 仅簇中心（第一次训练） | 200 | <0.01 s | 0.9016 | 0.8937 |

k=100 时只用约 38% 的样本、不到一半的时间，F1 与全量训练几乎一致。
