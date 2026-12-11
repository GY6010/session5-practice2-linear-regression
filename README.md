# Linear Regression from Scratch — TDD & PyTest (Session 5, Practice 2)

用**纯 numpy** 手写线性回归，梯度自己推，走一遍 TDD 的 Red → Green → Refactor。

## 目录结构

```
linear-regression-tdd/
├── linear_regression.py
├── tests/
│   └── test_linear_regression.py
├── requirements.txt
└── .github/workflows/test.yml
```

## 数学推导

模型（$\hat y$ 是预测值，$\mathbf{w}$ 是权重向量，$b$ 是偏置）：

$$\hat y = \mathbf{X}\mathbf{w} + b$$

损失用 MSE，除以 $n$ 取平均：

$$L = \frac{1}{n}\sum_{i=1}^{n}\left(\hat y_i - y_i\right)^2$$

对权重求偏导（$\mathbf{X}^\top(\hat{\mathbf{y}}-\mathbf{y})$ 一次算完所有样本的梯度）：

$$\frac{\partial L}{\partial \mathbf{w}} = \frac{2}{n}\mathbf{X}^\top(\hat{\mathbf{y}}-\mathbf{y}),
\qquad
\frac{\partial L}{\partial b} = \frac{2}{n}\sum_{i=1}^{n}(\hat y_i - y_i)$$

更新：

$$\mathbf{w} \leftarrow \mathbf{w} - \eta\frac{\partial L}{\partial \mathbf{w}},
\qquad
b \leftarrow b - \eta\frac{\partial L}{\partial b}$$

> **为什么要乘 $2/n$？** MSE 求导时平方项会掉下来一个 2。这个 2 经常被省略
> （改成 $\frac{1}{2n}$ 定义损失），但只要损失和梯度用的是同一套定义就没问题。
> 这里严格按 $\frac{1}{n}\sum(\cdot)^2$ 定义，所以梯度带 2。

## 代码里填的五个空

```python
y_predicted = np.dot(X, self.weights) + self.bias
dw = (2 / n_samples) * np.dot(X.T, (y_predicted - y))
db = (2 / n_samples) * np.sum(y_predicted - y)
self.weights = self.weights - self.lr * dw
self.bias    = self.bias    - self.lr * db
```

## 实测结果

用老师模板里的数据生成方式（`y = 3x + 2 + N(0, 0.5)`，100 个点，`lr=0.01`，2000 轮）：

| 指标 | 数值 |
|---|---|
| 学到的权重 $w$ | **2.9770**（真值 3.0） |
| 学到的偏置 $b$ | **2.1075**（真值 2.0） |
| 最终 MSE | 0.2016 |
| $R^2$ | **0.9974** |
| 损失下降 | 337.22 → 0.20 |

两个参数都落在测试要求的 $\pm 0.3$ 容差内。

## 五个测试

| 测试 | 检查什么 |
|---|---|
| `test_linear_regression_on_random_data` | 能学回 $w\approx3$、$b\approx2$（老师给的 Red 测试） |
| `test_predict_returns_correct_shape` | `predict()` 返回形状与 `y` 一致（老师给的第二个测试） |
| `test_loss_decreases_monotonically_on_clean_data` | 损失必须单调下降，不能震荡发散 |
| `test_fit_handles_multiple_features` | 3 维特征也能收敛到 `[2, -1.5, 0.5]`、偏置 0.7 |
| `test_fit_does_not_mutate_inputs` | `fit` 不能改调用方的 `X`、`y` |

后三个是我补的：老师的两个测试只验证「单特征、能收敛」，多加一条多特征能提前发现
`np.dot(X.T, ...)` 里维度写反的问题；加一条「不改入参」是因为 `X` 是 float 数组，
如果某次改成原地操作（`X -= ...`）就会静默污染调用方数据。

## 本地运行

```bash
pip install -r requirements.txt
pytest -v
```

```
collected 5 items
tests/test_linear_regression.py::test_linear_regression_on_random_data PASSED
tests/test_linear_regression.py::test_predict_returns_correct_shape PASSED
tests/test_linear_regression.py::test_loss_decreases_monotonically_on_clean_data PASSED
tests/test_linear_regression.py::test_fit_handles_multiple_features PASSED
tests/test_linear_regression.py::test_fit_does_not_mutate_inputs PASSED

5 passed in 0.61s
```

## TDD 三步

1. **Red** — 先写测试，`from linear_regression import MyOwnLinearRegression` 直接 `ModuleNotFoundError`
2. **Green** — 写最小的类让测试过，先不优化结构
3. **Refactor** — 测试绿了之后才动结构；绿了就说明重构没破坏行为

## 参考

- 任务原文：`session-5/practice-pytest-TDD-2.md`
