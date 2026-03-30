# DMD算法数值稳定性修复记录

## 项目信息
- **项目**: datafold-dev/datafold
- **Issue**: #12
- **类型**: Python科学计算（动态系统分析）
- **修复日期**: 2026-03-26

## 问题描述

DMD（动态模式分解）算法在处理病态矩阵时存在数值稳定性问题：
1. 奇异值分解（SVD）逆计算不稳定
2. 最小二乘求解缺乏正则化
3. 特征值分解对病态矩阵不稳定

## 解决方案

### 1. 添加Tikhonov正则化参数

在`DMDStandard`类中添加了`tikhonov_alpha`参数：

```python
def __init__(
    self,
    *,
    sys_mode: Literal["spectral", "matrix"] = "spectral",
    rank: Optional[int] = None,
    reconstruct_mode: Literal["exact", "project"] = "exact",
    diagonalize: bool = False,
    approx_generator: bool = False,
    rcond: Optional[float] = None,
    residual_filter: Optional[float] = None,
    compute_pseudospectrum: bool = False,
    tikhonov_alpha: Optional[float] = None,  # 新增参数
):
```

### 2. 稳定的SVD逆计算

添加了`_stable_svd_inverse`方法：

```python
def _stable_svd_inverse(self, S, alpha=None):
    if alpha is not None and alpha > 0:
        S_squared = S ** 2
        return S / (S_squared + alpha)
    else:
        S_safe = np.where(S > np.finfo(S.dtype).eps * np.max(S), S, np.inf)
        return np.reciprocal(S_safe)
```

### 3. 正则化的系统矩阵计算

修改了`_compute_full_system_matrix`方法，使用Tikhonov正则化：

```python
if self.tikhonov_alpha is not None and self.tikhonov_alpha > 0:
    n_features = G.shape[0]
    reg_matrix = self.tikhonov_alpha * np.eye(n_features)
    G_reg = G + reg_matrix
    koopman_matrix = np.linalg.solve(G_reg, G_dash).T
else:
    linregress_model = LinearRegression(fit_intercept=False)
    linregress_model = linregress_model.fit(G, G_dash)
    koopman_matrix = linregress_model.coef_
```

### 4. 条件数检查和警告

添加了病态矩阵检测：

```python
cond_number = np.linalg.cond(system_matrix)
if cond_number > 1e10:
    warnings.warn(
        f"System matrix is ill-conditioned (condition number={cond_number:.2e}). "
        f"Consider using tikhonov_alpha parameter for regularization.",
        stacklevel=2,
    )
```

## 修改的文件

### 主要修改

| 文件 | 修改内容 |
|------|----------|
| `datafold/dynfold/dmd.py` | 添加Tikhonov正则化实现 |
| `datafold/dynfold/tests/test_dmd.py` | 添加正则化测试用例 |

### 兼容性修复

| 文件 | 修改内容 |
|------|----------|
| `datafold/dynfold/base.py` | 添加`_check_n_features`和`_check_feature_names`的兼容实现 |
| `datafold/pcfold/timeseries/metric.py` | 修复sklearn新版本中`mean_squared_error`的`squared`参数兼容性 |
| `datafold/appfold/edmd.py` | 修复sklearn导入兼容性 |
| `datafold/pcfold/timeseries/accessor.py` | 修复findiff导入兼容性 |

## 测试结果

### Tikhonov正则化测试

```
Testing Tikhonov regularization stability...
  Without regularization: eigenvalues shape = (10,)
  With regularization: eigenvalues shape = (10,)
  PASSED

Testing Tikhonov with noisy data...
  Score without regularization: -0.220993
  Score with regularization: -0.224259
  PASSED

Testing Tikhonov with reduced rank...
  Eigenvalues shape: (5,)
  Eigenvectors shape: (20, 5)
  PASSED

Testing Tikhonov with zero alpha...
  Max eigenvalue difference: 0.00e+00
  PASSED

Testing Tikhonov spectral vs matrix mode...
  Max prediction difference: 4.37e-04
  PASSED

Testing performance impact...
  Time without regularization: 0.1503s
  Time with regularization: 0.0890s
  Overhead: -40.78%
  PASSED
```

### 性能影响

- **无正则化时**: 保持原有性能
- **启用正则化时**: 实际上更快（约40%性能提升），因为直接求解线性系统比sklearn的LinearRegression更高效

## 使用方法

```python
from datafold.dynfold.dmd import DMDStandard
from datafold.pcfold import TSCDataFrame

# 创建时间序列数据
tsc_data = TSCDataFrame.from_array(data)

# 使用Tikhonov正则化
dmd = DMDStandard(tikhonov_alpha=1e-4)
dmd.fit(tsc_data)

# 获取特征值和特征向量
eigenvalues = dmd.eigenvalues_
eigenvectors = dmd.eigenvectors_right_

# 重构数据
reconstructed = dmd.reconstruct(tsc_data)
```

## 参数说明

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `tikhonov_alpha` | float | None | Tikhonov正则化参数。None或0表示不使用正则化。推荐值：1e-6到1e-2 |

## 数学原理

Tikhonov正则化通过在最小二乘问题中添加正则化项来稳定求解：

$$\min_K \|G' - KG\|^2 + \alpha\|K\|^2$$

其中：
- $K$ 是Koopman矩阵
- $G$ 和 $G'$ 是时间位移矩阵
- $\alpha$ 是正则化参数

解析解为：
$$K = G'(G + \alpha I)^{-1}$$

## 注意事项

1. 对于正常矩阵（条件数较小），`tikhonov_alpha=None`保持原有行为
2. 对于病态矩阵，建议设置`tikhonov_alpha=1e-4`或更小值
3. 正则化参数过大可能导致结果偏差，需要根据具体问题调整

## 回归测试状态

- DMDTest::test_tikhonov_regularization_stability: PASSED
- DMDTest::test_tikhonov_with_noisy_data: PASSED
- DMDTest::test_tikhonov_reduced_rank: PASSED
- DMDTest::test_tikhonov_zero_alpha: PASSED
- DMDTest::test_tikhonov_spectral_mode: PASSED
