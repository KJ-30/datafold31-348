#!/usr/bin/env python3
"""
测试脚本：验证DMD算法的Tikhonov正则化实现
"""

import time
import warnings
import numpy as np
import numpy.testing as nptest
import pandas as pd
from scipy.linalg import expm

from datafold.dynfold.dmd import DMDStandard
from datafold.pcfold import TSCDataFrame


def create_ill_conditioned_data(n_samples=200, n_features=50, condition_number=1e12, noise_level=0.01, random_state=42):
    """
    创建病态矩阵测试数据
    """
    rng = np.random.default_rng(random_state)
    
    # 创建一个具有指定条件数的系统矩阵
    U, _ = np.linalg.qr(rng.normal(size=(n_features, n_features)))
    V, _ = np.linalg.qr(rng.normal(size=(n_features, n_features)))
    
    # 创建奇异值，使条件数达到指定值
    singular_values = np.logspace(0, -np.log10(condition_number), n_features)
    S = np.diag(singular_values)
    
    # 系统矩阵
    A = U @ S @ V.T
    
    # 生成时间序列数据
    x0 = rng.normal(size=n_features)
    X_data = np.zeros((n_samples, n_features))
    
    # 使用线性动态系统生成数据
    dt = 0.01
    for i in range(n_samples):
        X_data[i] = x0
        # 添加一些噪声
        x0 = A @ x0 + noise_level * rng.normal(size=n_features)
    
    # 创建TSCDataFrame
    time_values = np.arange(n_samples) * dt
    tsc_df = TSCDataFrame.from_array(
        X_data,
        time_values=time_values,
        feature_names=[f"x{i}" for i in range(n_features)]
    )
    
    return tsc_df, A


def test_tikhonov_regularization_basic():
    """测试Tikhonov正则化基本功能"""
    print("=" * 60)
    print("测试1: Tikhonov正则化基本功能")
    print("=" * 60)
    
    # 创建测试数据
    tsc_df, true_A = create_ill_conditioned_data(
        n_samples=300, 
        n_features=30, 
        condition_number=1e10,
        noise_level=0.01
    )
    
    # 测试无正则化
    print("\n1.1 测试无正则化 (tikhonov_regularization=0.0)...")
    dmd_no_reg = DMDStandard(
        sys_mode="matrix",
        tikhonov_regularization=0.0
    )
    
    try:
        dmd_no_reg.fit(tsc_df)
        print("   ✓ 无正则化拟合成功")
        
        # 检查重构误差
        X_reconstructed = dmd_no_reg.reconstruct(tsc_df)
        reconstruction_error = np.linalg.norm(X_reconstructed.to_numpy() - tsc_df.to_numpy()) / np.linalg.norm(tsc_df.to_numpy())
        print(f"   重构误差: {reconstruction_error:.6f}")
    except Exception as e:
        print(f"   ✗ 无正则化拟合失败: {e}")
    
    # 测试有正则化
    print("\n1.2 测试Tikhonov正则化 (tikhonov_regularization=1e-8)...")
    dmd_reg = DMDStandard(
        sys_mode="matrix",
        tikhonov_regularization=1e-8
    )
    
    try:
        dmd_reg.fit(tsc_df)
        print("   ✓ 正则化拟合成功")
        
        # 检查重构误差
        X_reconstructed = dmd_reg.reconstruct(tsc_df)
        reconstruction_error = np.linalg.norm(X_reconstructed.to_numpy() - tsc_df.to_numpy()) / np.linalg.norm(tsc_df.to_numpy())
        print(f"   重构误差: {reconstruction_error:.6f}")
    except Exception as e:
        print(f"   ✗ 正则化拟合失败: {e}")
    
    # 测试不同正则化参数
    print("\n1.3 测试不同正则化参数...")
    reg_params = [0.0, 1e-12, 1e-10, 1e-8, 1e-6]
    for reg in reg_params:
        dmd = DMDStandard(sys_mode="matrix", tikhonov_regularization=reg)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                dmd.fit(tsc_df)
            X_recon = dmd.reconstruct(tsc_df)
            error = np.linalg.norm(X_recon.to_numpy() - tsc_df.to_numpy()) / np.linalg.norm(tsc_df.to_numpy())
            print(f"   reg={reg:1.0e}: 重构误差={error:.6f}")
        except Exception as e:
            print(f"   reg={reg:1.0e}: 失败 - {e}")
    
    print("\n✓ 基本功能测试完成")


def test_numerical_stability():
    """测试数值稳定性"""
    print("\n" + "=" * 60)
    print("测试2: 数值稳定性测试（含噪声数据）")
    print("=" * 60)
    
    # 创建高噪声数据
    tsc_df, _ = create_ill_conditioned_data(
        n_samples=200,
        n_features=40,
        condition_number=1e12,
        noise_level=0.1  # 高噪声
    )
    
    print("\n2.1 测试高噪声数据下的稳定性...")
    
    # 无正则化
    print("   无正则化:")
    dmd_no_reg = DMDStandard(sys_mode="spectral", tikhonov_regularization=0.0)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            dmd_no_reg.fit(tsc_df)
        eigenvalues_no_reg = dmd_no_reg.eigenvalues_
        print(f"     特征值数量: {len(eigenvalues_no_reg)}")
        print(f"     特征值模范围: [{np.min(np.abs(eigenvalues_no_reg)):.6f}, {np.max(np.abs(eigenvalues_no_reg)):.6f}]")
        
        # 检查是否有发散的特征值（模远大于1）
        divergent = np.sum(np.abs(eigenvalues_no_reg) > 2.0)
        print(f"     发散特征值数量 (|λ|>2): {divergent}")
    except Exception as e:
        print(f"     失败: {e}")
    
    # 有正则化
    print("   有正则化 (1e-10):")
    dmd_reg = DMDStandard(sys_mode="spectral", tikhonov_regularization=1e-10)
    try:
        dmd_reg.fit(tsc_df)
        eigenvalues_reg = dmd_reg.eigenvalues_
        print(f"     特征值数量: {len(eigenvalues_reg)}")
        print(f"     特征值模范围: [{np.min(np.abs(eigenvalues_reg)):.6f}, {np.max(np.abs(eigenvalues_reg)):.6f}]")
        
        # 检查是否有发散的特征值
        divergent = np.sum(np.abs(eigenvalues_reg) > 2.0)
        print(f"     发散特征值数量 (|λ|>2): {divergent}")
    except Exception as e:
        print(f"     失败: {e}")
    
    print("\n✓ 数值稳定性测试完成")


def test_performance_impact():
    """测试性能影响"""
    print("\n" + "=" * 60)
    print("测试3: 性能影响测试")
    print("=" * 60)
    
    # 创建较大规模数据
    tsc_df, _ = create_ill_conditioned_data(
        n_samples=1000,
        n_features=100,
        condition_number=1e8,
        noise_level=0.01
    )
    
    n_runs = 10
    
    # 测试无正则化性能
    print(f"\n3.1 测试无正则化性能 ({n_runs}次运行)...")
    times_no_reg = []
    for i in range(n_runs):
        dmd = DMDStandard(sys_mode="matrix", tikhonov_regularization=0.0)
        start = time.time()
        dmd.fit(tsc_df)
        times_no_reg.append(time.time() - start)
    
    avg_time_no_reg = np.mean(times_no_reg)
    print(f"   平均运行时间: {avg_time_no_reg*1000:.2f} ms")
    
    # 测试有正则化性能
    print(f"\n3.2 测试Tikhonov正则化性能 (reg=1e-8, {n_runs}次运行)...")
    times_reg = []
    for i in range(n_runs):
        dmd = DMDStandard(sys_mode="matrix", tikhonov_regularization=1e-8)
        start = time.time()
        dmd.fit(tsc_df)
        times_reg.append(time.time() - start)
    
    avg_time_reg = np.mean(times_reg)
    print(f"   平均运行时间: {avg_time_reg*1000:.2f} ms")
    
    # 计算性能差异
    overhead_pct = ((avg_time_reg - avg_time_no_reg) / avg_time_no_reg) * 100
    print(f"\n3.3 性能对比:")
    print(f"   无正则化平均时间: {avg_time_no_reg*1000:.2f} ms")
    print(f"   有正则化平均时间: {avg_time_reg*1000:.2f} ms")
    print(f"   性能开销: {overhead_pct:.2f}%")
    
    if overhead_pct <= 15:
        print(f"   ✓ 性能开销在15%以内")
    else:
        print(f"   ✗ 性能开销超过15%")
    
    print("\n✓ 性能影响测试完成")


def test_svd_stability():
    """测试SVD稳定性"""
    print("\n" + "=" * 60)
    print("测试4: SVD稳定性测试")
    print("=" * 60)
    
    # 创建病态数据
    tsc_df, _ = create_ill_conditioned_data(
        n_samples=150,
        n_features=80,
        condition_number=1e14,
        noise_level=0.05
    )
    
    print("\n4.1 测试SVD收敛性...")
    
    # 无正则化
    print("   无正则化:")
    try:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            dmd_no_reg = DMDStandard(sys_mode="spectral", tikhonov_regularization=0.0)
            dmd_no_reg.fit(tsc_df)
            
            # 检查警告
            svd_warnings = [x for x in w if "SVD" in str(x.message) or "converge" in str(x.message).lower()]
            print(f"     SVD相关警告数量: {len(svd_warnings)}")
            print(f"     总警告数量: {len(w)}")
    except Exception as e:
        print(f"     失败: {e}")
    
    # 有正则化
    print("   有正则化 (1e-10):")
    try:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            dmd_reg = DMDStandard(sys_mode="spectral", tikhonov_regularization=1e-10)
            dmd_reg.fit(tsc_df)
            
            # 检查警告
            svd_warnings = [x for x in w if "SVD" in str(x.message) or "converge" in str(x.message).lower()]
            print(f"     SVD相关警告数量: {len(svd_warnings)}")
            print(f"     总警告数量: {len(w)}")
    except Exception as e:
        print(f"     失败: {e}")
    
    print("\n✓ SVD稳定性测试完成")


def test_backward_compatibility():
    """测试向后兼容性"""
    print("\n" + "=" * 60)
    print("测试5: 向后兼容性测试")
    print("=" * 60)
    
    # 创建标准测试数据
    tsc_df, _ = create_ill_conditioned_data(
        n_samples=200,
        n_features=20,
        condition_number=1e6,
        noise_level=0.01
    )
    
    print("\n5.1 测试默认参数行为...")
    
    # 使用默认参数（tikhonov_regularization=0.0）
    dmd_default = DMDStandard()
    dmd_explicit = DMDStandard(tikhonov_regularization=0.0)
    
    dmd_default.fit(tsc_df)
    dmd_explicit.fit(tsc_df)
    
    # 比较结果
    sys_matrix_default = dmd_default.sys_matrix_
    sys_matrix_explicit = dmd_explicit.sys_matrix_
    
    diff = np.linalg.norm(sys_matrix_default - sys_matrix_explicit)
    print(f"   默认参数与显式0正则化的差异: {diff:.2e}")
    
    if diff < 1e-10:
        print("   ✓ 默认参数行为一致")
    else:
        print("   ✗ 默认参数行为不一致")
    
    print("\n✓ 向后兼容性测试完成")


def run_all_tests():
    """运行所有测试"""
    print("\n" + "=" * 60)
    print("DMD Tikhonov正则化实现测试套件")
    print("=" * 60)
    
    test_tikhonov_regularization_basic()
    test_numerical_stability()
    test_performance_impact()
    test_svd_stability()
    test_backward_compatibility()
    
    print("\n" + "=" * 60)
    print("所有测试完成!")
    print("=" * 60)


if __name__ == "__main__":
    run_all_tests()
