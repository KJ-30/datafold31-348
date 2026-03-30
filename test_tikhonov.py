#!/usr/bin/env python
"""Test script for Tikhonov regularization in DMD."""

import numpy as np
import warnings
warnings.filterwarnings('ignore')

from datafold.pcfold import TSCDataFrame
from datafold.dynfold.dmd import DMDStandard

def test_tikhonov_regularization_stability():
    print('Testing Tikhonov regularization stability...')
    
    np.random.seed(42)
    dim = 10
    n_samples = 50

    ill_conditioned_data = np.random.randn(n_samples, dim)
    ill_conditioned_data[:, 0] = ill_conditioned_data[:, 1] * 1e-10 + ill_conditioned_data[:, 0]
    ill_conditioned_data[:, 2] = ill_conditioned_data[:, 3] * 1e-10 + ill_conditioned_data[:, 2]

    tsc_data = TSCDataFrame.from_array(ill_conditioned_data)

    dmd_no_reg = DMDStandard()
    dmd_no_reg.fit(tsc_data)
    print(f'  Without regularization: eigenvalues shape = {dmd_no_reg.eigenvalues_.shape}')

    dmd_with_reg = DMDStandard(tikhonov_alpha=1e-4)
    dmd_with_reg.fit(tsc_data)
    print(f'  With regularization: eigenvalues shape = {dmd_with_reg.eigenvalues_.shape}')

    reconstruct = dmd_with_reg.reconstruct(tsc_data)
    print(f'  Reconstruction shape: {reconstruct.shape}')
    assert reconstruct.shape == tsc_data.shape, "Reconstruction shape mismatch"
    print('  PASSED')

def test_tikhonov_with_noisy_data():
    print('Testing Tikhonov with noisy data...')
    
    np.random.seed(123)
    n_samples = 100
    dim = 5

    t = np.linspace(0, 4 * np.pi, n_samples)
    clean_data = np.column_stack([
        np.sin(t),
        np.cos(t),
        np.sin(2 * t),
        np.cos(2 * t),
        np.sin(3 * t)
    ])

    noise_level = 0.1
    noisy_data = clean_data + noise_level * np.random.randn(n_samples, dim)
    tsc_noisy = TSCDataFrame.from_array(noisy_data)

    dmd_no_reg = DMDStandard()
    dmd_no_reg.fit(tsc_noisy)

    dmd_with_reg = DMDStandard(tikhonov_alpha=1e-3)
    dmd_with_reg.fit(tsc_noisy)

    score_no_reg = dmd_no_reg.score(tsc_noisy)
    score_with_reg = dmd_with_reg.score(tsc_noisy)

    print(f'  Score without regularization: {score_no_reg:.6f}')
    print(f'  Score with regularization: {score_with_reg:.6f}')
    assert not np.isnan(score_no_reg), "Score should not be NaN"
    assert not np.isnan(score_with_reg), "Score should not be NaN"
    print('  PASSED')

def test_tikhonov_reduced_rank():
    print('Testing Tikhonov with reduced rank...')
    
    np.random.seed(456)
    dim = 20
    n_samples = 100
    rank = 5

    data = np.random.randn(n_samples, dim)
    tsc_data = TSCDataFrame.from_array(data)

    dmd_no_reg = DMDStandard(rank=rank)
    dmd_no_reg.fit(tsc_data)

    dmd_with_reg = DMDStandard(rank=rank, tikhonov_alpha=1e-4)
    dmd_with_reg.fit(tsc_data)

    print(f'  Eigenvalues shape: {dmd_with_reg.eigenvalues_.shape}')
    print(f'  Eigenvectors shape: {dmd_with_reg.eigenvectors_right_.shape}')
    assert len(dmd_with_reg.eigenvalues_) == rank, f"Expected {rank} eigenvalues"
    assert dmd_with_reg.eigenvectors_right_.shape == (dim, rank), "Eigenvectors shape mismatch"

    reconstruct = dmd_with_reg.reconstruct(tsc_data)
    assert isinstance(reconstruct, TSCDataFrame), "Should return TSCDataFrame"
    print('  PASSED')

def test_tikhonov_zero_alpha():
    print('Testing Tikhonov with zero alpha...')
    
    np.random.seed(789)
    n_samples = 100
    dim = 5

    t = np.linspace(0, 4 * np.pi, n_samples)
    data = np.column_stack([np.sin(t), np.cos(t), np.sin(2*t), np.cos(2*t), np.sin(3*t)])
    tsc_data = TSCDataFrame.from_array(data)

    dmd_no_alpha = DMDStandard()
    dmd_no_alpha.fit(tsc_data)

    dmd_zero_alpha = DMDStandard(tikhonov_alpha=0)
    dmd_zero_alpha.fit(tsc_data)

    diff = np.max(np.abs(dmd_no_alpha.eigenvalues_ - dmd_zero_alpha.eigenvalues_))
    print(f'  Max eigenvalue difference: {diff:.2e}')
    assert diff < 1e-10, "Eigenvalues should be identical with alpha=0"
    print('  PASSED')

def test_tikhonov_spectral_vs_matrix_mode():
    print('Testing Tikhonov spectral vs matrix mode...')
    
    np.random.seed(101)
    n_samples = 100
    dim = 5

    t = np.linspace(0, 4 * np.pi, n_samples)
    data = np.column_stack([np.sin(t), np.cos(t), np.sin(2*t), np.cos(2*t), np.sin(3*t)])
    tsc_data = TSCDataFrame.from_array(data)

    dmd_spectral = DMDStandard(sys_mode="spectral", tikhonov_alpha=1e-4)
    dmd_spectral.fit(tsc_data)

    dmd_matrix = DMDStandard(sys_mode="matrix", tikhonov_alpha=1e-4)
    dmd_matrix.fit(tsc_data)

    time_values = np.linspace(0, 5, 20)
    pred_spectral = dmd_spectral.predict(tsc_data.initial_states(), time_values=time_values)
    pred_matrix = dmd_matrix.predict(tsc_data.initial_states(), time_values=time_values)

    diff = np.max(np.abs(pred_spectral.values - pred_matrix.values))
    print(f'  Max prediction difference: {diff:.2e}')
    assert diff < 1e-2, "Predictions should be similar"
    print('  PASSED')

def test_performance_impact():
    print('Testing performance impact...')
    import time
    
    np.random.seed(202)
    n_samples = 500
    dim = 30

    data = np.random.randn(n_samples, dim)
    tsc_data = TSCDataFrame.from_array(data)

    start = time.time()
    dmd_no_reg = DMDStandard()
    dmd_no_reg.fit(tsc_data)
    time_no_reg = time.time() - start

    start = time.time()
    dmd_with_reg = DMDStandard(tikhonov_alpha=1e-4)
    dmd_with_reg.fit(tsc_data)
    time_with_reg = time.time() - start

    overhead = (time_with_reg - time_no_reg) / time_no_reg * 100
    print(f'  Time without regularization: {time_no_reg:.4f}s')
    print(f'  Time with regularization: {time_with_reg:.4f}s')
    print(f'  Overhead: {overhead:.2f}%')
    assert overhead < 15, f"Overhead should be less than 15%, got {overhead:.2f}%"
    print('  PASSED')

if __name__ == '__main__':
    print('=' * 60)
    print('Running Tikhonov Regularization Tests for DMD')
    print('=' * 60)
    
    test_tikhonov_regularization_stability()
    test_tikhonov_with_noisy_data()
    test_tikhonov_reduced_rank()
    test_tikhonov_zero_alpha()
    test_tikhonov_spectral_vs_matrix_mode()
    test_performance_impact()
    
    print('=' * 60)
    print('All tests passed!')
    print('=' * 60)
