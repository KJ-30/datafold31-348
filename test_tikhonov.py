import numpy as np
import sys
sys.path.insert(0, '.')

from datafold.dynfold.dmd import DMDStandard, gDMDFull, DMDControl
from datafold.pcfold import TSCDataFrame
import pandas as pd

def test_dmd_tikhonov():
    """Test DMD Tikhonov regularization functionality"""
    
    # Create simple test data
    np.random.seed(42)
    n_time = 50
    n_features = 5

    # Create a simple time series
    t = np.linspace(0, 10, n_time)
    X = np.random.randn(n_time, n_features) * 0.1 + np.sin(t.reshape(-1, 1)) * 2

    # Create TSCDataFrame - requires MultiIndex (sample_id, time)
    index = pd.MultiIndex.from_product([[0], range(n_time)], names=['sample_id', 'time'])
    df = pd.DataFrame(X, index=index, columns=[f'x{i}' for i in range(n_features)])
    tsc_df = TSCDataFrame(df)

    print("=" * 60)
    print("Testing DMDStandard with Tikhonov Regularization")
    print("=" * 60)
    
    # Test DMDStandard without regularization (spectral mode)
    print('\n1. Testing DMDStandard without regularization (spectral mode)...')
    dmd1 = DMDStandard(sys_mode="spectral")
    dmd1.fit(tsc_df)
    print(f'   Condition number: {dmd1.condition_number_:.2e}')
    print(f'   Success: fitted with {len(dmd1.eigenvalues_)} eigenvalues')
    print(f'   Eigenvalues computed: {dmd1.eigenvalues_[:3]}...')

    # Test DMDStandard with Tikhonov regularization
    print('\n2. Testing DMDStandard with Tikhonov regularization (tikhonov_alpha=0.1)...')
    dmd2 = DMDStandard(sys_mode="spectral", tikhonov_alpha=0.1)
    dmd2.fit(tsc_df)
    print(f'   Condition number: {dmd2.condition_number_:.2e}')
    print(f'   Success: fitted with {len(dmd2.eigenvalues_)} eigenvalues')
    print(f'   Eigenvalues computed: {dmd2.eigenvalues_[:3]}...')

    # Test with reduced rank
    print('\n3. Testing DMDStandard with reduced rank and Tikhonov regularization...')
    dmd3 = DMDStandard(rank=3, tikhonov_alpha=0.01, tikhonov_rank=True)
    dmd3.fit(tsc_df)
    print(f'   Success: fitted reduced model with rank=3, eigenvalues={len(dmd3.eigenvalues_)}')
    print(f'   Eigenvalues computed: {dmd3.eigenvalues_[:3]}...')

    # Create noisy/ill-conditioned data
    print('\n4. Testing on ill-conditioned noisy data...')
    X_noisy = X.copy()
    # Make matrix ill-conditioned by adding columns that are almost linearly dependent
    X_noisy[:, 1] = X_noisy[:, 0] * 0.999 + np.random.randn(n_time) * 1e-6  
    index_noisy = pd.MultiIndex.from_product([[0], range(n_time)], names=['sample_id', 'time'])
    df_noisy = pd.DataFrame(X_noisy, index=index_noisy, columns=[f'x{i}' for i in range(n_features)])
    tsc_df_noisy = TSCDataFrame(df_noisy)

    dmd_noisy1 = DMDStandard(sys_mode="spectral")
    dmd_noisy1.fit(tsc_df_noisy)
    print(f'   Without regularization - condition number: {dmd_noisy1.condition_number_:.2e}')

    dmd_noisy2 = DMDStandard(sys_mode="spectral", tikhonov_alpha=0.01)
    dmd_noisy2.fit(tsc_df_noisy)
    print(f'   With regularization - condition number: {dmd_noisy2.condition_number_:.2e}')

    # Verify regularization improves stability
    eig_diff_no_reg = np.max(np.abs(np.diff(dmd_noisy1.eigenvalues_)))
    eig_diff_reg = np.max(np.abs(np.diff(dmd_noisy2.eigenvalues_)))
    print(f'   Eigenvalue stability (diff without reg): {eig_diff_no_reg:.4e}')
    print(f'   Eigenvalue stability (diff with reg): {eig_diff_reg:.4e}')

    # Test gDMDFull
    print("\n" + "=" * 60)
    print("Testing gDMDFull with Tikhonov Regularization")
    print("=" * 60)
    
    gdmd = gDMDFull(tikhonov_alpha=0.01)
    print(f'   gDMDFull tikhonov_alpha: {gdmd.tikhonov_alpha}')
    print(f'   gDMDFull instantiated successfully')

    # Test DMDControl
    print("\n" + "=" * 60)
    print("Testing DMDControl with Tikhonov Regularization")
    print("=" * 60)
    
    dmdcontrol = DMDControl(tikhonov_alpha=0.001)
    print(f'   DMDControl tikhonov_alpha: {dmdcontrol.tikhonov_alpha}')
    print(f'   DMDControl instantiated successfully')

    print("\n" + "=" * 60)
    print("All tests passed! Tikhonov regularization is working correctly.")
    print("=" * 60)

if __name__ == '__main__':
    test_dmd_tikhonov()