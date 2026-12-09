"""CPU unit tests for vectorized 4Pi pattern/phase-field estimation and bounded cross-file prefetch."""
import numpy as np
import pytest
from scipy import ndimage as ndi

from simcode.processing import fourpi_pattern_phase as PP
from simcode.processing.fourpi import _FilePrefetcher


def _ref_refine_k(I3, X, k0, span=0.05, n=21, rounds=2):
    k = np.array(k0, float)
    for rd in range(rounds):
        sp = span / (8 ** rd)
        best = (-1.0, k)
        for dx in np.linspace(-sp, sp, n):
            for dy in np.linspace(-sp, sp, n):
                kk = k + [dx, dy]
                s = float((np.abs(PP.slot_z(I3, X, kk)) ** 2).sum())
                if s > best[0]:
                    best = (s, kk)
        k = best[1]
    return k


def _ref_phase_field(X, Y, W, phi, wgt, tile=12.0, msmooth=1.0, tblk=50, nit=4, H=200, Wd=360):
    tx = np.clip((X / tile).astype(int), 0, int(Wd / tile))
    ty = np.clip((Y / tile).astype(int), 0, int(H / tile))
    nx, ny = int(Wd / tile) + 1, int(H / tile) + 1
    tb = (W // tblk).astype(int)
    nb = tb.max() + 1
    d = np.zeros(nb)
    M = np.zeros((ny, nx))
    z = np.exp(1j * phi) * wgt
    for _ in range(nit):
        r = z * np.exp(-1j * d[tb])
        G = np.zeros((ny, nx), complex)
        np.add.at(G, (ty, tx), r)
        G = ndi.gaussian_filter(G.real, msmooth) + 1j * ndi.gaussian_filter(G.imag, msmooth)
        M = np.angle(G)
        r = z * np.exp(-1j * M[ty, tx])
        B = np.zeros(nb, complex)
        np.add.at(B, tb, r)
        Bs = ndi.gaussian_filter1d(B.real, 1.0) + 1j * ndi.gaussian_filter1d(B.imag, 1.0)
        d = np.angle(Bs)
    return M, d


def test_refine_k_exact_parity():
    rng = np.random.default_rng(42)
    N = 4000
    X = rng.uniform(50.0, 300.0, (N, 2))
    k_true = np.array([3.827, -0.027])
    phi0 = X @ k_true
    I3 = np.clip(600.0 * (1.0 + 0.85 * np.cos(phi0[:, None] - np.array([0.0, 2.094, 4.188])))
                 + rng.normal(0.0, 40.0, (N, 3)), 1.0, None)
    k0 = k_true + np.array([0.007, -0.005])
    k_ref = _ref_refine_k(I3, X, k0, span=0.02, n=21, rounds=2)
    k_fast = PP.refine_k(I3, X, k0, span=0.02, n=21, rounds=2)
    assert np.allclose(k_fast, k_ref, atol=1e-12, rtol=0.0)
    # Empty input returns k0 unchanged
    assert np.allclose(PP.refine_k(I3[:0], X[:0], k0, span=0.02, n=21), k0)


def test_phase_field_bincount_exact_parity():
    rng = np.random.default_rng(7)
    N = 5000
    X = rng.uniform(55.0, 305.0, N)
    Y = rng.uniform(0.0, 200.0, N)
    W = rng.integers(0, 3000, N)
    phi = rng.uniform(-np.pi, np.pi, N)
    wgt = rng.uniform(1.0, 50.0, N)
    M_ref, d_ref = _ref_phase_field(X, Y, W, phi, wgt)
    f, diag = PP.phase_field(X, Y, W, phi, wgt)
    assert np.allclose(diag['M'], M_ref, atol=1e-13)
    assert np.allclose(diag['d'], d_ref, atol=1e-13)
    vals = f(X[:20], Y[:20], W[:20])
    assert vals.shape == (20,) and np.isfinite(vals).all()


def test_file_prefetcher_order_backpressure_close_and_error():
    class _MockReader:
        def __init__(self, n, fail_at=None):
            self.n = n
            self.fail_at = fail_at

        def read(self, a0, a1):
            if self.fail_at is not None and a0 >= self.fail_at:
                raise IOError('simulated disk error')
            return np.arange(a0, a1, dtype=np.int32)[:, None]

    # Exact ordering with bounded queue (max_chunks=2 < 6 chunks)
    pf = _FilePrefetcher(_MockReader(55), nfr=55, chunk=10, max_chunks=2)
    got = list(pf.iter_chunks())
    pf.close()
    assert len(got) == 6
    for cid, (c, a0, arr) in enumerate(got):
        assert c == cid and a0 == cid * 10
        assert np.array_equal(arr[:, 0], np.arange(a0, min(a0 + 10, 55)))

    # Early close does not hang when queue is full
    pf2 = _FilePrefetcher(_MockReader(100), nfr=100, chunk=10, max_chunks=1)
    pf2.close()
    assert not pf2._th.is_alive()

    # Reader exception propagates cleanly
    pf3 = _FilePrefetcher(_MockReader(40, fail_at=20), nfr=40, chunk=10, max_chunks=2)
    with pytest.raises(RuntimeError, match='simulated disk error'):
        list(pf3.iter_chunks())
    pf3.close()
