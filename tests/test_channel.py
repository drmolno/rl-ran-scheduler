import numpy as np
from scipy.special import j0

from ransched.channel import FadingChannel, ar1_coefficient, doppler_hz


def test_doppler_numbers():
    assert abs(doppler_hz(30, 3.5e9) - 97.2) < 0.1
    assert abs(ar1_coefficient(doppler_hz(30)) - j0(2 * np.pi * 97.2e-3)) < 1e-3


def test_ar1_statistics():
    ch = FadingChannel(np.zeros(2000), doppler_hz(30), rng=np.random.default_rng(0))
    hs = []
    for _ in range(200):
        hs.append(ch.h.copy())
        ch.step()
    h = np.array(hs)  # (T, users)
    assert abs(np.mean(np.abs(h) ** 2) - 1.0) < 0.02                       # E|h|^2 = 1
    lag1 = np.mean(h[1:] * np.conj(h[:-1])).real
    assert abs(lag1 - ch.rho) < 0.02                                         # lag-1 corr = rho


def test_cqi_delay():
    ch = FadingChannel(np.zeros(3), doppler_hz(120), cqi_delay=2, rng=np.random.default_rng(1))
    snrs = []
    for _ in range(5):
        snrs.append(ch.snr.copy())
        ch.step()
    snrs.append(ch.snr.copy())
    np.testing.assert_allclose(ch.reported_snr, snrs[-3])
