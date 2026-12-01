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


def test_packet_fits_in_one_slot_probability():
    """README claim: P(a 2000-bit packet does not fit in one slot) is about
    0.6% / 6% / 47% for the deadline users at 17 / 7 / -3 dB mean SNR.
    Rayleigh: |h|^2 ~ Exp(1), so P = 1 - exp(-snr_min / mean_snr)."""
    from ransched.channel import spectral_efficiency
    from ransched.env import CellConfig

    cfg = CellConfig()
    mean_db = np.array([17.0, 7.0, -3.0])
    ch = FadingChannel(mean_db, doppler_hz(cfg.speed_kmh), rng=np.random.default_rng(0))
    n_slots = 100_000
    too_small = np.zeros(3)
    for _ in range(n_slots):
        cap = spectral_efficiency(ch.snr, cfg.max_se) * cfg.bits_per_se
        too_small += cap < cfg.packet_bits
        ch.step()
    measured = too_small / n_slots

    snr_min = 2 ** (cfg.packet_bits / cfg.bits_per_se) - 1          # ~0.32 (-5 dB)
    predicted = 1 - np.exp(-snr_min / 10 ** (mean_db / 10))
    print("measured", measured.round(4), "predicted", predicted.round(4))
    np.testing.assert_allclose(measured, predicted, atol=0.01)
    np.testing.assert_allclose(predicted, [0.006, 0.062, 0.47], atol=0.005)
