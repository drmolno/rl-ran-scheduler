"""Small-scale fading channel and link model for one cell, one resource per TTI.

Model
-----
Each user i has a complex channel gain h_i[t] following a first-order
Gauss-Markov (AR(1)) process:

    h[t+1] = rho * h[t] + sqrt(1 - rho^2) * w[t],   w ~ CN(0, 1)

with rho = J0(2 pi f_D T) (Jakes/Clarke one-step autocorrelation), so that
E|h|^2 = 1 and the lag-1 correlation matches the physical Doppler spectrum.
The instantaneous SNR is

    snr_i[t] = mean_snr_i * |h_i[t]|^2

where mean_snr_i captures path loss (distance from the base station).

Link adaptation
---------------
The base station does not see snr[t]; it sees a CQI report that is `cqi_delay`
slots old. It picks a rate (MCS) from the reported SNR. If the chosen rate is
above what the *actual* channel supports, the transmission fails (block error)
and nothing is delivered. With cqi_delay = 0 every transmission succeeds.
This is a deliberately simple stand-in for 3GPP link adaptation + BLER curves
(no HARQ, no outer-loop back-off).
"""

from __future__ import annotations

from collections import deque

import numpy as np
from scipy.special import j0

SPEED_OF_LIGHT = 3e8


def doppler_hz(speed_kmh: float, carrier_hz: float = 3.5e9) -> float:
    """Maximum Doppler frequency f_D = v f_c / c."""
    return speed_kmh / 3.6 * carrier_hz / SPEED_OF_LIGHT


def ar1_coefficient(f_doppler_hz: float, tti_s: float = 1e-3) -> float:
    """One-step correlation rho = J0(2 pi f_D T) of the Jakes model.

    J0 goes negative beyond its first zero (~ 0.38 / f_D); an AR(1) with
    negative rho would oscillate, which is not physical, so clip at 0
    (i.e. treat very fast fading as i.i.d. per slot).
    """
    return float(max(j0(2 * np.pi * f_doppler_hz * tti_s), 0.0))


def spectral_efficiency(snr: np.ndarray, max_se: float = 5.55) -> np.ndarray:
    """Capped Shannon: log2(1 + snr) [bit/s/Hz], capped at the top MCS.

    5.55 bit/s/Hz is roughly the highest CQI in the 3GPP 64-QAM table.
    The cap matters: real radios have a finite set of modulation orders, so
    beyond ~20 dB more SNR buys nothing. It also caps the incentive of Max C/I
    to always serve the cell-centre user.
    """
    return np.minimum(np.log2(1.0 + snr), max_se)


class FadingChannel:
    """AR(1) Rayleigh fading for N users plus a delayed-CQI report buffer."""

    def __init__(
        self,
        mean_snr_db: np.ndarray,
        f_doppler_hz: float,
        tti_s: float = 1e-3,
        cqi_delay: int = 0,
        rng: np.random.Generator | None = None,
    ):
        self.mean_snr = 10.0 ** (np.asarray(mean_snr_db, dtype=float) / 10.0)
        self.n_users = len(self.mean_snr)
        self.rho = ar1_coefficient(f_doppler_hz, tti_s)
        self.cqi_delay = int(cqi_delay)
        self.rng = rng if rng is not None else np.random.default_rng()
        self.reset()

    def _cn(self, size) -> np.ndarray:
        """Samples of CN(0, 1): real and imaginary parts each N(0, 1/2)."""
        return (self.rng.standard_normal(size) + 1j * self.rng.standard_normal(size)) / np.sqrt(2)

    def reset(self) -> None:
        # Start in the stationary distribution, so no burn-in is needed.
        self.h = self._cn(self.n_users)
        # History of actual SNRs; reported SNR = oldest entry when full.
        self._history: deque[np.ndarray] = deque(maxlen=self.cqi_delay + 1)
        for _ in range(self.cqi_delay + 1):
            self._history.append(self.snr)

    @property
    def snr(self) -> np.ndarray:
        """Actual instantaneous SNR (linear) in the current slot."""
        return self.mean_snr * np.abs(self.h) ** 2

    @property
    def reported_snr(self) -> np.ndarray:
        """SNR as seen by the scheduler: `cqi_delay` slots old."""
        return self._history[0]

    def step(self) -> None:
        """Advance the fading process by one TTI."""
        self.h = self.rho * self.h + np.sqrt(1.0 - self.rho**2) * self._cn(self.n_users)
        self._history.append(self.snr)
