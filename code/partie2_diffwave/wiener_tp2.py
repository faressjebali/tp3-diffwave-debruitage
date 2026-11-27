"""Portage Python du filtre de Wiener RIF par trames du TP2 (separation_ola.m).
Variante oracle : r_d sur le signal propre. Variante réaliste : r_d = r_x - r_v,
r_v estimé une fois sur un passage sans parole."""
import numpy as np
from scipy.linalg import toeplitz
from scipy.signal import lfilter
from scipy.signal.windows import hann


def xcorr_biased(s, P):
    """Autocorrélation biaisée, retards 0..P-1 : r(k) = (1/N) sum_n s(n) s(n+k).
    Équivalent MATLAB : r = xcorr(s, P-1, 'biased'); r = r(P:end)."""
    s = np.asarray(s, dtype=float)
    N = len(s)
    return np.array([np.dot(s[:N - k], s[k:]) / N for k in range(P)])


def _wiener_ola(x, P, L, rd_trame):
    """Cœur commun : rd_trame(idx, rx) renvoie r_d pour la trame idx."""
    x = np.asarray(x, dtype=float).ravel()
    N = len(x)
    H = L // 2                          # avancement : recouvrement de 50 %
    win = hann(L, sym=False)            # hann(L, 'periodic')
    dhat = np.zeros(N)
    for s in range(0, N - L + 1, H):    # MATLAB : for s = 1:H:N-L+1
        idx = slice(s, s + L)
        rx = xcorr_biased(x[idx], P)
        rd = rd_trame(idx, rx)
        w = np.linalg.solve(toeplitz(rx), rd)      # w = toeplitz(rx) \ rd
        deb = max(0, s - P + 1)                     # P-1 échantillons passés
        y = lfilter(w, 1.0, x[deb:s + L])[-L:]      # filter(w, 1, x(deb:fin))
        dhat[idx] += win * y                        # overlap-add
    return dhat


def separation_ola(x, d, P, L):
    """Variante ORACLE (comme separation_ola.m) : r_d sur le signal propre d."""
    d = np.asarray(d, dtype=float).ravel()
    return _wiener_ola(x, P, L, lambda idx, rx: xcorr_biased(d[idx], P))


def wiener_tp2_realiste(x, P, L, r_v):
    """Variante RÉALISTE : r_d(k) = r_x(k) - r_v(k), r_v estimé hors parole."""
    r_v = np.asarray(r_v, dtype=float)
    return _wiener_ola(x, P, L, lambda idx, rx: rx - r_v)
