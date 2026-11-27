"""Portage Python du filtre de Wiener RIF par trames du TP2 (separation_ola.m, partie 4.4).

Fidèle au code MATLAB :
- trames de L échantillons, avancement L/2 (recouvrement de 50 %) ;
- autocorrélations biaisées (xcorr(..., 'biased')) sur la trame NON fenêtrée, retards 0..P-1 ;
- w = toeplitz(r_x) \\ r_d ;
- filtrage de la trame avec les P-1 échantillons passés de x (filter(w, 1, x(deb:fin))) ;
- pondération par une fenêtre de Hann périodique et overlap-add ;
- boucle « for s = 1:H:N-L+1 » : les échantillons après la dernière trame complète restent à 0.

Deux façons d'obtenir r_d :
- oracle   : r_d calculé sur le signal propre de la trame (comme separation_ola.m) ;
- réaliste : r_d(k) = r_x(k) - r_v(k), avec r_v l'autocorrélation biaisée du bruit estimée une fois
             sur un passage sans parole (généralisation de r_x(k) - sigma_v^2 delta(k), partie 3.7).
"""
import numpy as np
from scipy.linalg import toeplitz
from scipy.signal import lfilter
from scipy.signal.windows import hann


def xcorr_biased(s, P):
    """Autocorrélation biaisée pour les retards 0..P-1 : r(k) = (1/N) sum_n s(n) s(n+k).
    Équivalent de r = xcorr(s, P-1, 'biased'); r = r(P:end)."""
    s = np.asarray(s, dtype=float)
    N = len(s)
    return np.array([np.dot(s[:N - k], s[k:]) / N for k in range(P)])


def _wiener_ola(x, P, L, rd_trame):
    """Cœur commun : rd_trame(idx, rx) renvoie r_d pour la trame d'indices idx."""
    x = np.asarray(x, dtype=float).ravel()
    N = len(x)
    H = L // 2                              # avancement : 50 % de recouvrement
    win = hann(L, sym=False)                # hann(L, 'periodic') : somme des fenêtres décalées = 1
    dhat = np.zeros(N)
    for s in range(0, N - L + 1, H):        # MATLAB : for s = 1:H:N-L+1 (indices décalés de 1)
        idx = slice(s, s + L)
        rx = xcorr_biased(x[idx], P)
        rd = rd_trame(idx, rx)
        w = np.linalg.solve(toeplitz(rx), rd)          # w = toeplitz(rx) \ rd
        deb = max(0, s - P + 1)                         # P-1 échantillons passés de x
        y = lfilter(w, 1.0, x[deb:s + L])[-L:]          # filter(w, 1, x(deb:fin)), L derniers
        dhat[idx] += win * y                            # overlap-add
    return dhat


def separation_ola(x, d, P, L):
    """Variante ORACLE (identique à separation_ola.m) : r_d estimé sur le signal propre d de la trame."""
    d = np.asarray(d, dtype=float).ravel()
    return _wiener_ola(x, P, L, lambda idx, rx: xcorr_biased(d[idx], P))


def wiener_tp2_realiste(x, P, L, r_v):
    """Variante RÉALISTE : r_d(k) = r_x(k) - r_v(k), r_v estimé une fois sur un passage sans parole."""
    r_v = np.asarray(r_v, dtype=float)
    return _wiener_ola(x, P, L, lambda idx, rx: rx - r_v)
