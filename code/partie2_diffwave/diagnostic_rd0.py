"""Diagnostic du Wiener TP2 réaliste : part des trames où r_d(0) = r_x(0) - r_v(0) <= 0.

Mêmes données (rééchantillonnage + WAV 16 bits), mêmes réglages et mêmes trames
(signal complété par des zéros, voir wiener_tp2._completer) que run_wiener_tp2.py.
Usage : python diagnostic_rd0.py
"""
import glob, io, os, sys
import numpy as np, soundfile as sf, librosa

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ICI)
from wiener_tp2 import xcorr_biased, _completer

PROJECT = os.path.abspath(os.path.join(ICI, '..', '..'))
FS, P, L = 16000, 50, 640
H, T_BRUIT = L // 2, round(0.1 * FS)

def charger_16k(chemin):
    x, _ = librosa.load(chemin, sr=FS)
    tampon = io.BytesIO(); sf.write(tampon, x, FS, format='WAV'); tampon.seek(0)
    return sf.read(tampon)[0]

parts = {}
for f in sorted(glob.glob(os.path.join(PROJECT, 'donnees', 'audios', 'noisy', '*.wav'))):
    x = charger_16k(f)
    rv0 = xcorr_biased(x[:T_BRUIT], P)[0]          # puissance du bruit estimée (100 ms)
    xc = _completer(x, L)                           # mêmes trames que le filtre
    rx0 = np.array([np.dot(xc[s:s + L], xc[s:s + L]) / L
                    for s in range(0, len(xc) - L + 1, H)])
    parts[os.path.basename(f)] = np.mean(rx0 - rv0 <= 0)
for n, p in parts.items():
    print(f'{n} : {100 * p:5.1f} % des trames avec r_d(0) <= 0')
print(f'Moyenne sur {len(parts)} fichiers : {100 * np.mean(list(parts.values())):.1f} %')
