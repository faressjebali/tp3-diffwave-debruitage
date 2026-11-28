"""Question d : figures du rapport, à partir des zips de résultats (lus, jamais modifiés).

- figures/partie2/sisdr_entree_sortie.png : SI-SDR de sortie en fonction du SI-SDR d'entrée (un point par fichier)
- figures/partie2/spectrogrammes_p232_003.png : grille 3 x 2 des spectrogrammes de p232_003
Usage : python figures_question_d.py   (après run_wiener_tp2.py et les deux notebooks)
"""
import io, os, zipfile
import numpy as np, pandas as pd, soundfile as sf, librosa
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import stft

ICI = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.abspath(os.path.join(ICI, '..', '..'))
FIGS = os.path.join(PROJECT, 'figures', 'partie2'); os.makedirs(FIGS, exist_ok=True)
FS, EXEMPLE = 16000, 'p232_003.wav'
plt.rcParams.update({'font.size': 10, 'axes.titlesize': 10, 'axes.labelsize': 10,
                     'xtick.labelsize': 9.5, 'ytick.labelsize': 9.5, 'legend.fontsize': 9.5})

def lire_zip(nom, membre):
    with zipfile.ZipFile(os.path.join(PROJECT, 'resultats', nom)) as z:        # lecture seule
        return z.read(membre)

# --- 1. Nuage de points SI-SDR ---------------------------------------------------
df = pd.read_csv(io.BytesIO(lire_zip('resultats_wiener_tp2_v2.zip', 'metriques_par_fichier.csv')))
si = df.pivot(index='fichier', columns='méthode', values='SI-SDR (dB)')
methodes = {'Wiener TP2 réaliste': ('#257de0', 'v'), 'Wiener TP2 oracle': ('#f47230', 's'),
            'CDiffuSE': ('#00b894', 'o'), 'SGMSE+': ('#f2a600', 'D')}
fig, ax = plt.subplots(figsize=(5.4, 3.9))
xlim, ylim = (0, 19), (si.min().min() - 2, si.max().max() + 2)
ax.plot(xlim, xlim, color='0.4', lw=1, ls='--', zorder=1)
ax.text(9.5, 8.5, '$y = x$', ha='left', va='top', color='0.3')
ax.set_xticks(range(0, 20, 5))
for m, (c, mk) in methodes.items():
    ax.scatter(si['Bruité'], si[m], s=36, color=c, marker=mk, edgecolors='0.15', linewidths=0.5,
               label=m, zorder=2)
    print(f'{m} : au-dessus de y = x pour {(si[m] > si["Bruité"]).sum()} fichiers sur {len(si)}')
ax.set_xlim(xlim); ax.set_ylim(ylim)
ax.set_xlabel("SI-SDR d'entrée (signal bruité, dB)"); ax.set_ylabel('SI-SDR de sortie (dB)')
ax.grid(color='0.9', lw=0.6); ax.set_axisbelow(True)
ax.spines[['top', 'right']].set_visible(False)
ax.legend(loc='lower right', frameon=False)
fig.tight_layout()
fig.savefig(os.path.join(FIGS, 'sisdr_entree_sortie.png'), dpi=300)

# --- 2. Spectrogrammes de p232_003 (grille 3 x 2, une seule barre de couleur) -------
def charger_16k(chemin):                     # comme dans les notebooks et run_wiener_tp2.py
    x, _ = librosa.load(chemin, sr=FS)
    tampon = io.BytesIO(); sf.write(tampon, x, FS, format='WAV'); tampon.seek(0)
    return sf.read(tampon)[0]

def wav_zip(nom, membre):
    x, fs = sf.read(io.BytesIO(lire_zip(nom, membre))); assert fs == FS
    return x

versions = {'Propre': charger_16k(os.path.join(PROJECT, 'donnees', 'audios', 'clean', EXEMPLE)),
            'Bruité': charger_16k(os.path.join(PROJECT, 'donnees', 'audios', 'noisy', EXEMPLE)),
            'Wiener TP2 réaliste': wav_zip('resultats_wiener_tp2_v2.zip', f'wiener_tp2_realiste/{EXEMPLE}'),
            'Wiener TP2 oracle': wav_zip('resultats_wiener_tp2_v2.zip', f'wiener_tp2_oracle/{EXEMPLE}'),
            'CDiffuSE': wav_zip('resultats_cdiffuse.zip', f'cdiffuse/{EXEMPLE}'),
            'SGMSE+': wav_zip('resultats_sgmse.zip', f'sgmse/{EXEMPLE}')}
fig, axes = plt.subplots(3, 2, figsize=(6.3, 4.5), sharex=True, sharey=True)
for ax, (titre, x) in zip(axes.flat, versions.items()):
    f, tt, X = stft(x, FS, nperseg=512, noverlap=384)
    im = ax.pcolormesh(tt, f / 1000, 20 * np.log10(np.abs(X) + 1e-8), vmin=-100, vmax=-20,
                       shading='auto', cmap='magma', rasterized=True)
    ax.set_title(titre, loc='left')
for ax in axes[:, 0]: ax.set_ylabel('Fréq. (kHz)')
for ax in axes[-1]: ax.set_xlabel('Temps (s)')
fig.tight_layout(rect=(0, 0, 0.88, 1))
cax = fig.add_axes((0.89, 0.12, 0.02, 0.8))
fig.colorbar(im, cax=cax, label='Amplitude (dB)')
fig.savefig(os.path.join(FIGS, 'spectrogrammes_p232_003.png'), dpi=250, bbox_inches='tight')
print('Figures écrites dans', FIGS)
