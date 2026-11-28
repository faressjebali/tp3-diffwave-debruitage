"""Question d : filtre de Wiener du TP2 (P = 50, trames de 40 ms, OLA 50 %) sur les 20 paires VoiceBank-DEMAND.

Variantes : « Wiener TP2 oracle » (r_d sur le signal propre) et « Wiener TP2 réaliste »
(r_d = r_x - r_v, r_v estimé sur les 100 premières ms du signal bruité).
Scores de bruité / CDiffuSE / SGMSE+ repris des zips existants (lus, jamais modifiés).
Sortie : TP3/resultats/resultats_wiener_tp2_v2.zip
(v2 : bords du signal complétés par des zéros).
Usage : python run_wiener_tp2.py   (depuis n'importe quel dossier)
"""
import io, os, sys, time, json, glob, shutil, zipfile, tempfile, platform
import numpy as np, pandas as pd, soundfile as sf, librosa
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import stft
from pesq import pesq
from pystoi import stoi

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ICI)
from wiener_tp2 import separation_ola, wiener_tp2_realiste, xcorr_biased

PROJECT = os.path.abspath(os.path.join(ICI, '..', '..'))
FS = 16000
P = 50                          # ordre du filtre (réglage de référence du TP2)
L = round(40e-3 * FS)           # trames de 40 ms = 640 échantillons
T_BRUIT = round(0.1 * FS)       # 100 premières ms (sans parole) pour estimer r_v
EXEMPLE = 'p232_003.wav'
WORK = os.path.join(tempfile.gettempdir(), 'tp3_wiener_tp2')
OUT = os.path.join(WORK, 'resultats')

def si_sdr(ref, est):
    ref = ref - ref.mean(); est = est - est.mean()
    alpha = np.dot(est, ref) / np.dot(ref, ref)
    cible = alpha * ref
    return 10 * np.log10(np.sum(cible ** 2) / np.sum((cible - est) ** 2))

def scores(ref, est):
    n = min(len(ref), len(est)); ref, est = ref[:n], est[:n]
    return {'PESQ': pesq(FS, ref, est, 'wb'),
            'ESTOI': stoi(ref, est, FS, extended=True),
            'SI-SDR (dB)': si_sdr(ref, est)}

def nom_processeur():
    try:
        import winreg
        k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'HARDWARE\DESCRIPTION\System\CentralProcessor\0')
        return winreg.QueryValueEx(k, 'ProcessorNameString')[0].strip()
    except Exception:
        return platform.processor()

# ---------------------------------------------------------------------------
# 1. Validation du portage : reproduire les gains publiés au TP2 (Q4_ola.m, charger_voix(8))
# ---------------------------------------------------------------------------
TP2 = os.path.join(PROJECT, '..', 'TP2', 'TP2_Matlab', 'Partie4')
lignes_valid = []
if os.path.exists(os.path.join(TP2, 'OSR_us_000_0030_8k.wav')):
    d1, fs8 = sf.read(os.path.join(TP2, 'OSR_us_000_0030_8k.wav'))
    d2, _ = sf.read(os.path.join(TP2, 'OSR_us_000_0010_8k.wav'))
    n = min(len(d1), len(d2), round(8 * fs8)); d1 = d1[:n] - d1[:n].mean(); d2 = d2[:n] - d2[:n].mean()
    d2 = d2 * np.sqrt(np.mean(d1 ** 2) / np.mean(d2 ** 2)); xm = d1 + d2
    for (p, lms, ref) in [(20, 10, 10.60), (20, 20, 10.88), (20, 40, 10.73), (20, 100, 10.31), (50, 40, 12.31)]:
        l = round(lms * 1e-3 * fs8); E = slice(l, n - l)
        dh = separation_ola(xm, d1, p, l)
        g = 10 * np.log10(np.mean(d1[E] ** 2) / np.mean((d1[E] - dh[E]) ** 2))
        lignes_valid.append(f'P = {p:2d}, L = {lms:3d} ms : gain Python {g:.2f} dB | rapport TP2 {ref:.2f} dB')

# Contrôle synthétique de la variante réaliste : sinusoïde + bruit blanc, 100 ms de bruit seul au début
rng = np.random.default_rng(0)
t = np.arange(3 * FS) / FS
s_syn = np.sin(2 * np.pi * 440 * t); s_syn[:T_BRUIT] = 0
v_syn = np.sqrt(0.5) * rng.standard_normal(len(t)); x_syn = s_syn + v_syn
E = slice(L, len(t) - L)
for nom, dh in [('oracle', separation_ola(x_syn, s_syn, P, L)),
                ('réaliste', wiener_tp2_realiste(x_syn, P, L, xcorr_biased(x_syn[:T_BRUIT], P)))]:
    g = 10 * np.log10(np.mean(v_syn[E] ** 2) / np.mean((s_syn[E] - dh[E]) ** 2))
    lignes_valid.append(f'Synthétique (sinus 440 Hz + bruit blanc, sigma_v^2 = 0.5), {nom} : gain {g:.2f} dB')
print('\n'.join(lignes_valid))

# ---------------------------------------------------------------------------
# 2. Données : mêmes 20 paires, rééchantillonnées à 16 kHz comme dans les notebooks
# ---------------------------------------------------------------------------
shutil.rmtree(WORK, ignore_errors=True)
names = sorted(os.path.basename(f) for f in glob.glob(os.path.join(PROJECT, 'donnees', 'audios', 'noisy', '*.wav')))

def charger_16k(chemin):
    # Comme dans les notebooks : librosa.load(sr=16000), écriture en WAV (PCM 16 bits par défaut), relecture
    x, _ = librosa.load(chemin, sr=FS)
    tampon = io.BytesIO(); sf.write(tampon, x, FS, format='WAV'); tampon.seek(0)
    return sf.read(tampon)[0]

clean = {n: charger_16k(os.path.join(PROJECT, 'donnees', 'audios', 'clean', n)) for n in names}
noisy = {n: charger_16k(os.path.join(PROJECT, 'donnees', 'audios', 'noisy', n)) for n in names}
duree_audio = sum(len(noisy[n]) for n in names) / FS

# ---------------------------------------------------------------------------
# 3. Filtrage : les deux variantes, avec mesure du temps
# ---------------------------------------------------------------------------
sorties = {'Wiener TP2 réaliste': {}, 'Wiener TP2 oracle': {}}
dossiers = {'Wiener TP2 réaliste': 'wiener_tp2_realiste', 'Wiener TP2 oracle': 'wiener_tp2_oracle'}
temps = {}
t0 = time.perf_counter()
for n in names:
    r_v = xcorr_biased(noisy[n][:T_BRUIT], P)   # une fois par fichier
    sorties['Wiener TP2 réaliste'][n] = wiener_tp2_realiste(noisy[n], P, L, r_v)
temps['Wiener TP2 réaliste'] = time.perf_counter() - t0
t0 = time.perf_counter()
for n in names:
    sorties['Wiener TP2 oracle'][n] = separation_ola(noisy[n], clean[n], P, L)
temps['Wiener TP2 oracle'] = time.perf_counter() - t0
for meth, rep in dossiers.items():
    os.makedirs(os.path.join(OUT, rep))
    for n in names:
        sf.write(os.path.join(OUT, rep, n), sorties[meth][n], FS, subtype='FLOAT')

# ---------------------------------------------------------------------------
# 4. Indicateurs (mêmes fonctions) + reprise des scores existants dans les zips
# ---------------------------------------------------------------------------
lignes = [{'fichier': n, 'méthode': meth, **scores(clean[n], sorties[meth][n])}
          for n in names for meth in sorties]
df_tp2 = pd.DataFrame(lignes)

def lire_csv(zip_path):
    with zipfile.ZipFile(zip_path) as z:                 # lecture seule
        return pd.read_csv(io.BytesIO(z.read('metriques_par_fichier.csv')))
df_sg = lire_csv(os.path.join(PROJECT, 'resultats', 'resultats_sgmse.zip'))
df_cd = lire_csv(os.path.join(PROJECT, 'resultats', 'resultats_cdiffuse.zip'))
# Contrôle : le « Bruité » est identique dans les deux zips et égal à celui recalculé ici
bruite_ici = pd.DataFrame([{'fichier': n, **scores(clean[n], noisy[n])} for n in names]).set_index('fichier')
for nom_zip, d in [('sgmse', df_sg), ('cdiffuse', df_cd)]:
    b = d[d['méthode'] == 'Bruité'].set_index('fichier')[['PESQ', 'ESTOI', 'SI-SDR (dB)']]
    ecart = (b - bruite_ici.loc[b.index]).abs().max().max()
    print(f'Bruité recalculé vs zip {nom_zip} : écart max {ecart:.2e}')
    assert ecart < 1e-3     # écart résiduel possible : version de librosa (rééchantillonnage) sur Colab

ordre = ['Bruité', 'Wiener TP2 réaliste', 'Wiener TP2 oracle', 'CDiffuSE', 'SGMSE+']
df = pd.concat([df_sg[df_sg['méthode'] == 'Bruité'], df_tp2,
                df_cd[df_cd['méthode'] == 'CDiffuSE'], df_sg[df_sg['méthode'] == 'SGMSE+']])
df.to_csv(os.path.join(OUT, 'metriques_par_fichier.csv'), index=False)
moy = df.groupby('méthode')[['PESQ', 'ESTOI', 'SI-SDR (dB)']].mean().reindex(ordre)
moy.round(2).to_csv(os.path.join(OUT, 'metriques_moyennes.csv'))
print(moy.round(2).to_string())

# Temps de calcul : nouveaux (mesurés ici) + repris des zips
def lire_txt(zip_path):
    with zipfile.ZipFile(zip_path) as z:
        return z.read('temps_calcul.txt').decode('utf-8').replace('\r\n', '\n')
with open(os.path.join(OUT, 'temps_calcul.txt'), 'w', encoding='utf-8') as fh:
    fh.write(f'Wiener TP2 (P = {P}, L = {L} éch. = 40 ms, recouvrement 50 %, Hann, OLA) sur '
             f'{nom_processeur()} (Python, 1 thread) :\n')
    for meth in sorties:
        fh.write(f'  {meth} : {temps[meth]:.2f} s, RTF = {temps[meth]/duree_audio:.4f}\n')
    fh.write(f'Durée audio totale : {duree_audio:.1f} s ({len(names)} fichiers)\n\n')
    fh.write('--- repris de resultats_cdiffuse.zip ---\n' + lire_txt(os.path.join(PROJECT, 'resultats', 'resultats_cdiffuse.zip')))
    fh.write('\n--- repris de resultats_sgmse.zip ---\n' + lire_txt(os.path.join(PROJECT, 'resultats', 'resultats_sgmse.zip')))
with open(os.path.join(OUT, 'validation_portage.txt'), 'w', encoding='utf-8') as fh:
    fh.write('\n'.join(lignes_valid) + '\n')
print(open(os.path.join(OUT, 'temps_calcul.txt'), encoding='utf-8').read())

# ---------------------------------------------------------------------------
# 5. Figures PNG
# ---------------------------------------------------------------------------
FIGS = os.path.join(OUT, 'figs'); os.makedirs(FIGS)
couleurs = {'Bruité': '#9e9e9e', 'Wiener TP2 réaliste': '#e0892f', 'Wiener TP2 oracle': '#f2c27b',
            'CDiffuSE': '#2a8a5a', 'SGMSE+': '#2a6fb5'}
etiquettes = ['Bruité', 'Wiener TP2\nréaliste', 'Wiener TP2\noracle', 'CDiffuSE', 'SGMSE+']
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
for ax, ind in zip(axes, ['PESQ', 'ESTOI', 'SI-SDR (dB)']):
    barres = ax.bar(range(len(ordre)), moy[ind].values, color=[couleurs[m] for m in ordre])
    ax.bar_label(barres, fmt='%.2f', fontsize=8)
    ax.set_xticks(range(len(ordre)), etiquettes, fontsize=8)
    ax.set_title(ind); ax.spines[['top', 'right']].set_visible(False); ax.margins(y=0.15)
fig.suptitle(f'Moyennes sur {len(names)} fichiers VoiceBank-DEMAND (16 kHz)')
fig.tight_layout()
fig.savefig(os.path.join(FIGS, 'wiener_tp2_metriques_moyennes.png'), dpi=200)

def wav_zip(zip_path, membre):
    with zipfile.ZipFile(zip_path) as z:
        x, fs = sf.read(io.BytesIO(z.read(membre)))
    assert fs == FS
    return x
versions = {'Propre': clean[EXEMPLE], 'Bruité': noisy[EXEMPLE],
            'Wiener TP2 réaliste': sorties['Wiener TP2 réaliste'][EXEMPLE],
            'Wiener TP2 oracle': sorties['Wiener TP2 oracle'][EXEMPLE],
            'CDiffuSE': wav_zip(os.path.join(PROJECT, 'resultats', 'resultats_cdiffuse.zip'), f'cdiffuse/{EXEMPLE}'),
            'SGMSE+': wav_zip(os.path.join(PROJECT, 'resultats', 'resultats_sgmse.zip'), f'sgmse/{EXEMPLE}')}
fig, axes = plt.subplots(len(versions), 1, figsize=(9, 12), sharex=True)
for ax, (titre, x) in zip(axes, versions.items()):
    f, tt, X = stft(x, FS, nperseg=512, noverlap=384)
    im = ax.pcolormesh(tt, f / 1000, 20 * np.log10(np.abs(X) + 1e-8), vmin=-100, vmax=-20,
                       shading='auto', cmap='magma')
    ax.set_title(titre, loc='left'); ax.set_ylabel('Fréq. (kHz)')
axes[-1].set_xlabel('Temps (s)')
fig.colorbar(im, ax=axes, label='Amplitude (dB)', shrink=0.5)
fig.savefig(os.path.join(FIGS, 'wiener_tp2_spectrogrammes_p232_003.png'), dpi=200, bbox_inches='tight')

# ---------------------------------------------------------------------------
# 6. Zip final (avec le code utilisé)
# ---------------------------------------------------------------------------
os.makedirs(os.path.join(OUT, 'code'))
for f in ['wiener_tp2.py', 'run_wiener_tp2.py']:
    shutil.copy(os.path.join(ICI, f), os.path.join(OUT, 'code', f))
archive = shutil.make_archive(os.path.join(PROJECT, 'resultats', 'resultats_wiener_tp2_v2'), 'zip', OUT)
print('Zip écrit :', archive)
