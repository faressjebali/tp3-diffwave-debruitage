"""Mesure des temps du Wiener TP2 (réaliste et oracle) sur les 20 paires :
5 exécutions, médiane retenue. Vérifie que les sorties et les indicateurs sont
identiques à ceux de resultats_wiener_tp2_v2.zip, puis y remplace temps_calcul.txt
(les autres fichiers du zip sont recopiés tels quels).
Usage : python mesure_temps_wiener.py   (machine au repos)
"""
import io, os, sys, time, glob, zipfile
import numpy as np, pandas as pd, soundfile as sf, librosa
from pesq import pesq
from pystoi import stoi

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ICI)
from wiener_tp2 import separation_ola, wiener_tp2_realiste, xcorr_biased

PROJECT = os.path.abspath(os.path.join(ICI, '..', '..'))
ZIP = os.path.join(PROJECT, 'resultats', 'resultats_wiener_tp2_v2.zip')
FS, P, L, N_REP = 16000, 50, 640, 5
T_BRUIT = round(0.1 * FS)
REP = {'Wiener TP2 réaliste': 'wiener_tp2_realiste',
       'Wiener TP2 oracle': 'wiener_tp2_oracle'}


def charger_16k(chemin):                    # comme run_wiener_tp2.py
    x, _ = librosa.load(chemin, sr=FS)
    tampon = io.BytesIO(); sf.write(tampon, x, FS, format='WAV'); tampon.seek(0)
    return sf.read(tampon)[0]


def si_sdr(ref, est):
    ref = ref - ref.mean(); est = est - est.mean()
    cible = np.dot(est, ref) / np.dot(ref, ref) * ref
    return 10 * np.log10(np.sum(cible ** 2) / np.sum((cible - est) ** 2))


def scores(ref, est):
    n = min(len(ref), len(est)); ref, est = ref[:n], est[:n]
    return [pesq(FS, ref, est, 'wb'), stoi(ref, est, FS, extended=True),
            si_sdr(ref, est)]


names = sorted(os.path.basename(f) for f in
               glob.glob(os.path.join(PROJECT, 'donnees', 'audios', 'noisy', '*.wav')))
clean = {n: charger_16k(os.path.join(PROJECT, 'donnees', 'audios', 'clean', n)) for n in names}
noisy = {n: charger_16k(os.path.join(PROJECT, 'donnees', 'audios', 'noisy', n)) for n in names}
duree = sum(len(noisy[n]) for n in names) / FS

# Mêmes boucles chronométrées que run_wiener_tp2.py, répétées N_REP fois
temps = {m: [] for m in REP}
for _ in range(N_REP):
    t0 = time.perf_counter()
    sr = {}
    for n in names:
        r_v = xcorr_biased(noisy[n][:T_BRUIT], P)
        sr[n] = wiener_tp2_realiste(noisy[n], P, L, r_v)
    temps['Wiener TP2 réaliste'].append(time.perf_counter() - t0)
    t0 = time.perf_counter()
    so = {n: separation_ola(noisy[n], clean[n], P, L) for n in names}
    temps['Wiener TP2 oracle'].append(time.perf_counter() - t0)
sorties = {'Wiener TP2 réaliste': sr, 'Wiener TP2 oracle': so}

# Vérification : sorties et indicateurs identiques à ceux du zip v2
with zipfile.ZipFile(ZIP) as z:
    df = pd.read_csv(io.BytesIO(z.read('metriques_par_fichier.csv')))
    for m, rep in REP.items():
        for n in names:
            ref = sf.read(io.BytesIO(z.read(f'{rep}/{n}')))[0]
            assert np.max(np.abs(ref - sorties[m][n].astype(np.float32))) == 0
            csv = df[(df['méthode'] == m) & (df['fichier'] == n)]
            csv = csv[['PESQ', 'ESTOI', 'SI-SDR (dB)']].values[0]
            assert np.allclose(scores(clean[n], sorties[m][n]), csv, atol=1e-6)
print('Sorties et indicateurs identiques au zip v2 (40 fichiers).')

# Nouveau temps_calcul.txt : section Wiener remplacée, sections reprises gardées
with zipfile.ZipFile(ZIP) as z:
    membres = [(i, z.read(i)) for i in z.infolist()]
ancien = dict((i.filename, d) for i, d in membres)['temps_calcul.txt']
ancien = ancien.decode('utf-8')
entete = ancien.split('\n')[0]
reste = ancien[ancien.index('\n--- repris'):]
txt = entete.replace(' :', f', médiane de {N_REP} exécutions :', 1) + '\n'
for m, t in temps.items():
    med = float(np.median(t))
    txt += (f'  {m} : {med:.2f} s, RTF = {med / duree:.4f}   (exécutions : '
            + ', '.join(f'{v:.2f}' for v in t) + ' s)\n')
txt += f'Durée audio totale : {duree:.1f} s ({len(names)} fichiers)\n' + reste
print(txt)

tmp = ZIP + '.tmp'
with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as z:
    for info, data in membres:
        if info.filename == 'temps_calcul.txt':
            data = txt.encode('utf-8')
        z.writestr(info, data)
    with open(os.path.abspath(__file__), 'rb') as fh:
        z.writestr('code/mesure_temps_wiener.py', fh.read())
os.replace(tmp, ZIP)
print('Zip mis à jour :', ZIP)
