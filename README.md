# TP3 TNS (INSAT RT4) – Classification et filtrage bayésien – Étude du modèle DiffWave

Code du TP3 « Classification et filtrage bayésien – Étude du modèle DiffWave » :
- **Partie 1** : égalisation d'un canal vue comme une classification (classifieur bayésien MAP,
  filtre de Wiener, droite à marge maximale et droite à TEB minimal, montée en dimension) ;
- **Partie 2 (question d)** : test d'un modèle de diffusion pré-entraîné pour le **débruitage de la
  parole** (speech enhancement), comparé au filtre de Wiener du TP2.

## Partie 1 : classification bayésienne

`code/partie1_bayes/tp_partie1.py` calcule les motifs, le classifieur MAP et sa frontière, le filtre
de Wiener, la droite à marge maximale et la droite à TEB minimal, étudie l'influence du canal et la
montée en dimension (3D, t-SNE), affiche les résultats et enregistre les figures dans `figures/`
(graine fixe : résultats reproductibles). Chaque argument est une étape du TP :

```
pip install numpy scipy matplotlib scikit-learn
cd code/partie1_bayes
python tp_partie1.py 1 2 3 4 5 6 6b 7 8
```

## Partie 2 (question d) : contenu

| Fichier (`code/partie2_diffwave/`) | Rôle |
|---|---|
| `test_cdiffuse.ipynb` | CDiffuSE (DiffWave conditionné par la parole bruitée) : installation, poids, inférence, PESQ / ESTOI / SI-SDR. Colab (GPU) ou local (CPU). |
| `test_sgmse.ipynb` | SGMSE+ (référence) sur Google Colab (GPU T4). |
| `wiener_tp2.py` | Portage Python du filtre de Wiener RIF par trames du TP2 (`separation_ola.m`) : variantes oracle et réaliste. |
| `run_wiener_tp2.py` | Applique les deux variantes aux 20 paires, calcule les indicateurs, regroupe les résultats des 5 méthodes. |
| `mesure_temps_wiener.py` | Temps du Wiener (réaliste et oracle) : médiane de 5 exécutions ; vérifie que les sorties et indicateurs sont inchangés, puis met à jour `temps_calcul.txt` dans le zip v2. |
| `diagnostic_rd0.py` | Part des trames où r_d(0) ≤ 0 dans la variante réaliste. |
| `figures_question_d.py` | Figures du rapport (nuage SI-SDR entrée/sortie, spectrogrammes). |

## Partie 2 : données et poids (non inclus)

- **Données** : les 20 fichiers les plus longs (locuteurs p232 et p257) du jeu de test de
  VoiceBank-DEMAND, <https://datashare.ed.ac.uk/handle/10283/2791>. Placer les paires dans
  `donnees/audios/clean/` et `donnees/audios/noisy/` (mêmes noms de fichiers) ; les scripts
  rééchantillonnent à 16 kHz.
- **CDiffuSE** : <https://github.com/neillu23/CDiffuSE> (commit `3fb384b`) ; poids *Base*
  téléchargés automatiquement par le notebook depuis le lien Google Drive du README officiel.
- **SGMSE+** : <https://github.com/sp-uhh/sgmse> ; checkpoint VoiceBank-DEMAND téléchargé par le
  notebook depuis Hugging Face (`sp-uhh/speech-enhancement-sgmse`).

## Partie 2 : lancer

1. `test_sgmse.ipynb` sur Colab (GPU) → `resultats_sgmse.zip`, à placer dans `resultats/`.
2. `test_cdiffuse.ipynb` (Colab, ou en local depuis `code/partie2_diffwave/`) → `resultats/resultats_cdiffuse.zip`.
3. En local :
   ```
   pip install numpy scipy pandas soundfile librosa matplotlib pesq pystoi
   cd code/partie2_diffwave
   python run_wiener_tp2.py      # -> resultats/resultats_wiener_tp2_v2.zip
   python mesure_temps_wiener.py # temps (médiane de 5), machine au repos
   python diagnostic_rd0.py
   python figures_question_d.py  # -> figures/partie2/
   ```

## Partie 2 : résultats principaux (moyennes sur les 20 fichiers, 16 kHz)

| Méthode | PESQ | ESTOI | SI-SDR (dB) | RTF | Matériel |
|---|---|---|---|---|---|
| Signal bruité | 2,44 | 0,90 | 9,94 | – | – |
| Wiener TP2 réaliste | 2,02 | 0,81 | 6,80 | 0,013 | CPU |
| Wiener TP2 oracle | 2,88 | 0,93 | 15,66 | 0,019 | CPU |
| CDiffuSE (6 étapes) | 2,80 | 0,88 | 13,14 | 8,49 | CPU i5-1334U |
| SGMSE+ | 3,26 | 0,94 | 19,28 | 4,50 | GPU T4 |

CDiffuSE améliore nettement le signal bruité, surtout à faible RSB, mais reste sous le Wiener oracle ;
SGMSE+ dépasse l'oracle. Le Wiener réaliste échoue sur ce bruit non stationnaire. Les temps CPU et
GPU ne sont pas comparables entre eux ; temps du Wiener : médiane de 5 exécutions.
