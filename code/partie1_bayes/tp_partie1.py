# -*- coding: utf-8 -*-
"""
TP Classification et filtrage bayésien - PARTIE 1
Égalisation d'un canal vue comme un problème de classification.
Modèle (notations du cours) :  x(n) = CC . D_M(n) + v(n)
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")          # pas d'affichage écran : on enregistre les figures
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter


# Affichage à la française (virgule décimale) : n'intervient pas dans les calculs
def fr(x, spec="g"):
    """Nombre avec la virgule décimale : fr(0.05) -> '0,05'."""
    return format(x, spec).replace(".", ",")


def fr_liste(v):
    """Liste de nombres : fr_liste([1.0, 0.5]) -> '[1 ; 0,5]'."""
    return "[" + " ; ".join(fr(float(x)) for x in v) + "]"


class FormateurVirgule(ScalarFormatter):
    """Graduations des axes linéaires avec la virgule décimale."""
    def __call__(self, x, pos=None):
        return super().__call__(x, pos).replace(".", ",")

# =====================================================================
#  PARAMÈTRES (à modifier ici uniquement)
# =====================================================================
c = np.array([1.0, 0.5])       # coefficients du canal c(0), c(1), ..., c(M-1)
P = 2                          # longueur du vecteur régresseur x(n)
N = 1000                       # nombre d'échantillons à traiter
sigma_v2 = 0.05                # variance du bruit blanc gaussien v(n)
graine = 0                     # graine aléatoire (résultats reproductibles)
N_teb = 20000                  # nb d'échantillons pour comparer les TEB (étapes 6-7)

# Grandeurs déduites
M = len(c)                     # longueur du canal (déduite de c)
L = P + M - 1                  # longueur de D_M(n) = [d(n) ... d(n-P-M+2)]
DOSSIER_FIG = "figures"
os.makedirs(DOSSIER_FIG, exist_ok=True)
rng = np.random.default_rng(graine)


def sauver(fig, nom):
    """Enregistre une figure dans figures/ et la ferme."""
    chemin = os.path.join(DOSSIER_FIG, nom)
    for ax in fig.axes:                     # graduations : virgule décimale
        for axe in (ax.xaxis, ax.yaxis, getattr(ax, "zaxis", None)):
            if axe is not None and type(axe.get_major_formatter()) is ScalarFormatter:
                axe.set_major_formatter(FormateurVirgule())
    fig.savefig(chemin, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  figure enregistrée :", chemin)


import itertools


def legende_commune(fig, h, l):
    """Légende unique sous la figure ; on grossit seulement les petits points
    (nuages bruités, frontière) sans toucher aux marqueurs des motifs."""
    leg = fig.legend(h, l, loc="lower center", ncol=len(l), fontsize=9)
    poignees = getattr(leg, "legend_handles", None) or leg.legendHandles
    for hh, ll in zip(poignees, l):
        if "bruit" in ll or "partial" in ll:
            hh.set_sizes([30])


# =====================================================================
#  ÉTAPE 1 : matrice CC et motifs non bruités x_i+ et x_i-
# =====================================================================
def matrice_CC(c, P):
    """Matrice de convolution CC de taille P x (P+M-1).
    Ligne k : [0 ... 0  c(0) c(1) ... c(M-1)  0 ... 0], décalée de k."""
    M = len(c)
    CC = np.zeros((P, P + M - 1))
    for k in range(P):
        CC[k, k:k + M] = c
    return CC


def motifs(CC):
    """Énumère tous les D_M possibles (2^L vecteurs de +-1) et renvoie
    D+ , D- (d(n)=+1 / -1) et les motifs x_i+ = CC.D_i+ , x_i- = CC.D_i-."""
    L = CC.shape[1]
    tous_D = np.array(list(itertools.product([1, -1], repeat=L)))  # (2^L, L)
    D_plus = tous_D[tous_D[:, 0] == 1]      # d(n) = +1 (1re composante)
    D_moins = tous_D[tous_D[:, 0] == -1]    # d(n) = -1
    X_plus = D_plus @ CC.T                  # chaque ligne = un motif x_i+
    X_moins = D_moins @ CC.T                # chaque ligne = un motif x_i-
    return D_plus, D_moins, X_plus, X_moins


def trace_motifs(ax, X_plus, X_moins):
    """Affiche E+ en '+' (rouge) et E- en 'o' (bleu) dans le plan (x(n), x(n-1))."""
    ax.scatter(X_plus[:, 0], X_plus[:, 1], marker="+", s=150, c="red",
               linewidths=2, label=r"$x_i^+$ ($d(n)=+1$, $\mathcal{E}^+$)", zorder=3)
    ax.scatter(X_moins[:, 0], X_moins[:, 1], marker="o", s=90, facecolors="none",
               edgecolors="blue", linewidths=2,
               label=r"$x_i^-$ ($d(n)=-1$, $\mathcal{E}^-$)", zorder=3)
    ax.axhline(0, color="gray", lw=0.8)
    ax.axvline(0, color="gray", lw=0.8)
    ax.set_xlabel("$x(n)$")
    ax.set_ylabel("$x(n-1)$")
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)


def etape1():
    CC = matrice_CC(c, P)
    D_plus, D_moins, X_plus, X_moins = motifs(CC)
    print("CC =\n", CC)
    print("\n  D_i+        ->  x_i+ = CC.D_i+")
    for D, x in zip(D_plus, X_plus):
        print(f"  {D}  ->  {x}")
    print("\n  D_i-        ->  x_i- = CC.D_i-")
    for D, x in zip(D_moins, X_moins):
        print(f"  {D}  ->  {x}")
    if P == 2:
        fig, ax = plt.subplots(figsize=(6, 6))
        trace_motifs(ax, X_plus, X_moins)
        ax.set_title(f"Motifs non bruités, c = {fr_liste(c)}")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=9)
        sauver(fig, "q1_motifs.png")
    else:
        print("  (affichage 2D seulement pour P = 2 ; voir étape 8 pour P > 2)")


# =====================================================================
#  ÉTAPE 2 : observations bruitées x(n) = CC.D_M(n) + v(n)
# =====================================================================
liste_sigma_v2 = [0.01, 0.05, 0.2, 0.5]   # variances de bruit testées


def generer(CC, N, sigma_v2, rng):
    """Génère N vecteurs régresseurs bruités.
    d(n) i.i.d. dans {+1,-1}, v(n) bruit blanc N(0, sigma_v2).
    Renvoie X (N x P), D (N x L) et d (N,) = vrais symboles d(n)."""
    P, L = CC.shape
    d_seq = rng.choice([1, -1], size=N + L - 1)          # suite de symboles
    v_seq = np.sqrt(sigma_v2) * rng.standard_normal(N + P - 1)  # suite de bruit
    # D_M(n) = [d(n), d(n-1), ..., d(n-L+1)]  (ligne n de D)
    t = np.arange(L - 1, N + L - 1)
    D = d_seq[t[:, None] - np.arange(L)]
    # v(n) = [v(n), ..., v(n-P+1)] : le bruit est partagé entre régresseurs
    # successifs, exactement comme pour le vrai signal scalaire x(n)
    t = np.arange(P - 1, N + P - 1)
    V = v_seq[t[:, None] - np.arange(P)]
    X = D @ CC.T + V
    return X, D, D[:, 0]


def trace_bruit(ax, X, d):
    """Points bruités en '.' : orange si d(n)=+1, cyan si d(n)=-1."""
    ax.scatter(X[d == 1, 0], X[d == 1, 1], marker=".", s=8, c="orange",
               alpha=0.6, label="x(n) bruité, d(n)=+1")
    ax.scatter(X[d == -1, 0], X[d == -1, 1], marker=".", s=8, c="c",
               alpha=0.6, label="x(n) bruité, d(n)=-1")


def etape2():
    CC = matrice_CC(c, P)
    _, _, X_plus, X_moins = motifs(CC)
    if P != 2:
        print("  (affichage 2D seulement pour P = 2)")
        return
    fig, axes = plt.subplots(2, 2, figsize=(11, 11))
    for ax, s2 in zip(axes.ravel(), liste_sigma_v2):
        X, _, d = generer(CC, N, s2, rng)
        trace_bruit(ax, X, d)
        trace_motifs(ax, X_plus, X_moins)
        ax.set_title(rf"$\sigma_v^2$ = {fr(s2)}  ($\sigma_v$ = {fr(np.sqrt(s2), '.2f')})")
        ax.set_xlim(-3.2, 3.2); ax.set_ylim(-3.2, 3.2)
        # Fraction de points du « mauvais côté » de la bande séparatrice x(n)=0
        print(f"  sigma_v^2 = {s2:<5}: points de signe(x(n)) != d(n) : "
              f"{np.mean(np.sign(X[:, 0]) != d) * 100:.1f} %")
    h, l = axes[0, 0].get_legend_handles_labels()
    legende_commune(fig, h, l)
    fig.suptitle(f"Observations bruitées (N = {N}), c = {fr_liste(c)}")
    sauver(fig, "q2_bruit.png")


# =====================================================================
#  ÉTAPE 3 : probabilités P+(n), P-(n), décision MAP et TEB
# =====================================================================
def probas(X, X_plus, X_moins, sigma_v2):
    """P+(n) = (1/C) sum_i exp(-||x(n) - x_i+||^2 / (2 sigma_v^2))
       P-(n) = (1/C) sum_i exp(-||x(n) - x_i-||^2 / (2 sigma_v^2))
       C     = somme des deux sommes (pour que P+ + P- = 1).   (cours p.7-8)"""
    # Distances au carré de chaque x(n) à chaque motif : (N, nb_motifs)
    dist_plus = ((X[:, None, :] - X_plus[None, :, :]) ** 2).sum(axis=2)
    dist_moins = ((X[:, None, :] - X_moins[None, :, :]) ** 2).sum(axis=2)
    a_plus = -dist_plus / (2 * sigma_v2)      # exposants
    a_moins = -dist_moins / (2 * sigma_v2)
    # Stabilité numérique : on retire l'exposant max de chaque ligne
    # (sinon exp(-grand) = 0 pour les deux classes -> 0/0). Ce facteur
    # commun disparaît dans la division par C.
    m = np.maximum(a_plus.max(axis=1), a_moins.max(axis=1))[:, None]
    S_plus = np.exp(a_plus - m).sum(axis=1)
    S_moins = np.exp(a_moins - m).sum(axis=1)
    C = S_plus + S_moins
    return S_plus / C, S_moins / C


def decision_MAP(P_plus, P_moins):
    """d_MAP(n) = +1 si P+(n) > P-(n), -1 sinon."""
    return np.where(P_plus > P_moins, 1, -1)


def TEB(d_chap, d):
    """TEB = nombre d'erreurs / N."""
    return np.mean(d_chap != d)


def etape3():
    CC = matrice_CC(c, P)
    _, _, X_plus, X_moins = motifs(CC)
    print(f"  {'sigma_v^2':>9} | {'TEB MAP':>8} | {'TEB signe(x(n))':>15}")
    resultats = {}
    for s2 in liste_sigma_v2:
        X, _, d = generer(CC, N, s2, rng)
        Pp, Pm = probas(X, X_plus, X_moins, s2)
        d_map = decision_MAP(Pp, Pm)
        resultats[s2] = (X, d, Pp, d_map)
        print(f"  {s2:>9} | {TEB(d_map, d) * 100:7.2f}% | "
              f"{TEB(np.where(X[:, 0] > 0, 1, -1), d) * 100:14.2f}%")
    # Exemple de valeurs pour quelques échantillons
    X, d, Pp, d_map = resultats[0.2]
    print("\n  Exemples (sigma_v^2 = 0.2) :")
    for n in range(5):
        print(f"   x(n) = ({X[n,0]:+.2f}, {X[n,1]:+.2f})  P+ = {Pp[n]:.3f}  "
              f"P- = {1-Pp[n]:.3f}  d_MAP = {d_map[n]:+d}  d = {d[n]:+d}")
    if P != 2:
        return
    # Figure : points colorés par P+(n), erreurs MAP entourées en noir
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    for ax, s2 in zip(axes, [0.2, 0.5]):
        X, d, Pp, d_map = resultats[s2]
        sc = ax.scatter(X[:, 0], X[:, 1], c=Pp, cmap="coolwarm", s=10, vmin=0, vmax=1)
        err = d_map != d
        ax.scatter(X[err, 0], X[err, 1], s=60, facecolors="none", edgecolors="k",
                   linewidths=1, label=f"erreurs MAP ({err.sum()})")
        trace_motifs(ax, X_plus, X_moins)
        ax.set_xlim(-3.2, 3.2); ax.set_ylim(-3.2, 3.2)
        ax.set_title(rf"$\sigma_v^2$ = {fr(s2)} : TEB MAP = {fr(TEB(d_map, d)*100, '.1f')} %")
        ax.legend(loc="upper left", fontsize=8)
    fig.colorbar(sc, ax=axes, label="$P_+(n)$", shrink=0.8)
    sauver(fig, "q3_probas_MAP.png")


# =====================================================================
#  ÉTAPE 4 : frontière de décision bayésienne  dE = {x | P+(x) = P-(x)}
# =====================================================================
pas_grille = 0.01        # pas de discrétisation de l'espace de x(n)
epsilon = 0.02           # tolérance : on garde les x tels que |P+ - P-| < epsilon


def grille(X_plus, X_moins, marge=1.5, pas=pas_grille):
    """Grille 2D couvrant les motifs des deux classes (+ une marge)."""
    tous = np.vstack([X_plus, X_moins])
    u = np.arange(tous[:, 0].min() - marge, tous[:, 0].max() + marge, pas)
    w = np.arange(tous[:, 1].min() - marge, tous[:, 1].max() + marge, pas)
    G1, G2 = np.meshgrid(u, w)
    return G1, G2, np.column_stack([G1.ravel(), G2.ravel()])


def frontiere_bayes(X_plus, X_moins, sigma_v2, eps=epsilon):
    """Renvoie les points de la grille tels que |P+(x) - P-(x)| < eps."""
    _, _, Xg = grille(X_plus, X_moins)
    Pp, Pm = probas(Xg, X_plus, X_moins, sigma_v2)
    return Xg[np.abs(Pp - Pm) < eps]


def etape4():
    CC = matrice_CC(c, P)
    _, _, X_plus, X_moins = motifs(CC)
    if P != 2:
        print("  (frontière affichée seulement pour P = 2)")
        return
    fig, axes = plt.subplots(2, 2, figsize=(11, 11))
    for ax, s2 in zip(axes.ravel(), liste_sigma_v2):
        X, _, d = generer(CC, N, s2, rng)
        F = frontiere_bayes(X_plus, X_moins, s2)
        print(f"  sigma_v^2 = {s2:<5}: {len(F)} points de grille sur la frontière")
        trace_bruit(ax, X, d)
        trace_motifs(ax, X_plus, X_moins)
        ax.scatter(F[:, 0], F[:, 1], s=1, c="k", label=r"$\partial E$ bayésienne")
        ax.set_xlim(-3.2, 3.2); ax.set_ylim(-3.2, 3.2)
        ax.set_title(rf"$\sigma_v^2$ = {fr(s2)}")
    h, l = axes[0, 0].get_legend_handles_labels()
    legende_commune(fig, h, l)
    fig.suptitle(rf"Frontière bayésienne $|P_+ - P_-| < \epsilon$ "
                 rf"(pas = {fr(pas_grille)}, $\epsilon$ = {fr(epsilon)})")
    sauver(fig, "q4_frontiere_bayes.png")

    # Influence du réglage de epsilon (sigma_v^2 = 0.2)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, eps in zip(axes, [0.002, 0.02, 0.2]):
        F = frontiere_bayes(X_plus, X_moins, 0.2, eps)
        trace_motifs(ax, X_plus, X_moins)
        ax.scatter(F[:, 0], F[:, 1], s=1, c="k")
        ax.set_xlim(-3.2, 3.2); ax.set_ylim(-3.2, 3.2)
        ax.set_title(rf"$\sigma_v^2$ = 0,2, $\epsilon$ = {fr(eps)} : {len(F)} points")
    sauver(fig, "q4_influence_epsilon.png")


# =====================================================================
#  ÉTAPE 5 : filtre de Wiener g_opt (= w_opt) et hyperplan {x | g_opt^T x = 0}
# =====================================================================
def wiener(CC, sigma_v2):
    """g_opt = R_x^{-1} r_dx   (cours p.1-2)
    R_x  = CC.R_d.CC^T + sigma_v^2 I_P   avec R_d = I_L (d i.i.d., E[d^2]=1)
    r_dx = E[d(n) x(n)] = CC.E[D_M(n) d(n)] = CC.[1,0,...,0]^T
         = 1re colonne de CC = [c(0), 0, ..., 0]^T"""
    P = CC.shape[0]
    R_x = CC @ CC.T + sigma_v2 * np.eye(P)
    r_dx = CC[:, 0]
    return np.linalg.solve(R_x, r_dx)


def decision_lineaire(X, g):
    """d(n) = signe(g^T x(n)) : +1 d'un côté de l'hyperplan, -1 de l'autre."""
    return np.where(X @ g > 0, 1, -1)


def trace_droite(ax, g, style, label, lim=3.2):
    """Trace la droite g1.x1 + g2.x2 = 0 dans le plan (x(n), x(n-1))."""
    if abs(g[1]) > 1e-12:
        u = np.array([-lim, lim])
        ax.plot(u, -g[0] / g[1] * u, style, lw=2, label=label)
    else:                                   # droite verticale x1 = 0
        ax.axvline(0, ls=style[1:] or "-", color=style[0], lw=2, label=label)


def etape5():
    CC = matrice_CC(c, P)
    _, _, X_plus, X_moins = motifs(CC)
    print(f"  {'sigma_v^2':>9} | {'g_opt':>18} | {'pente':>6} | {'TEB Wiener':>10} | {'TEB MAP':>8}")
    donnees = {}
    for s2 in liste_sigma_v2:
        g = wiener(CC, s2)
        X, _, d = generer(CC, N, s2, rng)
        teb_w = TEB(decision_lineaire(X, g), d)
        teb_b = TEB(decision_MAP(*probas(X, X_plus, X_moins, s2)), d)
        donnees[s2] = (g, X, d, teb_w, teb_b)
        pente = -g[0] / g[1] if P == 2 else np.nan
        print(f"  {s2:>9} | {np.array2string(g, precision=3):>18} | {pente:6.2f} | "
              f"{teb_w*100:9.2f}% | {teb_b*100:7.2f}%")
    if P != 2:
        return
    fig, axes = plt.subplots(2, 2, figsize=(11, 11))
    for ax, s2 in zip(axes.ravel(), liste_sigma_v2):
        g, X, d, teb_w, teb_b = donnees[s2]
        trace_bruit(ax, X, d)
        trace_motifs(ax, X_plus, X_moins)
        F = frontiere_bayes(X_plus, X_moins, s2)
        ax.scatter(F[:, 0], F[:, 1], s=1, c="k", label=r"$\partial E$ bayésienne")
        trace_droite(ax, g, "g-", r"Wiener $g_{opt}^T x = 0$")
        ax.set_xlim(-3.2, 3.2); ax.set_ylim(-3.2, 3.2)
        ax.set_title(rf"$\sigma_v^2$ = {fr(s2)} : TEB Wiener {fr(teb_w*100, '.1f')} %, "
                     rf"MAP {fr(teb_b*100, '.1f')} %", fontsize=10)
    h, l = axes[0, 0].get_legend_handles_labels()
    legende_commune(fig, h, l)
    fig.suptitle(f"Hyperplan de Wiener vs frontière bayésienne, c = {fr_liste(c)}")
    sauver(fig, "q5_wiener_vs_bayes.png")


# =====================================================================
#  ÉTAPE 6 : droite à MARGE MAXIMALE (meilleure que Wiener)
#  Idée : éloigner au maximum la droite du motif le plus proche.
#     marge(g) = min_i  d_i . g^T x_i   avec ||g|| = 1
#  (d_i = +1 pour x_i+, -1 pour x_i- : marge < 0 si un motif est mal placé)
#  La droite passe par l'origine car E- = -E+ (symétrie).
# =====================================================================
from scipy.optimize import minimize


def marge(g, X_plus, X_moins):
    """Distance (signée) du motif le plus proche à l'hyperplan g^T x = 0."""
    g = g / np.linalg.norm(g)
    return min((X_plus @ g).min(), (-X_moins @ g).min())


def marge_max(X_plus, X_moins, nb_angles=36000):
    """Cherche g (||g|| = 1) qui maximise la marge.
    P = 2 : balayage de l'angle theta, g = [cos theta, sin theta].
    P > 2 : directions aléatoires sur la sphère, puis affinage local."""
    P = X_plus.shape[1]
    if P == 2:
        theta = np.linspace(0, 2 * np.pi, nb_angles, endpoint=False)
        G = np.column_stack([np.cos(theta), np.sin(theta)])
    else:
        G = rng.standard_normal((50000, P))
        G /= np.linalg.norm(G, axis=1, keepdims=True)
    # marge de chaque direction candidate (vectorisé)
    m = np.minimum((X_plus @ G.T).min(axis=0), (-X_moins @ G.T).min(axis=0))
    g = G[m.argmax()]
    if P > 2:   # affinage (fonction non dérivable -> Nelder-Mead)
        g = minimize(lambda h: -marge(h, X_plus, X_moins), g, method="Nelder-Mead",
                     options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 20000}).x
        g /= np.linalg.norm(g)
    return g, marge(g, X_plus, X_moins)


def etape6():
    CC = matrice_CC(c, P)
    _, _, X_plus, X_moins = motifs(CC)
    g_mm, m_mm = marge_max(X_plus, X_moins)
    print(f"  Droite à marge max : g = {np.array2string(g_mm, precision=4)}, "
          f"marge m* = {m_mm:.4f}")
    # Vecteurs de support = motifs situés à la distance m* de la droite
    sv = [x for x in X_plus if abs(x @ g_mm - m_mm) < 1e-3] + \
         [x for x in X_moins if abs(-x @ g_mm - m_mm) < 1e-3]
    print("  Vecteurs de support :", [tuple(np.round(x, 2)) for x in sv])

    # Mesure de séparabilité : m* (et m*/sigma_v, la marge en « nombre d'écarts-types »)
    print(f"\n  {'sigma_v^2':>9} | {'marge Wiener':>12} | {'m*/sigma_v':>10} | "
          f"{'TEB Wiener':>10} | {'TEB marge max':>13} | {'TEB MAP':>8}   (N = {N_teb})")
    res = {}
    for s2 in liste_sigma_v2:
        g_w = wiener(CC, s2)
        X, _, d = generer(CC, N_teb, s2, rng)
        t_w = TEB(decision_lineaire(X, g_w), d)
        t_m = TEB(decision_lineaire(X, g_mm), d)
        t_b = TEB(decision_MAP(*probas(X, X_plus, X_moins, s2)), d)
        res[s2] = (g_w, X[:N], d[:N], t_w, t_m, t_b)
        print(f"  {s2:>9} | {marge(g_w, X_plus, X_moins):12.4f} | "
              f"{m_mm/np.sqrt(s2):10.2f} | {t_w*100:9.2f}% | {t_m*100:12.2f}% | {t_b*100:7.2f}%")
    if P != 2:
        return

    # Figure 1 : marge en fonction de l'angle de la droite
    theta = np.linspace(-np.pi, np.pi, 3600)
    G = np.column_stack([np.cos(theta), np.sin(theta)])
    m = np.minimum((X_plus @ G.T).min(axis=0), (-X_moins @ G.T).min(axis=0))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(np.degrees(theta), m, "k-", label="marge(θ)")
    ax.axhline(0, color="gray", lw=0.8)
    ax.axvline(np.degrees(np.arctan2(g_mm[1], g_mm[0])), color="m", ls="-",
               label=f"marge max : m* = {fr(m_mm, '.3f')}")
    for s2, sty in zip([0.01, 0.5], ["--", ":"]):
        gw = wiener(CC, s2)
        ax.axvline(np.degrees(np.arctan2(gw[1], gw[0])), color="g", ls=sty,
                   label=rf"Wiener $\sigma_v^2$={fr(s2)} : "
                         rf"marge {fr(marge(gw, X_plus, X_moins), '.3f')}")
    ax.set_xlabel("angle θ du vecteur g (degrés)")
    ax.set_ylabel("marge (distance du motif le plus proche)")
    ax.set_xlim(-60, 20); ax.set_ylim(-0.6, 0.8)
    ax.grid(alpha=0.3); ax.legend(fontsize=8, loc="lower left")
    ax.set_title("Marge de la droite gᵀx = 0 selon son orientation")
    sauver(fig, "q6_marge_angle.png")

    # Figure 2 : Wiener vs marge max vs Bayes (sigma_v^2 = 0.05 et 0.2)
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.5))
    for ax, s2 in zip(axes, [0.05, 0.2]):
        g_w, X, d, t_w, t_m, t_b = res[s2]
        trace_bruit(ax, X, d)
        trace_motifs(ax, X_plus, X_moins)
        F = frontiere_bayes(X_plus, X_moins, s2)
        ax.scatter(F[:, 0], F[:, 1], s=1, c="k", label=r"$\partial E$ bayésienne")
        trace_droite(ax, g_w, "g-", "Wiener")
        trace_droite(ax, g_mm, "m-", "marge maximale")
        # bande de marge : droites parallèles à distance m*
        u = np.array([-3.2, 3.2])
        for s in (+1, -1):
            ax.plot(u, (s * m_mm - g_mm[0] * u) / g_mm[1], "m:", lw=1)
        for x in sv:
            ax.scatter(*x, s=300, facecolors="none", edgecolors="m", linewidths=1.5)
        ax.set_xlim(-3.2, 3.2); ax.set_ylim(-3.2, 3.2)
        ax.set_title(rf"$\sigma_v^2$={fr(s2)} : TEB Wiener {fr(t_w*100, '.2f')}%, "
                     rf"marge max {fr(t_m*100, '.2f')}%, MAP {fr(t_b*100, '.2f')}%",
                     fontsize=10)
    h, l = axes[0].get_legend_handles_labels()
    legende_commune(fig, h, l)
    sauver(fig, "q6_marge_max_vs_wiener.png")


# =====================================================================
#  ÉTAPE 6 (suite) : droite à TEB MINIMAL  (notre droite)
#  Le bruit projeté sur g (||g||=1) suit N(0, sigma_v^2), donc le motif x_i
#  est mal classé avec la probabilité Q(dist_i / sigma_v). Les motifs étant
#  équiprobables :   TEB(g) = moyenne_i  Q( d_i . g^T x_i / sigma_v )
#  On choisit g qui minimise ce TEB théorique (il dépend de sigma_v^2).
# =====================================================================
from scipy.stats import norm


def TEB_theorique(G, X_plus, X_moins, sigma_v2):
    """TEB exact d'une ou plusieurs droites g^T x = 0 (G : (P,) ou (K, P))."""
    G = np.atleast_2d(G)
    G = G / np.linalg.norm(G, axis=1, keepdims=True)
    # distances signées des motifs aux droites : tableau (motifs, K)
    dist = np.vstack([X_plus @ G.T, -X_moins @ G.T])
    return norm.sf(dist / np.sqrt(sigma_v2)).mean(axis=0)   # sf(t) = Q(t)


def droite_TEB_min(X_plus, X_moins, sigma_v2, nb_angles=36000):
    """g (||g||=1) minimisant le TEB théorique. Même recherche que marge_max."""
    P = X_plus.shape[1]
    if P == 2:
        theta = np.linspace(0, 2 * np.pi, nb_angles, endpoint=False)
        G = np.column_stack([np.cos(theta), np.sin(theta)])
    else:
        G = rng.standard_normal((50000, P))
        G /= np.linalg.norm(G, axis=1, keepdims=True)
    g = G[TEB_theorique(G, X_plus, X_moins, sigma_v2).argmin()]
    if P > 2:
        g = minimize(lambda h: TEB_theorique(h, X_plus, X_moins, sigma_v2)[0], g,
                     method="Nelder-Mead",
                     options={"xatol": 1e-8, "maxiter": 20000}).x
        g /= np.linalg.norm(g)
    return g


def etape6b():
    CC = matrice_CC(c, P)
    _, _, X_plus, X_moins = motifs(CC)
    g_mm, _ = marge_max(X_plus, X_moins)
    print(f"  {'sigma_v^2':>9} | {'g TEB min':>18} | {'pente':>5} | TEB théorique : "
          f"{'Wiener':>9} {'marge max':>9} {'TEB min':>9} | TEB simulé (N={N_teb}) : "
          f"Wiener / TEB min / MAP")
    res = {}
    for s2 in liste_sigma_v2:
        g_w = wiener(CC, s2)
        g_t = droite_TEB_min(X_plus, X_moins, s2)
        th = [TEB_theorique(g, X_plus, X_moins, s2)[0] for g in (g_w, g_mm, g_t)]
        X, _, d = generer(CC, N_teb, s2, rng)
        sim = [TEB(decision_lineaire(X, g_w), d), TEB(decision_lineaire(X, g_t), d),
               TEB(decision_MAP(*probas(X, X_plus, X_moins, s2)), d)]
        res[s2] = (g_w, g_t, X[:N], d[:N], th, sim)
        pente = -g_t[0] / g_t[1] if P == 2 else np.nan
        print(f"  {s2:>9} | {np.array2string(g_t, precision=3):>18} | {pente:5.2f} | "
              f"{'':>15}{th[0]:9.2e} {th[1]:9.2e} {th[2]:9.2e} | "
              f"{sim[0]*100:.2f}% / {sim[1]*100:.2f}% / {sim[2]*100:.2f}%")
    if P != 2:
        return

    # Figure 1 : TEB théorique en fonction de l'angle de la droite
    theta = np.linspace(-np.pi / 3, np.pi / 9, 2000)
    G = np.column_stack([np.cos(theta), np.sin(theta)])
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for ax, s2 in zip(axes, [0.05, 0.2, 0.5]):
        g_w, g_t = res[s2][0], res[s2][1]
        ax.semilogy(np.degrees(theta), TEB_theorique(G, X_plus, X_moins, s2), "k-")
        for g, col, lab in [(g_w, "g", "Wiener"), (g_mm, "m", "marge max"),
                            (g_t, "r", "TEB min (notre droite)")]:
            ax.axvline(np.degrees(np.arctan2(g[1], g[0])), color=col, ls="--",
                       label=f"{lab} : "
                             f"{fr(TEB_theorique(g, X_plus, X_moins, s2)[0]*100, '.3f')} %")
        ax.set_xlabel("angle θ de g (degrés)"); ax.set_ylabel("TEB théorique")
        ax.set_title(rf"$\sigma_v^2$ = {fr(s2)}"); ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8)
    sauver(fig, "q6_TEB_angle.png")

    # Figure 2 : les trois droites + Bayes
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.5))
    for ax, s2 in zip(axes, [0.2, 0.5]):
        g_w, g_t, X, d, th, sim = res[s2]
        trace_bruit(ax, X, d)
        trace_motifs(ax, X_plus, X_moins)
        F = frontiere_bayes(X_plus, X_moins, s2)
        ax.scatter(F[:, 0], F[:, 1], s=1, c="k", label=r"$\partial E$ bayésienne")
        trace_droite(ax, g_w, "g-", "Wiener")
        trace_droite(ax, g_mm, "m--", "marge maximale")
        trace_droite(ax, g_t, "r-", "TEB minimal (notre droite)")
        ax.set_xlim(-3.2, 3.2); ax.set_ylim(-3.2, 3.2)
        ax.set_title(rf"$\sigma_v^2$={fr(s2)} : TEB Wiener {fr(sim[0]*100, '.2f')}%, "
                     rf"TEB min {fr(sim[1]*100, '.2f')}%, MAP {fr(sim[2]*100, '.2f')}%",
                     fontsize=10)
    h, l = axes[0].get_legend_handles_labels()
    legende_commune(fig, h, l)
    sauver(fig, "q6_TEB_min_vs_wiener.png")


# =====================================================================
#  ÉTAPE 7 : influence de c, TEB en fonction du RSB
#  RSB = 10 log10( c^T R_d c / sigma_v^2 ) = 10 log10( ||c||^2 / sigma_v^2 )  (R_d = I)
# =====================================================================
liste_c = [[1, 0.5], [1, 0.9], [0.5, 1]]   # canaux testés
liste_RSB = np.arange(0, 31, 2)            # RSB en dB
RSB_affichage = 10                         # RSB des figures de disposition (dB)


def sigma2_depuis_RSB(c, rsb_db):
    """sigma_v^2 tel que RSB = 10 log10(||c||^2 / sigma_v^2)."""
    return np.sum(np.asarray(c) ** 2) / 10 ** (rsb_db / 10)


def etape7():
    resultats = {}
    for cc in liste_c:
        cc = np.asarray(cc, float)
        CC = matrice_CC(cc, P)
        _, _, X_plus, X_moins = motifs(CC)
        g_mm, m_mm = marge_max(X_plus, X_moins)
        print(f"\n  c = {cc.tolist()} : marge max m* = {m_mm:+.3f} -> "
              + ("linéairement séparable" if m_mm > 0 else "NON linéairement séparable"))
        print(f"  {'RSB':>4} {'sigma_v^2':>9} | TEB simulés (N={N_teb}) : "
              f"{'Bayes':>8} {'Wiener':>8} {'notre':>8}")
        lignes = []
        for rsb in liste_RSB:
            s2 = sigma2_depuis_RSB(cc, rsb)
            g_w = wiener(CC, s2)
            g_t = droite_TEB_min(X_plus, X_moins, s2)
            X, _, d = generer(CC, N_teb, s2, rng)
            sim = [TEB(decision_MAP(*probas(X, X_plus, X_moins, s2)), d),
                   TEB(decision_lineaire(X, g_w), d),
                   TEB(decision_lineaire(X, g_t), d)]
            th = [TEB_theorique(g, X_plus, X_moins, s2)[0] for g in (g_w, g_t)]
            lignes.append([rsb, s2] + sim + th)
            print(f"  {rsb:4d} {s2:9.4f} | {'':>25}{sim[0]*100:7.3f}% {sim[1]*100:7.3f}% "
                  f"{sim[2]*100:7.3f}%")
        resultats[tuple(cc)] = (CC, X_plus, X_moins, m_mm, np.array(lignes))
    if P != 2:
        return

    # Figure 1 : disposition des classes et frontières pour chaque c (RSB fixé)
    fig, axes = plt.subplots(1, len(liste_c), figsize=(6 * len(liste_c), 6.5))
    for ax, cc in zip(np.atleast_1d(axes), liste_c):
        CC, X_plus, X_moins, m_mm, _ = resultats[tuple(np.asarray(cc, float))]
        s2 = sigma2_depuis_RSB(cc, RSB_affichage)
        X, _, d = generer(CC, N, s2, rng)
        trace_bruit(ax, X, d)
        trace_motifs(ax, X_plus, X_moins)
        F = frontiere_bayes(X_plus, X_moins, s2)
        ax.scatter(F[:, 0], F[:, 1], s=1, c="k", label=r"$\partial E$ bayésienne")
        lim = np.abs(np.vstack([X_plus, X_moins])).max() + 1.2
        trace_droite(ax, wiener(CC, s2), "g-", "Wiener", lim)
        trace_droite(ax, droite_TEB_min(X_plus, X_moins, s2), "r--", "notre droite (TEB min)", lim)
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
        ax.set_title(f"c = {fr_liste(cc)}, RSB = {RSB_affichage} dB\n"
                     f"marge max m* = {fr(m_mm, '+.2f')}")
    h, l = np.atleast_1d(axes)[0].get_legend_handles_labels()
    legende_commune(fig, h, l)
    sauver(fig, "q7_disposition_classes.png")

    # Figure 2 : TEB en fonction du RSB
    fig, axes = plt.subplots(1, len(liste_c), figsize=(6 * len(liste_c), 5), sharey=True)
    for ax, cc in zip(np.atleast_1d(axes), liste_c):
        *_, m_mm, R = resultats[tuple(np.asarray(cc, float))]
        nz = lambda v: np.where(v > 0, v, np.nan)       # log : on masque les TEB nuls
        ax.semilogy(R[:, 0], nz(R[:, 2]), "ko-", label="Bayes (MAP), simulé")
        ax.semilogy(R[:, 0], nz(R[:, 3]), "gs", label="Wiener, simulé")
        ax.semilogy(R[:, 0], nz(R[:, 4]), "r^", mfc="none", label="notre droite, simulé")
        ax.semilogy(R[:, 0], R[:, 5], "g-", lw=1, label="Wiener, théorique")
        ax.semilogy(R[:, 0], R[:, 6], "r--", lw=1, label="notre droite, théorique")
        ax.set_ylim(1 / N_teb / 2, 0.6)
        ax.set_xlabel("RSB (dB)"); ax.grid(alpha=0.3, which="both")
        ax.set_title(f"c = {fr_liste(cc)}  (m* = {fr(m_mm, '+.2f')})")
    np.atleast_1d(axes)[0].set_ylabel("TEB")
    np.atleast_1d(axes)[0].legend(fontsize=8, loc="lower left")
    sauver(fig, "q7_TEB_RSB.png")


# =====================================================================
#  ÉTAPE 8 : montée en dimension
#  M = 3 -> on prend P = M = 3 : x(n) dans R^3, affichage 3D
#  M > 3 -> P = M > 3 : réduction de dimension par t-SNE pour afficher
# =====================================================================
c_3D = [1, 0.5, 0.25]                       # canal à 3 coefficients c(0), c(1), c(2)
liste_c_tSNE = [[1, 0.5, 0.25, 0.125], [1, 0.9, 0.5, 0.3]]   # canaux avec M > 3
sigma_v2_dim = 0.05                         # bruit utilisé pour les figures


def bilan_dimension(cc, Pd, s2):
    """Calcule motifs, marge m*, TEB (Bayes / Wiener / notre droite) en dimension Pd."""
    CC = matrice_CC(np.asarray(cc, float), Pd)
    _, _, X_plus, X_moins = motifs(CC)
    _, m_mm = marge_max(X_plus, X_moins)
    g_w = wiener(CC, s2)
    g_t = droite_TEB_min(X_plus, X_moins, s2)
    X, _, d = generer(CC, N_teb, s2, rng)
    tebs = [TEB(decision_MAP(*probas(X, X_plus, X_moins, s2)), d),
            TEB(decision_lineaire(X, g_w), d), TEB(decision_lineaire(X, g_t), d)]
    print(f"  c = {cc}, P = {Pd} : {len(X_plus)} motifs par classe, m* = {m_mm:+.3f} | "
          f"TEB Bayes {tebs[0]*100:.3f}%  Wiener {tebs[1]*100:.3f}%  notre {tebs[2]*100:.3f}%")
    return CC, X_plus, X_moins, g_w, X, d


def etape8():
    from sklearn.manifold import TSNE
    s2 = sigma_v2_dim
    print(f"  sigma_v^2 = {s2}, P = M, N = {N_teb} pour les TEB")

    # ---- M = 3 : affichage 3D ----
    CC, X_plus, X_moins, g_w, X, d = bilan_dimension(c_3D, len(c_3D), s2)
    X, d = X[:N], d[:N]
    fig = plt.figure(figsize=(13, 6))
    # vue 2 : on regarde « dans le plan » de Wiener (direction horizontale
    # orthogonale à g) -> le plan apparaît comme une droite
    azim_plan = np.degrees(np.arctan2(g_w[0], -g_w[1]))
    for k, (elev, azim) in enumerate([(20, -60), (0, azim_plan)]):
        ax = fig.add_subplot(1, 2, k + 1, projection="3d")
        ax.scatter(*X[d == 1].T, marker=".", s=4, c="orange", alpha=0.4, label="x(n), d(n)=+1")
        ax.scatter(*X[d == -1].T, marker=".", s=4, c="c", alpha=0.4, label="x(n), d(n)=-1")
        ax.scatter(*X_plus.T, marker="+", s=80, c="red", linewidths=2, label="$x_i^+$")
        ax.scatter(*X_moins.T, marker="o", s=40, facecolors="none", edgecolors="blue",
                   linewidths=1.5, label="$x_i^-$")
        # plan de Wiener g^T x = 0, presque vertical (g3 petit) : on l'écrit
        #   x(n) = -(g2 x(n-1) + g3 x(n-2)) / g1   (g1 = composante dominante)
        u = np.linspace(-2.2, 2.2, 10)
        V, W = np.meshgrid(u, u)
        U = -(g_w[1] * V + g_w[2] * W) / g_w[0]
        ax.plot_surface(U, V, W, color="g", alpha=0.25)
        ax.set_xlim(-2.2, 2.2); ax.set_ylim(-2.2, 2.2)
        for set_t in (ax.set_xticks, ax.set_yticks, ax.set_zticks):
            set_t([-2, -1, 0, 1, 2])
        ax.set_zlim(-2.2, 2.2)
        ax.set_xlabel("x(n)"); ax.set_ylabel("x(n-1)"); ax.set_zlabel("x(n-2)")
        ax.view_init(elev=elev, azim=azim)
        ax.set_title("vue 1 : perspective" if k == 0 else
                     "vue 2 : dans l'alignement du plan de Wiener", fontsize=10)
    fig.axes[0].legend(fontsize=8, loc="upper left")
    fig.suptitle(rf"M = P = 3, c = {fr_liste(c_3D)}, $\sigma_v^2$ = {fr(s2)} "
                 rf"(plan vert : Wiener)")
    sauver(fig, "q8_3D.png")

    # ---- M > 3 : t-SNE ----
    fig, axes = plt.subplots(1, len(liste_c_tSNE), figsize=(7 * len(liste_c_tSNE), 6.5))
    for ax, cc in zip(np.atleast_1d(axes), liste_c_tSNE):
        CC, X_plus, X_moins, _, X, d = bilan_dimension(cc, len(cc), s2)
        X, d = X[:1500], d[:1500]
        # on projette ensemble les points bruités ET les motifs
        tout = np.vstack([X, X_plus, X_moins])
        Y = TSNE(n_components=2, perplexity=30, init="pca",
                 random_state=graine).fit_transform(tout)
        Yx, Yp, Ym = Y[:len(X)], Y[len(X):len(X) + len(X_plus)], Y[len(X) + len(X_plus):]
        ax.scatter(*Yx[d == 1].T, marker=".", s=6, c="orange", alpha=0.5, label="x(n), d(n)=+1")
        ax.scatter(*Yx[d == -1].T, marker=".", s=6, c="c", alpha=0.5, label="x(n), d(n)=-1")
        ax.scatter(*Yp.T, marker="+", s=80, c="red", linewidths=2, label="$x_i^+$")
        ax.scatter(*Ym.T, marker="o", s=40, facecolors="none", edgecolors="blue",
                   linewidths=1.5, label="$x_i^-$")
        ax.set_title(f"t-SNE, c = {fr_liste(cc)} (P = M = {len(cc)}, "
                     f"{len(X_plus)} motifs/classe)",
                     fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
    np.atleast_1d(axes)[0].legend(fontsize=8, loc="best")
    sauver(fig, "q8_tSNE.png")


if __name__ == "__main__":
    import sys
    print(f"c = {c}  ->  M = {M} ; P = {P}, N = {N}, sigma_v^2 = {sigma_v2}, L = {L}")
    etapes = sys.argv[1:] or ["1"]          # ex : python3 tp_partie1.py 1
    for e in etapes:
        print(f"\n===== ÉTAPE {e} =====")
        rng = np.random.default_rng(graine)   # même tirage quel que soit l'ordre des étapes
        globals()["etape" + e]()
