"""
grafici_voyager.py
Visualizzazione della traiettoria e delle fionde gravitazionali di Voyager 1:
1. Allontanamento 2D (solo Giove, Nettuno, Plutone, Eris e Voyager 1) + cerchio 1 giorno-luce.
2. Allontanamento 3D (stessi corpi) per evidenziare l'uscita dal piano dell'eclittica.
3. Pannello fionde gravitazionali: velocità eliocentrica, energia specifica e distanza in ore-luce.
4. Zoom planetocentrico sulle traiettorie iperboliche di flyby attorno a Giove e Saturno.
5. Animazione 2D (.gif) dell'allontanamento verso lo spazio interstellare.
"""

import numpy as np
import matplotlib.pyplot as plt

from sistema_1 import SistemaPlanetario
from costanti import UA, ANNO
from grafici import plot_orbite_2d, plot_orbite_3d, anima_orbite_2d

CARTELLA = "output/sonde/voyager1_1979_2027"
UN_GIORNO_LUCE_UA = 173.145


def filtra_sistema(sistema_completo: SistemaPlanetario, nomi_corpi: set) -> SistemaPlanetario:
    stella = sistema_completo.corpi[0]
    corpi_scelti = [c for c in sistema_completo.corpi[1:] if c.nome in nomi_corpi]
    nuovo = SistemaPlanetario(stella, corpi_scelti)
    nuovo.cronologia_tempo = list(sistema_completo.cronologia_tempo)
    nuovo.tempo_corrente = sistema_completo.tempo_corrente
    return nuovo


if __name__ == "__main__":
    sistema_completo = SistemaPlanetario.carica(f"{CARTELLA}/sistema_voyager.npz")
    diag = np.load(f"{CARTELLA}/diagnostica_voyager.npz")

    # Sottosistema con SOLO Giove, Nettuno, Plutone, Eris e Voyager 1 (+ Sole)
    sis_esterno = filtra_sistema(
        sistema_completo,
        {"Giove", "Nettuno", "Plutone", "Eris", "Voyager 1"},
    )

    # ==========================================================================
    # 1. GRAFICO 2D DELL'ALLONTANAMENTO (tramite grafici.py)
    # ==========================================================================
    plot_orbite_2d(
        sis_esterno,
        limite_ua=185.0,
        titolo="Allontanamento Voyager 1 vs Giove, Nettuno, Plutone ed Eris (1979-2027)",
        salva=True,
        nome_file=f"{CARTELLA}/01_voyager_allontanamento_2d.png",
    )

    # ==========================================================================
    # 2. GRAFICO 3D DELL'ALLONTANAMENTO (tramite grafici.py)
    # ==========================================================================
    plot_orbite_3d(
        sis_esterno,
        limite_ua=180.0,
        titolo="Traiettoria 3D Voyager 1: Uscita dall'Eclittica vs Plutone ed Eris",
        salva=True,
        nome_file=f"{CARTELLA}/02_voyager_allontanamento_3d.png",
    )

    # ==========================================================================
    # 3. PANNELLO FIONDE GRAVITAZIONALI & TRAGUARDO 1 GIORNO-LUCE
    # ==========================================================================
    anni = 1979.0 + diag["tempi"] / ANNO

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(11, 8.5), sharex=True)

    # Velocità eliocentrica
    ax1.plot(anni, diag["vel_helio_kms"], color="#FF4757", linewidth=1.7)
    ax1.set_ylabel("Velocità [km/s]")
    ax1.set_title("Dinamica delle Fionde Gravitazionali e Viaggio verso 1 Giorno-Luce (Voyager 1)")
    ax1.grid(True, linestyle="--", alpha=0.35)

    # Energia orbitale specifica (il passaggio da <0 a >0 segna la fuga dal Sistema Solare)
    ax2.plot(anni, diag["energia_spec_mj"], color="#1E90FF", linewidth=1.7)
    ax2.axhline(0.0, color="black", linestyle="--", linewidth=1.0, label="Soglia di fuga (E = 0)")
    ax2.fill_between(anni, diag["energia_spec_mj"], 0, where=(diag["energia_spec_mj"] > 0), color="#1E90FF", alpha=0.12)
    ax2.set_ylabel("Energia spec. [MJ/kg]")
    ax2.legend(loc="lower right")
    ax2.grid(True, linestyle="--", alpha=0.35)

    # Distanza dalla Terra in ore-luce
    ax3.plot(anni, diag["ore_luce"], color="#2ED573", linewidth=1.8)
    ax3.axhline(24.0, color="#E55039", linestyle="--", linewidth=1.2, label="1 Giorno-Luce (24 ore-luce ≈ 173.1 UA)")
    ax3.set_xlabel("Anno")
    ax3.set_ylabel("Distanza Terra [ore-luce]")
    ax3.legend(loc="upper left")
    ax3.grid(True, linestyle="--", alpha=0.35)

    plt.tight_layout()
    plt.savefig(f"{CARTELLA}/03_voyager_fionde_energia_giorno_luce.png", dpi=300, bbox_inches="tight")
    plt.show()

    # ==========================================================================
    # 4. ZOOM PLANETOCENTRICO SUI FLYBY (GIOVE E SATURNO)
    # ==========================================================================
    voyager = next(c for c in sistema_completo.corpi if c.nome == "Voyager 1")
    pos_v = np.array(voyager.cronologia_posizioni)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.5))
    config_flyby = [
        ("Giove", "#D980FA", 45.0, axes[0]),
        ("Saturno", "#F8C291", 60.0, axes[1]),
    ]

    for nome_p, col_p, lim_rp, ax in config_flyby:
        pianeta = next(c for c in sistema_completo.corpi if c.nome == nome_p)
        pos_p = np.array(pianeta.cronologia_posizioni)
        rel_rp = (pos_v - pos_p) / pianeta.raggio
        dist_rp = np.linalg.norm(rel_rp, axis=1)
        idx_min = int(np.argmin(dist_rp))

        finestra = slice(max(0, idx_min - 45), min(len(dist_rp), idx_min + 46))
        ax.add_patch(plt.Circle((0, 0), 1.0, color=col_p, zorder=5, label=f"{nome_p} (1 R)"))
        ax.plot(rel_rp[finestra, 0], rel_rp[finestra, 1], color="#FF4757", linewidth=1.8, label="Traiettoria iperbolica")
        ax.scatter(rel_rp[idx_min, 0], rel_rp[idx_min, 1], color="black", s=45, zorder=6, label=f"Pericentro ({dist_rp[idx_min]:.1f} R)")

        ax.set_xlim(-lim_rp, lim_rp)
        ax.set_ylim(-lim_rp, lim_rp)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(f"Δx [R_{nome_p}]")
        ax.set_ylabel(f"Δy [R_{nome_p}]")
        ax.set_title(f"Flyby Planetocentrico — {nome_p}")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="upper right", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(f"{CARTELLA}/04_voyager_zoom_flyby.png", dpi=300, bbox_inches="tight")
    plt.show()

    # ==========================================================================
    # 5. ANIMAZIONE 2D DELL'ALLONTANAMENTO (.GIF tramite grafici.py)
    # ==========================================================================
    passo = max(1, len(anni) // 240)
    anim = anima_orbite_2d(
        sis_esterno,
        passo_frame=passo,
        lunghezza_scia=1800,
        limite_ua=185.0,
        titolo="Viaggio Voyager 1 fino a 1 Giorno-Luce (1979-2027)",
        salva=True,
        nome_file=f"{CARTELLA}/05_animazione_voyager1.gif",
    )