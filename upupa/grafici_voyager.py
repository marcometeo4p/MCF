"""
grafici_voyager.py
Visualizzazione delle 3 fasi simulate di Voyager 1:
1. Zoom planetocentrico affiancato sui flyby di Giove (1979) e Saturno (1980),
   con confronto nel piano orbitale (xy) e vista laterale (xz, deviazione fuori dall'eclittica).
2. Profilo di velocità ed energia specifica nei 3 segmenti + distanza in ore-luce fino a 1 giorno-luce.
3. Allontanamento 2D e 3D tramite grafici.py mostrando SOLO Giove, Nettuno, Plutone ed Eris (+ Sole e Voyager 1).
4. Animazione 2D (.gif) dell'allontanamento.
"""

import numpy as np
import matplotlib.pyplot as plt

from sistema_1 import SistemaPlanetario
from costanti import ANNO
from grafici import plot_orbite_2d, plot_orbite_3d, anima_orbite_2d,plot_orbite_3d_rotante

CARTELLA= "output/sonde/voyager_1📡📀💫"


def filtra_sistema(sistema_completo: SistemaPlanetario, nomi_corpi: set) -> SistemaPlanetario:
    stella = sistema_completo.corpi[0]
    corpi_scelti = [c for c in sistema_completo.corpi[1:] if c.nome in nomi_corpi]
    nuovo = SistemaPlanetario(stella, corpi_scelti)
    nuovo.cronologia_tempo = list(sistema_completo.cronologia_tempo)
    nuovo.tempo_corrente = sistema_completo.tempo_corrente
    return nuovo


if __name__ == "__main__":
    sis_giove = SistemaPlanetario.carica(f"{CARTELLA}/fase1_flyby_giove.npz")
    sis_saturno = SistemaPlanetario.carica(f"{CARTELLA}/fase2_flyby_saturno.npz")
    sis_fuga = SistemaPlanetario.carica(f"{CARTELLA}/fase3_allontanamento.npz")
    diag = np.load(f"{CARTELLA}/diagnostica_fasi.npz")

    # ==========================================================================
    # 1. ZOOM PLANETOCENTRICO SUI DUE FLYBY (GIOVE 1979 E SATURNO 1980)
    # ==========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 10.5))

    config = [
        (sis_giove, "Giove", "#D980FA", 35.0, 0, "Flyby Giove (Marzo 1979) — Fionda nel piano eclittico"),
        (sis_saturno, "Saturno", "#F8C291", 35.0, 1, "Flyby Saturno (Novembre 1980) — Fionda + Deflessione Nord (+z)"),
    ]

    for sis, nome_p, col_p, lim_r, col_idx, titolo_col in config:
        pianeta = next(c for c in sis.corpi if c.nome == nome_p)
        voyager = next(c for c in sis.corpi if c.nome == "Voyager 1")

        rel = (np.array(voyager.cronologia_posizioni) - np.array(pianeta.cronologia_posizioni)) / pianeta.raggio
        dist = np.linalg.norm(rel, axis=1)
        idx_min = int(np.argmin(dist))

        # Finestra di +/- 15 giorni attorno al pericentro (360 ore)
        fin = slice(max(0, idx_min - 360), min(len(dist), idx_min + 361))

        # Riga superiore: vista dall'alto (piano xy)
        ax_xy = axes[0, col_idx]
        ax_xy.add_patch(plt.Circle((0, 0), 1.0, color=col_p, zorder=5, label=f"{nome_p} (1 R)"))
        ax_xy.plot(rel[fin, 0], rel[fin, 1], color="#FF4757", linewidth=1.8, label="Traiettoria iperbolica")
        ax_xy.scatter(rel[idx_min, 0], rel[idx_min, 1], color="black", s=45, zorder=6, label=f"Pericentro ({dist[idx_min]:.1f} R)")
        ax_xy.set_xlim(-lim_r, lim_r)
        ax_xy.set_ylim(-lim_r, lim_r)
        ax_xy.set_aspect("equal", adjustable="box")
        ax_xy.set_xlabel(f"Δx [R_{nome_p}]")
        ax_xy.set_ylabel(f"Δy [R_{nome_p}]")
        ax_xy.set_title(f"{titolo_col}\nVista dall'alto (Piano xy)")
        ax_xy.grid(True, linestyle="--", alpha=0.35)
        ax_xy.legend(loc="upper right", fontsize=8.5)

        # Riga inferiore: vista laterale (piano xz, mostra l'impennata verticale dopo Saturno)
        ax_xz = axes[1, col_idx]
        ax_xz.add_patch(plt.Circle((0, 0), 1.0, color=col_p, zorder=5, label=f"{nome_p} (1 R)"))
        ax_xz.plot(rel[fin, 0], rel[fin, 2], color="#1E90FF", linewidth=1.8, label="Profilo verticale (xz)")
        ax_xz.scatter(rel[idx_min, 0], rel[idx_min, 2], color="black", s=45, zorder=6)
        ax_xz.set_xlim(-lim_r, lim_r)
        ax_xz.set_ylim(-lim_r, lim_r)
        ax_xz.set_aspect("equal", adjustable="box")
        ax_xz.set_xlabel(f"Δx [R_{nome_p}]")
        ax_xz.set_ylabel(f"Δz [R_{nome_p}]")
        ax_xz.set_title("Vista laterale (Piano xz)")
        ax_xz.grid(True, linestyle="--", alpha=0.35)
        ax_xz.legend(loc="upper right", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(f"{CARTELLA}/01_zoom_flyby_giove_e_saturno.png", dpi=300, bbox_inches="tight")
    plt.show()

    # ==========================================================================
    # 2. DINAMICA DELLE 3 FASI: VELOCITÀ, ENERGIA SPECIFICA E 1 GIORNO-LUCE
    # ==========================================================================
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))

    t_g = np.array(sis_giove.cronologia_tempo) / (24 * 3600.0)
    t_s = np.array(sis_saturno.cronologia_tempo) / (24 * 3600.0)
    anni_f = 1981.0 + np.array(sis_fuga.cronologia_tempo) / ANNO

    # Colonna 1: Fase 1 (Giove)
    axes[0, 0].plot(t_g, diag["g_vel"], color="#D980FA", linewidth=1.8)
    axes[0, 0].set_title("Fase 1: Flyby Giove (120 gg)")
    axes[0, 0].set_ylabel("Velocità eliocentrica [km/s]")
    axes[0, 0].grid(True, linestyle="--", alpha=0.35)

    axes[1, 0].plot(t_g, diag["g_en"], color="#D980FA", linewidth=1.8)
    axes[1, 0].axhline(0, color="black", linestyle="--", linewidth=0.9)
    axes[1, 0].set_ylabel("Energia specifica [MJ/kg]")
    axes[1, 0].set_xlabel("Giorni dal 01/01/1979")
    axes[1, 0].grid(True, linestyle="--", alpha=0.35)

    # Colonna 2: Fase 2 (Saturno)
    axes[0, 1].plot(t_s, diag["s_vel"], color="#F39C12", linewidth=1.8)
    axes[0, 1].set_title("Fase 2: Flyby Saturno (122 gg)")
    axes[0, 1].grid(True, linestyle="--", alpha=0.35)

    axes[1, 1].plot(t_s, diag["s_en"], color="#F39C12", linewidth=1.8)
    axes[1, 1].axhline(0, color="black", linestyle="--", linewidth=0.9, label="Soglia fuga (E=0)")
    axes[1, 1].set_xlabel("Giorni dal 01/09/1980")
    axes[1, 1].legend(loc="lower right", fontsize=8.5)
    axes[1, 1].grid(True, linestyle="--", alpha=0.35)

    # Colonna 3: Fase 3 (Allontanamento fino a 1 giorno-luce)
    axes[0, 2].plot(anni_f, diag["f_vel"], color="#FF4757", linewidth=1.8)
    axes[0, 2].set_title("Fase 3: Fuga Interstellare (1981-2027)")
    axes[0, 2].grid(True, linestyle="--", alpha=0.35)

    axes[1, 2].plot(anni_f, diag["f_ore_luce"], color="#2ED573", linewidth=1.8)
    axes[1, 2].axhline(24.0, color="#E55039", linestyle="--", linewidth=1.2, label="1 Giorno-Luce (24 h)")
    axes[1, 2].set_ylabel("Distanza dalla Terra [ore-luce]")
    axes[1, 2].set_xlabel("Anno")
    axes[1, 2].legend(loc="upper left", fontsize=8.5)
    axes[1, 2].grid(True, linestyle="--", alpha=0.35)

    plt.tight_layout()
    plt.savefig(f"{CARTELLA}/02_profilo_energetico_3_fasi.png", dpi=300, bbox_inches="tight")
    plt.show()

    # ==========================================================================
    # 3. ALLONTANAMENTO 2D E 3D (SOLO GIOVE, NETTUNO, PLUTONE ED ERIS)
    # ==========================================================================
    sis_fuga_filtrato = filtra_sistema(
        sis_fuga,
        {"Giove", "Nettuno", "Plutone", "Eris", "Voyager 1"},
    )

    '''plot_orbite_2d(
        sis_fuga_filtrato,
        scala_giorni_luce=True,
        limite_ua=1.1,
        titolo="Allontanamento Voyager 1 vs Giove, Nettuno, Plutone ed Eris (1981-2027)",
        salva=True,
        nome_file=f"{CARTELLA}/03_allontanamento_voyager_2d.png",
    )

    
    plot_orbite_3d(
        sis_fuga_filtrato,
        scala_giorni_luce=True,
        limite_ua=1.1,
        titolo="Traiettoria 3D Voyager 1: Uscita a Nord dell'Eclittica vs Plutone ed Eris",
        salva=True,
        nome_file=f"{CARTELLA}/04_allontanamento_voyager_3d.png",
    )
    passo = max(1, len(anni_f) // 240)
    plot_orbite_3d_rotante(
        sis_fuga_filtrato,
        limite_ua=185.0,
        titolo="Voyager 1 verso 1 Giorno-Luce (1981-2027)",
        elevazione=20.0,
        fps=45,
        durata_s=10.0,
        salva=True,
        nome_file=f"{CARTELLA}/05_animazione_voyager_fuga.gif",
    )
    # ==========================================================================
    # 4. ANIMAZIONE 2D (.GIF) DELL'ALLONTANAMENTO
    # ==========================================================================
    
    anim = anima_orbite_2d(
        sis_fuga_filtrato,
        passo_frame=passo,
        lunghezza_scia=1800,
        limite_ua=185.0,
        titolo="Voyager 1 verso 1 Giorno-Luce (1981-2027)",
        salva=True,
        nome_file=f"{CARTELLA}/05_animazione_voyager_fuga.gif",
    )
    '''