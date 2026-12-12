"""
grafici_halley.py
Visualizzazione dei risultati salvati della cometa 1P/Halley (300 anni)
riutilizzando direttamente le funzioni di grafici.py su sottosistemi
contenenti solo i pianeti di riferimento scelti.
"""

import numpy as np
import matplotlib.pyplot as plt

from sistema_1 import SistemaPlanetario
from costanti import UA, ANNO
from grafici import plot_orbite_2d, plot_orbite_3d_rotante, anima_orbite_2d

CARTELLA = "output/comete/halley_300_anni🧜‍♂️🪲"


def filtra_sistema(sistema_completo: SistemaPlanetario, nomi_corpi: set) -> SistemaPlanetario:
    """
    Crea un nuovo SistemaPlanetario contenente solo la stella e i corpi
    presenti in 'nomi_corpi', mantenendo le cronologie già simulate.
    """
    stella = sistema_completo.corpi[0]
    corpi_scelti = [c for c in sistema_completo.corpi[1:] if c.nome in nomi_corpi]

    nuovo_sistema = SistemaPlanetario(stella, corpi_scelti)
    nuovo_sistema.cronologia_tempo = list(sistema_completo.cronologia_tempo)
    nuovo_sistema.tempo_corrente = sistema_completo.tempo_corrente
    return nuovo_sistema


if __name__ == "__main__":
    # Carichiamo la simulazione completa (8 pianeti + Halley)
    sistema_completo = SistemaPlanetario.carica(f"{CARTELLA}/sistema_halley.npz")
    #print(sistema_completo)

    # 1. Sottosistema su larga scala (fino a Nettuno, 30 UA)
    sis_larga_scala = filtra_sistema(sistema_completo, {"Terra", "Giove", "Saturno", "Nettuno", "Halley"})

    plot_orbite_2d(
        sis_larga_scala,
        limite_ua=38.0,
        titolo="Orbita Completa 1P/Halley (2027 - 2327)",
        salva=True,
        nome_file=f"{CARTELLA}/01_halley_orbita_completa_2d.png",
    )

    plot_orbite_3d_rotante(
        sis_larga_scala,
        limite_ua=36.0,
        titolo="Orbita 3D 1P/Halley (Inclinazione 162°)",
        elevazione=20.0,
        durata_s=8.0,
        salva=True,
        nome_file=f"{CARTELLA}/02_halley_orbita_3d.png",
    )

    # 2. Sottosistema interno (solo pianeti rocciosi/Giove per zoomare sul perielio)
    sis_interno = filtra_sistema(sistema_completo, {"Terra", "Marte", "Giove", "Halley"})

    plot_orbite_2d(
        sis_interno,
        limite_ua=6.2,
        titolo="Zoom Sistema Interno 1P/Halley (Moto Retrogrado)",
        salva=True,
        nome_file=f"{CARTELLA}/03_halley_zoom_interno_2d.png",
    )

    # 3. Grafico dedicato: distanza dal Sole e velocità nel tempo (non presente in grafici.py)
    sole = sistema_completo.corpi[0]
    halley = next(c for c in sistema_completo.corpi if c.nome == "Halley")

    tempi_anni = 2027.0 + np.array(sistema_completo.cronologia_tempo) / ANNO
    dist_ua = np.linalg.norm(np.array(halley.cronologia_posizioni) - np.array(sole.cronologia_posizioni), axis=1) / UA
    vel_kms = np.linalg.norm(np.array(halley.cronologia_velocita) - np.array(sole.cronologia_velocita), axis=1) / 1000.0

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6.2), sharex=True)

    ax1.plot(tempi_anni, dist_ua, color="#00CEC9", linewidth=1.6)
    ax1.axhline(1.0, color="#2E86DE", linestyle="--", alpha=0.6, label="Orbita Terra (1 UA)")
    ax1.axhline(5.2, color="#D980FA", linestyle="--", alpha=0.6, label="Orbita Giove (5.2 UA)")
    ax1.axhline(30.1, color="#30336B", linestyle="--", alpha=0.6, label="Orbita Nettuno (30.1 UA)")
    ax1.set_ylabel("Distanza dal Sole [UA]")
    ax1.set_title("Distanza Eliocentrica e Velocità di 1P/Halley (2027 - 2327)")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper right", fontsize=8.5)

    ax2.plot(tempi_anni, vel_kms, color="#E55039", linewidth=1.6)
    ax2.set_xlabel("Anno")
    ax2.set_ylabel("Velocità eliocentrica [km/s]")
    ax2.grid(True, linestyle="--", alpha=0.35)

    plt.tight_layout()
    plt.savefig(f"{CARTELLA}/04_halley_distanza_velocita.png", dpi=300, bbox_inches="tight")
    plt.show()

    # 4. Animazione 2D tramite grafici.py sul sottosistema a larga scala
    passo = max(1, len(tempi_anni) // 250)
    anim = anima_orbite_2d(
        sis_larga_scala,
        passo_frame=passo,
        lunghezza_scia=1200,
        limite_ua=38.0,
        titolo="Evoluzione 1P/Halley (300 anni)",
        salva=True,
        nome_file=f"{CARTELLA}/05_animazione_halley.gif",
    )