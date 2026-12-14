"""
grafici.py
Funzioni di visualizzazione per orbite 2D/3D, moto baricentrico della stella
e diagnostica fisica della simulazione N-body.
"""

import numpy as np
import matplotlib.pyplot as plt
from costanti import UA, GIORNO,R_SOLE


def plot_orbite_2d(sistema, titolo: str = "Orbite nel piano XY", save_path: str | None = None):
    """Disegna le traiettorie dei corpi nel piano xy in Unità Astronomiche."""
    fig, ax = plt.subplots(figsize=(7.5, 7.5))

    for i, corpo in enumerate(sistema.corpi):
        pos = np.array(corpo.cronologia_posizioni) / UA
        colore = getattr(corpo, "colore", None)

        if i == 0:
            ax.scatter(pos[-1, 0], pos[-1, 1], s=180, color=colore or "#FDB813",
                       edgecolors="black", zorder=5, label=f"{corpo.nome} (Stella)")
        else:
            ax.plot(pos[:, 0], pos[:, 1], "-", color=colore or "#1b92cd", linewidth=1.8,
                    label=f"Traiettoria {corpo.nome}")
            ax.scatter(pos[-1, 0], pos[-1, 1], s=70, color=colore or "#1b92cd",
                       edgecolors="black", zorder=5)

    ax.scatter(0, 0, marker="+", s=100, color="black", label="Centro di Massa (0,0)")
    ax.set_xlabel("x [UA]")
    ax.set_ylabel("y [UA]")
    ax.set_title(titolo)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_wobble_stella(sistema, indice_stella: int = 0, save_path: str | None = None):
    """
    Mostra l'oscillazione baricentrica della stella ('wobble') su due scale:
    - Pannello sinistro: zoom stretto in km sull'orbita del centro della stella.
    - Pannello destro: confronto in raggi solari con il disco fisico della stella.
    """
    stella = sistema.corpi[indice_stella]
    pos_m = np.array(stella.cronologia_posizioni)
    pos_km = pos_m / 1000.0
    pos_rsol = pos_m / R_SOLE
    raggio_stella_rsol = stella.raggio / R_SOLE

    r_orbita_km = np.mean(np.linalg.norm(pos_km, axis=1))
    lim_zoom = np.max(np.abs(pos_km)) * 1.30 if np.max(np.abs(pos_km)) > 0 else 1.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.5))

    # --- Pannello 1: Zoom sull'orbita baricentrica in km ---
    ax1.plot(pos_km[:, 0], pos_km[:, 1], "-", color="#F39C12", linewidth=2.2,
             label=f"Traiettoria {stella.nome} ($r \\approx {r_orbita_km:.0f}$ km)")
    ax1.scatter(pos_km[0, 0], pos_km[0, 1], s=55, color="#2E86DE", zorder=5, label="Inizio")
    ax1.scatter(pos_km[-1, 0], pos_km[-1, 1], s=65, color="#E55039", zorder=6, label="Posizione finale")
    ax1.scatter(0, 0, marker="+", s=130, color="black", zorder=7, label="Baricentro (0, 0)")

    ax1.set_xlim(-lim_zoom, lim_zoom)
    ax1.set_ylim(-lim_zoom, lim_zoom)
    ax1.set_xlabel("x [km]")
    ax1.set_ylabel("y [km]")
    ax1.set_title(f"Zoom orbita baricentrica di {stella.nome}")
    ax1.set_aspect("equal", adjustable="box")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper right", fontsize=8.5)

    # --- Pannello 2: Confronto in scala con il disco stellare in R_sole ---
    disco = plt.Circle(
        (0, 0), raggio_stella_rsol,
        facecolor="#FDB813", edgecolor="gray", linestyle="--", alpha=0.25,
        label=f"Disco {stella.nome} ($R_\\star = {raggio_stella_rsol:.2f}\\,R_\\odot$)"
    )
    ax2.add_patch(disco)
    ax2.plot(pos_rsol[:, 0], pos_rsol[:, 1], "-", color="#E55039", linewidth=2)
    ax2.scatter(0, 0, marker="+", s=90, color="black", label="Baricentro (0, 0)")
    ax2.annotate(
        f"Orbita centro stella\n($r \\approx {r_orbita_km / (R_SOLE / 1000):.4f}\\,R_\\odot$)",
        xy=(0, 0), xytext=(0.28, 0.45),
        arrowprops=dict(arrowstyle="->", color="#E55039", lw=1.5),
        fontsize=9, fontweight="bold", color="#983232"
    )

    lim_rsol = raggio_stella_rsol * 1.15
    ax2.set_xlim(-lim_rsol, lim_rsol)
    ax2.set_ylim(-lim_rsol, lim_rsol)
    ax2.set_xlabel("$x\\ [R_\\odot]$")
    ax2.set_ylabel("$y\\ [R_\\odot]$")
    ax2.set_title("Confronto in scala con il raggio stellare")
    ax2.set_aspect("equal", adjustable="box")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper right", fontsize=8.5)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_orbita_3d(sistema, linea_di_vista: list | None = None, save_path: str | None = None):
    """
    Visualizza il sistema in 3D mostrando anche la direzione della linea di vista
    verso l'osservatore terrestre.
    """
    fig = plt.figure(figsize=(8.5, 7))
    ax = fig.add_subplot(111, projection="3d")

    max_r = 0.0
    for i, corpo in enumerate(sistema.corpi):
        pos = np.array(corpo.cronologia_posizioni) / UA
        colore = getattr(corpo, "colore", None)
        max_r = max(max_r, np.max(np.abs(pos)))

        if i == 0:
            ax.scatter(pos[-1, 0], pos[-1, 1], pos[-1, 2], s=160,
                       color=colore or "#FDB813", edgecolors="black", label=corpo.nome)
        else:
            ax.plot(pos[:, 0], pos[:, 1], pos[:, 2], "-",
                    color=colore or "#1b92cd", linewidth=1.8, label=corpo.nome)
            ax.scatter(pos[-1, 0], pos[-1, 1], pos[-1, 2], s=60,
                       color=colore or "#1b92cd", edgecolors="black")

    # Disegna il vettore linea di vista verso la Terra
    if linea_di_vista is not None:
        n_hat = np.array(linea_di_vista, dtype=float)
        n_hat /= np.linalg.norm(n_hat)
        scala = max_r * 1.1 if max_r > 0 else 0.05
        ax.quiver(0, 0, 0, n_hat[0] * scala, n_hat[1] * scala, n_hat[2] * scala,
                  color="#983232", linewidth=2.2, arrow_length_ratio=0.15,
                  label="Linea di vista verso la Terra")

    lim = max_r * 1.2 if max_r > 0 else 0.1
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_zlim(-lim, lim)
    ax.set_xlabel("x [UA]")
    ax.set_ylabel("y [UA]")
    ax.set_zlabel("z [UA]")
    ax.set_title("Geometria 3D dell'orbita e linea di vista")
    ax.legend()

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_diagnostica_sistema(tempi_sec: np.ndarray, energie: np.ndarray,
                             distanze_m: np.ndarray, save_path: str | None = None):
    """
    Mostra l'errore relativo sull'energia totale (validazione integratore)
    e l'andamento della distanza stella-pianeta nel tempo.
    """
    tempi_giorni = np.asarray(tempi_sec) / GIORNO
    err_rel_energia = (energie - energie[0]) / np.abs(energie[0])
    distanze_ua = np.asarray(distanze_m) / UA

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.5, 6.5), sharex=True)

    ax1.plot(tempi_giorni, err_rel_energia, "-", color="#2E86DE", linewidth=1.5)
    ax1.axhline(0, color="black", linestyle=":", alpha=0.6)
    ax1.set_ylabel("$\\Delta E / |E_0|$")
    ax1.set_title("Diagnostica numerica: conservazione dell'energia e distanza orbitale")
    ax1.grid(True, alpha=0.3)

    ax2.plot(tempi_giorni, distanze_ua, "-", color="#10AC84", linewidth=1.8)
    ax2.set_xlabel("Tempo [giorni]")
    ax2.set_ylabel("Distanza Stella-Pianeta [UA]")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
def plot_confronto_parametri(lista_confronti: list[dict], save_path: str | None = None):
    """
    Visualizza i risultati finali dell'analisi confrontando per ciascun parametro:
    - Colonna sinistra: valore nominale vs valore stimato con barra d'errore (+/- 1 sigma).
    - Colonna destra: scarto normalizzato in unità di sigma (test di compatibilità).
    """
    n_par = len(lista_confronti)
    fig = plt.figure(figsize=(12.5, 1.7 * n_par + 1.2))
    gs = fig.add_gridspec(n_par, 2, width_ratios=[1.35, 1.0], hspace=0.55, wspace=0.28)

    scarti_sigma = []
    nomi_brevi = []

    for idx, item in enumerate(lista_confronti):
        ax = fig.add_subplot(gs[idx, 0])
        nom = item["nominale"]
        stima = item["stimato"]
        err = item["errore"]
        unita = item["unita"]

        scarto = (stima - nom) / err if err > 0 else 0.0
        scarti_sigma.append(scarto)
        nomi_brevi.append(item["etichetta"])

        ax.axvline(nom, color="#2E86DE", linestyle="--", linewidth=2,
                   label="Nominale" if idx == 0 else None)
        ax.errorbar(stima, 0, xerr=err, fmt="o", color="#983232",
                    ecolor="#983232", elinewidth=2, capsize=5, markersize=7,
                    label="Stima Fit $\\pm 1\\sigma$" if idx == 0 else None)

        span = max(abs(stima - nom) + 2.2 * err, 3.0 * err)
        centro = 0.5 * (nom + stima)
        ax.set_xlim(centro - span, centro + span)
        ax.set_yticks([])
        ax.set_xlabel(f"{item['etichetta']} [{unita}]", fontsize=9.5)
        ax.set_title(
            f"{item['etichetta']}: nom = {nom:.4g} | stima = {stima:.4g} $\\pm$ {err:.2g} {unita}",
            loc="left", fontsize=9.5, fontweight="bold"
        )
        ax.grid(True, axis="x", alpha=0.3)
        if idx == 0:
            ax.legend(loc="upper right", fontsize=8.5)

    # Pannello destro unico: compatibilità statistica in unità di sigma
    ax_pull = fig.add_subplot(gs[:, 1])
    y_pos = np.arange(n_par)[::-1]

    ax_pull.axvspan(-1, 1, color="#10AC84", alpha=0.18, label="Fascia $\\pm 1\\sigma$ (ottimo accordo)")
    ax_pull.axvspan(-2, -1, color="#F39C12", alpha=0.12)
    ax_pull.axvspan(1, 2, color="#F39C12", alpha=0.12, label="Fascia $\\pm 2\\sigma$")
    ax_pull.axvline(0, color="black", linestyle="-", linewidth=1.2)

    ax_pull.errorbar(scarti_sigma, y_pos, xerr=1.0, fmt="s", color="#983232",
                     ecolor="#983232", elinewidth=1.8, capsize=4, markersize=7)

    ax_pull.set_yticks(y_pos)
    ax_pull.set_yticklabels(nomi_brevi, fontsize=10)
    ax_pull.set_xlim(-3.2, 3.2)
    ax_pull.set_xlabel("Scarto normalizzato $(X_{\\mathrm{stima}} - X_{\\mathrm{nom}}) / \\sigma$")
    ax_pull.set_title("Compatibilità statistica (Pull)", fontsize=10.5, fontweight="bold")
    ax_pull.grid(True, alpha=0.3)
    ax_pull.legend(loc="lower right", fontsize=8.5)

    fig.suptitle("Riepilogo Risultati Finali: Spettroscopia Doppler su 51 Pegasi",
                 fontsize=12.5, fontweight="bold", y=1.01)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()