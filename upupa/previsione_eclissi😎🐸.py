"""
previsione_eclissi.py
Simulazione a 10 anni (2027-2037) del sistema Terra-Luna perturbato dal Sole
e dai pianeti principali per la previsione delle eclissi solari tramite
calcolo degli angoli solidi apparenti e della parallasse geocentrica.
"""

from datetime import datetime, timedelta
import numpy as np
import matplotlib.pyplot as plt

from corpi import corpo_celeste
from sistema_1 import SistemaPlanetario
from costanti import EFFEMERIDI_2027, GIORNO, ANNO, crea_dir
from sim_terra_luna import crea_terra_e_luna

nf = "output/sistema_solare/previsione_eclissi_2027-2040😎🐸"  # Cartella per salvare grafici e txt
crea_dir(nf)

EPOCA_INIZIALE = datetime(2027, 1, 1, 0, 0, 0)


def area_intersezione_cerchi(r1: float, r2: float, d: float) -> float:
    """
    Calcola l'area (o angolo solido in approssimazione piccolo angolo)
    dell'intersezione tra due dischi di raggi angolari r1 e r2
    i cui centri distano d.
    """
    if d >= r1 + r2:
        return 0.0
    if d <= abs(r1 - r2):
        return np.pi * min(r1, r2) ** 2

    part1 = r1**2 * np.arccos((d**2 + r1**2 - r2**2) / (2.0 * d * r1))
    part2 = r2**2 * np.arccos((d**2 + r2**2 - r1**2) / (2.0 * d * r2))
    part3 = 0.5 * np.sqrt((-d + r1 + r2) * (d + r1 - r2) * (d - r1 + r2) * (d + r1 + r2))
    return float(part1 + part2 - part3)


def analizza_eclissi(
    terra: corpo_celeste,
    luna: corpo_celeste,
    sole: corpo_celeste,
    tempi: np.ndarray,
):
    """
    Analizza le cronologie di Sole, Terra e Luna, calcola ad ogni istante
    angoli solidi e separazione angolare, e raggruppa gli eventi di eclissi.
    """
    pos_t = np.array(terra.cronologia_posizioni)
    pos_l = np.array(luna.cronologia_posizioni)
    pos_s = np.array(sole.cronologia_posizioni)

    # Vettori geocentrici (dalla Terra verso Sole e Luna)
    r_ts = pos_s - pos_t
    r_tl = pos_l - pos_t

    d_ts = np.linalg.norm(r_ts, axis=1)
    d_tl = np.linalg.norm(r_tl, axis=1)

    # Separazione angolare theta tra centro del Sole e centro della Luna [rad]
    cos_theta = np.sum(r_ts * r_tl, axis=1) / (d_ts * d_tl)
    theta = np.arccos(np.clip(cos_theta, -1.0, 1.0))

    # Raggi angolari apparenti [rad] e angoli solidi [sr]
    alpha_s = np.arcsin(sole.raggio / d_ts)
    alpha_l = np.arcsin(luna.raggio / d_tl)
    omega_s = 2.0 * np.pi * (1.0 - np.cos(alpha_s))
    omega_l = 2.0 * np.pi * (1.0 - np.cos(alpha_l))

    # Parallasse orizzontale differenziale (tiene conto del raggio finito della Terra)
    parallasse = np.arcsin(terra.raggio / d_tl) - np.arcsin(terra.raggio / d_ts)

    # Condizione di eclissi visibile da almeno un punto della superficie terrestre:
    # Luna davanti al Sole (d_tl < d_ts) e separazione entro la somma dei raggi + parallasse
    in_eclissi = (d_tl < d_ts) & (theta < (alpha_s + alpha_l + parallasse))

    # Calcolo istante per istante della frazione massima di angolo solido solare oscurato
    frazione_oscurata = np.zeros_like(tempi)
    indici_attivi = np.where(in_eclissi)[0]

    for idx in indici_attivi:
        theta_migliore = max(0.0, theta[idx] - parallasse[idx])
        intersezione = area_intersezione_cerchi(alpha_s[idx], alpha_l[idx], theta_migliore)
        area_sole = np.pi * alpha_s[idx] ** 2
        frazione_oscurata[idx] = min(1.0, intersezione / area_sole)

    # Raggruppa gli istanti consecutivi in singoli eventi di eclissi
    eventi = []
    i = 0
    n = len(tempi)
    while i < n:
        if in_eclissi[i]:
            inizio = i
            while i < n and in_eclissi[i]:
                i += 1
            fine = i - 1

            # Istante di massimo oscuramento (minima separazione angolare)
            idx_picco = inizio + int(np.argmin(theta[inizio : fine + 1]))
            theta_min_globo = max(0.0, theta[idx_picco] - parallasse[idx_picco])
            rapporto_omega = omega_l[idx_picco] / omega_s[idx_picco]

            # Classificazione del tipo di eclissi al picco
            if theta_min_globo <= abs(alpha_l[idx_picco] - alpha_s[idx_picco]):
                tipo = "Totale" if alpha_l[idx_picco] >= alpha_s[idx_picco] else "Anulare"
            else:
                tipo = "Parziale"

            data_picco = EPOCA_INIZIALE + timedelta(seconds=float(tempi[idx_picco]))

            eventi.append({
                "idx_inizio": inizio,
                "idx_picco": idx_picco,
                "idx_fine": fine,
                "data_picco": data_picco,
                "data_file": data_picco.strftime("%Y-%m-%d"),
                "data_leggibile": data_picco.strftime("%d/%m/%Y %H:%M"),
                "tempo_picco_anni": tempi[idx_picco] / ANNO,
                "tempo_picco_giorni": tempi[idx_picco] / GIORNO,
                "durata_ore": (tempi[fine] - tempi[inizio]) / 3600.0,
                "tipo": tipo,
                "frazione_omega_oscurata": float(frazione_oscurata[idx_picco]),
                "rapporto_omega": float(rapporto_omega),
                "theta_min_gradi": float(np.degrees(theta[idx_picco])),
            })
        else:
            i += 1

    serie = {
        "tempi_anni": tempi / ANNO,
        "theta_gradi": np.degrees(theta),
        "alpha_s_arcmin": np.degrees(alpha_s) * 60.0,
        "alpha_l_arcmin": np.degrees(alpha_l) * 60.0,
        "omega_s": omega_s,
        "omega_l": omega_l,
        "rapporto_omega": omega_l / omega_s,
        "parallasse_gradi": np.degrees(parallasse),
        "frazione_oscurata": frazione_oscurata,
        "r_ts": r_ts,
        "r_tl": r_tl,
    }
    return eventi, serie


if __name__ == "__main__":
    # ==============================================================================
    # 1. SIMULAZIONE DEI PROSSIMI 10 ANNI (2027 - 2037)
    # ==============================================================================
    sole = corpo_celeste(
        "Sole",
        EFFEMERIDI_2027["Sole"]["massa"],
        EFFEMERIDI_2027["Sole"]["raggio"],
        EFFEMERIDI_2027["Sole"]["posizione"],
        EFFEMERIDI_2027["Sole"]["velocita"],
        EFFEMERIDI_2027["Sole"]["colore"],
    )

    terra, luna = crea_terra_e_luna(eliocentrico=True)

    # Includiamo Venere, Marte e Giove per perturbazioni realistiche sui nodi lunari
    pianeti_perturbatori = [
        corpo_celeste(
            nome,
            EFFEMERIDI_2027[nome]["massa"],
            EFFEMERIDI_2027[nome]["raggio"],
            EFFEMERIDI_2027[nome]["posizione"],
            EFFEMERIDI_2027[nome]["velocita"],
            EFFEMERIDI_2027[nome]["colore"],
        )
        for nome in ["Venere", "Marte", "Giove", "Saturno", "Urano", "Nettuno", "Mercurio"]
    ]

    sistema = SistemaPlanetario(sole, [terra, luna] + pianeti_perturbatori)
    sistema.sposta_nel_centro_di_massa()

    # Passo temporale di 0.5 ora su 13 anni (~113.952 passi)
    anni_sim = 13.0
    n_passi = int(anni_sim * 365.25 * 48)
    print(f"Avvio simulazione di {anni_sim:.0f} anni ({n_passi} passi da 0.5 ore)...")
    sistema.simula(tempo_totale=anni_sim * ANNO, n_passi=n_passi, metodo="solve_ivp")

    tempi = np.array(sistema.cronologia_tempo)
    eventi, serie = analizza_eclissi(terra, luna, sole, tempi)

    # Costruzione del report testuale (stampato a schermo e salvato in .txt)
    righe_report = [
        f"PREVISIONE ECLISSI SOLARI (2027 - 2040)",
        f"Trovate {len(eventi)} eclissi solari nei prossimi {anni_sim:.0f} anni:",
        "-" * 92,
        f"{'#':<3} {'Data Picco (UTC)':<18} {'Tipo':<10} {'Oscuramento':<13} {'Omega_L/Omega_S':<16} {'Sep. min [°]':<14} {'Durata [h]'}",
        "-" * 92,
    ]
    for k, ev in enumerate(eventi, start=1):
        righe_report.append(
            f"{k:<3} {ev['data_leggibile']:<18} {ev['tipo']:<10} "
            f"{ev['frazione_omega_oscurata']*100:>6.1f}%       "
            f"{ev['rapporto_omega']:<16.3f} {ev['theta_min_gradi']:<14.3f} {ev['durata_ore']:.1f}"
        )
    righe_report.append("-" * 92)

    testo_report = "\n".join(righe_report)
    print("\n" + testo_report)

    percorso_txt = f"{nf}/risultati_eclissi_2027-2040.txt"
    with open(percorso_txt, "w", encoding="utf-8") as f:
        f.write(testo_report + "\n")
    print(f"\nReport salvato in: {percorso_txt}")

    # ==============================================================================
    # 2. GRAFICO 1: TIMELINE DELLE STAGIONI DELLE ECLISSI (13 ANNI)
    # ==============================================================================
    colori_tipo = {"Totale": "#E55039", "Anulare": "#F39C12", "Parziale": "#2E86DE"}
    marker_tipo = {"Totale": "o", "Anulare": "s", "Parziale": "^"}

    fig, ax = plt.subplots(figsize=(12, 4.8))

    for tipo in ["Parziale", "Anulare", "Totale"]:
        sottoinsieme = [ev for ev in eventi if ev["tipo"] == tipo]
        if sottoinsieme:
            anni_ev = [2027.0 + ev["tempo_picco_anni"] for ev in sottoinsieme]
            oscuramenti = [ev["frazione_omega_oscurata"] * 100.0 for ev in sottoinsieme]
            ax.vlines(anni_ev, 0, oscuramenti, color=colori_tipo[tipo], alpha=0.5, linewidth=1.4)
            ax.scatter(
                anni_ev,
                oscuramenti,
                color=colori_tipo[tipo],
                marker=marker_tipo[tipo],
                s=75,
                zorder=4,
                label=f"Eclissi {tipo} ({len(sottoinsieme)})",
            )

    ax.set_xlabel("Anno")
    ax.set_ylabel("Frazione max angolo solido solare oscurato [%]")
    ax.set_title("Previsione Eclissi Solari (2027 - 2040) — Stagioni delle Eclissi ogni ~5.7 mesi")
    ax.set_ylim(0, 112)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(f"{nf}/Previsione_Eclissi_13_Anni.png", dpi=300, bbox_inches="tight")
    plt.show()

    # ==============================================================================
    # 3. GRAFICO 2: RAPPORTO DEGLI ANGOLI SOLIDI (OMEGA_LUNA / OMEGA_SOLE)
    # ==============================================================================
    fig, ax = plt.subplots(figsize=(12, 4.5))

    ax.plot(
        2027.0 + serie["tempi_anni"],
        serie["rapporto_omega"],
        color="#576574",
        linewidth=0.9,
        alpha=0.85,
        label=r"Rapporto $\Omega_{\mathrm{Luna}}(t) / \Omega_{\mathrm{Sole}}(t)$",
    )
    ax.axhline(
        1.0,
        color="black",
        linestyle="--",
        linewidth=1.1,
        label=r"Soglia $\Omega_L = \Omega_S$ (Totale sopra, Anulare sotto)",
    )

    for ev in eventi:
        if ev["tipo"] in ("Totale", "Anulare"):
            ax.scatter(
                2027.0 + ev["tempo_picco_anni"],
                ev["rapporto_omega"],
                color=colori_tipo[ev["tipo"]],
                s=70,
                zorder=5,
            )

    ax.set_xlabel("Anno")
    ax.set_ylabel(r"$\Omega_{\mathrm{Luna}} / \Omega_{\mathrm{Sole}}$")
    ax.set_title("Confronto Angoli Solidi Apparenti: perché alcune eclissi sono Totali e altre Anulari")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(f"{nf}/Rapporto_Angoli_Solidi_Eclissi.png", dpi=300, bbox_inches="tight")
    plt.show()

    # ==============================================================================
    # 4. GRAFICO 3: ZOOM GEOMETRICO PER OGNI ECLISSI TROVATA
    # ==============================================================================
    print(f"Salvataggio dei grafici singoli per tutte le {len(eventi)} eclissi...")
    z_hat = np.array([0.0, 0.0, 1.0])

    for k, ev in enumerate(eventi, start=1):
        idx_c = ev["idx_picco"]
        i_start = max(0, idx_c - 6)
        i_end = min(len(tempi), idx_c + 7)
        finestra = slice(i_start, i_end)  # +/- 6 ore attorno al picco

        # Proiezione angolare della Luna rispetto al Sole in arcominuti (piano eclittico)
        u_sole = serie["r_ts"][finestra] / np.linalg.norm(serie["r_ts"][finestra], axis=1, keepdims=True)
        u_luna = serie["r_tl"][finestra] / np.linalg.norm(serie["r_tl"][finestra], axis=1, keepdims=True)

        est_hat = np.cross(z_hat, u_sole)
        est_hat /= np.linalg.norm(est_hat, axis=1, keepdims=True)
        nord_hat = np.cross(u_sole, est_hat)

        dx_arcmin = np.degrees(np.sum((u_luna - u_sole) * est_hat, axis=1)) * 60.0
        dy_arcmin = np.degrees(np.sum((u_luna - u_sole) * nord_hat, axis=1)) * 60.0

        r_sole_arcmin = serie["alpha_s_arcmin"][idx_c]
        r_luna_arcmin = serie["alpha_l_arcmin"][idx_c]
        par_arcmin = serie["parallasse_gradi"][idx_c] * 60.0

        fig, (ax_sky, ax_curve) = plt.subplots(1, 2, figsize=(12, 5.2))

        # Pannello sinistro: transito nel cielo (vista geocentrica + fascia di parallasse)
        cerchio_sole = plt.Circle(
            (0, 0),
            r_sole_arcmin,
            color="#FDB813",
            alpha=0.85,
            label=f"Disco Solare ({r_sole_arcmin:.1f}')",
        )
        cerchio_parallasse = plt.Circle(
            (0, 0),
            r_sole_arcmin + r_luna_arcmin + par_arcmin,
            color="gray",
            fill=False,
            linestyle="--",
            label="Limite visibilità sul globo (con parallasse)",
        )
        ax_sky.add_patch(cerchio_sole)
        ax_sky.add_patch(cerchio_parallasse)

        ax_sky.plot(dx_arcmin, dy_arcmin, "-o", color="#2C3E50", markersize=4, label="Traiettoria Luna (1 punto/mezz'ora)")
        idx_rel = idx_c - i_start
        cerchio_luna_picco = plt.Circle(
            (dx_arcmin[idx_rel], dy_arcmin[idx_rel]),
            r_luna_arcmin,
            color="#7F8C8D",
            alpha=0.55,
            label=f"Disco Lunare al picco ({r_luna_arcmin:.1f}')",
        )
        ax_sky.add_patch(cerchio_luna_picco)

        lim_sky = r_sole_arcmin + r_luna_arcmin + par_arcmin + 15.0
        ax_sky.set_xlim(-lim_sky, lim_sky)
        ax_sky.set_ylim(-lim_sky, lim_sky)
        ax_sky.set_aspect("equal", adjustable="box")
        ax_sky.set_xlabel("Separazione longitudinale [arcominuti]")
        ax_sky.set_ylabel("Latitudine eclittica [arcominuti]")
        ax_sky.set_title(f"Transito Lunare — Eclissi {ev['tipo']} ({ev['data_leggibile']})")
        ax_sky.grid(True, linestyle="--", alpha=0.4)
        ax_sky.legend(loc="upper right", fontsize=8.5)

        # Pannello destro: curva temporale dell'angolo solido oscurato
        ore_rel = (tempi[finestra] - tempi[idx_c]) / 1800.0  # 0.5 ore
        ax_curve.plot(ore_rel, serie["frazione_oscurata"][finestra] * 100.0, "-o", color="#E55039", linewidth=1.8)
        ax_curve.set_xlabel("Ore rispetto al massimo dell'eclissi")
        ax_curve.set_ylabel("Angolo solido solare oscurato [%]")
        ax_curve.set_title(f"Oscuramento Max: {ev['frazione_omega_oscurata']*100:.1f}%")
        ax_curve.set_ylim(-5, 108)
        ax_curve.grid(True, linestyle="--", alpha=0.4)

        plt.tight_layout()
        nome_png = f"{nf}/eclissi_{ev['data_file']}_{ev['tipo'].lower()}.png"
        plt.savefig(nome_png, dpi=300, bbox_inches="tight")
        plt.close(fig)

    print("Fatto! Tutti i grafici delle eclissi sono stati salvati.")