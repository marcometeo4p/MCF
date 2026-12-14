"""
2_analisi_51_pegasi.py
Carica la simulazione salvata di 51 Pegasi, produce i grafici orbitali e diagnostici,
esegue l'esperimento di spettroscopia Doppler dalla linea di vista reale della Terra
e stima semiasse maggiore, massa minima e massa reale con relative incertezze.
"""

import numpy as np
import matplotlib.pyplot as plt

from costanti import (
    G_SI, UA, GIORNO, R_SOLE, M_GIOVE,
    secondi_a_giorni, metri_a_ua, kg_a_masse_gioviane,
    gradi_a_rad, crea_dir
)
from sistema_1 import SistemaPlanetario
from fun_sim_doppler import v_radiale, simula_dati, fit_doppler, mostra_risultati
#from grafici import plot_danza_sole
out="studio_51_pegasi🎠⚡☀️"
from grafici1 import (
    plot_orbite_2d,
    plot_wobble_stella,
    plot_orbita_3d,
    plot_diagnostica_sistema,
    plot_confronto_parametri,
)


def calcola_serie_diagnostiche(sistema: SistemaPlanetario):
    """Calcola energia meccanica totale e distanza stella-pianeta ad ogni istante salvato."""
    stella, pianeta = sistema.corpi[0], sistema.corpi[1]
    pos_s = np.array(stella.cronologia_posizioni)
    vel_s = np.array(stella.cronologia_velocita)
    pos_p = np.array(pianeta.cronologia_posizioni)
    vel_p = np.array(pianeta.cronologia_velocita)

    distanze = np.linalg.norm(pos_p - pos_s, axis=1)
    ec_s = 0.5 * stella.massa * np.sum(vel_s**2, axis=1)
    ec_p = 0.5 * pianeta.massa * np.sum(vel_p**2, axis=1)
    ep = -sistema.G * stella.massa * pianeta.massa / distanze

    energie = ec_s + ec_p + ep
    return energie, distanze


def stima_parametri_pianeta(K: float, K_err: float, P_giorni: float, P_err_giorni: float,
                            massa_stella: float, inc_deg: float, inc_err_deg: float = 2.0):
    """
    Deduce semiasse maggiore a, massa minima (m_p * sin i) e massa reale m_p
    a partire dai parametri del fit Doppler e dall'inclinazione orbitale.
    """
    P_sec = P_giorni * GIORNO
    P_err_sec = P_err_giorni * GIORNO

    # 1. Semiasse maggiore dalla 3a legge di Keplero
    a_m = ((G_SI * massa_stella * P_sec**2) / (4.0 * np.pi**2)) ** (1.0 / 3.0)
    a_ua = metri_a_ua(a_m)
    a_err_ua = a_ua * (2.0 / 3.0) * (P_err_sec / P_sec)

    # 2. Massa minima: m_p * sin(i)
    m_sini_kg = K * ((P_sec * massa_stella**2) / (2.0 * np.pi * G_SI)) ** (1.0 / 3.0)
    err_rel_msini = np.sqrt((K_err / K) ** 2 + ((1.0 / 3.0) * (P_err_sec / P_sec)) ** 2)
    m_sini_mj = kg_a_masse_gioviane(m_sini_kg)
    m_sini_err_mj = m_sini_mj * err_rel_msini

    # 3. Massa reale nota l'inclinazione i della linea di vista terrestre
    inc_rad = gradi_a_rad(inc_deg)
    inc_err_rad = gradi_a_rad(inc_err_deg)
    sin_i = np.sin(inc_rad)

    m_vera_mj = m_sini_mj / sin_i
    err_rel_inc = inc_err_rad / np.tan(inc_rad)
    m_vera_err_mj = m_vera_mj * np.sqrt(err_rel_msini**2 + err_rel_inc**2)

    return {
        "a_ua": a_ua, "a_err_ua": a_err_ua,
        "m_sini_mj": m_sini_mj, "m_sini_err_mj": m_sini_err_mj,
        "m_vera_mj": m_vera_mj, "m_vera_err_mj": m_vera_err_mj,
    }


def salva_risultati_txt(percorso_txt: str, lista_confronti: list[dict],
                        risultati_fit: dict, inc_deg: float, inc_err_deg: float):
    """Salva un report testuale ordinato dei risultati finali in formato .txt."""
    righe = [
        "=" * 82,
        "REPORT ANALISI SPETTROSCOPIA DOPPLER - SISTEMA 51 PEGASI",
        "=" * 82,
        f"Inclinazione orbitale reale assunta : i = {inc_deg:.1f} +/- {inc_err_deg:.1f} deg",
        f"Qualità del fit sinusoidale       : Chi2 ridotto = {risultati_fit['chi2_rid']:.3f}",
        f"Fase iniziale stimata (phi)        : {risultati_fit['phi']:.3f} +/- {risultati_fit['phi_err']:.3f} rad",
        "-" * 82,
        f"{'Parametro':<26} | {'Nominale':<12} | {'Stima +/- Errore':<22} | {'Scarto [sigma]'}",
        "-" * 82,
    ]

    for item in lista_confronti:
        nome_col = f"{item['etichetta']} [{item['unita']}]"
        stima_str = f"{item['stimato']:.4f} +/- {item['errore']:.4f}"
        scarto = (item["stimato"] - item["nominale"]) / item["errore"]
        righe.append(
            f"{nome_col:<26} | {item['nominale']:<12.4f} | {stima_str:<22} | {scarto:+.2f} sigma"
        )

    righe.append("=" * 82)

    testo_finale = "\n".join(righe) + "\n"
    with open(percorso_txt, "w", encoding="utf-8") as f:
        f.write(testo_finale)

    print("\n" + testo_finale)
    print(f"Report salvato in: {percorso_txt}")


def plot_analisi_doppler_avanzata(t_giorni, t_dati, v_mis, v_err, res, sistema, save_path=None):
    """
    Grafico extra:
    - Sinistra: Curva di velocità radiale ripiegata in fase (phase-folded).
    - Destra: Confronto tra diverse inclinazioni orbitali (90°, 79.6°, 30°).
    """
    P_fit = res["P"]
    fase_dati = (t_dati % P_fit) / P_fit
    fase_modello = np.linspace(0.0, 1.0, 500)
    v_modello_fase = v_radiale(fase_modello * P_fit, *res["par"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))

    ax1.errorbar(fase_dati, v_mis, yerr=v_err, fmt="o", color="#983232",
                 alpha=0.85, label="Osservazioni ripiegate in fase")
    ax1.plot(fase_modello, v_modello_fase, "-", color="#1b92cd", linewidth=2.2,
             label=f"Modello fit ($P = {P_fit:.3f}$ gg)")
    ax1.axhline(0, color="black", linestyle=":", alpha=0.5)
    ax1.set_xlabel(r"Fase orbitale $\varphi = (t \ \mathrm{mod} \ P) / P$")
    ax1.set_ylabel("Velocità radiale [m/s]")
    ax1.set_title("Curva di velocità radiale ripiegata in fase")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    maschera = t_giorni <= 10.0
    for inc_test, stile, label in [
        (90.0, "--", "$i = 90.0^\\circ$ (di taglio, $\\sin i = 1.00$)"),
        (79.6, "-",  "$i = 79.6^\\circ$ (linea di vista reale Terra)"),
        (30.0, ":",  "$i = 30.0^\\circ$ (orbita inclinata, $\\sin i = 0.50$)"),
    ]:
        rad = gradi_a_rad(inc_test)
        los = [np.sin(rad), 0.0, np.cos(rad)]
        vr_test = sistema.velocita_radiale_stella(indice_stella=0, linea_di_vista=los)
        ax2.plot(t_giorni[maschera], vr_test[maschera], linestyle=stile, linewidth=2, label=label)

    ax2.axhline(0, color="black", linestyle=":", alpha=0.4)
    ax2.set_xlabel("Tempo [giorni]")
    ax2.set_ylabel("Velocità radiale stella [m/s]")
    ax2.set_title("Degenerazione geometrica $\\sin i$ (prime 2 orbite)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8.5)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def main():
    crea_dir(out)

    # 1. Caricamento del sistema simulato
    sistema = SistemaPlanetario.carica(f"{out}/51_pegasi.npz")
    stella = sistema.corpi[0]
    pianeta = sistema.corpi[1]
    t_sec = np.array(sistema.cronologia_tempo)
    t_giorni = secondi_a_giorni(t_sec)

    # 2. Analisi diagnostica e 4 grafici orbitali da grafici.py
    energie, distanze = calcola_serie_diagnostiche(sistema)

    # Linea di vista reale della Terra rispetto al piano orbitale di 51 Pegasi b:
    # Inclinazione osservata i = 79.6 +/- 2.0 deg (Martins et al. 2015)
    inc_reale_deg = 79.6
    inc_err_deg = 2.0
    inc_rad = gradi_a_rad(inc_reale_deg)
    linea_di_vista_terra = [np.sin(inc_rad), 0.0, np.cos(inc_rad)]
    crea_dir(f"{out}/grafici_51_pegasi")
    plot_orbite_2d(
        sistema,
        titolo="Sistema 51 Pegasi - Orbita nel piano XY",
        save_path=f"{out}/grafici_51_pegasi/1_orbita_2d.png",
    )
    #plot_danza_sole(sistema,indice_stella=0,salva=True, nome_file=f"{out}/grafici_51_pegasi/2_wobble_stella.png")
    plot_wobble_stella(
        sistema,
        indice_stella=0,
        save_path=f"{out}/grafici_51_pegasi/2_wobble_stella.png",
    )
    plot_orbita_3d(
        sistema,
        linea_di_vista=linea_di_vista_terra,
        save_path=f"{out}/grafici_51_pegasi/3_orbita_3d.png",
    )
    plot_diagnostica_sistema(
        t_sec,
        energie,
        distanze,
        save_path=f"{out}/grafici_51_pegasi/4_diagnostica.png",
    )

    # 3. Spettroscopia Doppler dalla linea di vista reale della Terra
    vr_vera_terra = sistema.velocita_radiale_stella(
        indice_stella=0,
        linea_di_vista=linea_di_vista_terra,
    )

    K_vero_terra = 0.5 * (np.max(vr_vera_terra) - np.min(vr_vera_terra))
    P_vero_giorni = 4.2308

    t_dati, v_mis, v_err = simula_dati(
        t_sorgente=t_giorni,
        v_sorgente=vr_vera_terra,
        n_misure=45,
        errore_spettrografo=10.0,
        seed=42,
    )

    risultati_fit = fit_doppler(
        t_dati=t_dati,
        v_misurata=v_mis,
        v_err=v_err,
        P_init=4.0,
        phi_init=np.pi,
    )

    mostra_risultati(
        t_dati=t_dati,
        v_misurata=v_mis,
        v_err=v_err,
        res=risultati_fit,
        t_vero=t_giorni,
        v_vero=vr_vera_terra,
        veri={"A": K_vero_terra, "T": P_vero_giorni, "phi": np.pi},
        save_path=f"{out}/grafici_51_pegasi/5_fit_doppler.png",
    )

    plot_analisi_doppler_avanzata(
        t_giorni=t_giorni,
        t_dati=t_dati,
        v_mis=v_mis,
        v_err=v_err,
        res=risultati_fit,
        sistema=sistema,
        save_path=f"{out}/grafici_51_pegasi/6_doppler_fase_inclinazione.png",
    )

    # 4. Deduzione dei parametri fisici, salvataggio .txt e grafico riepilogativo
    dedotti = stima_parametri_pianeta(
        K=risultati_fit["A"],
        K_err=risultati_fit["A_err"],
        P_giorni=risultati_fit["P"],
        P_err_giorni=risultati_fit["P_err"],
        massa_stella=stella.massa,
        inc_deg=inc_reale_deg,
        inc_err_deg=inc_err_deg,
    )

    lista_confronti = [
        {
            "etichetta": "Semi-ampiezza K",
            "unita": "m/s",
            "nominale": K_vero_terra,
            "stimato": risultati_fit["A"],
            "errore": risultati_fit["A_err"],
        },
        {
            "etichetta": "Periodo P",
            "unita": "giorni",
            "nominale": P_vero_giorni,
            "stimato": risultati_fit["P"],
            "errore": risultati_fit["P_err"],
        },
        {
            "etichetta": "Semiasse a",
            "unita": "UA",
            "nominale": 0.05301,
            "stimato": dedotti["a_ua"],
            "errore": dedotti["a_err_ua"],
        },
        {
            "etichetta": "Massa minima m*sin(i)",
            "unita": "M_Giove",
            "nominale": 0.468,
            "stimato": dedotti["m_sini_mj"],
            "errore": dedotti["m_sini_err_mj"],
        },
        {
            "etichetta": "Massa reale m_p",
            "unita": "M_Giove",
            "nominale": 0.476,
            "stimato": dedotti["m_vera_mj"],
            "errore": dedotti["m_vera_err_mj"],
        },
    ]

    salva_risultati_txt(
        percorso_txt=f"{out}/grafici_51_pegasi/risultati_51_pegasi.txt",
        lista_confronti=lista_confronti,
        risultati_fit=risultati_fit,
        inc_deg=inc_reale_deg,
        inc_err_deg=inc_err_deg,
    )

    plot_confronto_parametri(
        lista_confronti=lista_confronti,
        save_path=f"{out}/grafici_51_pegasi/7_confronto_parametri_finali.png",
    )


if __name__ == "__main__":
    main()