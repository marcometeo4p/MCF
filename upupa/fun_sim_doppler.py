import numpy as np
import matplotlib.pyplot as plt
from scipy import optimize


def v_radiale(t, A, w, phi):
    """Modello fisico: v_r(t) = A * cos(w * t + phi)."""
    return A * np.cos(w * t + phi)


def simula_dati(t_sorgente, v_sorgente, n_misure, errore_spettrografo, seed=42):
    """
    Campiona una curva continua (analitica o da N-body) in n_misure punti casuali
    e aggiunge rumore gaussiano.
    """
    np.random.seed(seed)
    t_dati = np.sort(np.random.uniform(np.min(t_sorgente), np.max(t_sorgente), n_misure))
    
    # Valori esatti nei tempi estratti + rumore gaussiano
    v_teorica = np.interp(t_dati, t_sorgente, v_sorgente)
    v_err = np.full(n_misure, errore_spettrografo)
    v_misurata = v_teorica + np.random.normal(0, errore_spettrografo, size=n_misure)
    
    return t_dati, v_misurata, v_err


def fit_doppler(t_dati, v_misurata, v_err, P_init, phi_init=0.0):
    """Esegue il fit passando P_init e phi_init come parametri iniziali."""
    A_init = 0.5 * (np.max(v_misurata) - np.min(v_misurata))
    w_init = 2 * np.pi / P_init
    p0 = [A_init, w_init, phi_init]

    par, pcov = optimize.curve_fit(
        v_radiale, t_dati, v_misurata,
        p0=p0, sigma=v_err, absolute_sigma=True
    )
    perr = np.sqrt(np.diag(pcov))

    # Periodo e propagazione errore
    P_fit = 2 * np.pi / par[1]
    P_err = (2 * np.pi / (par[1] ** 2)) * perr[1]

    # Chi-quadro ridotto
    residui = v_misurata - v_radiale(t_dati, *par)
    chi2_rid = np.sum((residui / v_err) ** 2) / (len(t_dati) - len(par))
    residui = v_misurata - v_radiale(t_dati, *par)

    return {
        "par": par, "perr": perr,
        "A": par[0], "A_err": perr[0],
        "T": P_fit,  "T_err": P_err,
        "P": P_fit,  "P_err": P_err,
        "phi": par[2], "phi_err": perr[2],
        "chi2_rid": chi2_rid,
        "residui":residui
    }


def plot_fit_doppler(
    t_dati: np.ndarray,
    v_dati: np.ndarray,
    v_err: np.ndarray,
    risultati: dict,
    curva_vera: tuple[np.ndarray, np.ndarray] | None = None,
    unita_tempo: str = "giorni",
    save_path: str | None = None,
) -> None:
    """Genera il grafico del fit con pannello inferiore dei residui."""
    t_plot = np.linspace(np.min(t_dati), np.max(t_dati), 1000)

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(10, 7.5), sharex=True, gridspec_kw={"height_ratios":[2,1]}
    )

    # Pannello superiore: dati e modelli
    ax1.errorbar(t_dati, v_dati, yerr=v_err, fmt="o", color="#983232", label="Dati simulati (con rumore)")
    if curva_vera is not None:
        ax1.plot(curva_vera[0], curva_vera[1], "--", color="gray", linewidth=1.5, label="Segnale vero (senza rumore)")
    ax1.plot(t_plot, v_radiale(t_plot, *risultati["par"]), "-", color="#1b92cd", linewidth=2, label="Fit $A\\cos(\\omega t + \\phi)$")

    ax1.axhline(0, color="black", linestyle=":", alpha=0.5)
    ax1.set_ylabel("Velocità radiale [m/s]")
    ax1.set_title("Esito simulazione", pad=85)  # Spazio extra per ospitare la legenda sopra il grafico

    # Testo dei parametri formattato su due righe compatte
    titolo_legenda = (
        f"Parametri Fit ($\\chi^2_{{\\nu}} = {risultati['chi2_rid']:.2f}$):\n"
        f"$A = {risultati['A']:.1f} \\pm {risultati['A_err']:.1f}$ m/s   |   "
        f"$T = {risultati['T']:.2f} \\pm {risultati['T_err']:.2f}$ {unita_tempo}   |   "
        f"$\\phi = {risultati['phi']:.2f} \\pm {risultati['phi_err']:.2f}$ rad"
    )

    leg = ax1.legend(
        title=titolo_legenda,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.02, 1.0, 0.1),
        mode="expand",
        ncol=3,
        frameon=True,
        fontsize=9.5,
        title_fontsize=10,
    )
    leg._legend_box.align = "left"

    ax1.grid(True, alpha=0.3)

    # Pannello inferiore: residui
    ax2.errorbar(t_dati, risultati["residui"], yerr=v_err, fmt="o", color="#983232", alpha=0.8)
    ax2.axhline(0, color="#1b92cd", linestyle="-", linewidth=1.5)
    ax2.set_xlabel(f"Tempo [{unita_tempo}]")
    ax2.set_ylabel("Residui [m/s]")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=150)
    plt.show()


def mostra_risultati(t_dati, v_misurata, v_err, res, t_vero=None, v_vero=None, veri=None, save_path=None):
    """Stampa il report a terminale e mostra il grafico del fit."""
    print("=== RISULTATI FIT ===")
    if veri:
        print(f"Ampiezza A : vero = {veri['A']:.2f} m/s   | fit = {res['A']:.2f} ± {res['A_err']:.2f} m/s")
        print(f"Periodo  P : vero = {veri['T']:.3f} gg    | fit = {res['P']:.3f} ± {res['P_err']:.3f} gg")
        print(f"Fase   phi : vero = {veri['phi']:.2f} rad   | fit = {res['phi']:.2f} ± {res['phi_err']:.2f} rad")
    else:
        print(f"Ampiezza A : {res['A']:.2f} ± {res['A_err']:.2f} m/s")
        print(f"Periodo  P : {res['P']:.3f} ± {res['P_err']:.3f} gg")
        print(f"Fase   phi : {res['phi']:.2f} ± {res['phi_err']:.2f} rad")
    print(f"Chi2 / ndf = {res['chi2_rid']:.2f}")
    plot_fit_doppler(t_dati, v_misurata, v_err, res, [t_vero, v_vero], save_path=save_path)
    
    
    '''t_plot = np.linspace(np.min(t_dati), np.max(t_dati), 1000)
    plt.figure(figsize=(10, 6))
    plt.errorbar(t_dati, v_misurata, yerr=v_err, fmt='o', color='#983232', label='Dati simulati (con rumore)')
    
    if t_vero is not None and v_vero is not None:
        plt.plot(t_vero, v_vero, '--', color='gray', linewidth=1.5, label='Segnale vero (senza rumore)')
        
    plt.plot(t_plot, v_radiale(t_plot, *res["par"]), '-', color='#1b92cd', linewidth=2, label='Fit $A\\cos(\\omega t + \\phi)$')
    plt.axhline(0, color='black', linestyle=':', alpha=0.5)
    plt.xlabel('Tempo [giorni]')
    plt.ylabel('Velocità radiale [m/s]')
    plt.title(f"Simulazione esopianeta: $A = {res['A']:.1f} \\pm {res['A_err']:.1f}$ m/s, $P = {res['P']:.2f} \\pm {res['P_err']:.2f}$ gg")
    plt.legend()
    plt.grid(True, alpha=0.3)
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
    plt.show()'''

