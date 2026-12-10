"""
studio_terra_luna_fisico.py
Approccio fisico: sottrae la velocità orbitale dell'osservatore (correzione baricentrica)
e fitta congiuntamente il moto orbitale della Terra (armoniche orbitali) e l'oscillazione lunare.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import optimize

from corpi import corpo_celeste
from sistema_1 import SistemaPlanetario
from costanti import EFFEMERIDI_2027, GIORNO, ANNO, crea_dir
from sim_terra_luna import crea_terra_e_luna, estrai_sottosistema_baricentrico
from fun_sim_doppler import simula_dati, plot_fit_doppler

folder = "output/sistema_solare/doppler_luna"
crea_dir(folder)


def doppler_corretto_baricentro(osservatore: corpo_celeste, bersaglio: corpo_celeste) -> np.ndarray:
    """
    Simula una misura Doppler reale: la velocità orbitale dell'osservatore è stata
    sottratta (correzione baricentrica), mentre resta la velocità baricentrica del
    bersaglio proiettata lungo la linea di vista istantanea.
    """
    pos_oss = np.array(osservatore.cronologia_posizioni)
    pos_ber = np.array(bersaglio.cronologia_posizioni)
    vel_ber = np.array(bersaglio.cronologia_velocita)

    vettore_vista = pos_ber - pos_oss
    versore_vista = vettore_vista / np.linalg.norm(vettore_vista, axis=1, keepdims=True)
    return np.sum(vel_ber * versore_vista, axis=1)


def v_radiale_fisica_con_luna(t, v0, a1, b1, a2, b2, w_orb, A_luna, w_luna, phi_luna):
    """
    Modello fisico: moto orbitale della Terra (fondamentale + 1a armonica per eccentricità
    e rotazione della linea di vista) + oscillazione sinusoidale indotta dalla Luna.
    """
    orbita = (
        v0
        + a1 * np.cos(w_orb * t) + b1 * np.sin(w_orb * t)
        + a2 * np.cos(2.0 * w_orb * t) + b2 * np.sin(2.0 * w_orb * t)
    )
    luna = A_luna * np.cos(w_luna * t + phi_luna)
    return orbita + luna


def fit_doppler_fisico(t_dati, v_misurata, v_err, P_orb_stima=365.25, P_luna_init=27.32):
    """
    Inizializza la componente orbitale via minimi quadrati lineari e poi raffina
    congiuntamente orbita + Luna tramite curve_fit. Restituisce i dati detrendizzati
    e il dizionario compatibile con plot_fit_doppler.
    """
    w_orb_0 = 2.0 * np.pi / P_orb_stima
    X_orb = np.column_stack([
        np.ones_like(t_dati),
        np.cos(w_orb_0 * t_dati), np.sin(w_orb_0 * t_dati),
        np.cos(2.0 * w_orb_0 * t_dati), np.sin(2.0 * w_orb_0 * t_dati),
    ])
    beta_orb, _, _, _ = np.linalg.lstsq(X_orb, v_misurata, rcond=None)
    residui_orb = v_misurata - (X_orb @ beta_orb)

    w_luna_0 = 2.0 * np.pi / P_luna_init
    X_luna = np.column_stack([np.cos(w_luna_0 * t_dati), np.sin(w_luna_0 * t_dati)])
    beta_luna, _, _, _ = np.linalg.lstsq(X_luna, residui_orb, rcond=None)
    A_luna_init = float(np.clip(np.hypot(beta_luna[0], beta_luna[1]), 1.0, 40.0))
    phi_luna_init = float(np.arctan2(-beta_luna[1], beta_luna[0]))

    p0 = [
        beta_orb[0], beta_orb[1], beta_orb[2], beta_orb[3], beta_orb[4],
        w_orb_0, A_luna_init, w_luna_0, phi_luna_init,
    ]
    bounds_inf = [-np.inf, -np.inf, -np.inf, -np.inf, -np.inf, 2 * np.pi / 1200.0, 0.0, 2 * np.pi / 35.0, -np.inf]
    bounds_sup = [ np.inf,  np.inf,  np.inf,  np.inf,  np.inf, 2 * np.pi / 150.0, 100.0, 2 * np.pi / 20.0,  np.inf]

    par, pcov = optimize.curve_fit(
        v_radiale_fisica_con_luna,
        t_dati,
        v_misurata,
        p0=p0,
        sigma=v_err,
        absolute_sigma=True,
        bounds=(bounds_inf, bounds_sup),
        maxfev=50000,
    )
    perr = np.sqrt(np.diag(pcov))

    v0, a1, b1, a2, b2, w_orb, A_luna, w_luna, phi_luna = par
    curva_orbita = (
        v0
        + a1 * np.cos(w_orb * t_dati) + b1 * np.sin(w_orb * t_dati)
        + a2 * np.cos(2.0 * w_orb * t_dati) + b2 * np.sin(2.0 * w_orb * t_dati)
    )
    v_solo_luna = v_misurata - curva_orbita

    P_luna = 2.0 * np.pi / w_luna
    P_err = (2.0 * np.pi / (w_luna ** 2)) * perr[7]
    residui = v_misurata - v_radiale_fisica_con_luna(t_dati, *par)
    chi2_rid = np.sum((residui / v_err) ** 2) / (len(t_dati) - len(par))

    risultati = {
        "par": np.array([A_luna, w_luna, phi_luna]),
        "perr": np.array([perr[6], perr[7], perr[8]]),
        "A": float(A_luna),
        "A_err": float(perr[6]),
        "T": float(P_luna),
        "T_err": float(P_err),
        "P": float(P_luna),
        "P_err": float(P_err),
        "phi": float(phi_luna),
        "phi_err": float(perr[8]),
        "chi2_rid": float(chi2_rid),
        "residui": residui,
    }
    return v_solo_luna, risultati


# --- Costruzione e simulazione del sistema (1 anno) ---
sole = corpo_celeste(
    "Sole",
    EFFEMERIDI_2027["Sole"]["massa"],
    EFFEMERIDI_2027["Sole"]["raggio"],
    EFFEMERIDI_2027["Sole"]["posizione"],
    EFFEMERIDI_2027["Sole"]["velocita"],
    EFFEMERIDI_2027["Sole"]["colore"],
)
terra_pert, luna_pert = crea_terra_e_luna(eliocentrico=True)
altri_pianeti = [
    corpo_celeste(
        nome,
        EFFEMERIDI_2027[nome]["massa"],
        EFFEMERIDI_2027[nome]["raggio"],
        EFFEMERIDI_2027[nome]["posizione"],
        EFFEMERIDI_2027[nome]["velocita"],
        EFFEMERIDI_2027[nome]["colore"],
    )
    for nome in ["Venere", "Marte", "Giove", "Plutone"]
]

sis_completo = SistemaPlanetario(sole, [terra_pert, luna_pert] + altri_pianeti)
sis_completo.sposta_nel_centro_di_massa()
sis_completo.simula(tempo_totale=ANNO, n_passi=3650, metodo="solve_ivp")

sis_tl_perturbato = estrai_sottosistema_baricentrico(terra_pert, luna_pert, sis_completo.cronologia_tempo)
tempi_giorni = np.array(sis_completo.cronologia_tempo) / GIORNO
vr_solo_luna = sis_tl_perturbato.velocita_radiale_stella(indice_stella=0, linea_di_vista=[1.0, 0.0, 0.0])

venere, marte, giove, plutone = altri_pianeti
osservatori_vr = {
    "Venere":  doppler_corretto_baricentro(venere, terra_pert),
    "Marte":   doppler_corretto_baricentro(marte, terra_pert),
    "Giove":   doppler_corretto_baricentro(giove, terra_pert),
    "Sole":    doppler_corretto_baricentro(sole, terra_pert),
    "Plutone": doppler_corretto_baricentro(plutone, terra_pert),
}

# (t_inizio, t_fine, periodo_orbitale_sinodico_stimato)
config_finestre = {
    "Venere":  (0.0,    70.0, 584.0),
    "Marte":   (180.0, 270.0, 780.0),  # Evita l'opposizione ravvicinata di inizio 2027
    "Giove":   (0.0,   120.0, 399.0),
    "Sole":    (0.0,   365.0, 365.25),
    "Plutone": (0.0,   365.0, 365.25),
}

N_MISURE = 80
ERRORE_STRUM = 2.5
SEED = 42

print("\n" + "=" * 92)
print("METODO 1: CORREZIONE BARICENTRICA + FIT FISICO CONGIUNTO (ORBITA ARMONICA + LUNA)")
print("=" * 92)
print(f"{'Osservatore':<10} | {'Finestra':<11} | {'A_fit [m/s]':<15} | {'P_fit [gg]':<15} | {'Chi2_rid':<8} | {'SNR':<6} | Esito")
print("-" * 92)

for nome_oss, (t0, t1, p_orb) in config_finestre.items():
    maschera = (tempi_giorni >= t0) & (tempi_giorni <= t1)
    t_finestra = tempi_giorni[maschera]
    vr_finestra = osservatori_vr[nome_oss][maschera]

    t_dati, v_mis, v_err = simula_dati(
        t_finestra, vr_finestra, n_misure=N_MISURE, errore_spettrografo=ERRORE_STRUM, seed=SEED
    )
    v_pulita, res = fit_doppler_fisico(t_dati, v_mis, v_err, P_orb_stima=p_orb)

    snr = res["A"] / res["A_err"]
    rilevata = (snr >= 3.0) and (abs(res["P"] - 27.32) <= 3.0)
    esito = "RILEVATA" if rilevata else "NON RILEVATA"

    print(
        f"{nome_oss:<10} | {t0:3.0f}-{t1:3.0f} gg | "
        f"{res['A']:6.2f} ± {res['A_err']:4.2f} | "
        f"{res['P']:6.2f} ± {res['P_err']:4.2f} | "
        f"{res['chi2_rid']:8.2f} | {snr:6.1f} | {esito}"
    )

    if nome_oss == "Marte":
        plot_fit_doppler(
            t_dati,
            v_pulita,
            v_err,
            res,
            curva_vera=(t_finestra, vr_solo_luna[maschera]),
            save_path=f"{folder}/fit_fisico_marte.png",
        )