"""
studio_terra_luna_polinomiale.py
Approccio empirico: parte dagli stessi dati baricentrici dello Script 1,
rimuove il moto orbitale lento tramite polinomio e fitta il singolo coseno lunare.
"""

import numpy as np

from corpi import corpo_celeste
from sistema_1 import SistemaPlanetario
from costanti import EFFEMERIDI_2027, GIORNO, ANNO, crea_dir
from sim_terra_luna import crea_terra_e_luna, estrai_sottosistema_baricentrico
from fun_sim_doppler import simula_dati, fit_doppler, plot_fit_doppler

folder = "output/sistema_solare/doppler_luna"
crea_dir(folder)


def doppler_corretto_baricentro(osservatore: corpo_celeste, bersaglio: corpo_celeste) -> np.ndarray:
    """
    Stessa definizione dello Script 1: sottrae la velocità propria dell'osservatore
    mantenendo la rotazione della linea di vista.
    """
    pos_oss = np.array(osservatore.cronologia_posizioni)
    pos_ber = np.array(bersaglio.cronologia_posizioni)
    vel_ber = np.array(bersaglio.cronologia_velocita)

    vettore_vista = pos_ber - pos_oss
    versore_vista = vettore_vista / np.linalg.norm(vettore_vista, axis=1, keepdims=True)
    return np.sum(vel_ber * versore_vista, axis=1)


def rimuovi_orbita_polinomio(t_dati, v_misurata, grado=4):
    """
    Approssima il moto orbitale lento con un polinomio di grado 'grado'
    normalizzando il tempo in [-1, 1] per stabilità numerica.
    """
    t_centro = 0.5 * (np.max(t_dati) + np.min(t_dati))
    t_scala = 0.5 * (np.max(t_dati) - np.min(t_dati))
    t_norm = (t_dati - t_centro) / t_scala

    coeff = np.polyfit(t_norm, v_misurata, deg=grado)
    trend_orbitale = np.polyval(coeff, t_norm)
    return v_misurata - trend_orbitale, trend_orbitale


# --- Costruzione e simulazione del sistema (identica allo Script 1) ---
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

# Stesse finestre temporali dello Script 1 + grado del polinomio detrendizzante
config_polinomio = {
    "Venere":  (0.0,    70.0, 4),
    "Marte":   (180.0, 270.0, 4),
    "Giove":   (0.0,   120.0, 5),
    "Sole":    (0.0,   365.0, 6),
    "Plutone": (0.0,   365.0, 8),
}

N_MISURE = 80
ERRORE_STRUM = 2.5
SEED = 42

print("\n" + "=" * 98)
print("METODO 2: CORREZIONE BARICENTRICA + DETRENDING POLINOMIALE + SINGOLO COSENO")
print("=" * 98)
print(f"{'Osservatore':<10} | {'Finestra':<11} | {'Poly':<5} | {'A_fit [m/s]':<15} | {'P_fit [gg]':<15} | {'Chi2_rid':<8} | {'SNR':<6} | Esito")
print("-" * 98)

for nome_oss, (t0, t1, grado_poly) in config_polinomio.items():
    maschera = (tempi_giorni >= t0) & (tempi_giorni <= t1)
    t_finestra = tempi_giorni[maschera]
    vr_finestra = osservatori_vr[nome_oss][maschera]

    t_dati, v_mis, v_err = simula_dati(
        t_finestra, vr_finestra, n_misure=N_MISURE, errore_spettrografo=ERRORE_STRUM, seed=SEED
    )
    v_pulita, _ = rimuovi_orbita_polinomio(t_dati, v_mis, grado=grado_poly)
    res = fit_doppler(t_dati, v_pulita, v_err, P_init=27.32)

    A_fit = abs(res["A"])
    snr = A_fit / res["A_err"]
    rilevata = (snr >= 3.0) and (abs(res["P"] - 27.32) <= 3.0)
    esito = "RILEVATA" if rilevata else "NON RILEVATA"

    print(
        f"{nome_oss:<10} | {t0:3.0f}-{t1:3.0f} gg | deg {grado_poly} | "
        f"{A_fit:6.2f} ± {res['A_err']:4.2f} | "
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
            save_path=f"{folder}/fit_polinomiale_marte.png",
        )