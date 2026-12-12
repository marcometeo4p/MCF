"""
sim_voyager.py
Simulazione della sonda Voyager 1 dal 01/01/1979 al 01/01/2027 (48 anni):
- Fionde gravitazionali con Giove e Saturno
- Uscita dal piano dell'eclittica e confronto con Plutone ed Eris
- Raggiungimento della distanza di 1 giorno-luce dalla Terra
"""

from datetime import datetime, timedelta
import numpy as np

from corpi import corpo_celeste
from sistema_1 import SistemaPlanetario
from costanti import EFFEMERIDI_1979_VOYAGER, G_SI, C_SI, UA, GIORNO, ANNO, crea_dir

CARTELLA_OUTPUT = "output/sonde/voyager1_1979_2027"
crea_dir(CARTELLA_OUTPUT)

EPOCA_INIZIALE = datetime(1979, 1, 1, 0, 0, 0)
UN_GIORNO_LUCE_M = C_SI * GIORNO          # ~2.5902e13 m
UN_GIORNO_LUCE_UA = UN_GIORNO_LUCE_M / UA  # ~173.145 UA


def crea_corpo(nome: str, colore_default: str = None) -> corpo_celeste:
    dati = EFFEMERIDI_1979_VOYAGER[nome]
    colore = dati.get("colore", colore_default)
    return corpo_celeste(nome, dati["massa"], dati["raggio"], dati["posizione"], dati["velocita"], colore)


if __name__ == "__main__":
    sole = crea_corpo("Sole", "#FDB813")
    nomi_corpi = ["Terra", "Giove", "Saturno", "Urano", "Nettuno", "Plutone", "Eris"]
    corpi_sistema = [crea_corpo(n) for n in nomi_corpi]
    voyager = crea_corpo("Voyager 1", "#FF4757")

    sistema = SistemaPlanetario(sole, corpi_sistema + [voyager])
    sistema.sposta_nel_centro_di_massa()

    anni_sim = 48.0
    dt = 1.0 * GIORNO  # Passo di 1 giorno (~17.532 passi)
    n_passi = int((anni_sim * ANNO) / dt)

    print(f"Avvio simulazione Voyager 1 ({anni_sim:.0f} anni, {n_passi} passi)...")
    sistema.simula(tempo_totale=n_passi * dt, n_passi=n_passi, metodo="solve_ivp", atol=1e-5)

    # --- Analisi cinematica ed energetica ---
    tempi = np.array(sistema.cronologia_tempo)
    pos_sole = np.array(sole.cronologia_posizioni)
    vel_sole = np.array(sole.cronologia_velocita)
    pos_terra = np.array(corpi_sistema[0].cronologia_posizioni)
    pos_v = np.array(voyager.cronologia_posizioni)
    vel_v = np.array(voyager.cronologia_velocita)

    r_helio = pos_v - pos_sole
    v_helio = vel_v - vel_sole
    dist_sole_m = np.linalg.norm(r_helio, axis=1)
    vel_helio_ms = np.linalg.norm(v_helio, axis=1)

    # Energia orbitale specifica eliocentrica [J/kg = m^2/s^2]:
    # < 0 orbita legata al Sole; > 0 orbita iperbolica di fuga
    mu_sole = G_SI * sole.massa
    energia_specifica = 0.5 * vel_helio_ms**2 - mu_sole / dist_sole_m

    # Distanza dalla Terra in ore-luce
    dist_terra_m = np.linalg.norm(pos_v - pos_terra, axis=1)
    ore_luce = dist_terra_m / (C_SI * 3600.0)

    # Istante in cui supera 1 giorno-luce (24 ore-luce) dalla Terra
    indici_1gl = np.where(ore_luce >= 24.0)[0]
    if len(indici_1gl) > 0:
        idx_1gl = int(indici_1gl[0])
        data_1gl = EPOCA_INIZIALE + timedelta(seconds=float(tempi[idx_1gl]))
        riga_1gl = f"Traguardo 1 giorno-luce raggiunto il: {data_1gl:%d/%m/%Y} ({dist_sole_m[idx_1gl]/UA:.2f} UA dal Sole)"
    else:
        riga_1gl = f"Distanza finale dalla Terra: {ore_luce[-1]:.2f} ore-luce ({dist_sole_m[-1]/UA:.2f} UA)"

    # Analisi passaggi ravvicinati ai pianeti giganti (Giove e Saturno)
    righe_flyby = []
    for pianeta in [corpi_sistema[1], corpi_sistema[2]]:  # Giove e Saturno
        d_p = np.linalg.norm(pos_v - np.array(pianeta.cronologia_posizioni), axis=1)
        idx_min = int(np.argmin(d_p))
        data_fb = EPOCA_INIZIALE + timedelta(seconds=float(tempi[idx_min]))
        v_prima = vel_helio_ms[max(0, idx_min - 30)] / 1000.0
        v_dopo = vel_helio_ms[min(len(vel_helio_ms) - 1, idx_min + 30)] / 1000.0
        righe_flyby.append(
            f"- Flyby {pianeta.nome:<8}: {data_fb:%d/%m/%Y} | "
            f"d_min = {d_p[idx_min]/pianeta.raggio:>5.1f} R_{pianeta.nome[0]} | "
            f"v_helio: {v_prima:.2f} -> {v_dopo:.2f} km/s"
        )

    report = "\n".join([
        "SIMULAZIONE MISSIONE VOYAGER 1 (1979 - 2027)",
        "=" * 76,
        *righe_flyby,
        "-" * 76,
        f"Energia specifica iniziale: {energia_specifica[0]/1e6:+.2f} MJ/kg (orbita legata)",
        f"Energia specifica finale:   {energia_specifica[-1]/1e6:+.2f} MJ/kg (orbita di fuga)",
        riga_1gl,
        "=" * 76,
    ])
    print("\n" + report)

    with open(f"{CARTELLA_OUTPUT}/report_voyager1.txt", "w", encoding="utf-8") as f:
        f.write(report + "\n")

    # Salvataggio del sistema e delle grandezze diagnostiche
    sistema.salva(f"{CARTELLA_OUTPUT}/sistema_voyager.npz")
    np.savez_compressed(
        f"{CARTELLA_OUTPUT}/diagnostica_voyager.npz",
        tempi=tempi,
        dist_sole_ua=dist_sole_m / UA,
        vel_helio_kms=vel_helio_ms / 1000.0,
        energia_spec_mj=energia_specifica / 1e6,
        ore_luce=ore_luce,
    )
    print(f"\nSimulazione salvata in: {CARTELLA_OUTPUT}/sistema_voyager.npz")