"""
sim_trappist1.py
Simulazione del sistema compatto risonante a 7 pianeti TRAPPIST-1 (Agol et al., 2021).
Esegue e salva due run:
1) Configurazione nominale da catalogo (stabile in catena risonante)
2) Configurazione con velocità iniziali perturbate (studio dell'instabilità dinamica)
"""

import os
import numpy as np
from costanti import G_SI, UA, ANNO
from corpi import corpo_celeste
from sistema_1 import SistemaPlanetario
from upupa.simulazioni.sim_51_pegasi import elementi_a_cartesiano

# Costanti astrofisiche in unità SI
M_SOLE = 1.98847e30
R_SOLE = 6.9634e8
M_TERRA = 5.9722e24
R_TERRA = 6.371e6


def crea_sistema_trappist1(perturbazione_vel: float = 0.0, seed: int = 42) -> SistemaPlanetario:
    """
    Costruisce una nuova istanza del sistema TRAPPIST-1.
    Se perturbazione_vel > 0, aggiunge rumore gaussiano relativo alle velocità dei pianeti.
    """
    rng = np.random.default_rng(seed)

    m_stella = 0.0898 * M_SOLE
    r_stella = 0.1192 * R_SOLE
    stella = corpo_celeste("TRAPPIST-1", m_stella, r_stella, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], colore="#D63031")

    # (nome, massa_Mterra, raggio_Rterra, a_UA, ecc, inc_deg, omega_deg, nu_deg, colore)
    dati_pianeti = [
        ("TRAPPIST-1 b", 1.374, 1.116, 0.01154, 0.0062, 89.73, 336.0, 0.0, "#E17055"),
        ("TRAPPIST-1 c", 1.308, 1.097, 0.01580, 0.0065, 89.78, 282.0, 52.0, "#FDCB6E"),
        ("TRAPPIST-1 d", 0.388, 0.788, 0.02227, 0.0084, 89.89, 8.0, 110.0, "#00B894"),
        ("TRAPPIST-1 e", 0.692, 0.920, 0.02925, 0.0051, 89.79, 108.0, 165.0, "#0984E3"),
        ("TRAPPIST-1 f", 1.039, 1.045, 0.03849, 0.0101, 89.74, 368.0, 220.0, "#6C5CE7"),
        ("TRAPPIST-1 g", 1.321, 1.129, 0.04683, 0.0021, 89.74, 191.0, 275.0, "#00CEC9"),
        ("TRAPPIST-1 h", 0.326, 0.755, 0.06189, 0.0057, 89.80, 338.0, 330.0, "#B2BEC3"),
    ]

    pianeti = []
    for nome, m_e, r_e, a_ua, ecc, inc, omega, nu, col in dati_pianeti:
        massa = m_e * M_TERRA
        raggio = r_e * R_TERRA
        pos, vel = elementi_a_cartesiano(m_stella, massa, a_ua * UA, ecc, inc, omega, nu)

        if perturbazione_vel > 0.0:
            vel = np.array(vel) * (1.0 + rng.normal(0.0, perturbazione_vel, size=3))

        pianeti.append(corpo_celeste(nome, massa, raggio, pos, vel, colore=col))

    sistema = SistemaPlanetario(stella=stella, pianeti=pianeti, relativistico=False, interazione_pianeti=True)
    sistema.sposta_nel_centro_di_massa()
    return sistema


def main():
    os.makedirs("simulazioni", exist_ok=True)
    tempo_totale = 1.0 * ANNO  # ~242 orbite del pianeta b e ~19.5 orbite del pianeta h
    n_passi = 6000

    # 1. Simulazione nominale
    print("Avvio simulazione TRAPPIST-1 (nominale)...")
    sis_nom = crea_sistema_trappist1(perturbazione_vel=0.0)
    E0_nom = sis_nom.energia_totale()
    sis_nom.simula(tempo_totale=tempo_totale, n_passi=n_passi, metodo="solve_ivp", salva_cronologia=True)
    err_nom = abs(sis_nom.energia_totale() - E0_nom) / abs(E0_nom)
    print(f"Nominale -> t_finale: {sis_nom.tempo_corrente / ANNO:.3f} anni | Collisione: {sis_nom.collisione_avvenuta} | dE/E0: {err_nom:.3e}")
    sis_nom.salva("simulazioni/trappist1_nominale.npz")

    # 2. Simulazione con velocità perturbate del 4% (rottura catena risonante)
    print("\nAvvio simulazione TRAPPIST-1 (velocità perturbate 4%)...")
    sis_pert = crea_sistema_trappist1(perturbazione_vel=0.04, seed=42)
    E0_pert = sis_pert.energia_totale()
    sis_pert.simula(tempo_totale=tempo_totale, n_passi=n_passi, metodo="solve_ivp", salva_cronologia=True)
    err_pert = abs(sis_pert.energia_totale() - E0_pert) / abs(E0_pert)
    print(f"Perturbato -> t_finale: {sis_pert.tempo_corrente / ANNO:.3f} anni | Collisione: {sis_pert.collisione_avvenuta} | dE/E0: {err_pert:.3e}")
    sis_pert.salva("simulazioni/trappist1_perturbato.npz")

    print("\nFile salvati in 'simulazioni/trappist1_nominale.npz' e 'simulazioni/trappist1_perturbato.npz'.")


if __name__ == "__main__":
    main()