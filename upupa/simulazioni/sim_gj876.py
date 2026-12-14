"""
sim_gj876.py
Simulazione del sistema multi-planetario risonante GJ 876 (Rivera et al., 2010).
Confronta due evoluzioni su 6 anni:
1) interazione_pianeti=False (approssimazione kepleriana pura)
2) interazione_pianeti=True  (motore N-body completo con interazione tra i giganti b e c)
Per isolare nella successiva analisi il segnale dinamico non-kepleriano.
"""

import os
import numpy as np
from costanti import G_SI, UA, ANNO
from corpi import corpo_celeste
from sistema_1 import SistemaPlanetario
from costanti import G_SI, UA, ANNO,M_SOLE,R_SOLE,M_GIOVE,R_nubi_GIOVE,M_TERRA,R_TERRA
from upupa.simulazioni.sim_51_pegasi import elementi_a_cartesiano

# Costanti astrofisiche in unità SI
R_GIOVE = R_nubi_GIOVE

def crea_sistema_gj876(interazione_pianeti: bool) -> SistemaPlanetario:
    """
    Costruisce il sistema GJ 876 (stella + pianeti d, c, b, e in risonanza 4:2:1).
    """
    m_stella = 0.32 * M_SOLE
    r_stella = 0.376 * R_SOLE
    stella = corpo_celeste("GJ 876", m_stella, r_stella, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], colore="#E55039")

    inc_sistema = 59.0  # Inclinazione coplanare da fit dinamico Rivera et al. (2010)

    # (nome, massa_kg, raggio_m, a_UA, ecc, omega_deg, nu_deg, colore)
    dati_pianeti = [
        ("GJ 876 d", 6.83 * M_TERRA, 1.65 * R_TERRA, 0.02081, 0.2070, 234.0, 120.0, "#7F8FA6"),
        ("GJ 876 c", 0.833 * M_GIOVE, 1.05 * R_GIOVE, 0.12959, 0.2559, 48.7, 0.0, "#FBC531"),
        ("GJ 876 b", 2.655 * M_GIOVE, 1.15 * R_GIOVE, 0.20832, 0.0324, 50.3, 15.0, "#00A8FF"),
        ("GJ 876 e", 17.0 * M_TERRA, 3.80 * R_TERRA, 0.33430, 0.0550, 239.0, 180.0, "#4CD137"),
    ]

    pianeti = []
    for nome, massa, raggio, a_ua, ecc, omega, nu, col in dati_pianeti:
        pos, vel = elementi_a_cartesiano(m_stella, massa, a_ua * UA, ecc, inc_sistema, omega, nu)
        pianeti.append(corpo_celeste(nome, massa, raggio, pos, vel, colore=col))

    sistema = SistemaPlanetario(
        stella=stella,
        pianeti=pianeti,
        relativistico=False,
        interazione_pianeti=interazione_pianeti,
    )
    sistema.sposta_nel_centro_di_massa()
    return sistema


def main():
    os.makedirs("simulazioni", exist_ok=True)
    tempo_totale = 6.0 * ANNO  # ~36 orbite di GJ 876 b e ~73 orbite di GJ 876 c
    n_passi = 8000

    # 1. Simulazione senza interazione tra pianeti (riferimento kepleriano puro)
    print("Avvio simulazione GJ 876 (kepleriana pura, interazione_pianeti=False)...")
    sis_kep = crea_sistema_gj876(interazione_pianeti=False)
    E0_kep = sis_kep.energia_totale()
    sis_kep.simula(tempo_totale=tempo_totale, n_passi=n_passi, metodo="solve_ivp", salva_cronologia=True)
    err_kep = abs(sis_kep.energia_totale() - E0_kep) / abs(E0_kep)
    print(f"Kepleriano -> Collisione: {sis_kep.collisione_avvenuta} | dE/E0: {err_kep:.3e}")
    sis_kep.salva("simulazioni/gj876_kepleriano.npz")

    # 2. Simulazione con interazioni gravitazionali complete tra tutti i pianeti
    print("\nAvvio simulazione GJ 876 (N-body completo, interazione_pianeti=True)...")
    sis_nbody = crea_sistema_gj876(interazione_pianeti=True)
    E0_nb = sis_nbody.energia_totale()
    sis_nbody.simula(tempo_totale=tempo_totale, n_passi=n_passi, metodo="solve_ivp", salva_cronologia=True)
    err_nb = abs(sis_nbody.energia_totale() - E0_nb) / abs(E0_nb)
    print(f"N-body     -> Collisione: {sis_nbody.collisione_avvenuta} | dE/E0: {err_nb:.3e}")
    sis_nbody.salva("simulazioni/gj876_nbody.npz")

    print("\nFile salvati in 'simulazioni/gj876_kepleriano.npz' e 'simulazioni/gj876_nbody.npz'.")


if __name__ == "__main__":
    main()