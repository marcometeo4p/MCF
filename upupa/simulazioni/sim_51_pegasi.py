"""
sim_51_pegasi.py
Simulazione temporale del sistema stella-pianeta 51 Pegasi (Mayor & Queloz, 1995).
Salva lo stato evoluto del sistema per la successiva analisi Doppler.
"""

import os
import numpy as np
from costanti import G_SI, UA, GIORNO
from corpi import corpo_celeste
from sistema_1 import SistemaPlanetario

# Costanti astrofisiche in unità SI
M_SOLE = 1.98847e30
R_SOLE = 6.9634e8
M_GIOVE = 1.89813e27
R_GIOVE = 7.1492e7


def elementi_a_cartesiano(massa_stella, massa_pianeta, a, e=0.0, inc_deg=90.0, omega_deg=0.0, nu_deg=0.0):
    """
    Converte gli elementi orbitali kepleriani in vettori posizione [m] e velocità [m/s].
    """
    mu = G_SI * (massa_stella + massa_pianeta)
    inc = np.radians(inc_deg)
    omega = np.radians(omega_deg)
    nu = np.radians(nu_deg)

    r = a * (1.0 - e**2) / (1.0 + e * np.cos(nu))
    h = np.sqrt(mu * a * (1.0 - e**2))

    theta = omega + nu
    x_orb = r * np.cos(theta)
    y_orb = r * np.sin(theta)

    vr = (mu / h) * e * np.sin(nu)
    vtheta = (mu / h) * (1.0 + e * np.cos(nu))
    vx_orb = vr * np.cos(theta) - vtheta * np.sin(theta)
    vy_orb = vr * np.sin(theta) + vtheta * np.cos(theta)

    pos = [x_orb * np.sin(inc), y_orb, x_orb * np.cos(inc)]
    vel = [vx_orb * np.sin(inc), vy_orb, vx_orb * np.cos(inc)]
    return pos, vel


def main():
    # Parametri fisici 51 Pegasi e 51 Pegasi b
    m_stella = 1.09 * M_SOLE
    r_stella = 1.15 * R_SOLE

    m_pianeta = 0.47 * M_GIOVE
    r_pianeta = 1.20 * R_GIOVE
    a_pianeta = 0.0527 * UA
    e_pianeta = 0.006

    pos_b, vel_b = elementi_a_cartesiano(
        massa_stella=m_stella,
        massa_pianeta=m_pianeta,
        a=a_pianeta,
        e=e_pianeta,
        inc_deg=90.0,
        omega_deg=0.0,
        nu_deg=0.0,
    )

    stella = corpo_celeste("51 Pegasi", m_stella, r_stella, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], colore="#FDB813")
    pianeta_b = corpo_celeste("51 Pegasi b", m_pianeta, r_pianeta, pos_b, vel_b, colore="#E55039")

    sistema = SistemaPlanetario(stella=stella, pianeti=[pianeta_b], relativistico=False, interazione_pianeti=True)
    sistema.sposta_nel_centro_di_massa()
    print(sistema)

    E_iniziale = sistema.energia_totale()

    # Evoluzione per 25 giorni (~6 orbite da 4.23 giorni)
    tempo_totale = 25.0 * GIORNO
    n_passi = 2500

    print("Avvio simulazione 51 Pegasi...")
    sistema.simula(tempo_totale=tempo_totale, n_passi=n_passi, metodo="solve_ivp", salva_cronologia=True)

    E_finale = sistema.energia_totale()
    errore_energia = abs(E_finale - E_iniziale) / abs(E_iniziale)

    print(f"Simulazione completata ({sistema.tempo_corrente / GIORNO:.2f} giorni).")
    print(f"Collisione avvenuta: {sistema.collisione_avvenuta}")
    print(f"Errore relativo sull'energia totale: {errore_energia:.3e}")

    os.makedirs("simulazioni", exist_ok=True)
    sistema.salva("simulazioni/51_pegasi.npz")
    print("Sistema salvato in 'simulazioni/51_pegasi.npz'.")


if __name__ == "__main__":
    main()