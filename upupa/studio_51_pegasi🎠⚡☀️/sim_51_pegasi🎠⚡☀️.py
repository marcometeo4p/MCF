"""
1_simula_51_pegasi.py
Definisce il sistema 51 Pegasi con condizioni iniziali cartesiane esplicite,
esegue l'integrazione N-body per 30 giorni e salva lo stato su file .npz.
"""

from costanti import (
    M_SOLE, R_SOLE, M_GIOVE, R_GIOVE,
    giorni_a_secondi, crea_dir
)
from corpi import corpo_celeste
from sistema_1 import SistemaPlanetario


def main():
    crea_dir("studio_51_pegasi🎠⚡☀️")
    file_output = "studio_51_pegasi🎠⚡☀️/51_pegasi.npz"

    # 1. Parametri fisici in unità SI (kg, m, m/s)
    # Stella: 51 Pegasi (Helvetios) -> M = 1.11 M_sole, R = 1.237 R_sole
    massa_stella = 1.11 * M_SOLE
    raggio_stella = 1.237 * R_SOLE

    # Pianeta: 51 Pegasi b (Dimidium) -> M_vera = 0.476 M_giove, R = 1.20 R_giove
    # Nota: con inclinazione reale i = 79.6 deg, m_p * sin(i) = 0.468 M_giove
    massa_pianeta = 0.476 * M_GIOVE
    raggio_pianeta = 1.20 * R_GIOVE

    # 2. Condizioni iniziali cartesiane nel piano xy (a = 0.05301 UA, P = 4.2308 gg)
    stella = corpo_celeste(
        nome="51 Pegasi",
        massa=massa_stella,
        raggio=raggio_stella,
        posizione=[0.0, 0.0, 0.0],
        velocita=[0.0, 0.0, 0.0],
        colore="#FDB813",
    )

    pianeta = corpo_celeste(
        nome="51 Pegasi b",
        massa=massa_pianeta,
        raggio=raggio_pianeta,
        posizione=[7.93072e9, 0.0, 0.0],      # [m] (~0.05301 UA)
        velocita=[0.0, 136319.0, 0.0],        # [m/s] (~136.32 km/s)
        colore="#2E86DE",
    )

    # 3. Costruzione del sistema e passaggio al riferimento del baricentro
    sistema = SistemaPlanetario(stella=stella, pianeti=[pianeta])
    sistema.sposta_nel_centro_di_massa()

    energia_iniziale = sistema.energia_totale()
    print(f"Velocità orbitale iniziale della stella attorno al baricentro: "
          f"{abs(stella.velocita[1]):.3f} m/s")

    # 4. Simulazione per 30 giorni (~7.1 orbite complete) con 3000 passi
    durata_giorni = 30.0
    n_passi = 3000
    sistema.simula(
        tempo_totale=giorni_a_secondi(durata_giorni),
        n_passi=n_passi,
        metodo="odeint",
        salva_cronologia=True,
    )

    energia_finale = sistema.energia_totale()
    deriva_energia = abs((energia_finale - energia_iniziale) / energia_iniziale)
    print(f"Simulazione completata ({durata_giorni} giorni).")
    print(f"Deriva relativa energia meccanica: {deriva_energia:.2e}")

    # 5. Salvataggio completo della simulazione
    sistema.salva(file_output)
    print(f"Sistema salvato con successo in: {file_output}")


if __name__ == "__main__":
    main()