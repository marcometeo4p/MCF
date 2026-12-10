from es_1 import tutto, analisi_sangue
from funzioni import forza_sinusoidale
tutto(forza_sinusoidale,"F_1.png")

from functools import partial
from funzioni import (
    forza_biarmonica,
    forza_impulso_gamma,
    forza_chirp,
    forza_pacchetto_gaussiano,
    forza_onda_quadra,f_2
)

# Esempi di esecuzione
tutto(partial(f_2, omega_f=1.5), "F_2.png")
tutto(partial(f_2, omega_f=2.0,F0=50), "F_3.png")
tutto(partial(forza_biarmonica, omega_f=1.225), "biarmonica.png")
tutto(partial(forza_impulso_gamma, tau=1.5), "impulso_gamma.png")
tutto(partial(forza_chirp, omega_start=0.5, omega_end=5.0, durata=20.0), "chirp.png")
analisi_sangue(partial(forza_pacchetto_gaussiano, t0=4.0, sigma=1.2), "pacchetto.png")
tutto(partial(forza_onda_quadra, omega_f=2.449 / 3), "onda_quadra.png")


