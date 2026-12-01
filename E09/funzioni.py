import numpy as np
#import matplotlib.pyplot as plt
#import matplotlib.animation as animation
#from scipy import integrate
from typing import Callable

def stocazzoooooo(
    stato: list[float],
    t: float,
    gamma: float,
    omega: float,
    m: float,
    F: Callable[[float], float],
) -> list[float]:
    """Calcola le derivate temporali per un oscillatore armonico smorzato e forzato.

    Riduce l'equazione differenziale ordinaria del secondo ordine:
        d²x/dt² + 2 * gamma * (dx/dt) + omega0² * x = F(t) / m
    a un sistema del primo ordine accoppiato per il vettore di stato [x, v]:
        dx/dt = v
        dv/dt = -2 * gamma * v - omega0² * x + F(t) / m

    Compatibile con i risolutori numerici standard (es. `scipy.integrate.odeint`
    o funzioni personalizzate come Runge-Kutta).

    Args:
        state (list[float]): Vettore di stato istantaneo `[x, v]`, dove `x` è
            la posizione [m] e `v` è la velocità [m/s] al tempo `t`.
        t (float): Istante di tempo corrente [s].
        gamma (float): Coefficiente di smorzamento [s⁻¹], definito come
            `b / (2 * m)` dove `b` è il coefficiente di attrito viscoso.
        omega (float): Pulsazione propria (naturale) del sistema non smorzato
            [rad/s], pari a `sqrt(k / m)`.
        m (float): Massa inerziale dell'oscillatore [kg]. Deve essere > 0.
        F (Callable[[float], float]): Funzione forzante esterna `F(t)` che
            accetta il tempo `t` [s] e restituisce la forza applicata [N].

    Returns:
        list[float]: Lista `[dxdt, dvdt]` contenente rispettivamente la
            velocità [m/s] e l'accelerazione [m/s²] all'istante `t`.
    """
    x, v = stato
    dxdt = v
    dvdt = -2 * gamma * v - (omega**2) * x + F(t) / m
    return [dxdt, dvdt]

def forza_sinusoidale(t: float,omega_f = 2.0 ,F0 = 0.5) -> float:
    return F0 * np.cos(omega_f * t)

def f_2(t: float,omega_f = 2.0 ,F0 = 0.5) -> float:
    F0 = 0.5      # ampiezza [N]
    omega = omega_f  # pulsazione forzante [rad/s]
    return F0 * np.sin(omega * t)

import numpy as np
from typing import Union

ArrayOrFloat = Union[float, np.ndarray]


# ==============================================================================
# 1. FORZANTI BASE E RICHIESTE
# ==============================================================================

def forza_sinusoidale(t: ArrayOrFloat, omega_f: float = 2.0, F0: float = 2.0) -> ArrayOrFloat:
    """F(t) = F0 * cos(omega_f * t)"""
    return F0 * np.cos(omega_f * t)


def f_2(t: ArrayOrFloat, omega_f: float = 2.0, F0: float = 2.0) -> ArrayOrFloat:
    """F(t) = F0 * sin(omega_f * t)"""
    return F0 * np.sin(omega_f * t)


def forza_biarmonica(t: ArrayOrFloat, omega_f: float = 1.225) -> ArrayOrFloat:
    """F(t) = 2*sin(omega_f * t) + sin(2 * omega_f * t)"""
    return 2.0 * np.sin(omega_f * t) + np.sin(2.0 * omega_f * t)


def forza_impulso_gamma(t: ArrayOrFloat, tau: float = 1.0) -> ArrayOrFloat:
    """F(t) = 2 * (t / tau)^2 * exp(-t / tau)"""
    t_arr = np.asarray(t)
    val = 2.0 * ((t_arr / tau) ** 2) * np.exp(-t_arr / tau)
    return float(val) if np.isscalar(t) else val


# ==============================================================================
# 2. FORZANTI AGGIUNTIVE
# ==============================================================================

def forza_chirp(
    t: ArrayOrFloat,
    F0: float = 2.0,
    omega_start: float = 0.5,
    omega_end: float = 5.0,
    durata: float = 20.0,
) -> ArrayOrFloat:
    """Sweep in frequenza lineare da omega_start a omega_end."""
    k_sweep = (omega_end - omega_start) / durata
    fase = (omega_start + 0.5 * k_sweep * t) * t
    return F0 * np.sin(fase)


def forza_pacchetto_gaussiano(
    t: ArrayOrFloat,
    F0: float = 3.0,
    omega_f: float = 2.45,
    t0: float = 5.0,
    sigma: float = 1.5,
) -> ArrayOrFloat:
    """Pacchetto d'onde gaussiano centrato in t0."""
    inviluppo = np.exp(-((t - t0) ** 2) / (2.0 * sigma**2))
    return F0 * inviluppo * np.sin(omega_f * t)


def forza_onda_quadra(
    t: ArrayOrFloat,
    F0: float = 1.5,
    omega_f: float = 0.816,
) -> ArrayOrFloat:
    """Onda quadra periodica di ampiezza +/- F0."""
    segno = np.where(np.sin(omega_f * t) >= 0.0, 1.0, -1.0)
    val = F0 * segno
    return float(val) if np.isscalar(t) else val