import numpy as np
import matplotlib.pyplot as plt
from scipy import integrate
from funzioni import stocazzoooooo, forza_sinusoidale


# --- Dizionario per associare ogni funzione alla sua formula nei titoli ---
FORMULE_FORZE = {
    "forza_sinusoidale": r"$F(t) = 2\sin(\omega_f t)$",
    "forza_biarmonica": r"$F(t) = 2\sin(\omega_f t) + \sin(2\omega_f t)$",
    "forza_impulso_gamma": r"$F(t) = 2(t/\tau)^2 e^{-t/\tau}$",
    "forza_chirp": r"$F(t) = F_0 \sin(\omega(t)\,t)$ (Chirp)",
    "forza_pacchetto_gaussiano": r"$F(t) = F_0 e^{-(t-t_0)^2 / 2\sigma^2}\sin(\omega_f t)$",
    "forza_onda_quadra": r"$F(t) = F_0\,\mathrm{sgn}(\sin(\omega_f t))$",
}


def ottieni_etichetta_forza(fun_forza) -> str:
    """Restituisce la formula LaTeX se nota, altrimenti il nome della funzione."""
    base_func = getattr(fun_forza, "func", fun_forza)
    nome = getattr(base_func, "__name__", "F(t)")
    if nome == "<lambda>":
        return "$F(t)$ personalizzata"
    return FORMULE_FORZE.get(nome, nome.replace("_", " "))


# --- Parametri del sistema ---
m = 0.5       # massa [kg]
k = 3.0       # costante elastica [N/m]
C = 0.5       # coefficiente di smorzamento [N*s/m]

gamma = C / (2 * m)          # 0.5 s^-1
omega0 = np.sqrt(k / m)      # ~2.449 rad/s
stato_iniziale = [0.0, 0.0]


# ==============================================================================
# PUNTO 2: Grafico di x(t), v(t) e F(t) per un valore scelto di omega_f
# ==============================================================================
def analisi_sangue(fun_forza, nome_graf: str = "F_1.png"):
    t = np.linspace(0, 25, 1500)

    soluzione = integrate.odeint(
        func=stocazzoooooo,
        y0=stato_iniziale,
        t=t,
        args=(gamma, omega0, m, fun_forza),
    )

    x = soluzione[:, 0]
    v = soluzione[:, 1]

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 9), sharex=True)

    # 1. Posizione x(t)
    ax1.plot(t, x, color="tab:blue", label="Posizione $x(t)$")
    ax1.set_ylabel("Posizione $x$ [m]")
    ax1.set_title(f"Oscillatore armonico forzato: {ottieni_etichetta_forza(fun_forza)}")
    ax1.grid(True, alpha=0.4)
    ax1.legend(loc="upper right")

    # 2. Velocità v(t)
    ax2.plot(t, v, color="tab:orange", linestyle="--", label="Velocità $v(t)$")
    ax2.set_ylabel("Velocità $v$ [m/s]")
    ax2.grid(True, alpha=0.4)
    ax2.legend(loc="upper right")

    # 3. Forza forzante F(t)
    ax3.plot(t, fun_forza(t), color="tab:green", linestyle="-.", label="Forza $F(t)$")
    ax3.set_xlabel("Tempo $t$ [s]")
    ax3.set_ylabel("Forza $F$ [N]")
    ax3.grid(True, alpha=0.4)
    ax3.legend(loc="upper right")

    plt.tight_layout()
    plt.savefig(nome_graf, dpi=150)
    plt.close()


# ==============================================================================
# PUNTO 3: Ampiezza massima di oscillazione in funzione di omega_f
# ==============================================================================
def curva_risonanza(fun_forza, nome_graf: str = "curva_risonanza.png"):
    # Intervallo di pulsazioni forzanti da esplorare [rad/s]
    valori_omega_f = np.linspace(0.1, 6.0, 150)
    ampiezze_max = []

    # Griglia temporale lunga per permettere l'estinzione del transitorio (tau = 1/gamma = 2 s)
    t = np.linspace(0, 40, 2000)
    indice_regime = len(t) // 2  # Consideriamo solo la seconda metà (t >= 20 s)

    for wf in valori_omega_f:
        forza_corrente = lambda tau, wf=wf: fun_forza(tau, omega_f=wf)
        soluzione = integrate.odeint(
            func=stocazzoooooo,
            y0=stato_iniziale,
            t=t,
            args=(gamma, omega0, m, forza_corrente),
        )
        x_regime = soluzione[indice_regime:, 0]
        ampiezze_max.append(np.max(np.abs(x_regime)))

    ampiezze_max = np.array(ampiezze_max)

    # Pulsazione teorica del picco di risonanza in ampiezza: sqrt(omega0^2 - 2*gamma^2)
    omega_ris = np.sqrt(omega0**2 - 2 * gamma**2)

    plt.figure(figsize=(10, 5))
    plt.plot(valori_omega_f, ampiezze_max, color="tab:red", linewidth=2, label="Ampiezza stazionaria $A(\\omega_f)$")
    plt.axvline(omega0, color="gray", linestyle="--", alpha=0.7, label=f"$\\omega_0 = {omega0:.2f}$ rad/s")
    plt.axvline(omega_ris, color="black", linestyle=":", alpha=0.8, label=f"$\\omega_{{\\mathrm{{ris}}}} = {omega_ris:.2f}$ rad/s")

    plt.title(f"Curva di risonanza: {ottieni_etichetta_forza(fun_forza)}")
    plt.xlabel("Pulsazione forzante $\\omega_f$ [rad/s]")
    plt.ylabel("Ampiezza massima $A$ [m]")
    plt.grid(True, alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig(nome_graf, dpi=150)
    plt.close()


import inspect

def tutto(fun_F, nome: str):
    analisi_sangue(fun_F, nome_graf=nome)

    # Controlla se la funzione (anche dentro partial) accetta 'omega_f'
    if "omega_f" in inspect.signature(fun_F).parameters:
        curva_risonanza(fun_F, "risonanza_" + nome)
    else:
        print(f"Curva di risonanza saltata per {nome} (forza non periodica in omega_f)")

    print("fatto:", nome)


# Esecuzione
#tutto(forza_sinusoidale, "F_1.png")