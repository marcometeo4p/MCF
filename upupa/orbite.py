"""
orbite.py
Conversione tra elementi orbitali kepleriani e coordinate cartesiane 3D,
calcolo degli elementi orbitali istantanei e misura della precessione del periastro.
"""

import numpy as np
from corpi import corpo_celeste
from costanti import G_SI, ANNO, SECOLO, rad_a_gradi, rad_a_arcosec


def risolvi_equazione_keplero(M: float, e: float, toll: float = 1e-13, max_iter: int = 100) -> float:
    """
    Risolve l'equazione di Keplero M = E - e * sin(E) tramite il metodo di Newton-Raphson.
    Restituisce l'anomalia eccentrica E [rad].
    """
    if e < 0.0 or e >= 1.0:
        raise ValueError("L'eccentricità deve essere compresa in [0, 1) per orbite ellittiche.")

    # Riporta M nell'intervallo [0, 2*pi)
    M_norm = M % (2.0 * np.pi)

    # Stima iniziale (per orbite molto eccentriche conviene partire da pi)
    E = M_norm if e < 0.8 else np.pi

    for _ in range(max_iter):
        f = E - e * np.sin(E) - M_norm
        f_primo = 1.0 - e * np.cos(E)
        delta = f / f_primo
        E -= delta
        if abs(delta) < toll:
            break

    return float(E)


def kepler_a_cartesiano(
    massa_stella: float,
    massa_pianeta: float,
    a: float,
    e: float,
    inc: float = 0.0,
    Omega: float = 0.0,
    omega: float = 0.0,
    M0: float = 0.0,
    G: float = G_SI,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Converte i 6 elementi orbitali kepleriani in vettori cartesiani 3D (posizione, velocita)
    nel riferimento relativo alla stella (in unità SI: metri e m/s).

    Parametri:
    - massa_stella, massa_pianeta: masse [kg]
    - a: semiasse maggiore [m]
    - e: eccentricità (0 <= e < 1)
    - inc: inclinazione orbitale [rad]
    - Omega: longitudine del nodo ascendente [rad]
    - omega: argomento del periastro [rad]
    - M0: anomalia media iniziale [rad]
    """
    if a <= 0:
        raise ValueError("Il semiasse maggiore 'a' deve essere positivo.")

    mu = G * (massa_stella + massa_pianeta)

    # 1. Anomalia eccentrica E e anomalia vera nu
    E = risolvi_equazione_keplero(M0, e)
    nu = 2.0 * np.arctan2(
        np.sqrt(1.0 + e) * np.sin(E / 2.0),
        np.sqrt(1.0 - e) * np.cos(E / 2.0),
    )

    # 2. Distanza radiale e momento angolare specifico
    r = a * (1.0 - e * np.cos(E))
    h = np.sqrt(mu * a * (1.0 - e**2))

    # 3. Posizione e velocità nel piano orbitale (sistema perifocale)
    pos_orb = np.array([r * np.cos(nu), r * np.sin(nu), 0.0], dtype=float)
    vel_orb = np.array(
        [-(mu / h) * np.sin(nu), (mu / h) * (e + np.cos(nu)), 0.0],
        dtype=float,
    )

    # 4. Matrici di rotazione dal piano orbitale al sistema di riferimento 3D
    Rz_Omega = np.array([
        [np.cos(Omega), -np.sin(Omega), 0.0],
        [np.sin(Omega),  np.cos(Omega), 0.0],
        [0.0,            0.0,           1.0],
    ])
    Rx_inc = np.array([
        [1.0,  0.0,          0.0],
        [0.0,  np.cos(inc), -np.sin(inc)],
        [0.0,  np.sin(inc),  np.cos(inc)],
    ])
    Rz_omega = np.array([
        [np.cos(omega), -np.sin(omega), 0.0],
        [np.sin(omega),  np.cos(omega), 0.0],
        [0.0,            0.0,           1.0],
    ])

    matrice_rotazione = Rz_Omega @ Rx_inc @ Rz_omega

    posizione = matrice_rotazione @ pos_orb
    velocita = matrice_rotazione @ vel_orb

    return posizione, velocita


def _elementi_da_vettori(r_rel: np.ndarray, v_rel: np.ndarray, mu: float) -> dict:
    """
    Funzione interna: calcola gli elementi orbitali istantanei dati posizione e velocità relative.
    """
    r = np.linalg.norm(r_rel)
    v = np.linalg.norm(v_rel)

    # Energia orbitale specifica -> semiasse maggiore a
    energia = 0.5 * v**2 - mu / r
    a = -mu / (2.0 * energia)

    # Momento angolare specifico h
    h_vec = np.cross(r_rel, v_rel)
    h = np.linalg.norm(h_vec)

    # Vettore eccentricità (Laplace-Runge-Lenz) -> punta verso il periastro
    e_vec = (np.cross(v_rel, h_vec) / mu) - (r_rel / r)
    e = float(np.linalg.norm(e_vec))

    # Inclinazione inc in [0, pi]
    inc = float(np.arccos(np.clip(h_vec[2] / h, -1.0, 1.0)))

    # Vettore linea dei nodi n = z_hat x h
    n_vec = np.array([-h_vec[1], h_vec[0], 0.0], dtype=float)
    n = np.linalg.norm(n_vec)

    # Longitudine del nodo ascendente Omega in [0, 2*pi)
    if n > 1e-12:
        Omega = float(np.arccos(np.clip(n_vec[0] / n, -1.0, 1.0)))
        if n_vec[1] < 0:
            Omega = 2.0 * np.pi - Omega
    else:
        Omega = 0.0

    # Argomento del periastro omega in [0, 2*pi)
    if e > 1e-12:
        if n > 1e-12:
            omega = float(np.arccos(np.clip(np.dot(n_vec, e_vec) / (n * e), -1.0, 1.0)))
            if e_vec[2] < 0:
                omega = 2.0 * np.pi - omega
        else:
            # Caso di orbita piana (i ~ 0): angolo del vettore eccentricità nel piano xy
            omega = float(np.arctan2(e_vec[1], e_vec[0]) % (2.0 * np.pi))
    else:
        omega = 0.0

    return {
        "a": float(a),
        "e": e,
        "inc": inc,
        "Omega": Omega,
        "omega": omega,
        "vettore_e": e_vec,
    }


def cartesiano_a_kepler(
    corpo_pianeta: corpo_celeste,
    corpo_stella: corpo_celeste,
    G: float = G_SI,
) -> dict:
    """
    Restituisce gli elementi orbitali istantanei (a, e, inc, Omega, omega)
    di 'corpo_pianeta' rispetto a 'corpo_stella'.
    """
    r_rel = corpo_pianeta.posizione - corpo_stella.posizione
    v_rel = corpo_pianeta.velocita - corpo_stella.velocita
    mu = G * (corpo_stella.massa + corpo_pianeta.massa)
    return _elementi_da_vettori(r_rel, v_rel, mu)


def evoluzione_elementi_orbitali(
    corpo_pianeta: corpo_celeste,
    corpo_stella: corpo_celeste,
    G: float = G_SI,
) -> dict:
    """
    Ricostruisce l'evoluzione temporale degli elementi orbitali a partire dalle
    cronologie salvate nei due corpi celesti dopo una simulazione.
    """
    if len(corpo_pianeta.cronologia_posizioni) == 0 or len(corpo_stella.cronologia_posizioni) == 0:
        raise ValueError("Cronologia vuota: esegui prima sistema.simula(..., salva_cronologia=True).")

    mu = G * (corpo_stella.massa + corpo_pianeta.massa)

    lista_a = []
    lista_e = []
    lista_inc = []
    lista_Omega = []
    lista_omega = []

    for r_p, v_p, r_s, v_s in zip(
        corpo_pianeta.cronologia_posizioni,
        corpo_pianeta.cronologia_velocita,
        corpo_stella.cronologia_posizioni,
        corpo_stella.cronologia_velocita,
    ):
        elem = _elementi_da_vettori(r_p - r_s, v_p - v_s, mu)
        lista_a.append(elem["a"])
        lista_e.append(elem["e"])
        lista_inc.append(elem["inc"])
        lista_Omega.append(elem["Omega"])
        lista_omega.append(elem["omega"])

    return {
        "a": np.array(lista_a),
        "e": np.array(lista_e),
        "inc": np.array(lista_inc),
        "Omega": np.array(lista_Omega),
        "omega": np.array(lista_omega),
    }


def calcola_precessione(
    cronologia_omega: np.ndarray,
    cronologia_tempo: np.ndarray,
    unita: str = "arcosec_secolo",
) -> dict:
    """
    Calcola la velocità di precessione del periastro tramite regressione lineare
    sull'angolo omega srotolato nel tempo.

    Parametri:
    - cronologia_omega: array di angoli del periastro [rad]
    - cronologia_tempo: array dei tempi corrispondenti [s]
    - unita: 'arcosec_secolo' (default, es. Mercurio), 'gradi_anno' (es. Pulsar), oppure 'rad_s'
    """
    omega_arr = np.asarray(cronologia_omega, dtype=float)
    tempi_arr = np.asarray(cronologia_tempo, dtype=float)

    if len(omega_arr) < 2 or len(omega_arr) != len(tempi_arr):
        raise ValueError("cronologia_omega e cronologia_tempo devono avere la stessa lunghezza (>= 2).")

    # Elimina i salti di 2*pi quando l'orbita compie giri completi
    omega_srotolata = np.unwrap(omega_arr)

    # Fit lineare: omega(t) = pendenza * t + intercetta
    coeff, cov = np.polyfit(tempi_arr, omega_srotolata, 1, cov=True)
    pendenza_rad_s = float(coeff[0])
    errore_rad_s = float(np.sqrt(cov[0, 0]))

    if unita == "arcosec_secolo":
        fattore = rad_a_arcosec(1.0) * SECOLO
    elif unita == "gradi_anno":
        fattore = rad_a_gradi(1.0) * ANNO
    elif unita == "rad_s":
        fattore = 1.0
    else:
        raise ValueError("Unità non supportata. Usa 'arcosec_secolo', 'gradi_anno' o 'rad_s'.")

    return {
        "velocita_precessione": pendenza_rad_s * fattore,
        "errore": errore_rad_s * fattore,
        "unita": unita,
        "omega_srotolata": omega_srotolata,
        "intercetta": float(coeff[1]),
    }