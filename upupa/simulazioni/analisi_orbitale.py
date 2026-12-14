import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def configura_stile_grafici() -> None:
    """Imposta uno stile grafico ad alta leggibilità per report scientifici."""
    plt.rcParams.update({
        "figure.dpi": 130,
        "savefig.dpi": 300,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
        "legend.frameon": True,
        "legend.framealpha": 0.85,
        "lines.linewidth": 1.4,
    })


def _estrai_metadati(raw_meta) -> dict:
    """Deserializza in sicurezza metadati_json.npy indipendentemente dal formato."""
    if hasattr(raw_meta, "ndim") and raw_meta.ndim == 0:
        raw_meta = raw_meta.item()
    if isinstance(raw_meta, bytes):
        raw_meta = raw_meta.decode("utf-8")
    if isinstance(raw_meta, str):
        try:
            return json.loads(raw_meta)
        except json.JSONDecodeError:
            return {"raw": raw_meta}
    if isinstance(raw_meta, dict):
        return raw_meta
    return {}


def _pad_3d(arr: np.ndarray) -> np.ndarray:
    """Garantisce vettori 3D (N, 3) anche se la simulazione è stata salvata in 2D."""
    arr = np.asarray(arr, dtype=float)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.shape[1] == 2:
        return np.hstack([arr, np.zeros((arr.shape[0], 1))])
    return arr


def carica_simulazione(percorso_npz: str | Path) -> dict:
    """
    Carica un archivio .npz generato dalla simulazione ed estrae:
    - t: array dei tempi (T,)
    - pos: array (T, N, 3) delle posizioni
    - vel: array (T, N, 3) delle velocità
    - masse: array (N,) delle masse
    - nomi: lista di N etichette
    - G: costante gravitazionale
    - meta: dizionario completo dei metadati
    """
    percorso = Path(percorso_npz)
    with np.load(percorso, allow_pickle=True) as data:
        chiavi = list(data.files)
        t = np.asarray(data["cronologia_tempo"], dtype=float)

        indici = sorted(
            int(k.split("_")[-1])
            for k in chiavi
            if k.startswith("cron_pos_")
        )
        n_corpi = len(indici)

        pos_list = [_pad_3d(data[f"cron_pos_{i}"]) for i in indici]
        vel_list = [_pad_3d(data[f"cron_vel_{i}"]) for i in indici]

        # Allinea la lunghezza temporale in caso di salvataggio parziale
        t_len = min(len(t), *(p.shape[0] for p in pos_list), *(v.shape[0] for v in vel_list))
        t = t[:t_len]
        pos = np.stack([p[:t_len] for p in pos_list], axis=1)  # (T, N, 3)
        vel = np.stack([v[:t_len] for v in vel_list], axis=1)  # (T, N, 3)

        meta = _estrai_metadati(data["metadati_json"]) if "metadati_json" in chiavi else {}

    # Estrazione flessibile di G, masse e nomi dai metadati
    G = float(meta.get("G", meta.get("costante_gravitazionale", 1.0)))

    masse = None
    for k in ("masse", "masses", "m", "mass"):
        if k in meta:
            masse = np.asarray(meta[k], dtype=float)
            break
    if masse is None and "corpi" in meta and isinstance(meta["corpi"], list):
        masse = np.array([c.get("massa", c.get("mass", 1.0)) for c in meta["corpi"]], dtype=float)
    if masse is None or len(masse) != n_corpi:
        masse = np.ones(n_corpi, dtype=float)

    nomi = None
    for k in ("nomi", "names", "etichette", "labels"):
        if k in meta and len(meta[k]) == n_corpi:
            nomi = [str(x) for x in meta[k]]
            break
    if nomi is None and "corpi" in meta and isinstance(meta["corpi"], list) and len(meta["corpi"]) == n_corpi:
        nomi = [str(c.get("nome", c.get("name", f"Corpo {i}"))) for i, c in enumerate(meta["corpi"])]
    if nomi is None:
        nomi = [f"Corpo {i}" for i in range(n_corpi)]

    unita_tempo = meta.get("unita_tempo", meta.get("time_unit", "t [unità sim.]"))
    unita_spazio = meta.get("unita_spazio", meta.get("length_unit", "r [unità sim.]"))

    return {
        "t": t,
        "pos": pos,
        "vel": vel,
        "masse": masse,
        "nomi": nomi,
        "G": G,
        "meta": meta,
        "unita_tempo": unita_tempo,
        "unita_spazio": unita_spazio,
    }


def trasforma_in_baricentrico(pos: np.ndarray, vel: np.ndarray, masse: np.ndarray) -> tuple:
    """Calcola posizione/velocità del centro di massa e restituisce le coordinate baricentriche."""
    m_tot = np.sum(masse)
    w = masse[None, :, None] / m_tot
    r_cm = np.sum(pos * w, axis=1)
    v_cm = np.sum(vel * w, axis=1)
    return pos - r_cm[:, None, :], vel - v_cm[:, None, :], r_cm, v_cm


def diagnostica_conservazione(pos: np.ndarray, vel: np.ndarray, masse: np.ndarray, G: float) -> dict:
    """
    Calcola la cronologia di:
    - Energia cinetica K(t), potenziale U(t), totale E(t) ed errore relativo dE/|E0|
    - Momento angolare totale L(t) e deriva relativa ||L(t)-L0||/||L0||
    - Rapporto viriale 2K(t) + U(t)
    """
    T, N, _ = pos.shape
    v2 = np.sum(vel**2, axis=-1)  # (T, N)
    K = 0.5 * np.sum(masse[None, :] * v2, axis=1)

    U = np.zeros(T, dtype=float)
    for i in range(N):
        for j in range(i + 1, N):
            dr = np.linalg.norm(pos[:, i, :] - pos[:, j, :], axis=-1)
            dr = np.maximum(dr, 1e-15)
            U -= G * masse[i] * masse[j] / dr

    E = K + U
    E0 = E[0] if abs(E[0]) > 1e-15 else 1.0
    err_E = (E - E[0]) / abs(E0)

    L_vec = np.sum(masse[None, :, None] * np.cross(pos, vel), axis=1)  # (T, 3)
    L_norm = np.linalg.norm(L_vec, axis=-1)
    L0_norm = np.linalg.norm(L_vec[0]) if np.linalg.norm(L_vec[0]) > 1e-15 else 1.0
    err_L = np.linalg.norm(L_vec - L_vec[0], axis=-1) / L0_norm

    return {
        "K": K,
        "U": U,
        "E": E,
        "err_E": err_E,
        "L_vec": L_vec,
        "L_norm": L_norm,
        "err_L": err_L,
        "viriale": 2.0 * K + U,
    }


def elementi_osculatori(
    r_rel: np.ndarray,
    v_rel: np.ndarray,
    mu: float,
) -> dict:
    """
    Calcola gli elementi orbitali osculatori istantanei da posizione e velocità relative:
    - a: semiasse maggiore
    - e: eccentricità
    - inc: inclinazione [deg]
    - Omega: longitudine del nodo ascendente [deg]
    - omega: argomento del pericentro [deg]
    - nu: anomalia vera [deg]
    - r_peri: distanza al pericentro a(1-e)
    - eps: energia orbitale specifica
    - h_norm: momento angolare specifico
    """
    r = np.linalg.norm(r_rel, axis=-1)
    v2 = np.sum(v_rel**2, axis=-1)
    h_vec = np.cross(r_rel, v_rel)
    h = np.linalg.norm(h_vec, axis=-1)

    eps = 0.5 * v2 - mu / np.maximum(r, 1e-15)
    a = -mu / (2.0 * np.where(np.abs(eps) > 1e-15, eps, -1e-15))

    # Vettore eccentricità (Laplace-Runge-Lenz normalizzato)
    rv = np.sum(r_rel * v_rel, axis=-1)
    e_vec = (np.cross(v_rel, h_vec) / mu) - (r_rel / np.maximum(r, 1e-15)[:, None])
    e = np.linalg.norm(e_vec, axis=-1)

    cos_i = np.clip(h_vec[:, 2] / np.maximum(h, 1e-15), -1.0, 1.0)
    inc = np.degrees(np.arccos(cos_i))

    # Vettore linea dei nodi n = k x h
    n_vec = np.stack([-h_vec[:, 1], h_vec[:, 0], np.zeros_like(h)], axis=-1)
    n = np.linalg.norm(n_vec, axis=-1)

    Omega = np.degrees(np.arctan2(n_vec[:, 1], n_vec[:, 0])) % 360.0

    # Argomento del pericentro omega
    cos_om = np.sum(n_vec * e_vec, axis=-1) / np.maximum(n * e, 1e-15)
    omega = np.degrees(np.arccos(np.clip(cos_om, -1.0, 1.0)))
    omega = np.where(e_vec[:, 2] < 0.0, 360.0 - omega, omega)

    # Anomalia vera nu
    cos_nu = np.sum(e_vec * r_rel, axis=-1) / np.maximum(e * r, 1e-15)
    nu = np.degrees(np.arccos(np.clip(cos_nu, -1.0, 1.0)))
    nu = np.where(rv < 0.0, 360.0 - nu, nu)

    return {
        "r": r,
        "a": a,
        "e": e,
        "inc": inc,
        "Omega": Omega,
        "omega": omega,
        "nu": nu,
        "r_peri": a * (1.0 - e),
        "eps": eps,
        "h_norm": h,
    }


def invoca_plotter_pacchetto_se_disponibile(sim_data: dict, output_dir: Path) -> bool:
    """
    Hook modulare: se il pacchetto universitario/custom espone una classe o funzione
    di visualizzazione (es. VisualizzatoreSistema / plot_sistema), la richiama qui.
    Restituisce True se eseguito con successo, False altrimenti.
    """
    try:
        # Sostituisci con il nome effettivo del tuo pacchetto se desideri usarne i metodi nativi:
        # from mio_pacchetto import Visualizzatore
        # vis = Visualizzatore.da_dizionario(sim_data)
        # vis.genera_tutti_i_grafici(output_dir)
        return False
    except Exception:
        return False