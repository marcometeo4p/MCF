"""
sim_voyager.py
Simulazione della missione Voyager 1 suddivisa in 3 fasi calibrate:
1. Flyby di Giove (01/01/1979 -> 01/05/1979, passo 1 ora)
2. Flyby di Saturno (01/09/1980 -> 01/01/1981, passo 1 ora)
3. Crociera interstellare fino a 1 giorno-luce (01/01/1981 -> 01/01/2027, passo 1 giorno)
"""

from datetime import datetime, timedelta
import numpy as np

from corpi import corpo_celeste
from sistema_1 import SistemaPlanetario
from costanti import (
    EFFEMERIDI_1979_GIOVE,
    EFFEMERIDI_1980_SATURNO,
    EFFEMERIDI_1981_FUGA,
    G_SI,
    C_SI,
    UA,
    GIORNO,
    ANNO,
    crea_dir,
)

CARTELLA_OUTPUT = "output/sonde/voyager_1📡📀💫"
crea_dir(CARTELLA_OUTPUT)

'''COLORI_VOYAGER = {
    "Sole": "#FDB813",
    "Terra": "#2E86DE",
    "Giove": "#D980FA",
    "Saturno": "#F8C291",
    "Nettuno": "#30336B",
    "Plutone": "#A29BFE",
    "Eris": "#00CEC9",
    "Voyager 1": "#FF4757",
}'''


def costruisci_sistema(dizionario_eff: dict) -> SistemaPlanetario:
    corpi = []
    for nome, dati in dizionario_eff.items():
        #colore = dati.get("colore", COLORI_VOYAGER.get(nome))
        corpi.append(
            corpo_celeste(nome, dati["massa"], dati["raggio"], dati["posizione"], dati["velocita"],dati["colore"])
        )
    sistema = SistemaPlanetario(corpi[0], corpi[1:])
    sistema.sposta_nel_centro_di_massa()
    return sistema


def analizza_segmento(sistema: SistemaPlanetario, epoca_inizio: datetime, nome_pianeta_flyby: str = None):
    sole = sistema.corpi[0]
    voyager = next(c for c in sistema.corpi if c.nome == "Voyager 1")

    tempi = np.array(sistema.cronologia_tempo)
    date_dt = [epoca_inizio + timedelta(seconds=float(t)) for t in tempi]

    pos_voyager = np.array(voyager.cronologia_posizioni)
    r_helio = pos_voyager - np.array(sole.cronologia_posizioni)
    v_helio = np.array(voyager.cronologia_velocita) - np.array(sole.cronologia_velocita)

    dist_sole_m = np.linalg.norm(r_helio, axis=1)
    vel_helio_ms = np.linalg.norm(v_helio, axis=1)
    
    # Energia specifica: cinetica eliocentrica + potenziale solare
    energia_spec = 0.5 * vel_helio_ms**2 - (G_SI * sole.massa) / dist_sole_m

    # Aggiunta del contributo potenziale gravitazionale di tutti i pianeti
    for corpo in sistema.corpi:
        if corpo is not sole and corpo is not voyager and corpo.massa > 0:
            dist_corpo_m = np.linalg.norm(pos_voyager - np.array(corpo.cronologia_posizioni), axis=1)
            energia_spec -= (G_SI * corpo.massa) / dist_corpo_m

    info = {
        "tempi": tempi,
        "date_str": np.array([d.strftime("%Y-%m-%d %H:%M") for d in date_dt]),
        "dist_sole_ua": dist_sole_m / UA,
        "vel_helio_kms": vel_helio_ms / 1000.0,
        "energia_spec_mj": energia_spec / 1e6,
        "v_iniziale_kms": float(vel_helio_ms[0] / 1000.0),
        "v_finale_kms": float(vel_helio_ms[-1] / 1000.0),
        "e_iniziale_mj": float(energia_spec[0] / 1e6),
        "e_finale_mj": float(energia_spec[-1] / 1e6),
    }

    if nome_pianeta_flyby:
        pianeta = next(c for c in sistema.corpi if c.nome == nome_pianeta_flyby)
        d_p = np.linalg.norm(
            pos_voyager - np.array(pianeta.cronologia_posizioni),
            axis=1,
        )
        idx_min = int(np.argmin(d_p))
        info["flyby_data"] = date_dt[idx_min].strftime("%d/%m/%Y %H:%M")
        info["flyby_d_min_rp"] = float(d_p[idx_min] / pianeta.raggio)
        info["flyby_d_min_km"] = float(d_p[idx_min] / 1000.0)

    # Se c'è la Terra nel sistema, calcoliamo anche la distanza in ore-luce
    terra = next((c for c in sistema.corpi if c.nome == "Terra"), None)
    if terra is not None:
        dist_terra_m = np.linalg.norm(
            np.array(voyager.cronologia_posizioni) - np.array(terra.cronologia_posizioni),
            axis=1,
        )
        ore_luce = dist_terra_m / (C_SI * 3600.0)
        info["ore_luce"] = ore_luce
        idx_1gl = np.where(ore_luce >= 24.0)[0]
        if len(idx_1gl) > 0:
            i0 = int(idx_1gl[0])
            info["data_1_giorno_luce"] = date_dt[i0].strftime("%d/%m/%Y")
            info["ua_1_giorno_luce"] = float(dist_sole_m[i0] / UA)

    return info


if __name__ == "__main__":
    # ==========================================================================
    # FASE 1: FLYBY DI GIOVE (01/01/1979 -> 01/05/1979, 120 giorni, step 1 ora)
    # ==========================================================================
    print("Fase 1: simulazione flyby di Giove...")
    sis_giove = costruisci_sistema(EFFEMERIDI_1979_GIOVE)
    n_passi_g = 120 * 24
    sis_giove.simula(tempo_totale=120.0 * GIORNO, n_passi=n_passi_g, metodo="solve_ivp", atol=1e-5)
    sis_giove.salva(f"{CARTELLA_OUTPUT}/fase1_flyby_giove.npz")
    info_g = analizza_segmento(sis_giove, datetime(1979, 1, 1), nome_pianeta_flyby="Giove")

    # ==========================================================================
    # FASE 2: FLYBY DI SATURNO (01/09/1980 -> 01/01/1981, 122 giorni, step 1 ora)
    # ==========================================================================
    print("Fase 2: simulazione flyby di Saturno...")
    sis_saturno = costruisci_sistema(EFFEMERIDI_1980_SATURNO)
    n_passi_s = 122 * 24
    sis_saturno.simula(tempo_totale=122.0 * GIORNO, n_passi=n_passi_s, metodo="solve_ivp", atol=1e-5)
    sis_saturno.salva(f"{CARTELLA_OUTPUT}/fase2_flyby_saturno.npz")
    print(sis_saturno)
    info_s = analizza_segmento(sis_saturno, datetime(1980, 9, 1), nome_pianeta_flyby="Saturno")

    # ==========================================================================
    # FASE 3: ALLONTANAMENTO INTERSTELLARE (01/01/1981 -> 01/01/2027, 46 anni)
    # ==========================================================================
    print("Fase 3: simulazione allontanamento fino a 1 giorno-luce...")
    sis_fuga = costruisci_sistema(EFFEMERIDI_1981_FUGA)
    n_passi_f = int(46.0 * 365.25)
    sis_fuga.simula(tempo_totale=46.0 * ANNO, n_passi=n_passi_f, metodo="solve_ivp", atol=1e-5)
    sis_fuga.salva(f"{CARTELLA_OUTPUT}/fase3_allontanamento.npz")
    info_f = analizza_segmento(sis_fuga, datetime(1981, 1, 1))

    # Salvataggio serie diagnostiche per grafici rapidi
    np.savez_compressed(
        f"{CARTELLA_OUTPUT}/diagnostica_fasi.npz",
        g_vel=info_g["vel_helio_kms"],
        g_en=info_g["energia_spec_mj"],
        s_vel=info_s["vel_helio_kms"],
        s_en=info_s["energia_spec_mj"],
        f_vel=info_f["vel_helio_kms"],
        f_en=info_f["energia_spec_mj"],
        f_dist_ua=info_f["dist_sole_ua"],
        f_ore_luce=info_f["ore_luce"],
    )

    traguardo_str = (
        f"Traguardo 1 giorno-luce raggiunto il: {info_f['data_1_giorno_luce']} ({info_f['ua_1_giorno_luce']:.2f} UA)"
        if "data_1_giorno_luce" in info_f
        else f"Distanza finale dalla Terra: {info_f['ore_luce'][-1]:.2f} ore-luce ({info_f['dist_sole_ua'][-1]:.2f} UA)"
    )

    report = "\n".join([
        "SIMULAZIONE MISSIONE VOYAGER 1 — ANALISI A 3 FASI CALIBRATE",
        "=" * 82,
        f"1. FLYBY GIOVE   | Pericentro: {info_g['flyby_data']} UTC | d_min = {info_g['flyby_d_min_rp']:.2f} R_G ({info_g['flyby_d_min_km']:.0f} km)",
        f"                   v_helio: {info_g['v_iniziale_kms']:.2f} -> {info_g['v_finale_kms']:.2f} km/s | E_spec: {info_g['e_iniziale_mj']:+.1f} -> {info_g['e_finale_mj']:+.1f} MJ/kg",
        "-" * 82,
        f"2. FLYBY SATURNO | Pericentro: {info_s['flyby_data']} UTC | d_min = {info_s['flyby_d_min_rp']:.2f} R_S ({info_s['flyby_d_min_km']:.0f} km)",
        f"                   v_helio: {info_s['v_iniziale_kms']:.2f} -> {info_s['v_finale_kms']:.2f} km/s | E_spec: {info_s['e_iniziale_mj']:+.1f} -> {info_s['e_finale_mj']:+.1f} MJ/kg",
        "-" * 82,
        f"3. CROCIERA FUGA | 1981 -> 2027 | v_helio finale: {info_f['v_finale_kms']:.2f} km/s | E_spec: {info_f['e_finale_mj']:+.1f} MJ/kg",
        f"                   {traguardo_str}",
        "=" * 82,
    ])
    print("\n" + report)
    with open(f"{CARTELLA_OUTPUT}/report_voyager_fasi.txt", "w", encoding="utf-8") as f:
        f.write(report + "\n")