"""
sim_sl9.py
Simulazione della cometa Shoemaker-Levy 9 (1992-1994):
1. Fase 1: avvicinamento al perigiovio del 07/07/1992 e rottura al limite di Roche.
2. Generazione dei 15 frammenti storici (A-W) come particelle test (massa < 1).
3. Fase 2A/2B: propagazione fino all'apogiovio e rilevamento continuo degli impatti
   su Giove (luglio 1994), con salvataggio compatibile con grafici_sl9.py.
"""

from datetime import datetime, timedelta
import numpy as np

from corpi import corpo_celeste
from sistema_1 import SistemaPlanetario
from costanti import GIORNO, crea_dir, EFFEMERIDI_1_6_1992_SL9, raggi_s_solare


# ==============================================================================
# 1. COSTANTI E PARAMETRI DI SIMULAZIONE
# ==============================================================================
T_START = datetime(1992, 6, 1, 0, 0, 0)
CARTELLA_OUTPUT = "output/comete/sl9_1992_1994"
crea_dir(CARTELLA_OUTPUT)

R_GIOVE = float(raggi_s_solare["Giove_nubi"])      # ~71.492 km [m]
RHO_GIOVE = 1326.0                            # Densità media Giove [kg/m^3]
RHO_COMETA = 500.0                            # Densità media nucleo cometario [kg/m^3]
R_ROCHE = 2.44 * R_GIOVE * (RHO_GIOVE / RHO_COMETA) ** (1.0 / 3.0)  # ~174.440 km

# Massa < 1: SistemaPlanetario tratta i frammenti come particelle test (zero attrazione
# mutua, ma controllo collisioni attivo). Per l'energia d'impatto usiamo MASSA_REALE_KG.
MASSA_FRAMMENTO_TEST = 0.5
MASSA_REALE_KG = 0.5e12                       # [kg]

# Finestra di validazione della velocità relativa d'impatto su Giove (~60 km/s)
V_IMP_MIN_KMS = 55.0
V_IMP_MAX_KMS = 65.0

# I 15 frammenti principali: (Sigla, Colore matplotlib, dv_0 tangenziale [m/s])
FRAMMENTI_DEF = [
    ("A",  "red",         -1.85),
    ("B",  "darkorange",  -1.55),
    ("C",  "gold",        -1.25),
    ("E",  "limegreen",   -0.95),
    ("F",  "cyan",        -0.65),
    ("G",  "royalblue",   -0.35),
    ("H",  "indigo",      -0.10),
    ("K",  "violet",       0.15),
    ("L",  "magenta",      0.40),
    ("N",  "slategray",    0.65),
    ("P2", "dimgray",      0.90),
    ("Q1", "goldenrod",    1.15),
    ("R",  "silver",       1.40),
    ("S",  "coral",        1.65),
    ("W",  "turquoise",    1.95),
]


# ==============================================================================
# 2. FUNZIONI DI SUPPORTO FISICO E GEOMETRICO
# ==============================================================================
def costruisci_sistema_iniziale() -> tuple[SistemaPlanetario, dict]:
    """
    Crea gli oggetti corpo_celeste da EFFEMERIDI_1_6_1992_SL9 mantenendo l'ordine
    atteso da grafici_sl9.py: Sole (0), Terra (1), Marte (2), Giove (3), Saturno (4), SL9 (5).
    """
    ordine_atteso = ["Sole", "Terra", "Marte", "Giove_nubi", "Saturno", "SL9"]
    nomi_ordinati = [n for n in ordine_atteso if n in EFFEMERIDI_1_6_1992_SL9]
    nomi_ordinati += [n for n in EFFEMERIDI_1_6_1992_SL9 if n not in nomi_ordinati]

    mappa_corpi = {}
    for nome in nomi_ordinati:
        dati = EFFEMERIDI_1_6_1992_SL9[nome]
        massa = float(dati["massa"])
        raggio = float(raggi_s_solare.get(nome, dati.get("raggio", 1000.0)))
        pos = np.asarray(dati["posizione"], dtype=float)
        vel = np.asarray(dati["velocita"], dtype=float)
        colore = dati.get("colore", "#00CEC9" if nome == "SL9" else "white")

        mappa_corpi[nome] = corpo_celeste(nome, massa, raggio, pos, vel, colore)

    stella = mappa_corpi["Sole"]
    pianeti = [mappa_corpi[n] for n in nomi_ordinati if n != "Sole"]
    sistema = SistemaPlanetario(stella, pianeti)
    return sistema, mappa_corpi


def intersezione_segmento_giove(
    r1: np.ndarray, r2: np.ndarray, r_target: float
) -> tuple[bool, float | None]:
    """
    Rilevamento continuo: verifica se il segmento traiettoria [r1, r2] interseca
    la sfera di Giove di raggio 'r_target'. Evita che un frammento veloce (~60 km/s)
    attraversi il pianeta tra un passo e il successivo senza attivare l'urto.
    """
    if np.dot(r1, r1) <= r_target**2:
        return True, 0.0

    d = r2 - r1
    a = float(np.dot(d, d))
    if a == 0.0:
        return False, None

    b = 2.0 * float(np.dot(r1, d))
    c = float(np.dot(r1, r1)) - r_target**2
    disc = b * b - 4.0 * a * c
    if disc < 0.0:
        return False, None

    alpha = (-b - np.sqrt(disc)) / (2.0 * a)
    if 0.0 <= alpha <= 1.0:
        return True, float(alpha)
    return False, None


# ==============================================================================
# 3. ESECUZIONE DELLA SIMULAZIONE
# ==============================================================================
if __name__ == "__main__":
    print("Inizializzazione SistemaPlanetario con EFFEMERIDI_1_6_1992_SL9...")
    sistema, corpi_init = costruisci_sistema_iniziale()

    sole = corpi_init["Sole"]
    giove = corpi_init["Giove_nubi"]
    sl9 = corpi_init["SL9"]
    pianeti_base = [c for nome, c in corpi_init.items() if nome not in ("Sole", "SL9")]

    # --------------------------------------------------------------------------
    # FASE 1: Avvicinamento al perigiovio (luglio 1992) e rottura mareale
    # --------------------------------------------------------------------------
    print("Fase 1: avvicinamento al limite di Roche di Giove...")
    t_limite_f1 = 45.0 * GIORNO

    while sistema.tempo_corrente < t_limite_f1:
        dist_corrente = float(np.linalg.norm(sl9.posizione - giove.posizione))
        # Passo adattivo: 60 s vicino al perigiovio, 30 min (1800 s) lontano
        if dist_corrente < 5.0 * R_ROCHE:
            dt_blocco, n_step = 600.0, 10     # passi da 60 s
        else:
            dt_blocco, n_step = 21600.0, 12   # passi da 1800 s (30 min)

        sistema.collisione_avvenuta = False
        sistema.simula(tempo_totale=dt_blocco, n_passi=n_step, metodo="solve_ivp", atol=1e-5)

    # Individua l'istante esatto di massimo avvicinamento (perigiovio)
    pos_giove_f1 = np.array(giove.cronologia_posizioni)
    pos_sl9_f1 = np.array(sl9.cronologia_posizioni)
    distanze_f1 = np.linalg.norm(pos_sl9_f1 - pos_giove_f1, axis=1)

    idx_peri = int(np.argmin(distanze_f1))
    d_min = float(distanze_f1[idx_peri])
    t_rottura = float(sistema.cronologia_tempo[idx_peri])
    data_rottura = T_START + timedelta(seconds=t_rottura)

    print(f"Perigiovio raggiunto il {data_rottura:%d/%m/%Y %H:%M UTC}")
    print(f"Distanza minima dal centro di Giove: {d_min / 1e3:.2f} km ({d_min / R_GIOVE:.2f} R_Giove)")
    print(f"Limite di Roche di Giove:            {R_ROCHE / 1e3:.2f} km ({R_ROCHE / R_GIOVE:.2f} R_Giove)\n")

    if d_min >= R_ROCHE:
        raise RuntimeError("La cometa non è entrata nel limite di Roche: controlla le effemeridi iniziali.")

    # Tronca tutte le cronologie all'istante esatto della rottura mareale
    n_keep = idx_peri + 1
    sistema.cronologia_tempo = sistema.cronologia_tempo[:n_keep]
    sistema.tempo_corrente = t_rottura

    for c in sistema.corpi:
        c.cronologia_posizioni = c.cronologia_posizioni[:n_keep]
        c.cronologia_velocita = c.cronologia_velocita[:n_keep]
        c.posizione = c.cronologia_posizioni[-1].copy()
        c.velocita = c.cronologia_velocita[-1].copy()
        c.età = t_rottura

    # --------------------------------------------------------------------------
    # GENERAZIONE DEI 15 FRAMMENTI AL LIMITE DI ROCHE
    # --------------------------------------------------------------------------
    pos_rottura = sl9.posizione.copy()
    vel_rottura = sl9.velocita.copy()
    v_rel_rot = vel_rottura - giove.velocita
    u_tang = v_rel_rot / np.linalg.norm(v_rel_rot)

    frammenti = []
    info_frammenti = {}
    nan_passati = [np.full(3, np.nan) for _ in range(n_keep - 1)]

    for sigla, colore, dv0 in FRAMMENTI_DEF:
        # Separazione iniziale di ~2.5 km tra frammenti adiacenti e raggio 1.0 m
        # per evitare falsi urti reciproci allo step 0 dentro simula()
        pos_f = pos_rottura + (dv0 * 10000.0) * u_tang
        vel_f = vel_rottura + dv0 * u_tang

        frag = corpo_celeste(
            nome=sigla,
            massa=MASSA_FRAMMENTO_TEST,
            raggio=1.0,
            posizione=pos_f,
            velocita=vel_f,
            colore=colore,
        )
        frag.cronologia_posizioni = [arr.copy() for arr in nan_passati] + [pos_f.copy()]
        frag.cronologia_velocita = [arr.copy() for arr in nan_passati] + [vel_f.copy()]
        frag.età = t_rottura

        frammenti.append(frag)
        info_frammenti[sigla] = {
            "corpo": frag,
            "colore": colore,
            "dv0": dv0,
            "impattato": False,
        }

    # Sostituisce SL9 intero con i 15 frammenti nel motore di integrazione
    sistema = SistemaPlanetario(sole, pianeti_base + frammenti)
    sistema.tempo_corrente = t_rottura
    sistema.cronologia_tempo = list(giove.cronologia_età)

    # --------------------------------------------------------------------------
    # FASE 2A (APOGIOVIO) E FASE 2B (RILEVAMENTO CONTINUO IMPATTI LUGLIO-AGOSTO 1994)
    # --------------------------------------------------------------------------
    print("Fase 2A: propagazione lungo l'orbita fino all'apogiovio e ritorno (1992-1994)...")
    t_fine_sim = (datetime(1994, 8, 15, 0, 0, 0) - T_START).total_seconds()
    in_fase_2b = False
    frammenti_attivi = list(frammenti)
    risultati_impatti = []

    while sistema.tempo_corrente < t_fine_sim and len(frammenti_attivi) > 0:
        d_min_corrente = min(
            float(np.linalg.norm(f.posizione - giove.posizione)) for f in frammenti_attivi
        )

        # Ingresso nella sfera di controllo gioviana -> passa a passi fini da 30 min
        if not in_fase_2b and sistema.tempo_corrente > t_rottura + 400.0 * GIORNO and d_min_corrente < 15.0 * R_ROCHE:
            in_fase_2b = True
            print("Fase 2B: ingresso nella sfera di controllo gioviana (passo 30 min + eventi continui)...\n")

        if in_fase_2b:
            dt_blocco, n_step = 10800.0, 6    # blocchi da 3 h con passi da 30 min (1800 s)
        else:
            dt_blocco, n_step = 86400.0, 4    # blocchi da 24 h con passi da 6 h

        t_prima = sistema.tempo_corrente
        n_prima = len(giove.cronologia_posizioni)
        sistema.corpi = [sole] + pianeti_base + frammenti_attivi
        sistema.collisione_avvenuta = False
        sistema.simula(tempo_totale=dt_blocco, n_passi=n_step, metodo="solve_ivp", atol=1e-5)
        n_dopo = len(giove.cronologia_posizioni)
        n_aggiunti = n_dopo - n_prima

        if n_aggiunti <= 0:
            break

        # Allinea con NaN la cronologia di SL9 intero e dei frammenti già impattati
        for _ in range(n_aggiunti):
            sl9.cronologia_posizioni.append(np.full(3, np.nan))
            sl9.cronologia_velocita.append(np.full(3, np.nan))

        for frag in frammenti:
            if frag not in frammenti_attivi:
                for _ in range(n_aggiunti):
                    frag.cronologia_posizioni.append(np.full(3, np.nan))
                    frag.cronologia_velocita.append(np.full(3, np.nan))

        # Controllo continuo di intersezione segmento-sfera su ogni passo del blocco
        pos_g_blk = np.array(giove.cronologia_posizioni[n_prima - 1 : n_dopo])
        vel_g_blk = np.array(giove.cronologia_velocita[n_prima - 1 : n_dopo])
        tempi_blk = np.array(sistema.cronologia_tempo[n_prima - 1 : n_dopo])

        nuovi_impattati = []
        for frag in frammenti_attivi:
            pos_f_blk = np.array(frag.cronologia_posizioni[n_prima - 1 : n_dopo])
            vel_f_blk = np.array(frag.cronologia_velocita[n_prima - 1 : n_dopo])

            for k in range(len(tempi_blk) - 1):
                r1 = pos_f_blk[k] - pos_g_blk[k]
                r2 = pos_f_blk[k + 1] - pos_g_blk[k + 1]
                colpito, alpha = intersezione_segmento_giove(r1, r2, R_GIOVE)

                if colpito:
                    t0_step, t1_step = float(tempi_blk[k]), float(tempi_blk[k + 1])
                    t_imp = t0_step + alpha * (t1_step - t0_step)

                    v1 = vel_f_blk[k] - vel_g_blk[k]
                    v2 = vel_f_blk[k + 1] - vel_g_blk[k + 1]
                    r_imp_rel = r1 + alpha * (r2 - r1)
                    v_imp_rel = v1 + alpha * (v2 - v1)

                    v_imp_ms = float(np.linalg.norm(v_imp_rel))
                    v_imp_kms = v_imp_ms / 1e3

                    if V_IMP_MIN_KMS <= v_imp_kms <= V_IMP_MAX_KMS:
                        info = info_frammenti[frag.nome]
                        info["impattato"] = True
                        data_imp = T_START + timedelta(seconds=t_imp)
                        energia_mt = (0.5 * MASSA_REALE_KG * (v_imp_ms**2)) / 4.184e15

                        risultati_impatti.append({
                            "sigla": frag.nome,
                            "colore": info["colore"],
                            "data_imp": data_imp,
                            "data_str": data_imp.strftime("%d/%m/%Y %H:%M"),
                            "t_imp": t_imp,
                            "dv0": info["dv0"],
                            "v_imp_kms": v_imp_kms,
                            "energia_mt": energia_mt,
                            "pos_rel_rj": r_imp_rel / R_GIOVE,
                        })

                        # Fissa l'ultimo punto valido sul punto esatto di impatto e mette NaN dopo
                        idx_hit_globale = (n_prima - 1) + k + 1
                        pos_giove_hit = pos_g_blk[k] + alpha * (pos_g_blk[k + 1] - pos_g_blk[k])
                        frag.cronologia_posizioni[idx_hit_globale] = pos_giove_hit + r_imp_rel

                        for idx_post in range(idx_hit_globale + 1, n_dopo):
                            frag.cronologia_posizioni[idx_post] = np.full(3, np.nan)
                            frag.cronologia_velocita[idx_post] = np.full(3, np.nan)

                        nuovi_impattati.append(frag)
                        break

        for frag in nuovi_impattati:
            frammenti_attivi.remove(frag)

        # Paracadute nel caso in cui simula() si fermi allo step 0 senza avanzare t
        if sistema.tempo_corrente <= t_prima:
            raise RuntimeError(
                f"Il tempo di simulazione non è avanzato (t={sistema.tempo_corrente} s): "
                "verifica i raggi di collisione dei corpi."
            )

    risultati_impatti.sort(key=lambda x: x["t_imp"])

    # ==========================================================================
    # 4. SALVATAGGIO COMPATIBILE CON grafici_sl9.py E REPORT TESTUALE
    # ==========================================================================
    sistema_finale = SistemaPlanetario(sole, pianeti_base + [sl9] + frammenti)
    sistema_finale.tempo_corrente = sistema.tempo_corrente
    sistema_finale.cronologia_tempo = list(giove.cronologia_età)
    sistema_finale.collisione_avvenuta = len(risultati_impatti) > 0

    percorso_npz = f"{CARTELLA_OUTPUT}/sistema_sl9.npz"
    sistema_finale.salva(percorso_npz)

    np.savez_compressed(
        f"{CARTELLA_OUTPUT}/eventi_sl9.npz",
        t_rottura=t_rottura,
        idx_perigiovio=idx_peri,
        dist_minima=d_min,
        limite_roche=R_ROCHE,
        raggio_giove=R_GIOVE,
        impatti_nomi=np.array([x["sigla"] for x in risultati_impatti]),
        impatti_colori=np.array([x["colore"] for x in risultati_impatti]),
        impatti_delta_v=np.array([x["dv0"] for x in risultati_impatti]),
        impatti_t=np.array([x["t_imp"] for x in risultati_impatti]),
        impatti_date=np.array([x["data_str"] for x in risultati_impatti]),
        impatti_r_rj=np.array([x["pos_rel_rj"] for x in risultati_impatti]) if risultati_impatti else np.zeros((0, 3)),
        impatti_vel_kms=np.array([x["v_imp_kms"] for x in risultati_impatti]),
        impatti_energia_mt=np.array([x["energia_mt"] for x in risultati_impatti]),
    )

    righe = [
        "SIMULAZIONE SHOEMAKER-LEVY 9 (1992 - 1994)",
        "=" * 122,
        f"Data rottura mareale    : {data_rottura:%d/%m/%Y %H:%M UTC}",
        f"Tempo rottura (t)       : {t_rottura:.1f} s (indice perigiovio: {idx_peri})",
        f"Distanza minima (d_min) : {d_min / 1e3:.2f} km ({d_min / R_GIOVE:.2f} R_Giove)",
        f"Limite di Roche Giove   : {R_ROCHE / 1e3:.2f} km",
        f"Raggio di Giove         : {R_GIOVE / 1e3:.2f} km",
        f"Frammenti impattati     : {len(risultati_impatti)} su {len(FRAMMENTI_DEF)}",
        "=" * 122,
        f"{'#':<3} {'Frammento':<10} {'Colore':<12} {'Data Impatto (UTC)':<20} "
        f"{'t [s]':<13} {'dv_0 [m/s]':<11} {'v_imp [km/s]':<13} {'Energia [Mt]':<13} {'Posizione rel. [R_J]'}",
        "-" * 122,
    ]
    for i, res in enumerate(risultati_impatti, start=1):
        px, py, pz = res["pos_rel_rj"]
        righe.append(
            f"{i:<3} {res['sigla']:<10} {res['colore']:<12} {res['data_str'] + ' UTC':<20} "
            f"{res['t_imp']:<13.1f} {res['dv0']:<+11.2f} {res['v_imp_kms']:<13.2f} "
            f"{res['energia_mt']:<13.1f} ({px:+.2f}, {py:+.2f}, {pz:+.2f})"
        )
    righe.append("-" * 122)

    report = "\n".join(righe)
    print("\n" + report)
    with open(f"{CARTELLA_OUTPUT}/report_impatti_sl9.txt", "w", encoding="utf-8") as f:
        f.write(report + "\n")
    print(f"\nSimulazione salvata in: {percorso_npz}")