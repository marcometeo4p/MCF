"""
sim_sl9.py
Simulazione della cometa Shoemaker-Levy 9 (1992-1994):
1. Avvicinamento a Giove e frammentazione mareale al limite di Roche (luglio 1992).
2. Evoluzione della 'collana di perle' sotto l'effetto combinato di Giove e Sole.
3. Registrazione degli impatti sequenziali su Giove (luglio 1994) e salvataggio su disco.
"""

from datetime import datetime, timedelta
import numpy as np
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt

from corpi import corpo_celeste
from sistema_1 import SistemaPlanetario
from costanti import GIORNO, ANNO, crea_dir,EFFEMERIDI_1_6_1992_SL9,raggi_s_solare

CARTELLA_OUTPUT = "output/comete/sl9_1992_1994🦤🦏"
crea_dir(CARTELLA_OUTPUT)

EPOCA_INIZIALE = datetime(1992, 6, 1, 0, 0, 0)
RAGGIO_GIOVE = raggi_s_solare["Giove_nubi"]  # Raggio equatoriale alle nubi [m]
LIMITE_ROCHE_GIOVE = 2.44 * RAGGIO_GIOVE  # ~1.744e8 m (~174.400 km)
N_FRAMMENTI = 15


def crea_corpo_da_effemeridi(nome: str, colore_default: str = None) -> corpo_celeste:
    dati = EFFEMERIDI_1_6_1992_SL9[nome]
    raggio = RAGGIO_GIOVE if nome == "Giove" else dati["raggio"]
    colore = dati.get("colore", colore_default)
    return corpo_celeste(nome, dati["massa"], raggio, dati["posizione"], dati["velocita"], colore)


if __name__ == "__main__":
    # ==========================================================================
    # FASE 1: AVVICINAMENTO E PASSAGGIO DENTRO IL LIMITE DI ROCHE (GIUGNO-LUGLIO 1992)
    # ==========================================================================
    sole = crea_corpo_da_effemeridi("Sole", "#FDB813")
    terra = crea_corpo_da_effemeridi("Terra", "#2E86DE")
    marte = crea_corpo_da_effemeridi("Marte", "#E55039")
    giove = crea_corpo_da_effemeridi("Giove_nubi", "#D980FA")
    saturno = crea_corpo_da_effemeridi("Saturno", "#F8C291")
    sl9 = crea_corpo_da_effemeridi("SL9", "#00CEC9")

    pianeti_base = [terra, marte, giove, saturno]
    sistema = SistemaPlanetario(sole, pianeti_base + [sl9])

    # Simuliamo 55 giorni con passo di 30 minuti per catturare con precisione il perigiovio
    dt_fase1 = 1800.0
    n_passi_f1 = int((55.0 * GIORNO) / dt_fase1)
    print("Fase 1: simulazione avvicinamento al limite di Roche di Giove...")
    sistema.simula(tempo_totale=n_passi_f1 * dt_fase1, n_passi=n_passi_f1, metodo="solve_ivp", atol=1e-5)

    # Calcoliamo la distanza da Giove e troviamo il perigiovio
    pos_giove_f1 = np.array(giove.cronologia_posizioni)
    pos_sl9_f1 = np.array(sl9.cronologia_posizioni)
    distanze_f1 = np.linalg.norm(pos_sl9_f1 - pos_giove_f1, axis=1)

    idx_perigiovio = int(np.argmin(distanze_f1))
    dist_minima = float(distanze_f1[idx_perigiovio])
    t_rottura = float(sistema.cronologia_tempo[idx_perigiovio])
    data_rottura = EPOCA_INIZIALE + timedelta(seconds=t_rottura)

    print(f"Perigiovio raggiunto il {data_rottura:%d/%m/%Y %H:%M} UTC")
    print(f"Distanza minima dal centro di Giove: {dist_minima / 1e3:.0f} km ({dist_minima / RAGGIO_GIOVE:.2f} R_Giove)")
    print(f"Limite di Roche di Giove:            {LIMITE_ROCHE_GIOVE / 1e3:.0f} km (2.44 R_Giove)")

    if dist_minima >= LIMITE_ROCHE_GIOVE:
        raise RuntimeError("La cometa non è entrata nel limite di Roche: controlla le condizioni iniziali.")

    # Tronchiamo tutte le cronologie all'istante esatto della rottura mareale
    n_keep = idx_perigiovio + 1
    sistema.cronologia_tempo = sistema.cronologia_tempo[:n_keep]
    sistema.tempo_corrente = t_rottura

    for c in sistema.corpi:
        c.cronologia_posizioni = c.cronologia_posizioni[:n_keep]
        c.cronologia_velocita = c.cronologia_velocita[:n_keep]
        c.posizione = c.cronologia_posizioni[-1].copy()
        c.velocita = c.cronologia_velocita[-1].copy()
        c.età = t_rottura

    # ==========================================================================
    # GENERAZIONE DELLO SCIAME DI FRAMMENTI AL PERIGIOVIO
    # ==========================================================================
    pos_rottura = sl9.posizione.copy()
    vel_rottura = sl9.velocita.copy()
    vel_rel_giove = vel_rottura - giove.velocita
    versore_tangente = vel_rel_giove / np.linalg.norm(vel_rel_giove)

    # Gradiente cromatico dal primo all'ultimo frammento della 'collana di perle'
    cmap = plt.cm.plasma
    colori_frammenti = [mcolors.to_hex(cmap(x)) for x in np.linspace(0.08, 0.92, N_FRAMMENTI)]
    delta_v_lista = np.linspace(-0.25, 0.25, N_FRAMMENTI)  # [m/s] dispersione mareale

    frammenti = []
    massa_frammento = sl9.massa / N_FRAMMENTI
    nan_passati = [np.full(3, np.nan) for _ in range(n_keep - 1)]

    for k in range(N_FRAMMENTI):
        # Piccola separazione iniziale (10 km) e dispersione di velocità lungo l'orbita
        offset_pos = (k - N_FRAMMENTI // 2) * 1000.0 * versore_tangente
        vel_frag = vel_rottura + delta_v_lista[k] * versore_tangente

        frag = corpo_celeste(
            nome=f"F{k+1:02d}",
            massa=massa_frammento,
            raggio=100.0,  # 100 m (evita falsi contatti reciproci tra frammenti vicini)
            posizione=pos_rottura + offset_pos,
            velocita=vel_frag,
            colore=colori_frammenti[k],
        )
        # Allineiamo la lunghezza delle cronologie con i passi precedenti alla rottura
        frag.cronologia_posizioni = [arr.copy() for arr in nan_passati] + [frag.posizione.copy()]
        frag.cronologia_velocita = [arr.copy() for arr in nan_passati] + [frag.velocita.copy()]
        frag.età = t_rottura
        frammenti.append(frag)

    # Rimuoviamo SL9 intero dal motore attivo (conservando la sua cronologia pre-rottura)
    # e inseriamo i 15 frammenti
    sistema = SistemaPlanetario(sole, pianeti_base + frammenti)
    sistema.tempo_corrente = t_rottura
    sistema.cronologia_tempo = list(giove.cronologia_età)

    # ==========================================================================
    # FASE 2: EVOLUZIONE DELLA COLLANA DI PERLE E IMPATTI SU GIOVE (1992-1994)
    # ==========================================================================
    print(f"\nFase 2: evoluzione dei {N_FRAMMENTI} frammenti fino agli impatti su Giove...")
    durata_fase2 = 820.0 * GIORNO   # ~2.25 anni (fino ad agosto 1994)
    dt_blocco = 6.0 * 3600.0        # Blocchi da 6 ore (12 passi da 30 min per blocco)
    passi_per_blocco = 12
    n_blocchi = int(durata_fase2 / dt_blocco)

    frammenti_attivi = list(frammenti)
    impatti = []

    for blocco in range(n_blocchi):
        if len(frammenti_attivi) == 0:
            break

        # Aggiorniamo la lista dei corpi attivi nel sistema
        sistema.corpi = [sole] + pianeti_base + frammenti_attivi
        sistema.collisione_avvenuta = False
        sistema.simula(
            tempo_totale=dt_blocco,
            n_passi=passi_per_blocco,
            metodo="solve_ivp",
            atol=1e-5,
        )

        # Riempiamo con NaN i passi appena trascorsi per i frammenti già impattati in precedenza
        n_step_aggiunti = len(giove.cronologia_posizioni) - len(sl9.cronologia_posizioni)
        for _ in range(n_step_aggiunti):
            sl9.cronologia_posizioni.append(np.full(3, np.nan))
            sl9.cronologia_velocita.append(np.full(3, np.nan))

        for frag in frammenti:
            if frag not in frammenti_attivi:
                for _ in range(n_step_aggiunti):
                    frag.cronologia_posizioni.append(np.full(3, np.nan))
                    frag.cronologia_velocita.append(np.full(3, np.nan))

        # Controlliamo se uno o più frammenti attivi hanno colpito Giove
        nuovi_impattati = []
        for frag in frammenti_attivi:
            pos_f = np.array(frag.cronologia_posizioni[-n_step_aggiunti:])
            vel_f = np.array(frag.cronologia_velocita[-n_step_aggiunti:])
            pos_g = np.array(giove.cronologia_posizioni[-n_step_aggiunti:])
            vel_g = np.array(giove.cronologia_velocita[-n_step_aggiunti:])

            dist_g = np.linalg.norm(pos_f - pos_g, axis=1)
            indici_hit = np.where(dist_g <= RAGGIO_GIOVE)[0]

            if len(indici_hit) > 0:
                k_hit = int(indici_hit[0])
                idx_globale = len(giove.cronologia_posizioni) - n_step_aggiunti + k_hit
                t_hit = float(sistema.cronologia_tempo[idx_globale])
                data_hit = EPOCA_INIZIALE + timedelta(seconds=t_hit)

                r_rel = pos_f[k_hit] - pos_g[k_hit]
                v_rel = vel_f[k_hit] - vel_g[k_hit]
                vel_impatto = float(np.linalg.norm(v_rel))
                energia_joule = 0.5 * frag.massa * vel_impatto**2
                energia_megatoni = energia_joule / 4.184e15  # 1 Megatone TNT = 4.184e15 J

                impatti.append({
                    "nome": frag.nome,
                    "colore": frag.colore,
                    "delta_v_ms": float(delta_v_lista[int(frag.nome[1:]) - 1]),
                    "t_secondi": t_hit,
                    "data_str": data_hit.strftime("%d/%m/%Y %H:%M"),
                    "r_rel_rj": r_rel / RAGGIO_GIOVE,
                    "vel_impatto_kms": vel_impatto / 1000.0,
                    "energia_mt": energia_megatoni,
                })

                # Tronchiamo la cronologia del frammento subito dopo l'impatto
                for j_post in range(k_hit + 1, n_step_aggiunti):
                    idx_post = len(giove.cronologia_posizioni) - n_step_aggiunti + j_post
                    frag.cronologia_posizioni[idx_post] = np.full(3, np.nan)
                    frag.cronologia_velocita[idx_post] = np.full(3, np.nan)

                nuovi_impattati.append(frag)

        for frag in nuovi_impattati:
            frammenti_attivi.remove(frag)

    # ==========================================================================
    # SALVATAGGIO COMPLETO DEL SISTEMA E DEL REPORT IMPATTI
    # ==========================================================================
    # Ricomponiamo il sistema completo (Sole, pianeti, SL9 pre-rottura + tutti i frammenti)
    sistema_finale = SistemaPlanetario(sole, pianeti_base + [sl9] + frammenti)
    sistema_finale.tempo_corrente = sistema.tempo_corrente
    sistema_finale.cronologia_tempo = list(giove.cronologia_età)
    sistema_finale.collisione_avvenuta = len(impatti) > 0

    percorso_npz = f"{CARTELLA_OUTPUT}/sistema_sl9.npz"
    sistema_finale.salva(percorso_npz)

    # Ordiniamo gli impatti cronologicamente
    impatti.sort(key=lambda x: x["t_secondi"])

    np.savez_compressed(
        f"{CARTELLA_OUTPUT}/eventi_sl9.npz",
        t_rottura=t_rottura,
        idx_perigiovio=idx_perigiovio,
        dist_minima=dist_minima,
        limite_roche=LIMITE_ROCHE_GIOVE,
        raggio_giove=RAGGIO_GIOVE,
        impatti_nomi=np.array([x["nome"] for x in impatti]),
        impatti_colori=np.array([x["colore"] for x in impatti]),
        impatti_delta_v=np.array([x["delta_v_ms"] for x in impatti]),
        impatti_t=np.array([x["t_secondi"] for x in impatti]),
        impatti_date=np.array([x["data_str"] for x in impatti]),
        impatti_r_rj=np.array([x["r_rel_rj"] for x in impatti]) if impatti else np.zeros((0, 3)),
        impatti_vel_kms=np.array([x["vel_impatto_kms"] for x in impatti]),
        impatti_energia_mt=np.array([x["energia_mt"] for x in impatti]),
    )

    righe = [
        "SIMULAZIONE SHOEMAKER-LEVY 9 (1992 - 1994)",
        f"Rottura mareale al perigiovio: {data_rottura:%d/%m/%Y %H:%M} UTC (d_min = {dist_minima/RAGGIO_GIOVE:.2f} R_Giove)",
        f"Frammenti impattati su Giove: {len(impatti)} su {N_FRAMMENTI}",
        "-" * 82,
        f"{'#':<3} {'Frammento':<10} {'Data Impatto (UTC)':<20} {'dv_0 [m/s]':<12} {'v_imp [km/s]':<14} {'Energia [Mt]'}",
        "-" * 82,
    ]
    for k, imp in enumerate(impatti, start=1):
        righe.append(
            f"{k:<3} {imp['nome']:<10} {imp['data_str']:<20} "
            f"{imp['delta_v_ms']:>+7.3f}     {imp['vel_impatto_kms']:>8.2f}      {imp['energia_mt']:>10.1f}"
        )
    righe.append("-" * 82)

    report = "\n".join(righe)
    print("\n" + report)
    with open(f"{CARTELLA_OUTPUT}/report_impatti_sl9.txt", "w", encoding="utf-8") as f:
        f.write(report + "\n")
    print(f"\nSimulazione salvata in: {percorso_npz}")

    righe = [
        "SIMULAZIONE SHOEMAKER-LEVY 9 (1992 - 1994)",
        "=" * 95,
        f"Data rottura mareale    : {data_rottura:%d/%m/%Y %H:%M} UTC",
        f"Tempo rottura (t)       : {t_rottura} s (indice perigiovio: {idx_perigiovio})",
        f"Distanza minima (d_min) : {dist_minima:.2f} km ({dist_minima/RAGGIO_GIOVE:.2f} R_Giove)",
        f"Limite di Roche Giove   : {LIMITE_ROCHE_GIOVE:.2f} km",
        f"Raggio di Giove         : {RAGGIO_GIOVE:.2f} km",
        f"Frammenti impattati     : {len(impatti)} su {N_FRAMMENTI}",
        "=" * 95,
        "",
        f"{'#':<3} {'Frammento':<10} {'Colore':<10} {'Data Impatto (UTC)':<20} "
        f"{'t [s]':<14} {'dv_0 [m/s]':<11} {'v_imp [km/s]':<13} {'Energia [Mt]':<13} {'Posizione rel. [R_J]'}",
        "-" * 125,
    ]

    for k, imp in enumerate(impatti, start=1):
        rx, ry, rz = imp["r_rel_rj"]
        pos_str = f"[{rx:+.3f}, {ry:+.3f}, {rz:+.3f}]"
        righe.append(
            f"{k:<3} {imp['nome']:<10} {imp['colore']:<10} {imp['data_str']:<20} "
            f"{imp['t_secondi']:<14.1f} {imp['delta_v_ms']:>+8.3f}    {imp['vel_impatto_kms']:>9.2f}     "
            f"{imp['energia_mt']:>10.1f}    {pos_str}"
        )

    righe.append("-" * 125)

    report = "\n".join(righe)
    print("\n" + report)

    percorso_txt = f"{CARTELLA_OUTPUT}/report_impatti_sl9.txt"
    with open(percorso_txt, "w", encoding="utf-8") as f:
        f.write(report + "\n")

    print(f"\nSimulazione salvata in: {percorso_txt}")
