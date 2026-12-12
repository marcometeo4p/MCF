"""
sim_sl9.py
Simulazione della cometa Shoemaker-Levy 9 (1992-1994):
1. Avvicinamento a Giove e frammentazione mareale al limite di Roche (luglio 1992).
2. Impulso mareale + dispersione di velocità (Soluzione B) e formazione della 'collana di perle'.
3. Registrazione degli impatti sequenziali su Giove (luglio 1994) e salvataggio su disco.
"""

from datetime import datetime, timedelta
import numpy as np
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt

from corpi import corpo_celeste
from sistema_1 import SistemaPlanetario
from costanti import GIORNO, crea_dir, EFFEMERIDI_1_6_1992_SL9, raggi_s_solare

CARTELLA_OUTPUT = "output/comete/sl9_1992_1994🦤🦏"
crea_dir(CARTELLA_OUTPUT)

EPOCA_INIZIALE = datetime(1992, 6, 1, 0, 0, 0)
RAGGIO_GIOVE = raggi_s_solare["Giove_nubi"]       # Raggio equatoriale alle nubi [m]
LIMITE_ROCHE_GIOVE = 2.44 * RAGGIO_GIOVE        # ~1.744e8 m (~174.400 km)
N_FRAMMENTI = 15


def crea_corpo_da_effemeridi(nome: str, colore_default: str = None) -> corpo_celeste:
    dati = EFFEMERIDI_1_6_1992_SL9[nome]
    raggio = RAGGIO_GIOVE if nome == "Giove_nubi" else dati["raggio"]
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

    # 55 giorni con passo di 30 minuti per catturare il perigiovio
    dt_fase1 = 1800.0
    n_passi_f1 = int((55.0 * GIORNO) / dt_fase1)
    print("Fase 1: simulazione avvicinamento al limite di Roche di Giove...")
    sistema.simula(
        tempo_totale=n_passi_f1 * dt_fase1,
        n_passi=n_passi_f1,
        metodo="solve_ivp",
        rtol=1e-8,
        atol=1e-1,
    )

    # Troviamo l'istante di massimo avvicinamento a Giove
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
    # GENERAZIONE DELLO SCIAME DI FRAMMENTI AL PERIGIOVIO (SOLUZIONE B)
    # ==========================================================================
    pos_rottura = sl9.posizione.copy()
    vel_rottura = sl9.velocita.copy()
    vel_rel_giove = vel_rottura - giove.velocita
    versore_tangente = vel_rel_giove / np.linalg.norm(vel_rel_giove)

    cmap = plt.cm.plasma
    colori_frammenti = [mcolors.to_hex(cmap(x)) for x in np.linspace(0.08, 0.92, N_FRAMMENTI)]

    # Frenata mareale netta (-22 m/s) + dispersione tra i frammenti per formare la collana di perle
    frenata_mareale = -22.0 * versore_tangente
    delta_v_lista = np.linspace(-0.35, 0.35, N_FRAMMENTI)  # [m/s]

    frammenti = []
    massa_frammento = sl9.massa / N_FRAMMENTI
    nan_passati = [np.full(3, np.nan) for _ in range(n_keep - 1)]

    for k in range(N_FRAMMENTI):
        offset_pos = (k - N_FRAMMENTI // 2) * 1000.0 * versore_tangente
        vel_frag = vel_rottura + frenata_mareale + delta_v_lista[k] * versore_tangente

        frag = corpo_celeste(
            nome=f"F{k+1:02d}",
            massa=0.5,      # Particella di prova (velocizza enormemente l'integrazione)
            raggio=100.0,   # 100 m (evita falsi contatti reciproci tra frammenti vicini)
            posizione=pos_rottura + offset_pos,
            velocita=vel_frag,
            colore=colori_frammenti[k],
        )
        frag.cronologia_posizioni = [arr.copy() for arr in nan_passati] + [frag.posizione.copy()]
        frag.cronologia_velocita = [arr.copy() for arr in nan_passati] + [frag.velocita.copy()]
        frag.età = t_rottura
        frammenti.append(frag)

    # Sistema con Sole, pianeti e i 15 frammenti
    sistema = SistemaPlanetario(sole, pianeti_base + frammenti)
    sistema.tempo_corrente = t_rottura
    sistema.cronologia_tempo = list(giove.cronologia_età)

    # ==========================================================================
    # FASE 2A: LUNGO VIAGGIO VERSO L'APOGIOVIO E RITORNO (UNICA CHIAMATA RAPIDA)
    # ==========================================================================
    print(f"\nFase 2A: propagazione rapida verso l'apogiovio (720 giorni)...")
    n_prima = len(giove.cronologia_posizioni)
    durata_crociera = 720.0 * GIORNO
    n_passi_crociera = int(durata_crociera / (2.0 * 3600.0))  # Passo di 2 ore

    sistema.simula(
        tempo_totale=durata_crociera,
        n_passi=n_passi_crociera,
        metodo="solve_ivp",
        rtol=1e-7,
        atol=1.0,
    )

    # ==========================================================================
    # FASE 2B: FINESTRA FINALE AD ALTA RISOLUZIONE (100 GIORNI, PASSO 30 MIN)
    # ==========================================================================
    print("Fase 2B: avvicinamento finale e analisi impatti (100 giorni, passo 30 min)...")
    durata_finale = 100.0 * GIORNO
    n_passi_finale = int(durata_finale / 1800.0)  # Passo di 30 minuti

    sistema.simula(
        tempo_totale=durata_finale,
        n_passi=n_passi_finale,
        metodo="solve_ivp",
        rtol=1e-8,
        atol=1e-1,
    )

    # Allineiamo la cronologia di SL9 intero con NaN dopo la rottura
    n_step_totali_f2 = len(giove.cronologia_posizioni) - n_prima
    for _ in range(n_step_totali_f2):
        sl9.cronologia_posizioni.append(np.full(3, np.nan))
        sl9.cronologia_velocita.append(np.full(3, np.nan))

    # ==========================================================================
    # ANALISI POST-SIMULAZIONE DEGLI IMPATTI SU GIOVE
    # ==========================================================================
    pos_g_all = np.array(giove.cronologia_posizioni)
    vel_g_all = np.array(giove.cronologia_velocita)
    tempi_all = np.array(giove.cronologia_età)

    impatti = []
    for k, frag in enumerate(frammenti):
        pos_f = np.array(frag.cronologia_posizioni)
        vel_f = np.array(frag.cronologia_velocita)

        # Cerchiamo il primo ingresso dentro R_Giove dopo la rottura (da n_keep in poi)
        dist_g = np.linalg.norm(pos_f[n_keep:] - pos_g_all[n_keep:], axis=1)
        indici_hit = np.where(dist_g <= RAGGIO_GIOVE)[0]

        if len(indici_hit) > 0:
            idx_hit = n_keep + int(indici_hit[0])
            t_hit = float(tempi_all[idx_hit])
            data_hit = EPOCA_INIZIALE + timedelta(seconds=t_hit)

            r_rel = pos_f[idx_hit] - pos_g_all[idx_hit]
            v_rel = vel_f[idx_hit] - vel_g_all[idx_hit]
            vel_impatto = float(np.linalg.norm(v_rel))
            energia_joule = 0.5 * massa_frammento * vel_impatto**2
            energia_megatoni = energia_joule / 4.184e15  # 1 Megatone TNT = 4.184e15 J

            impatti.append({
                "nome": frag.nome,
                "colore": frag.colore,
                "delta_v_ms": float(delta_v_lista[k]),
                "t_secondi": t_hit,
                "data_str": data_hit.strftime("%d/%m/%Y %H:%M"),
                "r_rel_rj": r_rel / RAGGIO_GIOVE,
                "vel_impatto_kms": vel_impatto / 1000.0,
                "energia_mt": energia_megatoni,
            })

            # Tronchiamo la traiettoria del frammento subito dopo l'impatto
            for idx_post in range(idx_hit + 1, len(frag.cronologia_posizioni)):
                frag.cronologia_posizioni[idx_post] = np.full(3, np.nan)
                frag.cronologia_velocita[idx_post] = np.full(3, np.nan)

    # ==========================================================================
    # SALVATAGGIO COMPLETO DEL SISTEMA E DEL REPORT IMPATTI
    # ==========================================================================
    sistema_finale = SistemaPlanetario(sole, pianeti_base + [sl9] + frammenti)
    sistema_finale.tempo_corrente = sistema.tempo_corrente
    sistema_finale.cronologia_tempo = list(giove.cronologia_età)
    sistema_finale.collisione_avvenuta = len(impatti) > 0

    percorso_npz = f"{CARTELLA_OUTPUT}/sistema_sl9.npz"
    sistema_finale.salva(percorso_npz)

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
        "=" * 95,
        f"Data rottura mareale    : {data_rottura:%d/%m/%Y %H:%M} UTC",
        f"Tempo rottura (t)       : {t_rottura} s (indice perigiovio: {idx_perigiovio})",
        f"Distanza minima (d_min) : {dist_minima / 1e3:.2f} km ({dist_minima / RAGGIO_GIOVE:.2f} R_Giove)",
        f"Limite di Roche Giove   : {LIMITE_ROCHE_GIOVE / 1e3:.2f} km",
        f"Raggio di Giove         : {RAGGIO_GIOVE / 1e3:.2f} km",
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

    print(f"\nSimulazione salvata in: {percorso_npz}")
    print(f"Report salvato in:      {percorso_txt}")