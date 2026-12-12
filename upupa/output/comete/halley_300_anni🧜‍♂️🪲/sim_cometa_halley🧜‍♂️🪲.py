"""
sim_halley.py
Simulazione della cometa 1P/Halley per 300 anni a partire dal 01/01/2027
nel Sistema Solare completo (per includere tutte le perturbazioni planetarie).
Individua i futuri passaggi al perielio, le variazioni del periodo orbitale
e salva lo stato completo del sistema su disco.
"""

from datetime import datetime, timedelta
import numpy as np

from corpi import corpo_celeste
from sistema_1 import SistemaPlanetario
from costanti import EFFEMERIDI_2027, UA, GIORNO, ANNO, crea_dir

CARTELLA_OUTPUT = "output/comete/halley_300_anni🧜‍♂️🪲"


EPOCA_INIZIALE = datetime(2027, 1, 1, 0, 0, 0)

# Fallback nel caso in cui Halley non sia ancora stata aggiunta a EFFEMERIDI_2027
if "Halley" not in EFFEMERIDI_2027:
    EFFEMERIDI_2027["Halley"] = {
        "massa": 2.2e14,
        "raggio": 5500.0,
        "posizione": np.array([-18.8620, 27.7310, -9.7890]) * UA,
        "velocita": np.array([0.000696, -0.000080, 0.000203]) * (UA / GIORNO),
        "colore": "#00CEC9",
    }


def crea_corpo(nome: str, colore_default: str = None) -> corpo_celeste:
    dati = EFFEMERIDI_2027[nome]
    colore = dati.get("colore", colore_default)
    return corpo_celeste(nome, dati["massa"], dati["raggio"], dati["posizione"], dati["velocita"], colore)


if __name__ == "__main__":
    crea_dir(CARTELLA_OUTPUT)
    # Simuliamo tutti gli 8 pianeti per avere le perturbazioni gravitazionali reali
    # (in grafici_halley.py selezioneremo poi solo quelli utili come scala visiva)
    sole = crea_corpo("Sole")
    nomi_pianeti = ["Mercurio", "Venere", "Terra", "Marte", "Giove", "Saturno", "Urano", "Nettuno"]
    pianeti = [crea_corpo(nome) for nome in nomi_pianeti]
    halley = crea_corpo("Halley")

    sistema = SistemaPlanetario(sole, pianeti + [halley])
    sistema.sposta_nel_centro_di_massa()

    anni_sim = 300.0
    dt = 2.0 * GIORNO  # Passo di campionamento di 2 giorni (~54.788 punti)
    n_passi = int((anni_sim * ANNO) / dt)

    print(f"Avvio simulazione di {anni_sim:.0f} anni per 1P/Halley ({n_passi} passi)...")
    sistema.simula(tempo_totale=n_passi * dt, n_passi=n_passi, metodo="solve_ivp", atol=1e-5)

    # Analisi distanza eliocentrica e ricerca dei passaggi al perielio (minimi locali)
    pos_sole = np.array(sole.cronologia_posizioni)
    pos_halley = np.array(halley.cronologia_posizioni)
    vel_halley = np.array(halley.cronologia_velocita) - np.array(sole.cronologia_velocita)

    distanze_ua = np.linalg.norm(pos_halley - pos_sole, axis=1) / UA
    velocita_kms = np.linalg.norm(vel_halley, axis=1) / 1000.0
    tempi = np.array(sistema.cronologia_tempo)

    # Minimi locali della distanza (ignorando i primi e ultimi 10 passi)
    indici_perielio = [
        i for i in range(10, len(distanze_ua) - 10)
        if distanze_ua[i] < distanze_ua[i - 1] and distanze_ua[i] <= distanze_ua[i + 1]
    ]

    righe = [
        "SIMULAZIONE COMETA 1P/HALLEY (2027 - 2327)",
        f"Passaggi al perielio individuati in {anni_sim:.0f} anni: {len(indici_perielio)}",
        "-" * 84,
        f"{'#':<3} {'Data Perielio (UTC)':<22} {'q [UA]':<12} {'v_max [km/s]':<15} {'Periodo dal prec. [anni]'}",
        "-" * 84,
    ]

    for k, idx in enumerate(indici_perielio, start=1):
        data_p = EPOCA_INIZIALE + timedelta(seconds=float(tempi[idx]))
        periodo_str = (
            f"{(tempi[idx] - tempi[indici_perielio[k - 2]]) / ANNO:.2f}"
            if k > 1
            else "--- (primo passaggio)"
        )
        righe.append(
            f"{k:<3} {data_p:%d/%m/%Y %H:%M}       {distanze_ua[idx]:<12.4f} "
            f"{velocita_kms[idx]:<15.2f} {periodo_str}"
        )
    righe.append("-" * 84)

    report = "\n".join(righe)
    print("\n" + report)

    with open(f"{CARTELLA_OUTPUT}/report_halley_300_anni.txt", "w", encoding="utf-8") as f:
        f.write(report + "\n")

    # Salvataggio completo del sistema
    percorso_npz = f"{CARTELLA_OUTPUT}/sistema_halley.npz"
    sistema.salva(percorso_npz)
    print(f"\nSimulazione salvata in: {percorso_npz}")