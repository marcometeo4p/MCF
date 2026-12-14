"""
grafici.py
Visualizzazione 2D, 3D e animata delle orbite, analisi della velocità radiale
della stella (spettroscopia Doppler) e diagnostica energetica.
"""

import re
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from costanti import UA, GIORNO, ANNO, raggi_s_solare,colori_s_solare
RAGGI_SOLARI = raggi_s_solare  # Alias per compatibilità con codice esistente


# Colori leggibili per i pianeti del Sistema Solare (fallback automatico per altri corpi)
COLORI_DEFAULT = colori_s_solare
'''{
    "Sole": "#FDB813",
    "Mercurio": "#9E9E9E",
    "Venere": "#E6C27A",
    "Terra": "#2E86DE",
    "Marte": "#E55039",
    "Giove": "#D980FA",
    "Saturno": "#F8C291",
    "Urano": "#7ED6DF",
    "Nettuno": "#30336B",
}'''


def _colore_corpo(corpo, i: int):
    # Prende corpo.colore se esiste, altrimenti None
    colore_custom = getattr(corpo, "colore", None)
    
    if colore_custom:
        return colore_custom
    
    # Esempio di lista di colori di fallback basata sull'indice
    colori_default = ["blue", "orange", "green", "red", "purple"]
    return colori_default[i % len(colori_default)]

    '''if colore_custom:
        return colore_custom
    if corpo.nome in COLORI_DEFAULT:
        return COLORI_DEFAULT[corpo.nome]
    palette = plt.cm.tab10.colors
    return palette[indice % len(palette)]'''


def _nome_file_da_titolo(titolo: str, estensione: str,nome_folder: str = None, nome_file: str = None) -> str:
    """
    Costruisce un nome file valido a partire dal titolo del grafico
    se 'nome_file' non è stato specificato esplicitamente.
    """
    if nome_file:
        if not nome_file.lower().endswith(f".{estensione}"):
            return f"{nome_file}.{estensione}"
        return nome_file

    # Rimuove simboli matematici/speciali e sostituisce gli spazi con underscore
    pulito = re.sub(r"[^\w\s-]", "", titolo).strip()
    pulito = re.sub(r"[-\s]+", "_", pulito)
    if not pulito:
        pulito = "grafico"
    if nome_folder:
        return f"{nome_folder}/{pulito}.{estensione}"
    return f"{pulito}.{estensione}"


GIORNO_LUCE_M = 299792458.0 * 86400.0  # ~2.5902068e13 m (circa 173.1446 UA)

def plot_orbite_2d(
    sistema,
    scala_ua: bool = True,
    scala_giorni_luce: bool = False,
    limite_ua: float = None,
    titolo: str = "Traiettorie Orbitali (Piano xy)",
    salva: bool = False,
    nome_file: str = None,
    nome_folder: str = None,
):
    """
    Disegna le traiettorie 2D sul piano xy (piano dell'eclittica).
    Imposta 'scala_giorni_luce=True' per scale interstellari (1 giorno-luce ≈ 173.14 UA).
    Usa 'limite' nell'unità di misura selezionata per zoomare su una regione specifica.
    """
    if scala_giorni_luce:
        fattore = GIORNO_LUCE_M
        unita = "giorni-luce"
    elif scala_ua:
        fattore = UA
        unita = "UA"
    else:
        fattore = 1.0
        unita = "m"

    fig, ax = plt.subplots(figsize=(8, 8))

    for i, corpo in enumerate(sistema.corpi):
        if len(corpo.cronologia_posizioni) == 0:
            raise ValueError("Cronologia vuota: esegui prima sistema.simula(..., salva_cronologia=True).")

        pos = np.array(corpo.cronologia_posizioni) / fattore
        colore = _colore_corpo(corpo, i)

        ax.plot(pos[:, 0], pos[:, 1], label=corpo.nome, color=colore, linewidth=1.4)
        # Punto iniziale (croce) e posizione finale (pallino)
        ax.scatter(pos[0, 0], pos[0, 1], color=colore, marker="x", s=35, alpha=0.7)
        dimensione = 90 if i == 0 else 45
        ax.scatter(pos[-1, 0], pos[-1, 1], color=colore, s=dimensione, zorder=5)

    ax.set_xlabel(f"x [{unita}]")
    ax.set_ylabel(f"y [{unita}]")
    ax.set_title(titolo)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper right")
    limite=limite_ua
    if limite_ua is not None:
        ax.set_xlim(-limite, limite)
        ax.set_ylim(-limite, limite)

    plt.tight_layout()
    if salva:
        percorso = _nome_file_da_titolo(titolo, "png", nome_folder, nome_file)
        plt.savefig(percorso, dpi=300, bbox_inches="tight")
    plt.show()



def plot_orbite_3d(
    sistema,
    scala_ua: bool = True,
    scala_giorni_luce: bool = False,
    limite_ua: float = None,
    titolo: str = "Traiettorie Orbitali 3D",
    salva: bool = False,
    nome_file: str = None,
    nome_folder: str = None,
):
    """
    Grafico 3D statico con le sole traiettorie nello spazio e le posizioni finali.
    """
    if scala_giorni_luce:
        fattore = GIORNO_LUCE_M
        unita = "giorni-luce"
    elif scala_ua:
        fattore = UA
        unita = "UA"
    else:
        fattore = 1.0
        unita = "m"

    traiettorie = [np.array(c.cronologia_posizioni) / fattore for c in sistema.corpi]

    fig = plt.figure(figsize=(9, 8))
    ax = fig.add_subplot(111, projection="3d")

    for i, corpo in enumerate(sistema.corpi):
        if len(corpo.cronologia_posizioni) == 0:
            raise ValueError("Cronologia vuota: esegui prima sistema.simula(..., salva_cronologia=True).")

        pos = np.array(corpo.cronologia_posizioni) / fattore
        colore = _colore_corpo(corpo, i)

        ax.plot(pos[:, 0], pos[:, 1], pos[:, 2], label=corpo.nome, color=colore, linewidth=1.4)
        dimensione = 90 if i == 0 else 40
        ax.scatter(pos[-1, 0], pos[-1, 1], pos[-1, 2], color=colore, s=dimensione)

    ax.set_xlabel(f"x [{unita}]")
    ax.set_ylabel(f"y [{unita}]")
    ax.set_zlabel(f"z [{unita}]")
    ax.set_title(titolo)
    ax.legend(loc="upper right")
    # Limiti degli assi fissati sull'intera simulazione
    if limite_ua is not None and scala_ua:
        lim = limite_ua
    else:
        lim = max(np.max(np.abs(tr[:, :2])) for tr in traiettorie) * 1.05

    lim_z = max(np.max(np.abs(tr[:, 2])) for tr in traiettorie) * 1.05
    if lim_z == 0:
        lim_z = lim * 0.1  # evita zlim=(0, 0) se le orbite sono perfettamente piane

    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_zlim(-lim_z, lim_z)
    if limite_ua is not None and scala_ua:
        ax.set_xlim(-limite_ua, limite_ua)
        ax.set_ylim(-limite_ua, limite_ua)
        #ax.set_zlim(-limite_ua / 2.0, limite_ua / 2.0)

    plt.tight_layout()
    if salva:
        percorso = _nome_file_da_titolo(titolo, "png", nome_folder, nome_file)
        plt.savefig(percorso, dpi=300, bbox_inches="tight")
    plt.show()

def plot_orbite_3d_rotante(
    sistema,
    scala_ua: bool = True,
    limite_ua: float = None,
    titolo: str = "Traiettorie Orbitali 3D",
    elevazione: float = 25.0,
    fps: int = 30,
    durata_s: int = 12,
    salva: bool = False,
    nome_file: str = None,
    nome_folder: str = None,
):
    """
    Grafico 3D animato con rotazione continua della camera a 360° per evidenziare
    la tridimensionalità delle orbite.
    """
    fattore = UA if scala_ua else 1.0
    unita = "UA" if scala_ua else "m"

    for corpo in sistema.corpi:
        if len(corpo.cronologia_posizioni) == 0:
            raise ValueError("Cronologia vuota: esegui prima sistema.simula(..., salva_cronologia=True).")

    traiettorie = [np.array(c.cronologia_posizioni) / fattore for c in sistema.corpi]

    fig = plt.figure(figsize=(9, 8))
    ax = fig.add_subplot(111, projection="3d")

    for i, corpo in enumerate(sistema.corpi):
        pos = traiettorie[i]
        colore = _colore_corpo(corpo, i)

        ax.plot(pos[:, 0], pos[:, 1], pos[:, 2], label=corpo.nome, color=colore, linewidth=1.4)
        dimensione = 90 if i == 0 else 40
        ax.scatter(pos[-1, 0], pos[-1, 1], pos[-1, 2], color=colore, s=dimensione)

    ax.set_xlabel(f"x [{unita}]")
    ax.set_ylabel(f"y [{unita}]")
    ax.set_zlabel(f"z [{unita}]")
    ax.set_title(titolo)
    ax.legend(loc="upper right")

    # Limiti degli assi fissati sull'intera simulazione
    if limite_ua is not None and scala_ua:
        lim = limite_ua
    else:
        lim = max(np.max(np.abs(tr[:, :2])) for tr in traiettorie) * 1.05

    lim_z = max(np.max(np.abs(tr[:, 2])) for tr in traiettorie) * 1.05
    if lim_z == 0:
        lim_z = lim * 0.1  # evita zlim=(0, 0) se le orbite sono perfettamente piane

    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_zlim(-lim_z, lim_z)

    # Configurazione animazione (giro completo di 360°)
    n_frames = max(1, int(round(fps * durata_s)))
    angoli = np.linspace(0, 360, n_frames, endpoint=False)

    def aggiorna_camera(frame_idx):
        ax.view_init(elev=elevazione, azim=angoli[frame_idx])
        return (ax,)

    plt.tight_layout()
    anim = FuncAnimation(
        fig,
        aggiorna_camera,
        frames=n_frames,
        interval=1000 / fps,
        blit=False,
    )

    if salva:
        # Salva come GIF (usa pillow, già incluso con matplotlib)
        percorso = _nome_file_da_titolo(titolo, "gif", nome_folder, nome_file)
        anim.save(percorso, writer="pillow", fps=fps)

    plt.show()
    return anim


def anima_orbite_3d(
    sistema,
    passo_frame: int = 1,
    lunghezza_scia: int = 120,
    intervallo_ms: int = 25,
    scala_ua: bool = True,
    limite_ua: float = None,
    titolo: str = "Evoluzione 3D",
    salva: bool = False,
    nome_file: str = None,
    nome_folder: str = None,
):
    """
    Animazione 3D dell'evoluzione temporale del sistema con scia orbitale.
    - passo_frame: salta N passi per velocizzare l'animazione su simulazioni lunghe
    - lunghezza_scia: numero di punti mostrati dietro ogni corpo
    """
    fattore = UA if scala_ua else 1.0
    unita = "UA" if scala_ua else "m"

    traiettorie = [np.array(c.cronologia_posizioni) / fattore for c in sistema.corpi]
    tempi_anni = np.array(sistema.cronologia_tempo) / ANNO
    n_step = len(tempi_anni)
    indici_frame = range(0, n_step, passo_frame)

    fig = plt.figure(figsize=(9, 8))
    ax = fig.add_subplot(111, projection="3d")

    linee = []
    punti = []
    for i, corpo in enumerate(sistema.corpi):
        colore = _colore_corpo(corpo, i)
        (linea,) = ax.plot([], [], [], color=colore, linewidth=1.2, alpha=0.8, label=corpo.nome)
        dim = 9 if i == 0 else 6
        (punto,) = ax.plot([], [], [], marker="o", markersize=dim, color=colore)
        linee.append(linea)
        punti.append(punto)

# Limiti degli assi fissati sull'intera simulazione
    if limite_ua is not None and scala_ua:
        lim = limite_ua
    else:
        lim = max(np.max(np.abs(tr[:, :2])) for tr in traiettorie) * 1.05

    lim_z = max(np.max(np.abs(tr[:, 2])) for tr in traiettorie) * 1.05
    if lim_z == 0:
        lim_z = lim * 0.1  # evita zlim=(0, 0) se le orbite sono perfettamente piane

    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_zlim(-lim_z, lim_z)
    ax.set_xlabel(f"x [{unita}]")
    ax.set_ylabel(f"y [{unita}]")
    ax.set_zlabel(f"z [{unita}]")
    ax.legend(loc="upper right")
    titolo_ax = ax.set_title(f"{titolo} — Tempo: 0.00 anni")

    def aggiorna(frame):
        inizio = max(0, frame - lunghezza_scia)
        for i in range(len(sistema.corpi)):
            tr = traiettorie[i]
            linee[i].set_data(tr[inizio : frame + 1, 0], tr[inizio : frame + 1, 1])
            linee[i].set_3d_properties(tr[inizio : frame + 1, 2])

            punti[i].set_data([tr[frame, 0]], [tr[frame, 1]])
            punti[i].set_3d_properties([tr[frame, 2]])

        titolo_ax.set_text(f"{titolo} — Tempo: {tempi_anni[frame]:.2f} anni")
        return linee + punti + [titolo_ax]

    anim = FuncAnimation(fig, aggiorna, frames=indici_frame, interval=intervallo_ms, blit=False)

    plt.tight_layout()
    if salva:
        percorso = _nome_file_da_titolo(titolo, "gif", nome_folder, nome_file)
        anim.save(percorso, writer="pillow", fps=30)

    plt.show()
    return anim


def anima_orbite_2d(
    sistema,
    passo_frame: int = 1,
    lunghezza_scia: int = 120,
    intervallo_ms: int = 25,
    scala_ua: bool = True,
    limite_ua: float = None,
    titolo: str = "Evoluzione 2D (xy)",
    salva: bool = False,
    nome_file: str = None,
    nome_folder: str = None,
):
    """
    Animazione 2D sul piano xy: ideale per confrontare i periodi orbitali
    dei pianeti interni ed esterni.
    """
    fattore = UA if scala_ua else 1.0
    unita = "UA" if scala_ua else "m"

    traiettorie = [np.array(c.cronologia_posizioni) / fattore for c in sistema.corpi]
    tempi_anni = np.array(sistema.cronologia_tempo) / ANNO
    indici_frame = range(0, len(tempi_anni), passo_frame)

    fig, ax = plt.subplots(figsize=(8, 8))
    linee = []
    punti = []

    for i, corpo in enumerate(sistema.corpi):
        colore = _colore_corpo(corpo, i)
        (linea,) = ax.plot([], [], color=colore, linewidth=1.3, alpha=0.8, label=corpo.nome)
        dim = 10 if i == 0 else 6
        (punto,) = ax.plot([], [], marker="o", markersize=dim, color=colore)
        linee.append(linea)
        punti.append(punto)

    if limite_ua is not None and scala_ua:
        lim = limite_ua
    else:
        lim = max(np.max(np.abs(tr[:, :2])) for tr in traiettorie) * 1.05

    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(f"x [{unita}]")
    ax.set_ylabel(f"y [{unita}]")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper right")
    titolo_ax = ax.set_title(f"{titolo} — Tempo: 0.00 anni")

    def aggiorna(frame):
        inizio = max(0, frame - lunghezza_scia)
        for i in range(len(sistema.corpi)):
            tr = traiettorie[i]
            linee[i].set_data(tr[inizio : frame + 1, 0], tr[inizio : frame + 1, 1])
            punti[i].set_data([tr[frame, 0]], [tr[frame, 1]])

        titolo_ax.set_text(f"{titolo} — Tempo: {tempi_anni[frame]:.2f} anni")
        return linee + punti + [titolo_ax]

    anim = FuncAnimation(fig, aggiorna, frames=indici_frame, interval=intervallo_ms, blit=True)

    plt.tight_layout()
    if salva:
        percorso = _nome_file_da_titolo(titolo, "gif", nome_folder, nome_file)
        anim.save(percorso, writer="pillow", fps=30)

    plt.show()
    return anim


def plot_danza_sole(
    sistema,
    indice_stella: int = 0,
    titolo: str = None,
    salva: bool = False,
    nome_file: str = None,
    nome_folder: str = None,
):
    """
    Visualizza il moto della stella attorno al baricentro del sistema (in raggi solari).
    Richiede di aver chiamato prima sistema.sposta_nel_centro_di_massa().
    """
    stella = sistema.corpi[indice_stella]
    r_stella = stella.raggio if stella.raggio > 0 else RAGGI_SOLARI["Sole"]
    pos = np.array(stella.cronologia_posizioni) / r_stella

    if titolo is None:
        titolo = f"Oscillazione di {stella.nome} attorno al Centro di Massa"

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.plot(pos[:, 0], pos[:, 1], color="#FDB813", linewidth=1.8, label=f"Traiettoria {stella.nome}")
    ax.scatter(0, 0, color="black", marker="+", s=80, label="Baricentro (0, 0)")
    ax.scatter(pos[-1, 0], pos[-1, 1], color="#E55039", s=50, zorder=5, label="Posizione finale")

    # Cerchio di riferimento pari a 1 raggio solare
    cerchio = plt.Circle((0, 0), 1.0, color="gray", fill=False, linestyle="--", alpha=0.6, label="1 Raggio stellare")
    ax.add_patch(cerchio)

    ax.set_xlabel(r"$x\ [R_\odot]$")
    ax.set_ylabel(r"$y\ [R_\odot]$")
    ax.set_title(titolo)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="best")

    plt.tight_layout()
    if salva:
        percorso = _nome_file_da_titolo(titolo, "png", nome_folder, nome_file)
        plt.savefig(percorso, dpi=300, bbox_inches="tight")
    plt.show()


def plot_velocita_radiale(
    sistema,
    indice_stella: int = 0,
    linea_di_vista: list = [1.0, 0.0, 0.0],
    unita_tempo: str = "giorni",
    titolo: str = "Velocità Radiale della Stella (Effetto Doppler)",
    salva: bool = False,
    nome_file: str = None,
    nome_folder: str = None,
):
    """
    Traccia la velocità radiale v_r(t) della stella in m/s e mostra la semiampiezza K.
    """
    vr = sistema.velocita_radiale_stella(indice_stella=indice_stella, linea_di_vista=linea_di_vista)
    tempi = np.array(sistema.cronologia_tempo)

    if unita_tempo == "anni":
        tempi_plot = tempi / ANNO
        etichetta_t = "Tempo [anni]"
    else:
        tempi_plot = tempi / GIORNO
        etichetta_t = "Tempo [giorni]"

    semiampiezza_K = 0.5 * (np.max(vr) - np.min(vr))

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(tempi_plot, vr, color="#1B9CFC", linewidth=1.6, label=rf"$v_r(t)$  (Semiampiezza $K = {semiampiezza_K:.2f}$ m/s)")
    ax.axhline(0.0, color="gray", linestyle="--", linewidth=0.9)

    ax.set_xlabel(etichetta_t)
    ax.set_ylabel("Velocità radiale [m/s]")
    ax.set_title(titolo)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="best")

    plt.tight_layout()
    if salva:
        percorso = _nome_file_da_titolo(titolo, "png", nome_folder, nome_file)
        plt.savefig(percorso, dpi=300, bbox_inches="tight")
    plt.show()


def plot_confronto_doppler(
    lista_sistemi: list,
    etichette: list,
    indice_stella: int = 0,
    linea_di_vista: list = [1.0, 0.0, 0.0],
    unita_tempo: str = "giorni",
    titolo: str = "Confronto Velocità Radiali al variare dei parametri",
    salva: bool = False,
    nome_file: str = None,
    nome_folder: str = None,
):
    """
    Sovrappone le curve di velocità radiale di più simulazioni per studiare
    come massa, distanza o inclinazione influenzano la rivelabilità Doppler.
    """
    fig, ax = plt.subplots(figsize=(10, 5))

    for sistema, etichetta in zip(lista_sistemi, etichette):
        vr = sistema.velocita_radiale_stella(indice_stella=indice_stella, linea_di_vista=linea_di_vista)
        tempi = np.array(sistema.cronologia_tempo)
        tempi_plot = tempi / ANNO if unita_tempo == "anni" else tempi / GIORNO
        K = 0.5 * (np.max(vr) - np.min(vr))
        ax.plot(tempi_plot, vr, linewidth=1.6, label=f"{etichetta} (K = {K:.2f} m/s)")

    ax.axhline(0.0, color="gray", linestyle="--", linewidth=0.9)
    ax.set_xlabel("Tempo [anni]" if unita_tempo == "anni" else "Tempo [giorni]")
    ax.set_ylabel("Velocità radiale [m/s]")
    ax.set_title(titolo)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="best")

    plt.tight_layout()
    if salva:
        percorso = _nome_file_da_titolo(titolo, "png", nome_folder, nome_file)
        plt.savefig(percorso, dpi=300, bbox_inches="tight")
    plt.show()


def plot_conservazione_energia(
    tempi: np.ndarray,
    energie: np.ndarray,
    titolo: str = "Conservazione dell'Energia Meccanica Totale",
    salva: bool = False,
    nome_file: str = None,
    nome_folder: str = None,
):
    """
    Verifica la stabilità numerica mostrando l'errore relativo sull'energia totale:
    (E(t) - E(0)) / |E(0)|.
    """
    tempi_anni = np.asarray(tempi) / ANNO
    energie_arr = np.asarray(energie)
    deriva_relativa = (energie_arr - energie_arr[0]) / abs(energie_arr[0])

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(tempi_anni, deriva_relativa, color="#20BF6B", linewidth=1.4)
    ax.set_xlabel("Tempo [anni]")
    ax.set_ylabel(r"$(E(t) - E_0) / |E_0|$")
    ax.set_title(titolo)
    ax.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    if salva:
        percorso = _nome_file_da_titolo(titolo, "png", nome_folder, nome_file)
        plt.savefig(percorso, dpi=300, bbox_inches="tight")
    plt.show()