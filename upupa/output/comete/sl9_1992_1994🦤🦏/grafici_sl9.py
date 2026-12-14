"""
grafici_sl9.py
Visualizzazione dei risultati salvati della simulazione Shoemaker-Levy 9:
1. Vista eliocentrica 3D (tramite grafici.py).
2. Vista giovecentrica completa + zoom sulla rottura al limite di Roche e impatti.
3. Mappa degli impatti sul disco di Giove e timeline energetica.
4. Animazione 2D giovecentrica (.gif) della 'collana di perle'.
"""

from datetime import datetime, timedelta
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from sistema_1 import SistemaPlanetario
from costanti import GIORNO
from grafici import plot_orbite_3d

CARTELLA = "output/comete/sl9_1992_1994🦤🦏"
EPOCA_INIZIALE = datetime(1992, 6, 1, 0, 0, 0)

# --- Caricamento istantaneo dei dati simulati ---
sistema = SistemaPlanetario.carica(f"{CARTELLA}/sistema_sl9.npz")
ev = np.load(f"{CARTELLA}/eventi_sl9.npz")

R_J = float(ev["raggio_giove"])
R_ROCHE = float(ev["limite_roche"]) / R_J
idx_perigiovio = int(ev["idx_perigiovio"])

# Corpi principali: Sole (0), Terra (1), Marte (2), Giove (3), Saturno (4), SL9 (5), Frammenti (6...)
giove = sistema.corpi[3]
sl9 = sistema.corpi[5]
frammenti = sistema.corpi[6:]

pos_g = np.array(giove.cronologia_posizioni)
pos_sl9_rel = (np.array(sl9.cronologia_posizioni) - pos_g) / R_J
pos_frags_rel = [(np.array(f.cronologia_posizioni) - pos_g) / R_J for f in frammenti]
tempi = np.array(sistema.cronologia_tempo)

# ==============================================================================
# 1. GRAFICO ELIOCENTRICO 3D (riuso diretto di grafici.py)
# ==============================================================================
plot_orbite_3d(
    sistema,
    titolo="Cattura e Orbita Eliocentrica di Shoemaker-Levy 9 (1992-1994)",
    salva=True,
    nome_file=f"{CARTELLA}/01_orbita_eliocentrica_3d.png",
)

# ==============================================================================
# 2. VISTA GIOVECENTRICA: ORBITA COMPLETA + ZOOM SU LIMITE DI ROCHE E IMPATTI
# ==============================================================================
fig, (ax_full, ax_zoom) = plt.subplots(1, 2, figsize=(13, 6))

for ax, lim, titolo_pannello in [
    (ax_full, 720.0, "Orbita completa attorno a Giove (1992-1994)"),
    (ax_zoom, 12.0, "Zoom: Limite di Roche (1992) e Pioggia d'Impatto (1994)"),
]:
    # Disco di Giove e Limite di Roche
    ax.add_patch(plt.Circle((0, 0), 1.0, color="#D980FA", alpha=0.85, zorder=5, label="Giove (1 R_J)"))
    ax.add_patch(plt.Circle((0, 0), R_ROCHE, color="#E55039", fill=False, linestyle="--", linewidth=1.3, label="Limite di Roche (2.44 R_J)"))

    # Traiettoria pre-rottura
    ax.plot(pos_sl9_rel[:, 0], pos_sl9_rel[:, 1], color="#00CEC9", linewidth=2.0, label="SL9 integro (pre-rottura)")

    # Traiettorie dei frammenti
    for k, (frag, tr) in enumerate(zip(frammenti, pos_frags_rel)):
        lbl = "Sciame frammenti (F01-F15)" if k == 0 else None
        ax.plot(tr[:, 0], tr[:, 1], color=frag.colore, linewidth=1.1, alpha=0.85, label=lbl)

    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"$\Delta x\ [R_{\mathrm{Giove}}]$")
    ax.set_ylabel(r"$\Delta y\ [R_{\mathrm{Giove}}]$")
    ax.set_title(titolo_pannello)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=8.5)

plt.tight_layout()
plt.savefig(f"{CARTELLA}/02_vista_giovecentrica_roche.png", dpi=300, bbox_inches="tight")
plt.show()

# ==============================================================================
# 3. MAPPA DEGLI IMPATTI SU GIOVE & SEQUENZA TEMPORALE ('COLLANA DI PERLE')
# ==============================================================================
if len(ev["impatti_nomi"]) > 0:
    fig, (ax_disk, ax_time) = plt.subplots(1, 2, figsize=(13, 5.5))

    # Pannello sinistro: ingresso finale e punti d'impatto sul disco di Giove
    ax_disk.add_patch(plt.Circle((0, 0), 1.0, color="#F8C291", alpha=0.45))
    ax_disk.add_patch(plt.Circle((0, 0), 1.0, color="#D980FA", fill=False, linewidth=2.0, label="Superficie Giove (1 R_J)"))

    r_imp = ev["impatti_r_rj"]
    for k, (nome, col) in enumerate(zip(ev["impatti_nomi"], ev["impatti_colori"])):
        # Troviamo il frammento corrispondente per disegnare gli ultimi passi prima dell'impatto
        frag = next(f for f in frammenti if f.nome == nome)
        tr = (np.array(frag.cronologia_posizioni) - pos_g) / R_J
        validi = ~np.isnan(tr[:, 0])
        tr_val = tr[validi]
        ax_disk.plot(tr_val[-15:, 0], tr_val[-15:, 1], color=col, linewidth=1.3, alpha=0.8)
        ax_disk.scatter(r_imp[k, 0], r_imp[k, 1], color=col, s=65, edgecolor="black", linewidth=0.6, zorder=6)
        ax_disk.annotate(f"{k+1}", (r_imp[k, 0], r_imp[k, 1]), textcoords="offset points", xytext=(5, 4), fontsize=8, fontweight="bold")

    ax_disk.set_xlim(-2.2, 2.2)
    ax_disk.set_ylim(-2.2, 2.2)
    ax_disk.set_aspect("equal", adjustable="box")
    ax_disk.set_xlabel(r"$\Delta x\ [R_{\mathrm{Giove}}]$")
    ax_disk.set_ylabel(r"$\Delta y\ [R_{\mathrm{Giove}}]$")
    ax_disk.set_title("Traiettorie Finali e Punti di Impatto su Giove")
    ax_disk.grid(True, linestyle="--", alpha=0.35)
    ax_disk.legend(loc="upper right")

    # Pannello destro: sequenza temporale degli impatti ed energia liberata
    giorni_da_primo = (ev["impatti_t"] - ev["impatti_t"][0]) / GIORNO
    ax_time.vlines(giorni_da_primo, 0, ev["impatti_energia_mt"], color=ev["impatti_colori"], linewidth=2.0, alpha=0.7)
    ax_time.scatter(giorni_da_primo, ev["impatti_energia_mt"], c=ev["impatti_colori"], s=80, edgecolor="black", zorder=5)

    for k, (g, en, nome) in enumerate(zip(giorni_da_primo, ev["impatti_energia_mt"], ev["impatti_nomi"])):
        ax_time.annotate(nome, (g, en), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)

    ax_time.set_xlabel(f"Giorni dal primo impatto ({ev['impatti_date'][0]} UTC)")
    ax_time.set_ylabel("Energia cinetica d'impatto [Megatoni TNT]")
    ax_time.set_title("Sequenza Temporale degli Impatti ('Collana di Perle')")
    ax_time.set_ylim(0, max(ev["impatti_energia_mt"]) * 1.18)
    ax_time.grid(True, linestyle="--", alpha=0.35)

    plt.tight_layout()
    plt.savefig(f"{CARTELLA}/03_mappa_e_timeline_impatti.png", dpi=300, bbox_inches="tight")
    plt.show()

# ==============================================================================
# 4. ANIMAZIONE GIOVECENTRICA (.GIF)
# ==============================================================================
print("Generazione animazione GIF giovecentrica...")
fig, ax = plt.subplots(figsize=(7.5, 7.5))
ax.add_patch(plt.Circle((0, 0), 1.0, color="#D980FA", zorder=5, label="Giove"))
ax.add_patch(plt.Circle((0, 0), R_ROCHE, color="#E55039", fill=False, linestyle="--", alpha=0.7, label="Limite di Roche"))

(linea_sl9,) = ax.plot([], [], color="#00CEC9", linewidth=2.0, label="SL9 integro")
(punto_sl9,) = ax.plot([], [], marker="o", markersize=7, color="#00CEC9")

linee_f = []
punti_f = []
for frag in frammenti:
    (lf,) = ax.plot([], [], color=frag.colore, linewidth=1.0, alpha=0.8)
    (pf,) = ax.plot([], [], marker="o", markersize=4.5, color=frag.colore)
    linee_f.append(lf)
    punti_f.append(pf)

lim_anim = 680.0
ax.set_xlim(-lim_anim, lim_anim)
ax.set_ylim(-lim_anim, lim_anim)
ax.set_aspect("equal", adjustable="box")
ax.set_xlabel(r"$\Delta x\ [R_{\mathrm{Giove}}]$")
ax.set_ylabel(r"$\Delta y\ [R_{\mathrm{Giove}}]$")
ax.grid(True, linestyle="--", alpha=0.35)
ax.legend(loc="upper right")
titolo_anim = ax.set_title("")

# Campioniamo ~250 frame totali per una GIF fluida e leggera
passo = max(1, len(tempi) // 250)
frames = range(0, len(tempi), passo)
scia = 450

def aggiorna(frame):
    inizio = max(0, frame - scia)
    data_str = (EPOCA_INIZIALE + timedelta(seconds=float(tempi[frame]))).strftime("%d/%m/%Y")

    linea_sl9.set_data(pos_sl9_rel[inizio : frame + 1, 0], pos_sl9_rel[inizio : frame + 1, 1])
    punto_sl9.set_data([pos_sl9_rel[frame, 0]], [pos_sl9_rel[frame, 1]])

    for k, tr in enumerate(pos_frags_rel):
        linee_f[k].set_data(tr[inizio : frame + 1, 0], tr[inizio : frame + 1, 1])
        punti_f[k].set_data([tr[frame, 0]], [tr[frame, 1]])

    fase = "Avvicinamento" if frame < idx_perigiovio else "Collana di perle post-Roche"
    titolo_anim.set_text(f"SL9 attorno a Giove — {data_str} ({fase})")
    return [linea_sl9, punto_sl9, titolo_anim] + linee_f + punti_f

anim = FuncAnimation(fig, aggiorna, frames=frames, interval=35, blit=False)
plt.tight_layout()
anim.save(f"{CARTELLA}/04_animazione_sl9_giove.gif", writer="pillow", fps=25)
plt.show()