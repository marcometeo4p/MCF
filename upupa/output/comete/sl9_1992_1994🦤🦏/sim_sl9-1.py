from datetime import datetime, timedelta
import numpy as np
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt

from corpi import corpo_celeste
from sistema_1 import SistemaPlanetario
from costanti import GIORNO, crea_dir, EFFEMERIDI_1_6_1992_SL9, raggi_s_solare

# ==============================================================================
# 1. COSTANTI E PARAMETRI DI SIMULAZIONE
# ==============================================================================
T_START = datetime(1992, 6, 1, 0, 0, 0)       # Epoca di riferimento EFFEMERIDI_1_6_1992_SL9
OUT_DIR = crea_dir("simulazione_SL9_1992_1994")

R_GIOVE = float(raggi_s_solare["Giove"])      # ~71.492 km [m]
RHO_GIOVE = 1326.0                            # Densità media Giove [kg/m^3]
RHO_COMETA = 500.0                            # Densità media nucleo cometario [kg/m^3]
R_ROCHE = 2.44 * R_GIOVE * (RHO_GIOVE / RHO_COMETA) ** (1.0 / 3.0)  # ~174.440 km

# Massa dei frammenti (< 1 affinché SistemaPlanetario li tratti come particelle test
# senza esercitare attrazione mutua, ma SENZA escluderli dal controllo impatti)
MASSA_FRAMMENTO_TEST = 0.5
MASSA_REALE_KG = 0.5e12                       # Massa fisica per calcolo energia [kg]

# Finestra di validazione della velocità di impatto relativa a Giove (~60 km/s)
V_IMP_MIN_KMS = 55.0
V_IMP_MAX_KMS = 65.0

# Definizione dei 15 frammenti principali: (Sigla, Colore matplotlib, dv_0 [m/s])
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
# 2. ADATTATORI DI COMPATIBILITÀ CON corpi.py E sistema_1.py
# ==============================================================================
def get_pos(corpo):
    for attr in ("pos", "posizione", "r", "coord"):
        if hasattr(corpo, attr):
            return np.asarray(getattr(corpo, attr), dtype=float)
    raise AttributeError(f"Attributo posizione non trovato in {type(corpo)}")

def set_pos(corpo, val):
    for attr in ("pos", "posizione", "r", "coord"):
        if hasattr(corpo, attr):
            setattr(corpo, attr, np.asarray(val, dtype=float))
            return

def get_vel(corpo):
    for attr in ("vel", "velocita", "v"):
        if hasattr(corpo, attr):
            return np.asarray(getattr(corpo, attr), dtype=float)
    raise AttributeError(f"Attributo velocità non trovato in {type(corpo)}")

def set_vel(corpo, val):
    for attr in ("vel", "velocita", "v"):
        if hasattr(corpo, attr):
            setattr(corpo, attr, np.asarray(val, dtype=float))
            return

def get_nome(corpo):
    return getattr(corpo, "nome", getattr(corpo, "name", ""))

def get_corpi_sistema(sistema):
    for attr in ("corpi", "pianeti", "bodies", "lista_corpi"):
        if hasattr(sistema, attr):
            return getattr(sistema, attr)
    raise AttributeError("Lista dei corpi non trovata in SistemaPlanetario")

def crea_corpo_progetto(nome, massa, pos, vel, raggio=1.0, colore="white"):
    """Istanzia corpo_celeste adattandosi alla firma del costruttore in corpi.py."""
    pos = np.asarray(pos, dtype=float)
    vel = np.asarray(vel, dtype=float)
    try:
        return corpo_celeste(nome=nome, massa=massa, pos=pos, vel=vel, raggio=raggio, colore=colore)
    except TypeError:
        try:
            return corpo_celeste(nome=nome, massa=massa, posizione=pos, velocita=vel, raggio=raggio, colore=colore)
        except TypeError:
            try:
                return corpo_celeste(nome, massa, pos, vel, raggio, colore)
            except TypeError:
                return corpo_celeste(nome, massa, pos, vel)

def avanza_sistema(sistema, dt):
    """Avanza SistemaPlanetario di un passo dt [s]."""
    for metodo in ("step", "avanza", "aggiorna", "integra_passo", "update"):
        if hasattr(sistema, metodo):
            getattr(sistema, metodo)(dt)
            return
    if hasattr(sistema, "integra"):
        sistema.integra(dt, dt)
        return
    raise AttributeError("Metodo di avanzamento temporale non trovato in SistemaPlanetario")

def intersezione_segmento_giove(r1, r2, r_target):
    """
    Rilevamento continuo: verifica se il segmento traiettoria [r1, r2]
    interseca la sfera di Giove di raggio r_target.
    Risolve il bug del passo fisso da 30 min (dove ds ~ 108.000 km > R_Giove).
    Restituisce (True, alpha_hit) con alpha_hit in [0, 1], oppure (False, None).
    """
    if np.dot(r1, r1) <= r_target**2:
        return True, 0.0
    d = r2 - r1
    a = np.dot(d, d)
    if a == 0.0:
        return False, None
    b = 2.0 * np.dot(r1, d)
    c = np.dot(r1, r1) - r_target**2
    disc = b * b - 4.0 * a * c
    if disc < 0.0:
        return False, None
    alpha = (-b - np.sqrt(disc)) / (2.0 * a)
    if 0.0 <= alpha <= 1.0:
        return True, float(alpha)
    return False, None

# ==============================================================================
# 3. INIZIALIZZAZIONE SISTEMA PLANETARIO DA EFFEMERIDI_1_6_1992_SL9
# ==============================================================================
def costruisci_sistema_iniziale():
    corpi = []
    for nome, dati in EFFEMERIDI_1_6_1992_SL9.items():
        massa = float(dati.get("massa", dati.get("m", 0.5)))
        pos = dati.get("pos", dati.get("posizione", dati.get("r")))
        vel = dati.get("vel", dati.get("velocita", dati.get("v")))
        raggio = float(raggi_s_solare.get(nome, dati.get("raggio", 1000.0)))
        colore = dati.get("colore", "white")
        corpi.append(crea_corpo_progetto(nome, massa, pos, vel, raggio=raggio, colore=colore))

    try:
        sistema = SistemaPlanetario(corpi[0], corpi[1:])
    except TypeError:
        sistema = SistemaPlanetario()
        for c in corpi:
            if hasattr(sistema, "aggiungi_corpo"):
                sistema.aggiungi_corpo(c)
            else:
                get_corpi_sistema(sistema).append(c)
    return sistema

def trova_corpo(sistema, *nomi_possibili):
    nomi_lower = {n.lower() for n in nomi_possibili}
    for c in get_corpi_sistema(sistema):
        if get_nome(c).lower() in nomi_lower:
            return c
    raise KeyError(f"Corpo non trovato tra {nomi_possibili}")

# ==============================================================================
# 4. FASE 1: AVVICINAMENTO AL PERIGIOVIO DEL 07/07/1992 E ROTTURA MAREALE
# ==============================================================================
print("Inizializzazione SistemaPlanetario con EFFEMERIDI_1_6_1992_SL9...")
sistema = costruisci_sistema_iniziale()
giove = trova_corpo(sistema, "Giove", "Jupiter")
cometa = trova_corpo(sistema, "SL9", "Shoemaker-Levy 9", "Cometa", "D/1993 F2")

t_attuale = 0.0
t_limite_f1 = 45.0 * GIORNO  # Fino a metà luglio 1992

storia_t_f1 = []
storia_r_rel_f1 = []
storia_v_rel_f1 = []
storia_dist_f1 = []

print("Fase 1: avvicinamento al limite di Roche di Giove...")
while t_attuale < t_limite_f1:
    r_rel = get_pos(cometa) - get_pos(giove)
    v_rel = get_vel(cometa) - get_vel(giove)
    dist = float(np.linalg.norm(r_rel))

    storia_t_f1.append(t_attuale)
    storia_r_rel_f1.append(r_rel.copy())
    storia_v_rel_f1.append(v_rel.copy())
    storia_dist_f1.append(dist)

    # Passo adattivo: 60 s vicino al perigiovio per massima accuratezza della deflessione
    dt = 60.0 if dist < 5.0 * R_ROCHE else 1800.0
    avanza_sistema(sistema, dt)
    t_attuale += dt

idx_peri = int(np.argmin(storia_dist_f1))
t_rottura = storia_t_f1[idx_peri]
d_min = storia_dist_f1[idx_peri]
data_rottura = T_START + timedelta(seconds=t_rottura)

print(f"Perigiovio raggiunto il {data_rottura.strftime('%d/%m/%Y %H:%M UTC')}")
print(f"Distanza minima dal centro di Giove: {d_min/1e3:.0f} km ({d_min/R_GIOVE:.2f} R_Giove)")
print(f"Limite di Roche di Giove:            {R_ROCHE/1e3:.0f} km ({R_ROCHE/R_GIOVE:.2f} R_Giove)\n")

# ==============================================================================
# 5. GENERAZIONE DEI 15 FRAMMENTI AL LIMITE DI ROCHE
# ==============================================================================
# Riporta il sistema esattamente all'istante t_rottura
sistema = costruisci_sistema_iniziale()
giove = trova_corpo(sistema, "Giove", "Jupiter")
cometa = trova_corpo(sistema, "SL9", "Shoemaker-Levy 9", "Cometa", "D/1993 F2")

t_sync = 0.0
while t_sync < t_rottura:
    dist_tmp = np.linalg.norm(get_pos(cometa) - get_pos(giove))
    dt = min(60.0 if dist_tmp < 5.0 * R_ROCHE else 1800.0, t_rottura - t_sync)
    avanza_sistema(sistema, dt)
    t_sync += dt

pos_cometa_rot = get_pos(cometa).copy()
vel_cometa_rot = get_vel(cometa).copy()
r_rel_rot = pos_cometa_rot - get_pos(giove)
v_rel_rot = vel_cometa_rot - get_vel(giove)
u_tang = v_rel_rot / np.linalg.norm(v_rel_rot)

# Rimuove il nucleo madre e inserisce i 15 frammenti (massa = 0.5 -> test particles)
lista_corpi = get_corpi_sistema(sistema)
lista_corpi.remove(cometa)

frammenti_attivi = {}
traiettorie_rel = {}

for sigla, colore, dv0 in FRAMMENTI_DEF:
    pos_f = pos_cometa_rot + (dv0 * 1500.0) * u_tang
    vel_f = vel_cometa_rot + dv0 * u_tang
    frag = crea_corpo_progetto(
        nome=f"SL9_{sigla}",
        massa=MASSA_FRAMMENTO_TEST,
        pos=pos_f,
        vel=vel_f,
        raggio=1000.0,
        colore=colore,
    )
    lista_corpi.append(frag)
    frammenti_attivi[sigla] = {
        "corpo": frag,
        "colore": colore,
        "dv0": dv0,
        "impattato": False,
        "r_rel_prev": pos_f - get_pos(giove),
        "v_rel_prev": vel_f - get_vel(giove),
    }
    traiettorie_rel[sigla] = [(pos_f - get_pos(giove)).copy()]

# ==============================================================================
# 6. FASE 2A (APOGIOVIO) E FASE 2B (RILEVAMENTO CONTINUO IMPATTI LUGLIO 1994)
# ==============================================================================
print("Fase 2A: propagazione lungo l'orbita fino all'apogiovio e ritorno (1992-1994)...")
t_sim = t_rottura
t_fine_sim = (datetime(1994, 7, 25, 0, 0, 0) - T_START).total_seconds()
in_fase_2b = False
risultati_impatti = []

while t_sim < t_fine_sim:
    # Distanza minima tra i frammenti ancora attivi e Giove
    distanze_attive = [
        np.linalg.norm(get_pos(info["corpo"]) - get_pos(giove))
        for info in frammenti_attivi.values()
        if not info["impattato"]
    ]
    if not distanze_attive:
        break

    d_min_corrente = min(distanze_attive)

    # Passaggio automatico da Fase 2A (passo largo) a Fase 2B (passo fine 30 min)
    if not in_fase_2b and t_sim > t_rottura + 400.0 * GIORNO and d_min_corrente < 15.0 * R_ROCHE:
        in_fase_2b = True
        print("Fase 2B: ingresso nella sfera di controllo gioviana (passo 30 min + eventi continui)...\n")

    dt = 1800.0 if in_fase_2b else 6.0 * 3600.0
    avanza_sistema(sistema, dt)
    t_next = t_sim + dt

    r_giove_now = get_pos(giove)
    v_giove_now = get_vel(giove)

    for sigla, info in frammenti_attivi.items():
        if info["impattato"]:
            continue

        frag = info["corpo"]
        r_rel_now = get_pos(frag) - r_giove_now
        v_rel_now = get_vel(frag) - v_giove_now
        traiettorie_rel[sigla].append(r_rel_now.copy())

        # Verifica continua sull'intero segmento [r_rel_prev, r_rel_now]
        colpito, alpha = intersezione_segmento_giove(info["r_rel_prev"], r_rel_now, R_GIOVE)
        if colpito:
            t_imp = t_sim + alpha * dt
            r_imp_rel = info["r_rel_prev"] + alpha * (r_rel_now - info["r_rel_prev"])
            v_imp_rel = info["v_rel_prev"] + alpha * (v_rel_now - info["v_rel_prev"])
            v_imp_ms = float(np.linalg.norm(v_imp_rel))
            v_imp_kms = v_imp_ms / 1e3

            # Filtro velocità di impatto relativa a Giove
            if V_IMP_MIN_KMS <= v_imp_kms <= V_IMP_MAX_KMS:
                info["impattato"] = True
                data_imp = T_START + timedelta(seconds=t_imp)
                energia_mt = (0.5 * MASSA_REALE_KG * (v_imp_ms**2)) / 4.184e15
                risultati_impatti.append({
                    "sigla": sigla,
                    "colore": info["colore"],
                    "data_imp": data_imp,
                    "t_imp": t_imp,
                    "dv0": info["dv0"],
                    "v_imp_kms": v_imp_kms,
                    "energia_mt": energia_mt,
                    "pos_rel_rj": r_imp_rel / R_GIOVE,
                })
                # Rimuove il frammento impattato dal sistema
                if frag in lista_corpi:
                    lista_corpi.remove(frag)

        info["r_rel_prev"] = r_rel_now.copy()
        info["v_rel_prev"] = v_rel_now.copy()

    t_sim = t_next

risultati_impatti.sort(key=lambda x: x["t_imp"])

# ==============================================================================
# 7. REPORT TABELLARE FINALE
# ==============================================================================
print("SIMULAZIONE SHOEMAKER-LEVY 9 (1992 - 1994)")
print("=" * 122)
print(f"Data rottura mareale    : {data_rottura.strftime('%d/%m/%Y %H:%M UTC')}")
print(f"Tempo rottura (t)       : {t_rottura:.1f} s (indice perigiovio: {idx_peri})")
print(f"Distanza minima (d_min) : {d_min/1e3:.2f} km ({d_min/R_GIOVE:.2f} R_Giove)")
print(f"Limite di Roche Giove   : {R_ROCHE/1e3:.2f} km")
print(f"Raggio di Giove         : {R_GIOVE/1e3:.2f} km")
print(f"Frammenti impattati     : {len(risultati_impatti)} su {len(FRAMMENTI_DEF)}")
print("=" * 122)
print(
    f"{'#':<3} {'Frammento':<10} {'Colore':<12} {'Data Impatto (UTC)':<20} "
    f"{'t [s]':<13} {'dv_0 [m/s]':<11} {'v_imp [km/s]':<13} {'Energia [Mt]':<13} {'Posizione rel. [R_J]'}"
)
print("-" * 122)
for i, res in enumerate(risultati_impatti, start=1):
    px, py, pz = res["pos_rel_rj"]
    print(
        f"{i:<3} {res['sigla']:<10} {res['colore']:<12} {res['data_imp'].strftime('%d/%m/%Y %H:%M UTC'):<20} "
        f"{res['t_imp']:<13.1f} {res['dv0']:<+11.2f} {res['v_imp_kms']:<13.2f} "
        f"{res['energia_mt']:<13.1f} ({px:+.2f}, {py:+.2f}, {pz:+.2f})"
    )
print("-" * 122)

'''# ==============================================================================
# 8. GRAFICI MATPLOTLIB SALVATI IN OUT_DIR
# ==============================================================================
# Grafico 1: Traiettoria nel sistema gioviano (1992-1994)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 7))

# Pannello sinistro: orbita completa (milioni di km)
traj_f1_arr = np.array(storia_r_rel_f1) / 1e9  # Milioni di km
ax1.plot(traj_f1_arr[:, 0], traj_f1_arr[:, 1], "k--", lw=1.2, label="Avvicinamento 1992")
for sigla, info in frammenti_attivi.items():
    pts = np.array(traiettorie_rel[sigla]) / 1e9
    rgba = mcolors.to_rgba(info["colore"], alpha=0.8)
    ax1.plot(pts[:, 0], pts[:, 1], color=rgba, lw=1.0, label=f"Frammento {sigla}")
ax1.scatter([0], [0], color="orange", s=120, zorder=5, label="Giove")
ax1.set_title("Orbita cattura e apogiovio SL9 (1992–1994)")
ax1.set_xlabel("X gioviano [$10^6$ km]")
ax1.set_ylabel("Y gioviano [$10^6$ km]")
ax1.grid(True, alpha=0.3)
ax1.axis("equal")

# Pannello destro: zoom vicino a Giove (unità R_Giove)
theta = np.linspace(0, 2 * np.pi, 300)
ax2.fill(np.cos(theta), np.sin(theta), color="sandybrown", alpha=0.85, label="Giove (1 $R_J$)")
ax2.plot(
    (R_ROCHE / R_GIOVE) * np.cos(theta),
    (R_ROCHE / R_GIOVE) * np.sin(theta),
    "r:", lw=1.3, label=f"Limite di Roche ({R_ROCHE/R_GIOVE:.2f} $R_J$)"
)
for sigla, info in frammenti_attivi.items():
    pts_rj = np.array(traiettorie_rel[sigla]) / R_GIOVE
    mask = np.linalg.norm(pts_rj, axis=1) < 6.0
    if np.any(mask):
        ax2.plot(pts_rj[mask, 0], pts_rj[mask, 1], color=info["colore"], lw=1.3)

for res in risultati_impatti:
    px, py, _ = res["pos_rel_rj"]
    ax2.scatter([px], [py], color=res["colore"], edgecolor="black", s=60, zorder=6)
    ax2.text(px + 0.08, py + 0.08, res["sigla"], fontsize=8, fontweight="bold")

ax2.set_title("Zoom Limite di Roche e punti di impatto (Luglio 1994)")
ax2.set_xlabel("X gioviano [$R_J$]")
ax2.set_ylabel("Y gioviano [$R_J$]")
ax2.set_xlim(-4.5, 4.5)
ax2.set_ylim(-4.5, 4.5)
ax2.grid(True, alpha=0.3)
ax2.legend(loc="upper right", fontsize=8)

plt.tight_layout()
plt.savefig(f"{OUT_DIR}/traiettorie_sl9_gioviane.png", dpi=200)
plt.close(fig)

# Grafico 2: Cronologia ed energia degli impatti (Luglio 1994)
if risultati_impatti:
    fig2, ax = plt.subplots(figsize=(12, 5))
    date_imp = [r["data_imp"] for r in risultati_impatti]
    energie = [r["energia_mt"] for r in risultati_impatti]
    colori = [r["colore"] for r in risultati_impatti]
    sigle = [r["sigla"] for r in risultati_impatti]

    ax.bar(range(len(risultati_impatti)), energie, color=colori, edgecolor="black")
    ax.set_xticks(range(len(risultati_impatti)))
    ax.set_xticklabels(
        [f"{s}\n{d.strftime('%d/%m %H:%M')}" for s, d in zip(sigle, date_imp)],
        rotation=45, ha="right", fontsize=8
    )
    ax.set_ylabel("Energia cinetica di impatto [Megatoni TNT]")
    ax.set_title("Cronologia ed energia degli impatti della cometa Shoemaker-Levy 9 su Giove")
    ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/cronologia_impatti_sl9.png", dpi=200)
    plt.close(fig2)

print(f"Grafici salvati correttamente in: {OUT_DIR}")'''