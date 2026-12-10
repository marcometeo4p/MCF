"""
studio_terra_luna.py
Studio della dinamica del sistema Terra-Luna (isolato e perturbato da Sole e pianeti)
nel riferimento del baricentro Terra-Luna, con analisi Doppler.
"""

import numpy as np
import matplotlib.pyplot as plt

from corpi import corpo_celeste
from sistema_1 import SistemaPlanetario
from costanti import EFFEMERIDI_2027, GIORNO, ANNO,crea_dir
from grafici import plot_orbite_2d, plot_orbite_3d, anima_orbite_3d, anima_orbite_2d
from sim_terra_luna import crea_terra_e_luna, estrai_sottosistema_baricentrico
from fun_sim_doppler import simula_dati, fit_doppler, plot_fit_doppler
#🦧🐖

# --- Parametri fisici e stato geocentrico della Luna (epoca 1/1/2027, piano eclittico) ---
MASSA_LUNA = 7.342e22       # [kg]
RAGGIO_LUNA = 1.7374e6      # [m]
POS_LUNA_GEO = np.array([-3.22e8, -2.07e8, 3.10e7], dtype=float)   # [m] rispetto alla Terra
VEL_LUNA_GEO = np.array([548.0, -855.0, 42.0], dtype=float)        # [m/s] rispetto alla Terra
folder="output/sistema_solare/doppler_luna📡🪸"
crea_dir(folder)

def doppler_corretto_baricentro(osservatore: corpo_celeste, bersaglio: corpo_celeste):
    """
    Simula una misura Doppler reale: la velocità dell'osservatore è stata rimossa
    (correzione baricentrica), ma la linea di vista ruota con la posizione dell'osservatore.
    """
    pos_oss = np.array(osservatore.cronologia_posizioni)
    pos_ber = np.array(bersaglio.cronologia_posizioni)
    vel_ber = np.array(bersaglio.cronologia_velocita)  # già nel baricentro del sistema

    vettore_vista = pos_ber - pos_oss
    versore_vista = vettore_vista / np.linalg.norm(vettore_vista, axis=1, keepdims=True)

    return np.sum(vel_ber * versore_vista, axis=1)

def rimuovi_orbita_polinomio(t_dati, v_misurata, grado=4):
    """
    Approssima il moto orbitale lento con un polinomio di grado 'grado'
    e restituisce i dati ripuliti contenenti solo il segnale lunare + rumore.
    """
    t_centro = 0.5 * (np.max(t_dati) + np.min(t_dati))
    t_scala = 0.5 * (np.max(t_dati) - np.min(t_dati))
    t_norm = (t_dati - t_centro) / t_scala

    coeff = np.polyfit(t_norm, v_misurata, deg=grado)
    trend_orbitale = np.polyval(coeff, t_norm)

    return v_misurata - trend_orbitale, trend_orbitale



# ==============================================================================
# 2. SISTEMA TERRA - LUNA CON SOLE E PIANETI PRINCIPALI (Venere, Marte, Giove)
# ==============================================================================
sole = corpo_celeste(
    "Sole",
    EFFEMERIDI_2027["Sole"]["massa"],
    EFFEMERIDI_2027["Sole"]["raggio"],
    EFFEMERIDI_2027["Sole"]["posizione"],
    EFFEMERIDI_2027["Sole"]["velocita"],
    EFFEMERIDI_2027["Sole"]["colore"]
    
)

terra_pert, luna_pert = crea_terra_e_luna(eliocentrico=True)

altri_pianeti = [
    corpo_celeste(
        nome,
        EFFEMERIDI_2027[nome]["massa"],
        EFFEMERIDI_2027[nome]["raggio"],
        EFFEMERIDI_2027[nome]["posizione"],
        EFFEMERIDI_2027[nome]["velocita"],
        EFFEMERIDI_2027[nome]["colore"],
    )
    for nome in ["Venere", "Marte", "Giove", "Plutone"]
]

# Ordine: Sole (0), Terra (1), Luna (2), Venere (3), Marte (4), Giove (5), Plutone (6)
sis_completo = SistemaPlanetario(sole, [terra_pert, luna_pert] + altri_pianeti)
sis_completo.sposta_nel_centro_di_massa()
sis_completo.__str__()  # Stampa riepilogo iniziale

# Simulazione di 1 anno (365.25 giorni) per vedere la perturbazione solare sull'orbita lunare
sis_completo.simula(tempo_totale=ANNO, n_passi=3650, metodo="solve_ivp")

# Riportiamo Terra e Luna nel riferimento del loro baricentro comune
sis_tl_perturbato = estrai_sottosistema_baricentrico(terra_pert, luna_pert, sis_completo.cronologia_tempo)
print(sis_tl_perturbato)
'''
plot_orbite_2d(sis_tl_perturbato, scala_ua=False, titolo="Terra-Luna nel loro Baricentro (con Sole, Venere, Marte, Giove)", salva=True, nome_folder=folder)
anim = anima_orbite_2d(sis_tl_perturbato, passo_frame=10, lunghezza_scia=150, intervallo_ms=10, scala_ua=False, titolo="Evoluzione 2D Terra-Luna Perturbati",salva=True, nome_file="animazione_2d_terra_luna.gif", nome_folder=folder)
anim = anima_orbite_3d(sis_tl_perturbato, passo_frame=10, lunghezza_scia=150, intervallo_ms=10,scala_ua=False, titolo="Evoluzione 3D Terra-Luna Perturbati", salva=True, nome_folder=folder, nome_file="animazione_3d_terra_luna.gif")

# Zoom sul solo moto della Terra attorno al baricentro comune (~4670 km dal centro terrestre)
pos_terra_km = np.array(sis_tl_perturbato.corpi[0].cronologia_posizioni) / 1000.0
r_terra_km = sis_tl_perturbato.corpi[0].raggio / 1000.0

fig, ax = plt.subplots(figsize=(6.5, 6.5))
ax.plot(pos_terra_km[:, 0], pos_terra_km[:, 1], color="#2E86DE", label="Centro della Terra")
ax.scatter(0, 0, color="black", marker="+", s=80, label="Baricentro Terra-Luna")
superficie = plt.Circle((0, 0), r_terra_km, color="#2E86DE", fill=False, linestyle="--", alpha=0.5, label="Raggio terrestre (6371 km)")
ax.add_patch(superficie)
ax.set_xlabel("x [km]")
ax.set_ylabel("y [km]")
ax.set_title("Oscillazione della Terra attorno al Baricentro Terra-Luna")
ax.set_aspect("equal", adjustable="box")
ax.grid(True, linestyle="--", alpha=0.4)
ax.legend()
plt.tight_layout()
plt.savefig(f"{folder}/oscillazione_terra_perturbato.png", dpi=300)
plt.show()
'''

# ==============================================================================
# 3. ANALISI DOPPLER DELLA TERRA (Segnale della Luna e vista da Marte)
# ==============================================================================
tempi_giorni = np.array(sis_completo.cronologia_tempo) / GIORNO

# A) Velocità radiale della Terra nel baricentro Terra-Luna (lungo l'asse x):
#    mostra il puro segnale Doppler indotto dalla Luna (~12.5 m/s di semiampiezza)
vr_solo_luna = sis_tl_perturbato.velocita_radiale_stella(indice_stella=0, linea_di_vista=[1.0, 0.0, 0.0])

# B) Velocità radiale della Terra osservata da Marte (combinazione moto attorno al Sole + oscillazione lunare)
marte = altri_pianeti[1]
venere= altri_pianeti[0]
giove= altri_pianeti[2]

vr_da_marte = doppler_da_altro_pianeta(osservatore=marte, bersaglio=terra_pert)
vr_da_venere = doppler_da_altro_pianeta(osservatore=venere, bersaglio=terra_pert)
vr_da_giove = doppler_da_altro_pianeta(osservatore=giove, bersaglio=terra_pert)
vr_da_sole = doppler_da_altro_pianeta(osservatore=sole, bersaglio=terra_pert)
vr_da_pluto= doppler_da_altro_pianeta(osservatore=altri_pianeti[3], bersaglio=terra_pert)

# Configurazione per ogni osservatore: (curva_vr, giorni_osservazione, grado_polinomio)
config_osservatori = {
    "Venere":  (vr_da_venere,  70.0, 4),   # ~2.5 lunazioni: evita le svolte brusche della congiunzione
    "Marte":   (vr_da_marte,   90.0, 4),   # ~3.3 lunazioni
    "Giove":   (vr_da_giove,  120.0, 4),   # ~4.4 lunazioni
    "Sole":    (vr_da_sole,   365.0, 6),   # tutto l'anno (escursione orbitale piccola)
    "Plutone": (vr_da_pluto,  365.0, 8),   # tutto l'anno (osservatore quasi fermo)
}

for nome_oss, (vr_completa, durata_giorni, grado_poly) in config_osservatori.items():
    # 1. Ritaglia la finestra temporale scelta
    maschera = tempi_giorni <= durata_giorni
    t_finestra = tempi_giorni[maschera]
    vr_finestra = vr_completa[maschera]

    # 2. Campionamento casuale + rumore spettrografo (es. 2.5 m/s)
    t_dati, v_mis, v_err = simula_dati(
        t_finestra, vr_finestra, n_misure=80, errore_spettrografo=2.5, seed=42
    )

    # 3. Sottrazione del moto orbitale locale
    v_pulita, _ = rimuovi_orbita_polinomio(t_dati, v_mis, grado=grado_poly)

    # 4. Fit della sola componente lunare
    res = fit_doppler(t_dati, v_pulita, v_err, P_init=27.32)

    print(
        f"Da {nome_oss:7s} ({durata_giorni:5.0f} gg, poly deg {grado_poly}) -> "
        f"A = {res['A']:5.2f} ± {res['A_err']:4.2f} m/s | "
        f"P = {res['P']:5.2f} ± {res['P_err']:4.2f} gg | "
        f"Chi2_rid = {res['chi2_rid']:.2f}"
    )

    # Mostra il grafico del fit ad esempio per Marte
    if nome_oss == "Marte":
        vr_luna_vera_finestra = vr_solo_luna[maschera]
        plot_fit_doppler(
            t_dati,
            v_pulita,
            v_err,
            res,
            curva_vera=(t_finestra, vr_luna_vera_finestra),
        )
'''
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

ax1.plot(tempi_giorni, vr_solo_luna, color="#1B9CFC", linewidth=1.4)
ax1.set_ylabel("v_r baricentrica [m/s]")
ax1.set_title("Velocità Radiale della Terra dovuta alla Luna (nel baricentro Terra-Luna)")
ax1.grid(True, linestyle="--", alpha=0.4)

ax2.plot(tempi_giorni, vr_da_marte / 1000.0, color="#E55039", linewidth=1.5)
ax2.set_xlabel("Tempo [giorni]")
ax2.set_ylabel("v_r vista da Marte [km/s]")
ax2.set_title("Velocità Radiale della Terra osservata da Marte (moto orbitale + modulazione lunare)")
ax2.grid(True, linestyle="--", alpha=0.4)

plt.tight_layout()
plt.savefig(f"{folder}/velocita_radiale_terra_doppler.png", dpi=300)
plt.show()'''