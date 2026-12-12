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


# --- Parametri fisici e stato geocentrico della Luna (epoca 1/1/2027, piano eclittico) ---
MASSA_LUNA = 7.342e22       # [kg]
RAGGIO_LUNA = 1.7374e6      # [m]
POS_LUNA_GEO = np.array([-3.22e8, -2.07e8, 3.10e7], dtype=float)   # [m] rispetto alla Terra
VEL_LUNA_GEO = np.array([548.0, -855.0, 42.0], dtype=float)        # [m/s] rispetto alla Terra
folder="output/sistema_solare/studio_terra_luna🦧🐖"



def crea_terra_e_luna(eliocentrico: bool = False):
    """
    Crea gli oggetti corpo_celeste per Terra e Luna.
    - eliocentrico=False: nel riferimento geocentrico (per simulazione isolata)
    - eliocentrico=True: nelle coordinate del Sistema Solare al 1/1/2027
    """
    dati_terra = EFFEMERIDI_2027["Terra"]

    if eliocentrico:
        pos_t = dati_terra["posizione"].copy()
        vel_t = dati_terra["velocita"].copy()
    else:
        pos_t = np.zeros(3, dtype=float)
        vel_t = np.zeros(3, dtype=float)

    pos_l = pos_t + POS_LUNA_GEO
    vel_l = vel_t + VEL_LUNA_GEO

    terra = corpo_celeste("Terra", dati_terra["massa"], dati_terra["raggio"],pos_t, vel_t,  colore="#2E86DE")
    luna = corpo_celeste("Luna", MASSA_LUNA,RAGGIO_LUNA, pos_l, vel_l,  colore="#9E9E9E")
    return terra, luna


def estrai_sottosistema_baricentrico(terra: corpo_celeste, luna: corpo_celeste, cronologia_tempo: list):
    """
    Costruisce un mini-sistema con sole Terra e Luna spostate istante per istante
    nel riferimento del loro baricentro comune, così da poter riusare direttamente
    le funzioni di grafici.py anche quando c'è il Sole.
    """
    pos_t = np.array(terra.cronologia_posizioni)
    vel_t = np.array(terra.cronologia_velocita)
    pos_l = np.array(luna.cronologia_posizioni)
    vel_l = np.array(luna.cronologia_velocita)

    m_tot = terra.massa + luna.massa
    pos_bar = (terra.massa * pos_t + luna.massa * pos_l) / m_tot
    vel_bar = (terra.massa * vel_t + luna.massa * vel_l) / m_tot

    terra_rel = corpo_celeste("Terra", terra.massa, terra.raggio, pos_t[0] - pos_bar[0], vel_t[0] - vel_bar[0], colore="#2E86DE")
    luna_rel = corpo_celeste("Luna", luna.massa, luna.raggio, pos_l[0] - pos_bar[0], vel_l[0] - vel_bar[0], colore="#9E9E9E")

    terra_rel.cronologia_posizioni = list(pos_t - pos_bar)
    terra_rel.cronologia_velocita = list(vel_t - vel_bar)
    luna_rel.cronologia_posizioni = list(pos_l - pos_bar)
    luna_rel.cronologia_velocita = list(vel_l - vel_bar)

    sub_sistema = SistemaPlanetario(terra_rel, [luna_rel])
    sub_sistema.cronologia_tempo = list(cronologia_tempo)
    return sub_sistema


def doppler_da_altro_pianeta(osservatore: corpo_celeste, bersaglio: corpo_celeste):
    """
    Calcola la velocità radiale del 'bersaglio' (es. Terra) misurata da un osservatore
    su un altro pianeta in movimento (es. Marte), proiettando la velocità relativa
    lungo la linea di vista istantanea che unisce i due pianeti.
    """
    pos_oss = np.array(osservatore.cronologia_posizioni)
    vel_oss = np.array(osservatore.cronologia_velocita)
    pos_ber = np.array(bersaglio.cronologia_posizioni)
    vel_ber = np.array(bersaglio.cronologia_velocita)

    vettore_vista = pos_ber - pos_oss
    distanze = np.linalg.norm(vettore_vista, axis=1, keepdims=True)
    versore_vista = vettore_vista / distanze

    vel_relativa = vel_ber - vel_oss
    v_radiale = np.sum(vel_relativa * versore_vista, axis=1)
    return v_radiale

if __name__ == "__main__":
    # Esegui la simulazione e i grafici solo se il file viene eseguito direttamente
    crea_dir(folder)

    # ==============================================================================
    # 1. SIMULAZIONE SISTEMA TERRA - LUNA ISOLATO (60 giorni, ~2 lunazioni)
    # ==============================================================================
    terra_iso, luna_iso = crea_terra_e_luna(eliocentrico=False)
    sis_isolato = SistemaPlanetario(terra_iso, [luna_iso])
    sis_isolato.sposta_nel_centro_di_massa()  # Origine fissa sul baricentro Terra-Luna
    sis_isolato.__str__()  # Stampa riepilogo iniziale

    sis_isolato.simula(tempo_totale=60 * GIORNO, n_passi=1200, metodo="solve_ivp")

    # Grafici in metri (scala_ua=False perché la distanza Terra-Luna è ~3.84e8 m = 0.00257 UA)
    plot_orbite_2d(sis_isolato, scala_ua=False, titolo="Terra-Luna Isolati (Baricentro in 0,0)",salva=True, nome_folder=folder)
    plot_orbite_3d(sis_isolato, scala_ua=False, titolo="Orbita 3D Terra-Luna Isolati", salva=True, nome_folder=folder)

    # Zoom sul solo moto della Terra attorno al baricentro comune (~4670 km dal centro terrestre)
    pos_terra_km = np.array(terra_iso.cronologia_posizioni) / 1000.0
    r_terra_km = terra_iso.raggio / 1000.0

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
    plt.savefig(f"{folder}/oscillazione_terra_baricentro_isolato.png", dpi=300)
    plt.show()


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
        for nome in ["Venere", "Marte", "Giove"]
    ]

    # Ordine: Sole (0), Terra (1), Luna (2), Venere (3), Marte (4), Giove (5)
    sis_completo = SistemaPlanetario(sole, [terra_pert, luna_pert] + altri_pianeti)
    sis_completo.sposta_nel_centro_di_massa()
    sis_completo.__str__()  # Stampa riepilogo iniziale

    # Simulazione di 1 anno (365.25 giorni) per vedere la perturbazione solare sull'orbita lunare
    sis_completo.simula(tempo_totale=ANNO, n_passi=3650, metodo="solve_ivp")

    # Riportiamo Terra e Luna nel riferimento del loro baricentro comune
    sis_tl_perturbato = estrai_sottosistema_baricentrico(terra_pert, luna_pert, sis_completo.cronologia_tempo)
    sis_tl_perturbato.__str__()  # Stampa riepilogo del sottosistema Terra-Luna perturbato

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


    # ==============================================================================
    # 3. ANALISI DOPPLER DELLA TERRA (Segnale della Luna e vista da Marte)
    # ==============================================================================
    tempi_giorni = np.array(sis_completo.cronologia_tempo) / GIORNO

    # A) Velocità radiale della Terra nel baricentro Terra-Luna (lungo l'asse x):
    #    mostra il puro segnale Doppler indotto dalla Luna (~12.5 m/s di semiampiezza)
    vr_solo_luna = sis_tl_perturbato.velocita_radiale_stella(indice_stella=0, linea_di_vista=[1.0, 0.0, 0.0])

    # B) Velocità radiale della Terra osservata da Marte (combinazione moto attorno al Sole + oscillazione lunare)
    marte = altri_pianeti[1]
    vr_da_marte = doppler_da_altro_pianeta(osservatore=marte, bersaglio=terra_pert)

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
    plt.show()