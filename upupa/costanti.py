"""
costanti.py
Costanti fisiche fondamentali, parametri di riferimento dei corpi celesti
e semplici funzioni di conversione tra unità SI e unità astronomiche.
"""

import numpy as np

# ==============================================================================
# 1. COSTANTI FONDAMENTALI (Sistema Internazionale - SI: m, kg, s)
# ==============================================================================
G_SI = 6.67430e-11          # Costante di gravitazione universale [m^3 kg^-1 s^-2]
C_SI = 2.99792458e8         # Velocità della luce nel vuoto [m/s]

# Fattori di conversione base
UA = 1.495978707e11         # Unità Astronomica [m]
ANNO = 365.25 * 86400.0     # Anno giuliano [s]
GIORNO = 86400.0            # Giorno [s]
SECOLO = 100.0 * ANNO       # Secolo giuliano [s]
PARSEC = 3.085677581e16     # Parsec [m]

# ==============================================================================
# 2. COSTANTI IN UNITÀ ASTRONOMICHE (UA, Masse Solari, Anni)
# ==============================================================================
# Utile se si vuole integrare in unità naturali senza numeri troppo grandi/piccoli
G_ASTRO = 4.0 * np.pi**2    # ~ 39.4784176 [UA^3 M_sole^-1 anno^-2]
C_ASTRO = C_SI * ANNO / UA  # Velocità della luce [UA/anno] (~ 63241.077)

# ==============================================================================
# 3. MASSE E RAGGI DI RIFERIMENTO (SI: kg, m)
# ==============================================================================
# Sistema Solare
M_SOLE = 1.98847e30         # Massa del Sole [kg]
R_SOLE = 6.9634e8           # Raggio del Sole [m]

M_MERCURIO = 3.3011e23      # Massa di Mercurio [kg]
R_MERCURIO = 2.4397e6       # Raggio di Mercurio [m]

M_VENERE = 4.8675e24        # Massa di Venere [kg]
R_VENERE = 6.0518e6         # Raggio di Venere [m]

M_TERRA = 5.9722e24         # Massa della Terra [kg]
R_TERRA = 6.371e6           # Raggio della Terra [m]

MASSA_LUNA = 7.342e22       # [kg]
RAGGIO_LUNA = 1.7374e6      # [m]

M_MARTE = 6.4171e23         # Massa di Marte [kg]
R_MARTE = 3.3895e6          # Raggio di Marte [m]

M_GIOVE = 1.89813e27        # Massa di Giove [kg]
R_GIOVE = 6.9911e7          # Raggio di Giove [m]
R_nubi_GIOVE = 7.1492e7        # Raggio della "superficie" di Giove (top delle nubi) [m]

M_SATURNO = 5.6834e26       # Massa di Saturno [kg]
R_SATURNO = 5.8232e7        # Raggio di Saturno [m]

M_URANO = 8.6810e25         # Massa di Urano [kg]
R_URANO = 2.5362e7          # Raggio di Urano [m]

M_NETTUNO = 1.02413e26      # Massa di Nettuno [kg]
R_NETTUNO = 2.4622e7        # Raggio di Nettuno [m]

masse_s_solare = {
    "Sole": M_SOLE,
    "Mercurio": M_MERCURIO,
    "Venere": M_VENERE,
    "Terra": M_TERRA,
    "Luna":MASSA_LUNA,
    "Marte": M_MARTE,
    "Giove": M_GIOVE,
    "Saturno": M_SATURNO,
    "Urano": M_URANO,
    "Nettuno": M_NETTUNO,
    "Plutone": 1.303e22

}
raggi_s_solare = {
    "Sole": R_SOLE,
    "Mercurio": R_MERCURIO,
    "Venere": R_VENERE,
    "Terra": R_TERRA,
    "Luna": RAGGIO_LUNA,
    "Marte": R_MARTE,
    "Giove": R_GIOVE,
    "Giove_nubi": R_nubi_GIOVE,
    "Saturno": R_SATURNO,
    "Urano": R_URANO,
    "Plutone": 1.188e6,
    "Nettuno": R_NETTUNO
}

colori_s_solare = {
    "Sole": "#FDB813",
    "Mercurio": "#9E9E9E",
    "Venere": "#E6C27A",
    "Terra": "#2E86DE",
    "Luna":"#9E9E9E",
    "Marte": "#E55039",
    "Giove": "#D980FA",
    "Saturno": "#F8C291",
    "Urano": "#7ED6DF",
    "Nettuno": "#30336B",
    "Plutone": "#C9B39B",  # oppure "tan" / "lightgrey"
    "Halley":"#00CEC9",
    "SL9":"#00CEC9",
    "Voyager 1":"#FF4757",
    "Eris":"#00CEC9",
}
masse_s_solare["Giove_nubi"] = masse_s_solare["Giove"]
colori_s_solare["Giove_nubi"] = colori_s_solare["Giove"]
# Riferimenti per esopianeti e sistemi relativistici
M_NETTUNO_REF = M_NETTUNO   # Riferimento per pianeti nettuniani [kg]
M_SGR_A = 4.297e6 * M_SOLE  # Massa stimata buco nero Sagittarius A* [kg]
R_SGR_A = (2.0 * G_SI * M_SGR_A) / (C_SI**2)  # Raggio di Schwarzschild Sgr A* [m]
R_STELLA_NEUTRONI = 1.2e4   # Raggio tipico di una stella di neutroni (~12 km) [m]

# ==============================================================================
# 4. FUNZIONI DI CONVERSIONE RAPIDE
# ==============================================================================

# --- Lunghezze ---
def ua_a_metri(valore_ua):
    return valore_ua * UA

def metri_a_ua(valore_m):
    return valore_m / UA

# --- Tempi ---
def giorni_a_secondi(giorni):
    return giorni * GIORNO

def secondi_a_giorni(secondi):
    return secondi / GIORNO

def anni_a_secondi(anni):
    return anni * ANNO

def secondi_a_anni(secondi):
    return secondi / ANNO

# --- Masse ---
def masse_solari_a_kg(m_sol):
    return m_sol * M_SOLE

def kg_a_masse_solari(kg):
    return kg / M_SOLE

def masse_gioviane_a_kg(m_giov):
    return m_giov * M_GIOVE

def kg_a_masse_gioviane(kg):
    return kg / M_GIOVE

def masse_terrestri_a_kg(m_terr):
    return m_terr * M_TERRA

def kg_a_masse_terrestri(kg):
    return kg / M_TERRA

# --- Velocità ---
def ua_anno_a_ms(v_astro):
    return v_astro * UA / ANNO

def ms_a_ua_anno(v_ms):
    return v_ms * ANNO / UA

def kms_a_ms(v_kms):
    return v_kms * 1000.0

def ms_a_kms(v_ms):
    return v_ms / 1000.0

# --- Angoli (utili per precessione ed elementi orbitali) ---
def gradi_a_rad(gradi):
    return np.deg2rad(gradi)

def rad_a_gradi(rad):
    return np.rad2deg(rad)

def rad_a_arcosec(rad):
    """Converte radianti in arcosecondi (utile per precessione di Mercurio)."""
    return np.rad2deg(rad) * 3600.0

def arcosec_a_rad(arcosec):
    """Converte arcosecondi in radianti."""
    return np.deg2rad(arcosec / 3600.0)

def rad_a_gradi(rad: float) -> float:
    return float(np.degrees(rad))

def gradi_a_rad(gradi: float) -> float:
    return float(np.radians(gradi))

def rad_a_arcosec(rad: float) -> float:
    return float(np.degrees(rad) * 3600.0)

def ua_a_metri(valore_ua):
    return np.asarray(valore_ua, dtype=float) * UA

def metri_a_ua(valore_m):
    return np.asarray(valore_m, dtype=float) / UA

def uagiorno_a_ms(valore_uag):
    return np.asarray(valore_uag, dtype=float) * (UA / GIORNO)

# --- Effemeridi eliocentriche nel piano dell'eclittica --
# Aggiungi in MASSE_SOLARI e RAGGI_SOLARI [kg, m]
masse_s_solare["Halley"] = 2.2e14       # Massa stimata del nucleo [kg]
raggi_s_solare["Halley"] = 5500.0       # Raggio medio equivalente (~11 km di diametro) [m]
# --- Masse e raggi aggiuntivi:  Eris e Voyager 1 [kg, m] ---
masse_s_solare["Eris"] = 1.6466e22
masse_s_solare["Voyager 1"] = 721.9

raggi_s_solare["Eris"] = 1.163e6
raggi_s_solare["Voyager 1"] = 2.0

# Valori grezzi in [UA] per le posizioni e [UA/giorno] per le velocità.
_EFFEMERIDI_1900_UA = {
    "Sole":     ([0.0, 0.0, 0.0],             [0.0, 0.0, 0.0]),
    "Mercurio": ([-0.38738, -0.16267, 0.02239], [0.005081, -0.024702, -0.002482]),
    "Venere":   ([0.69987, -0.19368, -0.04305], [0.005289, 0.019404, -0.000046]),
    "Terra":    ([-0.19687, 0.96334, 0.0],      [-0.017137, -0.003509, 0.0]),
    "Marte":    ([0.43520, -1.35244, -0.03908], [0.013859, 0.005483, -0.000229]),
    "Giove":    ([-3.01779, -4.46121, 0.08586], [0.006156, -0.003884, -0.000122]),
    "Saturno":  ([-0.33678, -10.04546, 0.19026],[0.005269, -0.000205, -0.000205]),
    "Urano":    ([-6.4904, -17.8381, 0.01778],  [0.003663, -0.001529, -0.000053]),
    "Nettuno":  ([1.5211, 29.8315, -0.6492],    [-0.003151, 0.000180, 0.000069]),
    "Plutone":  ([10.3116, 45.1450, -7.8138],   [-0.002167, 0.000213, 0.000604]),

}

_EFFEMERIDI_2027_UA = {
    "Sole":     ([0.0, 0.0, 0.0],              [0.0, 0.0, 0.0]),
    "Mercurio": ([0.06857, -0.45134, -0.04318], [0.022172, 0.005667, -0.001570]),
    "Venere":   ([-0.56137, 0.44681, 0.03853],  [-0.012673, -0.015929, 0.000512]),
    "Terra":    ([-0.16987, 0.96855, 0.0],      [-0.017226, -0.003037, 0.0]),
    "Marte":    ([-1.02438, 1.28814, 0.05212],  [-0.010426, -0.007518, 0.000098]),
    "Giove":    ([-3.99305, 3.53536, 0.07467],  [-0.005090, -0.005306, 0.000136]),
    "Saturno":  ([9.11591, 2.28923, -0.40253],  [-0.001663, 0.005396, -0.000028]),
    "Urano":    ([8.6183, 17.4034, -0.04711],   [-0.003551, 0.001563, 0.000052]),
    "Nettuno":  ([29.8204, 1.6641, -0.7215],    [-0.000195, 0.003151, -0.000060]),
    "Plutone":  ([20.2069, -29.2769, -2.7116],  [0.002672, 0.001080, -0.000888]),
    "Halley":   ([-18.8620, 27.7310, -9.7890], [0.000696, -0.000080, 0.000203]),
}
_EFFEMERIDI_2027_UA["Eris"] = ([86.5120, 38.8040, -17.5100],[-0.000280, 0.000950, 0.000870])


# --- Effemeridi eliocentriche al 01/06/1992 (36 giorni prima del passaggio SL9 al perigiovio) ---
masse_s_solare["SL9"] = 1.0e13          # Massa stimata del nucleo originale (~2-5 km) [kg]
raggi_s_solare["SL9"] = 2000.0          # Raggio stimato pre-frammentazione [m]

_EFFEMERIDI_1_6_1992_SL9_UA = {
    "Sole":    ([0.0, 0.0, 0.0],              [0.0, 0.0, 0.0]),
    "Terra":   ([-0.34521, -0.95384, 0.0],    [0.015921, -0.005882, 0.0]),
    "Marte":   ([1.28145, 0.56210, -0.02140], [-0.005112, 0.013845, 0.000385]),
    "Giove_nubi":   ([-5.09310, 1.85420, 0.10615], [-0.002681, -0.006784, 0.000088]),
    "Saturno": ([6.51240, -7.28450, -0.14210],[0.003912, 0.003715, -0.000215]),
    # Cometa Shoemaker-Levy 9 (già catturata da Giove, in avvicinamento al perigiovio del 7/7/1992)
    "SL9":     ([-5.20050, 1.84120, 0.11735], [-0.000836, -0.006731, -0.000104]),
}

# --- Effemeridi eliocentriche al 01/01/1979 (pre-flyby Giove di Voyager 1) ---
# Posizioni in [UA], velocità in [UA/giorno] nel piano eclittico J2000
_EFFEMERIDI_1979_VOYAGER_UA = {
    "Sole":      ([0.0, 0.0, 0.0],               [0.0, 0.0, 0.0]),
    "Terra":     ([-0.17410, 0.96780, 0.0],      [-0.017210, -0.003100, 0.0]),
    "Giove":     ([-2.69400, 4.48300, 0.04150],  [-0.006460, -0.003880, 0.000160]),
    "Saturno":   ([-8.86400, 2.96600, 0.28500],  [-0.001820, -0.005450, 0.000170]),
    "Urano":     ([-13.2100, -13.1500, 0.12800], [0.002740, -0.002880, -0.000045]),
    "Nettuno":   ([-5.8400, -29.7100, 0.74200],  [0.003080, -0.000620, -0.000068]),
    "Plutone":   ([-27.5000, -8.9300, 8.90000],  [0.000980, -0.002920, -0.000150]),
    "Eris":      ([88.9300, 23.4900, -32.2200],  [0.000018, 0.001035, 0.000800]),
    # Voyager 1 (in avvicinamento al perigiovio del marzo 1979, ancora su orbita legata)
    "Voyager 1": ([-2.56600, 4.21800, 0.03500],  [-0.008050, -0.000380, 0.000260]),
}

def _converti_effemeridi_si(dizionario_ua: dict) -> dict:
    eff_si = {}
    for nome, (pos_ua, vel_uag) in dizionario_ua.items():
        eff_si[nome] = {
            "massa": masse_s_solare[nome],
            "raggio": raggi_s_solare[nome],
            "posizione": ua_a_metri(pos_ua),
            "velocita": uagiorno_a_ms(vel_uag),
            "colore": colori_s_solare[nome]
        }
    return eff_si



# Dizionari pronti in unità SI (metri, m/s, kg) per 01/01/1900 e 01/01/2027 (00:00 TDB)
EFFEMERIDI_1900 = _converti_effemeridi_si(_EFFEMERIDI_1900_UA)
EFFEMERIDI_2027 = _converti_effemeridi_si(_EFFEMERIDI_2027_UA)

EFFEMERIDI_1_6_1992_SL9 = _converti_effemeridi_si(_EFFEMERIDI_1_6_1992_SL9_UA)

#EFFEMERIDI_1979_VOYAGER = _converti_effemeridi_si(_EFFEMERIDI_1979_VOYAGER_UA)
# ==============================================================================
# EFFEMERIDI PER LO STUDIO A 3 FASI DI VOYAGER 1 (Piano Eclittico J2000)
# ==============================================================================

# 1) Pre-Flyby Giove: 01/01/1979 (incontro ravvicinato ~05-10/03/1979)
_EFFEMERIDI_1979_GIOVE_UA = {
    "Sole":      ([0.0, 0.0, 0.0],               [0.0, 0.0, 0.0]),
    "Giove":     ([-2.69400, 4.48300, 0.04150],  [-0.006460, -0.003880, 0.000160]),
    "Saturno":   ([-8.86400, 2.96600, 0.28500],  [-0.001820, -0.005450, 0.000170]),
    "Voyager 1": ([-2.56600, 4.21800, 0.03500],  [-0.008050, -0.000380, 0.000260]),
}

# 2) Pre-Flyby Saturno: 01/09/1980 (passaggio sotto il polo sud di Saturno ~12/11/1980)
_EFFEMERIDI_1980_SATURNO_UA = {
    "Sole":      ([0.0, 0.0, 0.0],               [0.0, 0.0, 0.0]),
    "Giove":     ([-4.98500, 1.54200, 0.10500],  [-0.002350, -0.006820, 0.000080]),
    "Saturno":   ([-9.51500, -0.31500, 0.38500], [0.000185, -0.005564, 0.000090]),
    # per far passare Voyager 1 sul lato posteriore (+y) di Saturno (fionda accelerante)
    "Voyager 1": ([-9.06880, -0.19850, 0.36150], [-0.006010, -0.007020, 0.000370]),
    #"Voyager 1": ([-9.06880, -0.21110, 0.36340], [-0.006010, -0.007020, 0.000370]),
}

# 3) Post-Flyby Saturno (Fuga Interstellare): 01/01/1981 -> 01/01/2027 (46 anni)
_EFFEMERIDI_1981_FUGA_UA = {
    "Sole":      ([0.0, 0.0, 0.0],               [0.0, 0.0, 0.0]),
    "Terra":     ([-0.17500, 0.96750, 0.0],      [-0.017210, -0.003110, 0.0]),
    "Giove":     ([-5.24500, 0.72000, 0.11400],  [-0.001150, -0.007180, 0.000050]),
    "Saturno":   ([-9.48500, -0.99200, 0.39500], [0.000580, -0.005530, 0.000085]),
    "Nettuno":   ([-4.62000, -29.9100, 0.71500], [0.003100, -0.000490, -0.000069]),
    "Plutone":   ([-27.1200, -10.9500, 8.75000], [0.001180, -0.002840, -0.000160]),
    "Eris":      ([88.9400, 24.2500, -31.6300],  [0.000012, 0.001040, 0.000805]),
    # per avere v_inf ~ 17.0 km/s e tagliare 1 giorno-luce a novembre 2026
    "Voyager 1": ([-9.78000, -1.22000, 0.75000], [-0.003020, -0.009850, 0.007220]), 
    #"Voyager 1": ([-9.64000, -1.17000, 0.72000], [-0.002920, -0.009540, 0.006990]),
}

EFFEMERIDI_1979_GIOVE = _converti_effemeridi_si(_EFFEMERIDI_1979_GIOVE_UA)
EFFEMERIDI_1980_SATURNO = _converti_effemeridi_si(_EFFEMERIDI_1980_SATURNO_UA)
EFFEMERIDI_1981_FUGA = _converti_effemeridi_si(_EFFEMERIDI_1981_FUGA_UA)

def crea_dir(nome_cartella: str) -> None:
    """
    Crea una cartella se non esiste già.
    """
    import os
    os.makedirs(nome_cartella, exist_ok=True)