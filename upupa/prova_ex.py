from corpi import corpo_celeste
from sistema_1 import SistemaPlanetario
from costanti import EFFEMERIDI_2027, ANNO
from grafici import (
    plot_orbite_2d,
    plot_orbite_3d,
    anima_orbite_3d,
    plot_danza_sole,
    plot_velocita_radiale,
    plot_conservazione_energia
)
import os
# Scegli l'epoca iniziale: EFFEMERIDI_1900 oppure EFFEMERIDI_2027
dati = EFFEMERIDI_2027

nf = "output/sistema_solare/simulazione_2027-2057🦧🦅"  # Nome della cartella per salvare i grafici
os.makedirs(nf, exist_ok=True)

sole = corpo_celeste("Sole", dati["Sole"]["massa"], dati["Sole"]["raggio"], dati["Sole"]["posizione"], dati["Sole"]["velocita"])
pianeti = [
    corpo_celeste(nome, dati[nome]["massa"], dati[nome]["raggio"], dati[nome]["posizione"], dati[nome]["velocita"])
    for nome in ["Mercurio", "Venere", "Terra", "Marte", "Giove", "Saturno", "Urano", "Nettuno"]
]

sistema = SistemaPlanetario(sole, pianeti)
sistema.sposta_nel_centro_di_massa()

# Simulazione di 30 anni (circa una rivoluzione completa di Saturno e più di due di Giove)
print("Inizio simulazione...")
sistema.simula(tempo_totale=30 * ANNO, n_passi=1500, metodo="odeint")
energia=sistema.energia_totale()
'''
plot_orbite_2d(sistema, limite_ua=2.0, titolo="Pianeti Interni (Piano xy)",salva=True, nome_folder=nf)
plot_orbite_2d(sistema, titolo="Sistema Solare Completo (Piano xy)",salva=True, nome_folder=nf)
plot_orbite_3d(sistema, limite_ua=1.7, titolo="Traiettorie 3D pianeti Interni",salva=True, nome_folder=nf)
plot_orbite_3d(sistema, titolo="Traiettorie 3D Sistema Solare",salva=True, nome_folder=nf)
plot_danza_sole(sistema,salva=True, nome_folder=nf)
plot_velocita_radiale(sistema, linea_di_vista=[1, 0, 0], unita_tempo="anni",salva=True, nome_folder=nf)'''
plot_conservazione_energia(sistema.cronologia_tempo, energia,salva=True, nome_folder=nf)
'''anim = anima_orbite_3d(sistema, passo_frame=25, lunghezza_scia=750,salva=True,nome_file="animazione sistema_solare.gif", nome_folder=nf)
anim = anima_orbite_3d(sistema, passo_frame=10, lunghezza_scia=50,limite_ua=1.7, salva=True,nome_file="animazione_pianeti_interni.gif", nome_folder=nf)
'''