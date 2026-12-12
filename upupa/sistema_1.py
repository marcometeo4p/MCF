"""
sistemi.py
Gestione del sistema ad N corpi, integrazione delle equazioni del moto
(con solve_ivp o odeint) e calcolo delle osservabili fisiche.
"""

import numpy as np
import json
from scipy.integrate import odeint, solve_ivp
from corpi import corpo_celeste
from costanti import G_SI, C_SI,ANNO


class SistemaPlanetario:
    """
    Classe che rappresenta un sistema planetario composto da corpi celesti.
    e ne calcola le interazioni gravitazionali e le evoluzioni temporali.
    """
    def __init__(self,stella:corpo_celeste,pianeti: list,G: float = G_SI,relativistico: bool = False,interazione_pianeti: bool = True,):
        corpi = [stella] + pianeti
        if not isinstance(corpi, list) or len(corpi) == 0:
            raise ValueError("Devi passare una lista non vuota di oggetti corpo_celeste.")
        for c in corpi:
            if not isinstance(c, corpo_celeste):
                raise ValueError("Tutti gli elementi della lista devono essere istanze di corpo_celeste.")

        self.corpi = corpi
        self.G = G
        self.relativistico = relativistico
        self.interazione_pianeti = interazione_pianeti

        self.tempo_corrente = 0.0
        self.cronologia_tempo = []
        self.collisione_avvenuta = False

    def __str__(self):
        print(f"SistemaPlanetario con {len(self.corpi)} corpi celesti:")
        print(f"==============Stella:=================")
        print(self.corpi[0])
        print("============Pianeti:===================")
        for pianeta in self.corpi[1:]:
            print(pianeta)
        print("=======================================")
        print(f"Tempo corrente: {self.tempo_corrente/ANNO} anni\n")
        if self.interazione_pianeti:
            print("Simulazione con interazioni tra tutti i corpi😵‍💫😵‍💫")
        else:
            print("Simulazione con interazioni solo tra stella e pianeti🫠🫠")

        if self.relativistico:
            print("Simulazione con correzioni relativistiche al primo ordine😵‍💫😵‍💫")
        else:
            print("Simulazione newtoniana classica🫠🫠")
        if self.collisione_avvenuta:
            print("⚠️ Collisione tra corpi celesti avvenuta durante la simulazione ⚠️")
        return "\n"


    def _equazioni_moto(self, t: float, stato: np.ndarray) -> np.ndarray:
        """
        Calcola le derivate dello stato [velocità, accelerazioni] all'istante t.
        Firma compatibile direttamente con scipy.integrate.solve_ivp.
        """
        n_corpi = len(self.corpi)
        posizioni = stato[: 3 * n_corpi].reshape((n_corpi, 3))
        velocita = stato[3 * n_corpi :].reshape((n_corpi, 3))
        accelerazioni = np.zeros((n_corpi, 3), dtype=float)

        for i in range(n_corpi):
            m_i = self.corpi[i].massa
            r_i = posizioni[i]
            v_i = velocita[i]

            for j in range(n_corpi):
                m_j = self.corpi[j].massa

                if i == j:
                    continue

                # Se interazione_pianeti è False, i pianeti (indici > 0) sentono solo la stella (indice 0)
                if not self.interazione_pianeti and i != 0 and j != 0:
                    continue
                # se la mia massa è trasurabile
                if m_i < 1:
                    continue
                r_j = posizioni[j]
                v_j = velocita[j]

                # Vettore distanza da i verso j: r_ij = r_j - r_i
                r_ij = r_j - r_i
                dist = np.linalg.norm(r_ij)

                if dist == 0:
                    continue

                # Contributo gravitazionale newtoniano classico
                acc_newton = (self.G * m_j / (dist**3)) * r_ij
                accelerazioni[i] += acc_newton

                #region relativistico
                # Contributo relativistico 1PN (Einstein-Infeld-Hoffmann)
                if self.relativistico:
                    v_i_sq = np.dot(v_i, v_i)
                    v_j_sq = np.dot(v_j, v_j)
                    vi_dot_vj = np.dot(v_i, v_j)
                    rij_dot_vi = np.dot(r_ij, v_i)
                    rij_dot_vj = np.dot(r_ij, v_j)

                    termine_radiale = (
                        v_i_sq
                        + 2.0 * v_j_sq
                        - 4.0 * vi_dot_vj
                        - 1.5 * (rij_dot_vj**2) / (dist**2)
                        - (5.0 * self.G * m_i) / dist
                        - (4.0 * self.G * m_j) / dist
                    ) * (r_ij / dist)

                    termine_velocita = (
                        -4.0 * (rij_dot_vi / dist) + 3.0 * (rij_dot_vj / dist)
                    ) * (v_i - v_j)

                    acc_1pn = (self.G * m_j / (C_SI**2 * dist**2)) * (
                        termine_radiale + termine_velocita
                    )
                    accelerazioni[i] += acc_1pn
                    #endregion

        # Rimpacchetta le derivate [dx/dt, dv/dt] in un unico vettore 1D
        return np.concatenate([velocita.flatten(), accelerazioni.flatten()])

    def _equazioni_moto_odeint(self, stato: np.ndarray, t: float) -> np.ndarray:
        """
        Wrapper con argomenti invertiti (stato, t) richiesto da scipy.integrate.odeint.
        """
        return self._equazioni_moto(t, stato)

    def simula(
        self,
        tempo_totale: float,
        n_passi: int,
        metodo: str = "odeint",
        salva_cronologia: bool = True,
        rtol: float = 1e-11,
        atol: float = 1e-13,
    ):
        """
        Evolve il sistema per 'tempo_totale' campionando 'n_passi' intervalli.
        """
        if tempo_totale <= 0 or n_passi <= 0:
            raise ValueError("tempo_totale e n_passi devono essere positivi.")

        n_corpi = len(self.corpi)
        tempi = np.linspace(self.tempo_corrente, self.tempo_corrente + tempo_totale, n_passi + 1)

        # Stato iniziale impacchettato: [x0,y0,z0, ..., vx0,vy0,vz0, ...]
        pos_iniziali = np.array([c.posizione for c in self.corpi], dtype=float).flatten()
        vel_iniziali = np.array([c.velocita for c in self.corpi], dtype=float).flatten()
        stato_iniziale = np.concatenate([pos_iniziali, vel_iniziali])

        # Risoluzione numerica del sistema di ODE
        if metodo == "solve_ivp":
            risultato = solve_ivp(
                self._equazioni_moto,
                t_span=(tempi[0], tempi[-1]),
                y0=stato_iniziale,
                t_eval=tempi,
                method="DOP853",
                rtol=rtol,
                atol=atol,
            )
            if not risultato.success:
                raise RuntimeError(f"Errore nell'integrazione solve_ivp: {risultato.message}")
            soluzione = risultato.y.T  # Forma: (n_passi + 1, 6 * n_corpi)

        elif metodo == "odeint":
            soluzione = odeint(
                self._equazioni_moto_odeint,
                y0=stato_iniziale,
                t=tempi,
                rtol=rtol,
                atol=atol,
            )
        else:
            raise ValueError("Metodo non valido. Scegli 'solve_ivp' oppure 'odeint'.")

        # Aggiornamento degli oggetti corpo_celeste e controllo collisioni
        for step_idx, t in enumerate(tempi):
            stato_step = soluzione[step_idx]
            pos_step = stato_step[: 3 * n_corpi].reshape((n_corpi, 3))
            vel_step = stato_step[3 * n_corpi :].reshape((n_corpi, 3))

            for i, corpo in enumerate(self.corpi):
                corpo.posizione = pos_step[i]
                corpo.velocita = vel_step[i]
                corpo.età = float(t)
                if salva_cronologia:
                    corpo.aggiorna_cronologia()

            if salva_cronologia:
                self.cronologia_tempo.append(float(t))

            # Verifica collisioni tra ogni coppia di corpi
            for i in range(n_corpi):
                for j in range(i + 1, n_corpi):
                    if self.corpi[i]._controllo_collisione(self.corpi[j]):
                        self.collisione_avvenuta = True
                        self.tempo_corrente = float(t)
                        return

        self.tempo_corrente = float(tempi[-1])

    def energia_totale(self) -> float:
        """
        Calcola l'energia meccanica totale istantanea (cinetica + potenziale) in Joule.
        """
        energia_cinetica = 0.0
        energia_potenziale = 0.0
        n_corpi = len(self.corpi)

        for i in range(n_corpi):
            v_sq = np.dot(self.corpi[i].velocita, self.corpi[i].velocita)
            energia_cinetica += 0.5 * self.corpi[i].massa * v_sq

            for j in range(i + 1, n_corpi):
                dist = self.corpi[i].distanza_da(self.corpi[j])
                if dist > 0:
                    energia_potenziale -= (
                        self.G * self.corpi[i].massa * self.corpi[j].massa / dist
                    )

        return float(energia_cinetica + energia_potenziale)

    def centro_di_massa(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Restituisce (posizione_cdm, velocita_cdm) del sistema.
        """
        massa_totale = sum(c.massa for c in self.corpi)
        pos_cdm = sum(c.massa * c.posizione for c in self.corpi) / massa_totale
        vel_cdm = sum(c.massa * c.velocita for c in self.corpi) / massa_totale
        return pos_cdm, vel_cdm

    def sposta_nel_centro_di_massa(self):
        """
        Trasla posizioni e velocità di tutti i corpi affinché il baricentro
        sia fermo nell'origine (0, 0, 0). Molto utile prima di avviare una simulazione.
        """
        pos_cdm, vel_cdm = self.centro_di_massa()
        for corpo in self.corpi:
            corpo.posizione = corpo.posizione - pos_cdm
            corpo.velocita = corpo.velocita - vel_cdm

    def velocita_radiale_stella(self, indice_stella: int = 0, linea_di_vista: list = [1.0, 0.0, 0.0]) -> np.ndarray:
        """
        Estrae la velocità radiale della stella lungo la linea di vista dell'osservatore
        a partire dalla cronologia registrata.
        """
        stella = self.corpi[indice_stella]
        if len(stella.cronologia_velocita) == 0:
            raise ValueError("Nessuna cronologia salvata. Esegui prima simula(..., salva_cronologia=True).")

        versore = np.array(linea_di_vista, dtype=float)
        norma = np.linalg.norm(versore)
        if norma == 0:
            raise ValueError("Il vettore linea_di_vista non può essere nullo.")
        versore = versore / norma

        vel_stella = np.array(stella.cronologia_velocita)
        return np.dot(vel_stella, versore)

    def reset(self):
        """
        Riporta tutti i corpi e il sistema allo stato iniziale.
        """
        for corpo in self.corpi:
            corpo.reset()
        self.tempo_corrente = 0.0
        self.cronologia_tempo = []
        self.collisione_avvenuta = False

    # region salva e carica
    def salva(self, percorso_file: str):
        """
        Salva lo stato completo del sistema (parametri, corpi, cronologie e tempi)
        in un archivio compresso .npz leggero e ricaricabile.
        """
        if not percorso_file.endswith(".npz"):
            percorso_file += ".npz"

        metadati = {
            "G": float(self.G),
            "relativistico": bool(self.relativistico),
            "interazione_pianeti": bool(self.interazione_pianeti),
            "tempo_corrente": float(self.tempo_corrente),
            "collisione_avvenuta": bool(self.collisione_avvenuta),
            "n_corpi": len(self.corpi),
            "corpi": [],
        }

        dati_array = {
            "cronologia_tempo": np.array(self.cronologia_tempo, dtype=float),
        }

        for i, c in enumerate(self.corpi):
            metadati["corpi"].append({
                "nome": c.nome,
                "massa": float(c.massa),
                "raggio": float(c.raggio),
                "colore": getattr(c, "colore", None),
                "eta": float(getattr(c, "età", 0.0)),
            })

            dati_array[f"pos_{i}"] = np.array(c.posizione, dtype=float)
            dati_array[f"vel_{i}"] = np.array(c.velocita, dtype=float)
            dati_array[f"cron_pos_{i}"] = np.array(c.cronologia_posizioni, dtype=float)
            dati_array[f"cron_vel_{i}"] = np.array(c.cronologia_velocita, dtype=float)

        dati_array["metadati_json"] = np.array(json.dumps(metadati))
        np.savez_compressed(percorso_file, **dati_array)

    @classmethod #permette di creare un costruttore alternativo
    def carica(cls, percorso_file: str) -> "SistemaPlanetario":
        """
        Ricostruisce un oggetto SistemaPlanetario completo a partire da un file .npz
        precedentemente salvato con sistema.salva().
        """
        if not percorso_file.endswith(".npz"):
            percorso_file += ".npz"

        with np.load(percorso_file, allow_pickle=False) as archivio:
            metadati = json.loads(str(archivio["metadati_json"]))
            corpi_ricostruiti = []

            for i, info in enumerate(metadati["corpi"]):
                pos = archivio[f"pos_{i}"]
                vel = archivio[f"vel_{i}"]
                cron_pos = archivio[f"cron_pos_{i}"]
                cron_vel = archivio[f"cron_vel_{i}"]

                # Ricrea il corpo usando posizione e velocità iniziali (primo punto della cronologia se presente)
                pos_init = cron_pos[0] if len(cron_pos) > 0 else pos
                vel_init = cron_vel[0] if len(cron_vel) > 0 else vel

                corpo = corpo_celeste(
                    info["nome"],
                    info["massa"],
                    info["raggio"],
                    pos_init,
                    vel_init,
                    info["colore"],
                )
                corpo.posizione = pos.copy()
                corpo.velocita = vel.copy()
                corpo.età = info["eta"]
                corpo.cronologia_posizioni = list(cron_pos)
                corpo.cronologia_velocita = list(cron_vel)
                corpi_ricostruiti.append(corpo)

            sistema = cls(
                stella=corpi_ricostruiti[0],
                pianeti=corpi_ricostruiti[1:],
                G=metadati["G"],
                relativistico=metadati["relativistico"],
                interazione_pianeti=metadati["interazione_pianeti"],
            )
            sistema.tempo_corrente = metadati["tempo_corrente"]
            sistema.collisione_avvenuta = metadati["collisione_avvenuta"]
            sistema.cronologia_tempo = list(archivio["cronologia_tempo"])

        return sistema
    #endregion