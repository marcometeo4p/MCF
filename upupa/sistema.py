import numpy as np
from scipy.integrate import odeint,solve_ivp
from corpi import CorpoCeleste

class SistemaPlanetario:
    """
    Classe che rappresenta un sistema planetario composto da corpi celesti.
    e ne calcola le interazioni gravitazionali e le evoluzioni temporali.
    """
    def __init__(self, corpi: list):
        """
        Inizializza il sistema planetario con una lista di corpi celesti.

        Args:
            corpi (list): Lista di oggetti CorpoCeleste.
        """
        self.corpi = corpi