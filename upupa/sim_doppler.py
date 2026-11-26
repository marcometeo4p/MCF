import argparse
import os
import numpy as np
from fun_sim_doppler import v_radiale, simula_dati, fit_doppler, mostra_risultati


def parse_args():
    parser = argparse.ArgumentParser(
        description="Simulazione e fit della velocità radiale per la ricerca di esopianeti."
    )

    # Parametri fisici veri del sistema
    parser.add_argument("--A", type=float, default=55.0, help="Semi-ampiezza vera A [m/s] (default: 55.0)")
    parser.add_argument("--T", type=float, default=4.2, help="Periodo orbitale vero T [giorni] (default: 4.2)")
    parser.add_argument("--phi", type=float, default=0.8, help="Fase iniziale vera phi [rad] (default: 0.8)")

    # Parametri di osservazione e simulazione
    parser.add_argument("--t-max", type=float, default=20.0, help="Durata totale della finestra temporale [giorni] (default: 20.0)")
    parser.add_argument("--n-punti", type=int, default=1000, help="Numero di punti per la curva teorica continua (default: 1000)")
    parser.add_argument("--n-misure", type=int, default=45, help="Numero di misure/notti osservate (default: 45)")
    parser.add_argument("--err", type=float, default=12.0, help="Errore gaussiano dello spettrografo [m/s] (default: 12.0)")
    parser.add_argument("--seed", type=int, default=42, help="Seed per la riproducibilità (default: 42)")

    # Parametri iniziali per il fit
    parser.add_argument("--P-init", type=float, default=4.0, help="Stima iniziale del periodo [giorni] (default: 4.0)")
    parser.add_argument("--phi-init", type=float, default=0.0, help="Stima iniziale della fase [rad] (default: 0.0)")

    # Percorso di salvataggio opzionale
    parser.add_argument("--save", type=str, default=None, help="Percorso del file .png da salvare (se omesso non salva)")

    return parser.parse_args()


def main():
    args = parse_args()

    # Se viene indicato un percorso con cartella, assicura che esista
    if args.save:
        cartella = os.path.dirname(args.save)
        if cartella:
            os.makedirs(cartella, exist_ok=True)

    # 1. Curva analitica di riferimento
    t_griglia = np.linspace(0.0, args.t_max, args.n_punti)
    v_griglia = v_radiale(t_griglia, args.A, 2.0 * np.pi / args.T, args.phi)

    # 2. Simulazione misure rumorose e fit
    t_dati, v_mis, v_err = simula_dati(
        t_griglia,
        v_griglia,
        n_misure=args.n_misure,
        errore_spettrografo=args.err,
        seed=args.seed,
    )
    risultati = fit_doppler(t_dati, v_mis, v_err, P_init=args.P_init, phi_init=args.phi_init)

    # 3. Report e grafico
    mostra_risultati(
        t_dati,
        v_mis,
        v_err,
        risultati,
        t_vero=t_griglia,
        v_vero=v_griglia,
        veri={"A": args.A, "T": args.T, "phi": args.phi},
        save_path="upupa/"+args.save,
    )


if __name__ == "__main__":
    main()

# 2. CASO N-BODY (quando collegherai il simulatore)
# t_nbody = sistema.history_t * 365.25
# v_nbody = sistema.get_radial_velocity(star_index=0)
#
# t_dati, v_mis, v_err = simula_dati(t_nbody, v_nbody, n_misure=50, errore_spettrografo=5.0)
# risultati_nb = fit_doppler(t_dati, v_mis, v_err, P_init=365.0)
# mostra_risultati(t_dati, v_mis, v_err, risultati_nb, t_vero=t_nbody, v_vero=v_nbody)