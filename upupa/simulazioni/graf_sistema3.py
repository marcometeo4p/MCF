from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from upupa.simulazioni.analisi_orbitale import (
    configura_stile_grafici,
    carica_simulazione,
    trasforma_in_baricentrico,
    diagnostica_conservazione,
    elementi_osculatori,
    invoca_plotter_pacchetto_se_disponibile,
)


def esegui_analisi_sistema_3(file_npz: str = "dati_sistema_3.npz", out_dir: str = "simulazioni/grafici_sistema_3") -> None:
    configura_stile_grafici()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    sim = carica_simulazione(file_npz)
    invoca_plotter_pacchetto_se_disponibile(sim, out_path)

    t = sim["t"]
    masse = sim["masse"]
    nomi = sim["nomi"]
    G = sim["G"]

    pos_cm, vel_cm, r_cm, _ = trasforma_in_baricentrico(sim["pos"], sim["vel"], masse)
    r_rel = pos_cm[:, 1] - pos_cm[:, 0]
    v_rel = vel_cm[:, 1] - vel_cm[:, 0]
    mu = G * (masse[0] + masse[1])

    osc = elementi_osculatori(r_rel, v_rel, mu)
    diag = diagnostica_conservazione(pos_cm, vel_cm, masse, G)

    # --- FIGURA 1: Orbite Baricentriche Individuali vs Orbita Relativa ---
    fig, (ax_bar, ax_rel) = plt.subplots(1, 2, figsize=(13, 6))

    ax_bar.plot(pos_cm[:, 0, 0], pos_cm[:, 0, 1], color="darkorange", label=f"{nomi[0]} (m={masse[0]:.3g})")
    ax_bar.plot(pos_cm[:, 1, 0], pos_cm[:, 1, 1], color="royalblue", label=f"{nomi[1]} (m={masse[1]:.3g})")
    ax_bar.scatter(0, 0, color="black", marker="+", s=100, zorder=5, label="Centro di Massa")
    ax_bar.scatter(*pos_cm[-1, 0, :2], color="darkorange", s=40)
    ax_bar.scatter(*pos_cm[-1, 1, :2], color="royalblue", s=28)
    ax_bar.set_title("Sistema 3 — Orbite nel Riferimento Baricentrico")
    ax_bar.set_xlabel(f"X [{sim['unita_spazio']}]")
    ax_bar.set_ylabel(f"Y [{sim['unita_spazio']}]")
    ax_bar.set_aspect("equal", adjustable="datalim")
    ax_bar.legend(fontsize=8)

    ax_rel.plot(r_rel[:, 0], r_rel[:, 1], color="teal", label="Orbita relativa $\mathbf{r}_1 - \mathbf{r}_0$")
    ax_rel.scatter(0, 0, color="gold", edgecolor="k", s=90, zorder=5, label=f"Fuoco ({nomi[0]})")
    ax_rel.scatter(*r_rel[0, :2], color="green", s=30, label="Posizione iniziale")
    ax_rel.set_title("Orbita Relativa Equivalente (Problema a 1 Corpo)")
    ax_rel.set_xlabel(f"X [{sim['unita_spazio']}]")
    ax_rel.set_ylabel(f"Y [{sim['unita_spazio']}]")
    ax_rel.set_aspect("equal", adjustable="datalim")
    ax_rel.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path / "s3_01_baricentrico_vs_relativo.png")
    plt.close(fig)

    # --- FIGURA 2: Verifica Leggi di Keplero & Teorema del Viriale ---
    vel_areolare = 0.5 * osc["h_norm"]
    dA_rel = (vel_areolare - vel_areolare[0]) / np.maximum(vel_areolare[0], 1e-15)

    # Stima periodo orbitale simulato vs analitico (III Legge di Keplero)
    a_med = float(np.median(osc["a"]))
    T_keplero = 2.0 * np.pi * np.sqrt(abs(a_med)**3 / mu) if a_med > 0 else np.nan
    idx_peri = np.where((osc["r"][1:-1] < osc["r"][:-2]) & (osc["r"][1:-1] < osc["r"][2:]))[0] + 1
    if len(idx_peri) >= 2:
        periodi_sim = np.diff(t[idx_peri])
        T_sim = float(np.mean(periodi_sim))
        err_T_pct = 100.0 * abs(T_sim - T_keplero) / T_keplero
        titolo_kepl = f"III Legge Keplero: $T_{{sim}}={T_sim:.4f}$ vs $T_{{teor}}={T_keplero:.4f}$ (err: {err_T_pct:.3f}%)"
    else:
        titolo_kepl = f"III Legge Keplero: $T_{{teor}}={T_keplero:.4f}$ (meno di 2 pericentri completi)"

    fig, axes = plt.subplots(3, 1, figsize=(11, 8.5), sharex=True)
    axes[0].plot(t, dA_rel, color="purple")
    axes[0].set_ylabel(r"$\Delta \dot{A}(t) / \dot{A}_0$")
    axes[0].set_title(f"Sistema 3 — II Legge di Keplero (Velocità Areolare) | {titolo_kepl}")

    axes[1].plot(t, diag["viriale"], color="slateblue", alpha=0.75, label=r"$2K(t) + U(t)$")
    axes[1].axhline(np.mean(diag["viriale"]), color="crimson", ls="--", label=f"Media temporale: {np.mean(diag['viriale']):.3e}")
    axes[1].set_ylabel(r"Viriale $2K + U$")
    axes[1].legend(fontsize=8)

    axes[2].plot(t, osc["r"], color="navy", label=r"Distanza $r(t)$")
    if len(idx_peri) > 0:
        axes[2].scatter(t[idx_peri], osc["r"][idx_peri], color="red", zorder=4, label="Pericentri")
    axes[2].set_ylabel(f"Distanza $r(t)$ [{sim['unita_spazio']}]")
    axes[2].set_xlabel(f"Tempo [{sim['unita_tempo']}]")
    axes[2].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path / "s3_02_keplero_viriale.png")
    plt.close(fig)

    # --- FIGURA 3: Precisione Numerica (Conservazione & Elementi Osculatori) ---
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), sharex=True)
    axes[0, 0].plot(t, np.abs(diag["err_E"]) + 1e-16, color="navy")
    axes[0, 0].set_yscale("log")
    axes[0, 0].set_ylabel(r"$|\Delta E / E_0|$")
    axes[0, 0].set_title("Errore Relativo Energia Totale")

    axes[0, 1].plot(t, diag["err_L"] + 1e-16, color="darkgreen")
    axes[0, 1].set_yscale("log")
    axes[0, 1].set_ylabel(r"$||\Delta \mathbf{L}|| / ||\mathbf{L}_0||$")
    axes[0, 1].set_title("Deriva Relativa Momento Angolare")

    axes[1, 0].plot(t, (osc["a"] - osc["a"][0]) / abs(osc["a"][0]), color="royalblue")
    axes[1, 0].set_ylabel(r"$\Delta a / a_0$")
    axes[1, 0].set_xlabel(f"Tempo [{sim['unita_tempo']}]")
    axes[1, 0].set_title("Stabilità Semiasse Maggiore")

    axes[1, 1].plot(t, osc["e"] - osc["e"][0], color="crimson")
    axes[1, 1].set_ylabel(r"$e(t) - e_0$")
    axes[1, 1].set_xlabel(f"Tempo [{sim['unita_tempo']}]")
    axes[1, 1].set_title("Variazione Eccentricità")

    fig.tight_layout()
    fig.savefig(out_path / "s3_03_precisione_numerica.png")
    plt.close(fig)
    print(f"[OK] Grafici Sistema 3 salvati in: {out_path.resolve()} | {titolo_kepl}")


if __name__ == "__main__":
    esegui_analisi_sistema_3("simulazioni/trappist1_nominale.npz")