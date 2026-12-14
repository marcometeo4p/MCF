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


def esegui_analisi_sistema_2(file_npz: str = "dati_sistema_2.npz", out_dir: str = "grafici_sistema_2") -> None:
    configura_stile_grafici()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    sim = carica_simulazione(file_npz)
    invoca_plotter_pacchetto_se_disponibile(sim, out_path)

    t = sim["t"]
    masse = sim["masse"]
    nomi = sim["nomi"]
    G = sim["G"]
    meta = sim["meta"]

    pos_cm, vel_cm, _, _ = trasforma_in_baricentrico(sim["pos"], sim["vel"], masse)
    r_rel = pos_cm[:, 1] - pos_cm[:, 0]
    v_rel = vel_cm[:, 1] - vel_cm[:, 0]
    mu = G * (masse[0] + masse[1])

    osc = elementi_osculatori(r_rel, v_rel, mu)
    v_rad = np.sum(r_rel * v_rel, axis=-1) / np.maximum(osc["r"], 1e-15)

    # Eventuale raggio di collisione nei metadati
    r_coll = meta.get("raggio_collisione", meta.get("r_collision", None))

    # --- FIGURA 1: Traiettoria Relativa Perturbata 3D e 2D con Loci Pericentro ---
    fig = plt.figure(figsize=(14, 6))
    ax3d = fig.add_subplot(1, 2, 1, projection="3d")
    ax2d = fig.add_subplot(1, 2, 2)

    ax3d.plot(r_rel[:, 0], r_rel[:, 1], r_rel[:, 2], color="royalblue", lw=1.0, label="Traiettoria relativa")
    ax3d.scatter(0, 0, 0, color="gold", edgecolor="k", s=90, label=nomi[0])
    ax3d.scatter(*r_rel[0], color="green", s=35, label="Inizio")
    ax3d.scatter(*r_rel[-1], color="red", s=35, label="Fine")
    ax3d.set_title("Sistema 2 (Perturbato) — Orbita Relativa 3D")
    ax3d.set_xlabel(f"X [{sim['unita_spazio']}]")
    ax3d.set_ylabel(f"Y [{sim['unita_spazio']}]")
    ax3d.set_zlabel(f"Z [{sim['unita_spazio']}]")
    ax3d.legend(fontsize=8)

    # Colora la traiettoria 2D in base al tempo per evidenziare la precessione
    sc = ax2d.scatter(r_rel[:, 0], r_rel[:, 1], c=t, cmap="plasma", s=2, alpha=0.8)
    ax2d.scatter(0, 0, color="gold", edgecolor="k", s=90, zorder=5, label=nomi[0])

    # Evidenzia i minimi locali di distanza (passaggi al pericentro)
    idx_peri = np.where((osc["r"][1:-1] < osc["r"][:-2]) & (osc["r"][1:-1] < osc["r"][2:]))[0] + 1
    if len(idx_peri) > 0:
        ax2d.scatter(
            r_rel[idx_peri, 0],
            r_rel[idx_peri, 1],
            color="cyan",
            edgecolor="k",
            s=25,
            zorder=4,
            label="Pericentri successivi",
        )

    cbar = fig.colorbar(sc, ax=ax2d, fraction=0.046, pad=0.04)
    cbar.set_label(f"Tempo [{sim['unita_tempo']}]")
    ax2d.set_title("Precessione Apsidale nel Piano XY")
    ax2d.set_xlabel(f"X [{sim['unita_spazio']}]")
    ax2d.set_ylabel(f"Y [{sim['unita_spazio']}]")
    ax2d.set_aspect("equal", adjustable="datalim")
    ax2d.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path / "s2_01_orbita_perturbata_precessione.png")
    plt.close(fig)

    # --- FIGURA 2: Diagnostica Collisioni & Incontri Ravvicinati ---
    d_min = float(np.min(osc["r"]))
    t_min = float(t[np.argmin(osc["r"])])

    fig, (ax_dist, ax_vrad) = plt.subplots(2, 1, figsize=(12, 7.5), sharex=True)
    ax_dist.plot(t, osc["r"], color="navy", label=r"Distanza istantanea $r(t)$")
    ax_dist.plot(t, osc["r_peri"], color="darkorange", ls="--", label=r"Pericentro osculatore $r_p(t) = a(1-e)$")
    ax_dist.axhline(d_min, color="crimson", ls=":", label=f"Minimo assoluto: $d_{{min}} = {d_min:.4e}$ a $t = {t_min:.2f}$")
    if r_coll is not None:
        ax_dist.axhline(float(r_coll), color="black", lw=1.8, label=f"Soglia collisione: {float(r_coll):.4e}")

    ax_dist.set_ylabel(f"Separazione [{sim['unita_spazio']}]")
    ax_dist.set_title("Sistema 2 — Diagnostica Collisioni e Passaggi al Pericentro")
    ax_dist.legend(loc="upper right", fontsize=8)

    ax_vrad.plot(t, v_rad, color="teal", label=r"Velocità radiale $v_r = \dot{r}$")
    ax_vrad.axhline(0, color="k", lw=0.8)
    ax_vrad.set_ylabel(r"Velocità Radiale $v_r$")
    ax_vrad.set_xlabel(f"Tempo [{sim['unita_tempo']}]")
    ax_vrad.legend()

    fig.tight_layout()
    fig.savefig(out_path / "s2_02_diagnostica_collisioni.png")
    plt.close(fig)

    # --- FIGURA 3: Modulazione Elementi Osculatori & Spazio delle Fasi ---
    fig = plt.figure(figsize=(13, 8))
    gs = fig.add_gridspec(3, 2, width_ratios=[1.4, 1.0])

    ax_a = fig.add_subplot(gs[0, 0])
    ax_e = fig.add_subplot(gs[1, 0], sharex=ax_a)
    ax_om = fig.add_subplot(gs[2, 0], sharex=ax_a)
    ax_ps = fig.add_subplot(gs[:, 1])

    ax_a.plot(t, osc["a"], color="royalblue")
    ax_a.set_ylabel("Semiasse $a(t)$")
    ax_a.set_title("Effetto delle Perturbazioni sugli Elementi Orbitali")

    ax_e.plot(t, osc["e"], color="crimson")
    ax_e.set_ylabel("Eccentricità $e(t)$")

    ax_om.plot(t, np.unwrap(np.radians(osc["omega"])) * 180 / np.pi, color="purple")
    ax_om.set_ylabel(r"Arg. pericentro $\omega(t)$ [deg]")
    ax_om.set_xlabel(f"Tempo [{sim['unita_tempo']}]")

    sc_ps = ax_ps.scatter(osc["r"], v_rad, c=t, cmap="viridis", s=3, alpha=0.85)
    ax_ps.set_xlabel(f"Distanza radiale $r$ [{sim['unita_spazio']}]")
    ax_ps.set_ylabel(r"Velocità radiale $v_r$")
    ax_ps.set_title("Ritratto nello Spazio delle Fasi $(r, v_r)$")
    fig.colorbar(sc_ps, ax=ax_ps, fraction=0.046, pad=0.04, label="Tempo")

    fig.tight_layout()
    fig.savefig(out_path / "s2_03_perturbazioni_spazio_fasi.png")
    plt.close(fig)

    # --- FIGURA 4: Variazioni di Energia ed Errore Integratore ---
    diag = diagnostica_conservazione(pos_cm, vel_cm, masse, G)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    ax1.plot(t, diag["E"], color="darkred", label="Energia meccanica totale $E(t)$")
    ax1.set_ylabel("Energia Totale $E$")
    ax1.set_title("Sistema 2 — Bilancio Energetico e Momento Angolare sotto Perturbazione")
    ax1.legend()

    ax2.plot(t, diag["L_norm"], color="darkgreen", label=r"Modulo momento angolare $||\mathbf{L}(t)||$")
    ax2.set_ylabel(r"$||\mathbf{L}(t)||$")
    ax2.set_xlabel(f"Tempo [{sim['unita_tempo']}]")
    ax2.legend()

    fig.tight_layout()
    fig.savefig(out_path / "s2_04_energia_momento.png")
    plt.close(fig)
    print(f"[OK] Grafici Sistema 2 salvati in: {out_path.resolve()} (d_min = {d_min:.4e})")


if __name__ == "__main__":
    esegui_analisi_sistema_2("simulazioni/gj876_kepleriano.npz")