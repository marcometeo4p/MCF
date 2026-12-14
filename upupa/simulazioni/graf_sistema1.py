from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from upupa.simulazioni.analisi_orbitale import (configura_stile_grafici,
    carica_simulazione,
    trasforma_in_baricentrico,
    diagnostica_conservazione,
    elementi_osculatori,
    invoca_plotter_pacchetto_se_disponibile,
)


def esegui_analisi_sistema_1(file_npz: str = "simulazioni/dati_sistema_1.npz", out_dir: str = "simulazioni/grafici_sistema_1") -> None:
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
    N = pos_cm.shape[1]

    # Indice del corpo più massiccio come riferimento primario
    idx_prim = int(np.argmax(masse))
    corpi_sec = [i for i in range(N) if i != idx_prim]
    colori = plt.cm.tab10(np.linspace(0, 1, N))

    # --- FIGURA 1: Traiettorie 3D e 2D con Inset Sistema Interno ---
    fig = plt.figure(figsize=(14, 6))
    ax3d = fig.add_subplot(1, 2, 1, projection="3d")
    ax2d = fig.add_subplot(1, 2, 2)

    for i in range(N):
        ax3d.plot(pos_cm[:, i, 0], pos_cm[:, i, 1], pos_cm[:, i, 2], color=colori[i], label=nomi[i])
        ax3d.scatter(*pos_cm[-1, i], color=colori[i], s=35 if i == idx_prim else 18)

        ax2d.plot(pos_cm[:, i, 0], pos_cm[:, i, 1], color=colori[i], label=nomi[i])
        ax2d.scatter(pos_cm[-1, i, 0], pos_cm[-1, i, 1], color=colori[i], s=40 if i == idx_prim else 18)

    ax3d.set_title("Sistema 1 (8 corpi) — Traiettorie 3D Baricentriche")
    ax3d.set_xlabel(f"X [{sim['unita_spazio']}]")
    ax3d.set_ylabel(f"Y [{sim['unita_spazio']}]")
    ax3d.set_zlabel(f"Z [{sim['unita_spazio']}]")

    ax2d.set_title("Proiezione Piano Orbitale XY (con Zoom Interno)")
    ax2d.set_xlabel(f"X [{sim['unita_spazio']}]")
    ax2d.set_ylabel(f"Y [{sim['unita_spazio']}]")
    ax2d.set_aspect("equal", adjustable="datalim")
    ax2d.legend(loc="upper right", fontsize=8, ncol=2)

    # Inset sul 25% più interno delle orbite
    raggi_medi = [np.median(np.linalg.norm(pos_cm[:, i] - pos_cm[:, idx_prim], axis=-1)) for i in corpi_sec]
    r_zoom = 1.35 * np.percentile(raggi_medi, 50)
    ax_ins = inset_axes(ax2d, width="36%", height="36%", loc="lower left", borderpad=2.0)
    for i in range(N):
        ax_ins.plot(pos_cm[:, i, 0], pos_cm[:, i, 1], color=colori[i], lw=1.1)
        ax_ins.scatter(pos_cm[-1, i, 0], pos_cm[-1, i, 1], color=colori[i], s=14)
    ax_ins.set_xlim(-r_zoom, r_zoom)
    ax_ins.set_ylim(-r_zoom, r_zoom)
    ax_ins.set_aspect("equal")
    ax_ins.set_title("Orbite Interne", fontsize=8)
    ax_ins.tick_params(labelsize=7)

    fig.tight_layout()
    fig.savefig(out_path / "s1_01_traiettorie_3d_2d.png")
    plt.close(fig)

    # --- FIGURA 2: Evoluzione Secolare Elementi Osculatori (a, e, i) ---
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    osc_dict = {}
    for i in corpi_sec:
        mu = G * (masse[idx_prim] + masse[i])
        osc = elementi_osculatori(pos_cm[:, i] - pos_cm[:, idx_prim], vel_cm[:, i] - vel_cm[:, idx_prim], mu)
        osc_dict[i] = osc

        da_rel = (osc["a"] - osc["a"][0]) / abs(osc["a"][0])
        axes[0].plot(t, da_rel, color=colori[i], label=nomi[i])
        axes[1].plot(t, osc["e"], color=colori[i], label=nomi[i])
        axes[2].plot(t, osc["inc"], color=colori[i], label=nomi[i])

    axes[0].set_ylabel(r"$\Delta a(t) / a_0$")
    axes[0].set_title("Sistema 1 — Evoluzione Secolare degli Elementi Osculatori")
    axes[0].legend(loc="upper right", ncol=4, fontsize=8)
    axes[1].set_ylabel("Eccentricità $e(t)$")
    axes[2].set_ylabel("Inclinazione $i(t)$ [deg]")
    axes[2].set_xlabel(f"Tempo [{sim['unita_tempo']}]")

    fig.tight_layout()
    fig.savefig(out_path / "s1_02_elementi_osculatori.png")
    plt.close(fig)

    # --- FIGURA 3: Matrice Distanze Minime & Escursione Radiale ---
    dist_min_mat = np.zeros((N, N))
    for i in range(N):
        for j in range(i + 1, N):
            d_ij = np.linalg.norm(pos_cm[:, i] - pos_cm[:, j], axis=-1)
            dist_min_mat[i, j] = dist_min_mat[j, i] = np.min(d_ij)

    fig, (ax_mat, ax_rad) = plt.subplots(1, 2, figsize=(13, 5.5))
    im = ax_mat.imshow(np.where(dist_min_mat > 0, np.log10(dist_min_mat), np.nan), cmap="viridis")
    ax_mat.set_xticks(range(N))
    ax_mat.set_yticks(range(N))
    ax_mat.set_xticklabels(nomi, rotation=45, ha="right", fontsize=8)
    ax_mat.set_yticklabels(nomi, fontsize=8)
    ax_mat.set_title(r"$\log_{10}(d_{\min})$ tra Coppie di Corpi")
    cbar = fig.colorbar(im, ax=ax_mat, fraction=0.046, pad=0.04)
    cbar.set_label(f"log10(d_min [{sim['unita_spazio']}])")

    y_pos = np.arange(len(corpi_sec))
    r_min = [np.min(osc_dict[i]["r"]) for i in corpi_sec]
    r_med = [np.median(osc_dict[i]["r"]) for i in corpi_sec]
    r_max = [np.max(osc_dict[i]["r"]) for i in corpi_sec]
    ax_rad.hlines(y_pos, r_min, r_max, color="steelblue", lw=4, label="Escursione [min, max]")
    ax_rad.scatter(r_med, y_pos, color="crimson", zorder=3, label="Distanza mediana")
    ax_rad.set_yticks(y_pos)
    ax_rad.set_yticklabels([nomi[i] for i in corpi_sec])
    ax_rad.set_xscale("log")
    ax_rad.set_xlabel(f"Distanza da {nomi[idx_prim]} [{sim['unita_spazio']}] (scala log)")
    ax_rad.set_title("Separazione Orbitale e Gerarchia Radiale")
    ax_rad.legend()

    fig.tight_layout()
    fig.savefig(out_path / "s1_03_stabilita_distanze.png")
    plt.close(fig)

    # --- FIGURA 4: Diagnostica di Conservazione ---
    diag = diagnostica_conservazione(pos_cm, vel_cm, masse, G)
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    axes[0].plot(t, np.abs(diag["err_E"]) + 1e-16, color="navy")
    axes[0].set_yscale("log")
    axes[0].set_ylabel(r"$|\Delta E / E_0|$")
    axes[0].set_title("Sistema 1 — Verifica Integratore: Conservazione Integrali Primi")

    axes[1].plot(t, diag["err_L"] + 1e-16, color="darkgreen")
    axes[1].set_yscale("log")
    axes[1].set_ylabel(r"$||\Delta \mathbf{L}|| / ||\mathbf{L}_0||$")

    deriva_cm = np.linalg.norm(r_cm - r_cm[0], axis=-1)
    axes[2].plot(t, deriva_cm, color="darkorange")
    axes[2].set_ylabel(r"$||\mathbf{r}_{CM}(t) - \mathbf{r}_{CM}(0)||$")
    axes[2].set_xlabel(f"Tempo [{sim['unita_tempo']}]")

    fig.tight_layout()
    fig.savefig(out_path / "s1_04_conservazione.png")
    plt.close(fig)
    print(f"[OK] Grafici Sistema 1 salvati in: {out_path.resolve()}")


if __name__ == "__main__":
    # Aggiorna il nome file se il tuo primo .npz ha un nome diverso
    esegui_analisi_sistema_1("simulazioni/51_pegasi.npz")