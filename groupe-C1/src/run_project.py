from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

from benchmarks import get_benchmarks
from landscape import analyze_problem
from algorithms import ALGO_REGISTRY


def generate_visualizations(df_land: pd.DataFrame, df_ranks: pd.DataFrame, out_dir: Path) -> None:
    """Génère les 3 figures principales pour le rapport."""
    out_dir.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(12, 5))
    x = np.linspace(-5.12, 5.12, 100)
    y = np.linspace(-5.12, 5.12, 100)
    X, Y = np.meshgrid(x, y)

    ax1 = fig.add_subplot(121, projection="3d")
    Z_sphere = X**2 + Y**2
    ax1.plot_surface(X, Y, Z_sphere, cmap="viridis", alpha=0.85)
    ax1.set_title("Sphère (Lisse, r1 élevé)")

    ax2 = fig.add_subplot(122, projection="3d")
    Z_rast = 20.0 + (X**2 - 10.0 * np.cos(2.0 * np.pi * X)) + (Y**2 - 10.0 * np.cos(2.0 * np.pi * Y))
    ax2.plot_surface(X, Y, Z_rast, cmap="plasma", alpha=0.85)
    ax2.set_title("Rastrigin (Multimodale / rugueuse)")

    plt.tight_layout()
    plt.savefig(out_dir / "fig1_landscapes_3d.png", dpi=200)
    plt.close(fig)

    n_algos = len(df_ranks.columns)
    fig, ax = plt.subplots(figsize=(9, 5))
    im = ax.imshow(df_ranks.values, cmap="RdYlGn_r", aspect="auto", vmin=1, vmax=n_algos)
    fig.colorbar(im, ax=ax, label=f"Rang médian (1 = Meilleur, {n_algos} = Pire)")
    ax.set_xticks(range(n_algos))
    ax.set_xticklabels(df_ranks.columns, rotation=25, ha="right")
    ax.set_yticks(range(len(df_ranks.index)))
    ax.set_yticklabels(df_ranks.index)

    for i in range(len(df_ranks.index)):
        for j in range(n_algos):
            ax.text(
                j,
                i,
                f"{df_ranks.values[i, j]:.1f}",
                ha="center",
                va="center",
                color="black",
                fontweight="bold",
            )

    ax.set_title("Classement relatif des algorithmes par problème")
    plt.tight_layout()
    plt.savefig(out_dir / "fig2_algo_ranks.png", dpi=200)
    plt.close(fig)

    merged = df_land.set_index("Problem").join(df_ranks)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(merged["Dispersion"], merged["GeneticAlgorithm"], s=100, color="royalblue")
    for prob_name, row in merged.iterrows():
        ax.annotate(
            prob_name,
            (row["Dispersion"], row["GeneticAlgorithm"]),
            xytext=(5, 5),
            textcoords="offset points",
        )
    ax.set_xlabel("Dispersion des meilleurs optima")
    ax.set_ylabel("Rang médian de GeneticAlgorithm (1 = 1er)")
    ax.set_title("Dispersion du paysage vs rang de GeneticAlgorithm")
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(out_dir / "fig3_prediction_scatter.png", dpi=200)
    plt.close(fig)


def main(n_runs: int = 25, max_evals: int = 5000, out_dir: Path = Path("outputs")) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    problems = get_benchmarks(dim_cont=10, max_evals=max_evals)

    print("1. Calcul des indicateurs de paysage...")
    land_rows = [analyze_problem(p, seed=42) for p in problems]
    df_land = pd.DataFrame(land_rows)
    df_land.to_csv(out_dir / "results_landscapes.csv", index=False)
    print(df_land.to_string(index=False))

    print(f"\n2. Lancement du benchmark ({n_runs} runs, budget = {max_evals} évals)...")
    perf_records = []
    for p in problems:
        row = {"Problem": p.name}
        for algo_name, algo_fn in ALGO_REGISTRY.items():
            scores = []
            for run in range(n_runs):
                p.reset()
                best = algo_fn(p, seed=100 + run)
                scores.append(best)
            row[algo_name] = float(np.median(scores))
        perf_records.append(row)

    df_perf = pd.DataFrame(perf_records).set_index("Problem")
    df_perf.to_csv(out_dir / "results_medians.csv")

    df_ranks = df_perf.rank(axis=1, method="average")
    df_ranks.to_csv(out_dir / "results_ranks.csv")

    print("\n--- RANGS MÉDIANS (1 = Gagnant) ---")
    print(df_ranks.round(2))

    print("\n3. Corrélations de Spearman (Indicateur <-> Rang) :")
    merged = df_land.set_index("Problem").join(df_ranks)
    metrics = ["r1", "Dispersion", "InfoContent", "Neutrality"]
    corr_matrix = pd.DataFrame(index=metrics, columns=list(ALGO_REGISTRY.keys()), dtype=float)
    pvals_matrix = pd.DataFrame(index=metrics, columns=list(ALGO_REGISTRY.keys()), dtype=float)

    for m in metrics:
        for a in ALGO_REGISTRY.keys():
            rho, pval = spearmanr(merged[m], merged[a])
            corr_matrix.loc[m, a] = round(float(rho), 3)
            pvals_matrix.loc[m, a] = round(float(pval), 4)

    corr_matrix.to_csv(out_dir / "results_correlations.csv")
    pvals_matrix.to_csv(out_dir / "results_correlations_pvalues.csv")
    print(corr_matrix)

    print("\n4. Génération des figures PNG...")
    generate_visualizations(df_land, df_ranks, out_dir)
    print(f"Terminé ! Fichiers générés dans '{out_dir}/'.")


if __name__ == "__main__":
    main()