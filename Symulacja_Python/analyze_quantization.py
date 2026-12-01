import os
import yaml
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn import metrics
from tqdm import tqdm
import tensorflow.keras as keras

import common as com
from numpy_inference import extract_folded_layers, forward_accelerator, calc_bram_stats


def main():
    os.makedirs("result", exist_ok=True)
    with open("baseline.yaml", "r") as f:
        param = yaml.safe_load(f)

    max_fpr = param.get("max_fpr", 0.1)
    target_dir = os.path.join("dev_data", "ToyCar")
    model_path = os.path.join("model", "model_ToyCar.hdf5")

    print("Wczytywanie modelu i zwijanie warstw BatchNormalization...")
    model = keras.models.load_model(model_path, compile=False)
    folded_layers = extract_folded_layers(model)

    # 1. Jednorazowa ekstrakcja cech audio dla wszystkich ID maszyny (01..04)
    machine_ids = com.get_machine_id_list_for_test(target_dir)
    cached_dataset = {}
    print(f"Ekstrakcja cech log-mel dla ID: {machine_ids} (jednorazowo)...")
    for id_str in machine_ids:
        test_files, y_true = com.test_file_list_generator(target_dir, id_str, True)
        features_list = []
        for fp in tqdm(test_files, desc=f"ToyCar {id_str}", leave=False):
            data = com.file_to_vector_array(
                fp,
                n_mels=param["feature"]["n_mels"],
                frames=param["feature"]["frames"],
                n_fft=param["feature"]["n_fft"],
                hop_length=param["feature"]["hop_length"],
                power=param["feature"]["power"],
            )
            features_list.append(data)
        cached_dataset[id_str] = (np.array(y_true), features_list)

    # 2. Definicja wariantów precyzji wag
    variants = [
        ("float32 (baseline)",      [32] * 10,                        "#1f77b4", "-",  3.0),
        ("int8 (cała sieć)",         [8] * 10,                         "#2ca02c", "--", 2.8),
        ("int8 + int4 (środek)",     [8, 4, 4, 4, 4, 4, 4, 4, 4, 8],   "#ff7f0e", "-.", 2.6),
        ("int4 (cała sieć)",         [4] * 10,                         "#d62728", ":",  2.6),
    ]

    results = {}
    print("\n" + "=" * 78)
    print(f"{'Wariant precyzji':24s} | {'Rozmiar':9s} | {'BRAM Z-7020':11s} | {'Avg AUC':8s} | {'Avg pAUC':8s}")
    print("=" * 78)

    fpr_grid = np.linspace(0.0, 1.0, 1000)

    for name, bit_widths, color, linestyle, lw in variants:
        size_kb, bram_pct, _ = calc_bram_stats(folded_layers, bit_widths)
        aucs, paucs, interp_tprs = [], [], []
        all_y_true, all_scores = [], []

        for id_str in machine_ids:
            y_true, features_list = cached_dataset[id_str]
            y_scores = np.zeros(len(features_list), dtype=np.float32)

            for idx, data in enumerate(features_list):
                _, frame_errors, _ = forward_accelerator(data, folded_layers, bit_widths=bit_widths)
                y_scores[idx] = np.mean(frame_errors)

            auc = metrics.roc_auc_score(y_true, y_scores)
            pauc = metrics.roc_auc_score(y_true, y_scores, max_fpr=max_fpr)
            aucs.append(auc)
            paucs.append(pauc)

            fpr, tpr, _ = metrics.roc_curve(y_true, y_scores)
            tpr_i = np.interp(fpr_grid, fpr, tpr)
            tpr_i[0] = 0.0
            interp_tprs.append(tpr_i)

            all_y_true.append(y_true)
            all_scores.append(y_scores)

        mean_auc = float(np.mean(aucs))
        mean_pauc = float(np.mean(paucs))
        mean_tpr = np.mean(interp_tprs, axis=0)
        mean_tpr[-1] = 1.0

        results[name] = {
            "bit_widths": bit_widths,
            "color": color,
            "linestyle": linestyle,
            "lw": lw,
            "size_kb": size_kb,
            "bram_pct": bram_pct,
            "mean_auc": mean_auc,
            "mean_pauc": mean_pauc,
            "mean_tpr": mean_tpr,
            "y_true": np.concatenate(all_y_true),
            "scores": np.concatenate(all_scores),
        }

        print(f"{name:24s} | {size_kb:6.1f} KB | {bram_pct:9.1f} % | {mean_auc:8.4f} | {mean_pauc:8.4f}")

    print("=" * 78)

    # =========================================================================
    # WYKRES 1: Krzywe ROC dopasowane do slajdu A4 poziomego (11.69 x 6.0 cala)
    # =========================================================================
    fig, ax = plt.subplots(figsize=(11.69, 6.0), dpi=300)

    for name, res in results.items():
        lbl = f"{name}  —  AUC: {res['mean_auc']:.4f} | pAUC: {res['mean_pauc']:.4f}"
        ax.plot(
            fpr_grid,
            res["mean_tpr"],
            label=lbl,
            color=res["color"],
            linestyle=res["linestyle"],
            linewidth=res["lw"],
        )

    ax.axvspan(0.0, max_fpr, color="#7f7f7f", alpha=0.10, label=f"Obszar pAUC (FPR ≤ {max_fpr})")
    ax.plot([0, 1], [0, 1], color="#444444", linestyle="--", linewidth=1.4, alpha=0.45, label="Klasyfikator losowy (AUC = 0.5000)")

    ax.set_title("Krzywe ROC dla różnych wariantów kwantyzacji wag (ToyCar, średnia ID 01–04)", fontsize=15, fontweight="bold", pad=14)
    ax.set_xlabel("False Positive Rate (FPR – odsetek fałszywych alarmów)", fontsize=13, labelpad=8)
    ax.set_ylabel("True Positive Rate (TPR – czułość detekcji)", fontsize=13, labelpad=8)

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.tick_params(axis="both", labelsize=11.5)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.legend(loc="lower right", fontsize=11.5, frameon=True, facecolor="white", framealpha=0.95, edgecolor="#cccccc")

    plt.tight_layout()
    plt.savefig("result/plot_1_roc_curves.png", dpi=300)
    plt.close()

    # =========================================================================
    # WYKRES 2: Analiza rozkładu błędu rekonstrukcji MSE (Normal vs Anomaly)
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=150)
    axes = axes.flatten()

    for ax, (name, res) in zip(axes, results.items()):
        y_t = res["y_true"]
        sc = res["scores"]
        norm_err = sc[y_t == 0]
        anom_err = sc[y_t == 1]

        x_max = np.percentile(sc, 97)
        bins = np.linspace(np.min(sc), x_max, 36)

        ax.hist(norm_err, bins=bins, density=True, alpha=0.55, color="#1f77b4", label=f"Normal (med={np.median(norm_err):.2f})")
        ax.hist(anom_err, bins=bins, density=True, alpha=0.55, color="#d62728", label=f"Anomaly (med={np.median(anom_err):.2f})")
        ax.axvline(np.median(norm_err), color="#1f77b4", linestyle="--", lw=1.5)
        ax.axvline(np.median(anom_err), color="#d62728", linestyle="--", lw=1.5)

        ax.set_title(f"{name} | AUC={res['mean_auc']:.4f}, pAUC={res['mean_pauc']:.4f}")
        ax.set_xlabel("Średni błąd rekonstrukcji MSE na nagranie")
        ax.set_ylabel("Gęstość prawdopodobieństwa")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="upper right", fontsize=8.5)

    plt.suptitle("Rozkład błędu rekonstrukcji MSE: próbki normalne vs anomalie", fontsize=13, y=1.01)
    plt.tight_layout()
    plt.savefig("result/plot_2_mse_distributions.png", bbox_inches="tight")
    plt.close()

    # =========================================================================
    # WYKRES 3: Kompresja kontra jakość (wykres punktowy bez łączenia wariantów)
    # =========================================================================
    fig, ax = plt.subplots(figsize=(11.69, 6.0), dpi=300)

    names = list(results.keys())
    sizes = [results[n]["size_kb"] for n in names]
    aucs_plot = [results[n]["mean_auc"] for n in names]
    paucs_plot = [results[n]["mean_pauc"] for n in names]

    # Pionowe łączniki par (AUC - pAUC) dla tego samego wariantu kwantyzacji
    ax.vlines(sizes, paucs_plot, aucs_plot, color="#888888", linestyle=":", linewidth=1.5, zorder=2)

    # Same punkty bez linii łączących pomiędzy wariantami
    ax.scatter(sizes, aucs_plot, marker="o", s=120, color="#1f77b4", edgecolors="white", linewidth=1.2, zorder=4, label="Average AUC")
    ax.scatter(sizes, paucs_plot, marker="D", s=105, color="#ff7f0e", edgecolors="white", linewidth=1.2, zorder=4, label="Average pAUC (FPR ≤ 0.1)")

    # Strefa pojemności BRAM układu Zynq Z-7020
    ax.axvspan(0.0, 630.0, color="#2ca02c", alpha=0.05, label="Mieści się w BRAM Zynq Z-7020 (≤ 630 KB)")
    ax.axvline(630.0, color="#d62728", linestyle="--", linewidth=2.0, zorder=3, label="Limit BRAM Zynq Z-7020 (630 KB)")

    # Dopasowane przesunięcia etykiet dla każdego z 4 wariantów (brak nakładania)
    label_offsets = {
        "float32 (baseline)":   ((0, 14),   "center"),
        "int8 (cała sieć)":      ((14, 8),   "left"),
        "int8 + int4 (środek)":  ((14, 2),   "left"),
        "int4 (cała sieć)":      ((0, 14),   "center"),
    }

    for i, n in enumerate(names):
        offset_xy, align = label_offsets.get(n, ((0, 12), "center"))
        short_lbl = f"{n}\n{sizes[i]:.1f} KB ({results[n]['bram_pct']:.0f}% BRAM) | AUC={aucs_plot[i]:.4f}"
        ax.annotate(
            short_lbl,
            (sizes[i], aucs_plot[i]),
            textcoords="offset points",
            xytext=offset_xy,
            ha=align,
            fontsize=9.5,
            fontweight="bold",
            color="#1a1a1a",
        )
        ax.annotate(
            f"pAUC={paucs_plot[i]:.4f}",
            (sizes[i], paucs_plot[i]),
            textcoords="offset points",
            xytext=(0, -17),
            ha="center",
            fontsize=9.0,
            color="#b35900",
        )

    ax.set_title("Kompresja wag kontra jakość detekcji anomalii (ToyCar, średnia ID 01–04)", fontsize=14.5, fontweight="bold", pad=14)
    ax.set_xlabel("Rozmiar wag, biasów i skal w pamięci [KB]", fontsize=12.5, labelpad=8)
    ax.set_ylabel("Wartość metryki (AUC / pAUC)", fontsize=12.5, labelpad=8)
    ax.set_ylim(0.50, 0.96)
    ax.set_xlim(0, 1180)
    ax.tick_params(axis="both", labelsize=11)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", fontsize=10.5, frameon=True, facecolor="white", framealpha=0.95, edgecolor="#cccccc")

    plt.tight_layout()
    plt.savefig("result/plot_3_compression_vs_quality.png", dpi=300)
    plt.close()

    print("\nZaktualizowano wykresy:")
    print("  1. result/plot_1_roc_curves.png")
    print("  2. result/plot_2_mse_distributions.png")
    print("  3. result/plot_3_compression_vs_quality.png (wykres punktowy, A4 poziomy)")


if __name__ == "__main__":
    main()
