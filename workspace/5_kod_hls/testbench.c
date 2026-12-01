/**
 * @file testbench.c
 * @brief Automated Design-Space Exploration testbench exporting results to CSV for Google Sheets.
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include "autoencoder_accel.h"
#include "test_data.h"

typedef struct {
    int max_diff;
    int32_t mean_mse;
    uint8_t alarm;
    uint64_t cycles_per_frame;
    uint32_t total_bram_bytes;
} SimResult;

static SimResult evaluate_recording(
    const int8_t input_frames[NUM_TEST_FRAMES][INPUT_SIZE],
    const int8_t golden_frames[NUM_TEST_FRAMES][INPUT_SIZE],
    int32_t threshold,
    const AccelConfig *cfg
) {
    int8_t hw_output[INPUT_SIZE];
    AccelMetrics metrics;
    SimResult res = {0, 0, 0, 0, 0};
    int64_t total_mse = 0;

    for (int f = 0; f < NUM_TEST_FRAMES; f++) {
        autoencoder_accel(input_frames[f], hw_output, threshold, cfg, &metrics);

        for (int i = 0; i < INPUT_SIZE; i++) {
            int diff = abs((int)hw_output[i] - (int)golden_frames[f][i]);
            if (diff > res.max_diff) {
                res.max_diff = diff;
            }
        }
        total_mse += metrics.mse;
    }

    res.mean_mse = (int32_t)(total_mse / NUM_TEST_FRAMES);
    res.alarm = (res.mean_mse > threshold) ? 1 : 0;
    res.cycles_per_frame = metrics.total_cycles;
    res.total_bram_bytes = metrics.bram_weight_bytes + metrics.bram_buffer_bytes;

    return res;
}

int main(void) {
    /* Definicja 5 wariantów badawczych do automatycznego przetestowania */
    AccelConfig variants[] = {
        {"Wariant 0 (Baseline: 1 MAC, Sekwencyjny, int8)",       1, 0, 0},
        {"Ulepszenie 1a (4 jednostki MAC, Sekwencyjny, int8)",   4, 0, 0},
        {"Ulepszenie 1b (8 jednostek MAC, Sekwencyjny, int8)",   8, 0, 0},
        {"Ulepszenie 2+4 (8 MAC, Dataflow, int8, Prog w FPGA)",  8, 1, 0},
        {"Ulepszenie 3 (8 MAC, Dataflow, int4 srodek, Prog)",    8, 1, 1}
    };
    int num_variants = sizeof(variants) / sizeof(variants[0]);

    const char *csv_filename = "wyniki_symulacji.csv";
    FILE *csv = fopen(csv_filename, "w");
    if (!csv) {
        perror("Nie mozna utworzyc pliku CSV");
        return 1;
    }

    /* Nagłówek pliku CSV (używamy średnika ';', który polskie Arkusze Google i Excel dzielą od razu na kolumny) */
    fprintf(csv, "Wariant;Jednostki_MAC_P;Tryb_Dataflow;Wagi_int4;Takty_na_wejscie;Czas_ms_100MHz;Przyspieszenie_Speedup;BRAM_KB;BRAM_Procent_Z7020;Miesci_sie_w_BRAM;Max_blad_vs_TFLite;Prog_MSE;Srednie_MSE_Norma;Decyzja_Norma;Srednie_MSE_Anomalia;Decyzja_Anomalia\n");

    uint64_t baseline_cycles = 0;

    printf("=== URUCHAMIANIE AUTOMATYCZNEJ SYMULACJI WSZYSTKICH WARIANTOW ===\n\n");

    for (int v = 0; v < num_variants; v++) {
        AccelConfig *cfg = &variants[v];
        printf("Testowanie: %s ...\n", cfg->variant_name);

        SimResult res_norm = evaluate_recording(TEST_INPUT_NORMAL,  GOLDEN_OUTPUT_NORMAL,  RECOMMENDED_THRESHOLD, cfg);
        SimResult res_anom = evaluate_recording(TEST_INPUT_ANOMALY, GOLDEN_OUTPUT_ANOMALY, RECOMMENDED_THRESHOLD, cfg);

        if (v == 0) {
            baseline_cycles = res_norm.cycles_per_frame;
        }

        double speedup      = (double)baseline_cycles / (double)res_norm.cycles_per_frame;
        double latency_ms   = (double)res_norm.cycles_per_frame / 100000.0; /* Zegar 100 MHz */
        double bram_kb      = (double)res_norm.total_bram_bytes / 1024.0;
        double bram_percent = (100.0 * (double)res_norm.total_bram_bytes) / (double)ZYNQ_7020_BRAM_BYTES;
        const char *fits    = (res_norm.total_bram_bytes <= ZYNQ_7020_BRAM_BYTES) ? "TAK" : "NIE";

        /* Zapis wiersza do pliku CSV */
        fprintf(csv, "%s;%d;%s;%s;%llu;%.3f;%.2fx;%.1f;%.1f%%;%s;%d;%d;%d;%s;%d;%s\n",
                cfg->variant_name,
                cfg->p_macs,
                cfg->enable_dataflow ? "TAK (Blok na warstwe)" : "NIE (Sekwencyjny)",
                cfg->enable_int4 ? "TAK (L1-L8 int4)" : "NIE (Pelne int8)",
                (unsigned long long)res_norm.cycles_per_frame,
                latency_ms,
                speedup,
                bram_kb,
                bram_percent,
                fits,
                res_norm.max_diff,
                RECOMMENDED_THRESHOLD,
                res_norm.mean_mse,
                res_norm.alarm ? "ANOMALIA (1)" : "NORMA (0)",
                res_anom.mean_mse,
                res_anom.alarm ? "ANOMALIA (1)" : "NORMA (0)"
        );
    }

    fclose(csv);
    printf("\n=== GOTOWE! Wyniki zapisano do pliku: %s ===\n", csv_filename);
    return 0;
}