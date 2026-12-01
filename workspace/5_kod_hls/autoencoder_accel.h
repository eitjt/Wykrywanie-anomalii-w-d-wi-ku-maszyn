/**
 * @file autoencoder_accel.h
 * @brief Configurable hardware accelerator interface for MLPerf Tiny Autoencoder.
 */

#ifndef AUTOENCODER_ACCEL_H
#define AUTOENCODER_ACCEL_H

#include <stdint.h>

#define INPUT_SIZE 640
#define ZYNQ_7020_BRAM_BYTES (140 * 4608) /* 630 KB */

/* Maksymalny współczynnik P dla statycznych pragm w Vitis HLS */
#define MAX_HLS_UNROLL_P 8

/**
 * @brief Konfiguracja wariantu architektonicznego dla eksploracji przestrzeni projektowej (DSE).
 */
typedef struct {
    const char *variant_name; /**< Nazwa wariantu do raportu CSV */
    int p_macs;               /**< Liczba równoległych jednostek MAC (1, 4, 8) */
    int enable_dataflow;      /**< 0 = wykonanie sekwencyjne, 1 = blok na warstwę (Dataflow) */
    int enable_int4;          /**< 0 = wagi int8, 1 = kompresja int4 dla warstw środkowych L1-L8 */
} AccelConfig;

/**
 * @brief Metryki sprzętowe i wynik detekcji zwracane przez akcelerator.
 */
typedef struct {
    uint64_t total_cycles;      /**< Liczba taktów zegara na jedno wejście (640 liczb) */
    uint32_t bram_weight_bytes; /**< Pamięć BRAM zajęta przez wagi, biasy i mnożniki (Bajty) */
    uint32_t bram_buffer_bytes; /**< Pamięć BRAM/LUTRAM zajęta przez bufory międzywarstwowe (Bajty) */
    int32_t  mse;               /**< Wyliczony sprzętowo błąd średniokwadratowy MSE */
    uint8_t  is_anomaly;        /**< Sprzętowa decyzja komparatora: 1 = Anomalia, 0 = Norma */
} AccelMetrics;

/**
 * @brief Główna funkcja akceleratora przetwarzająca jedną ramkę wejściową.
 */
void autoencoder_accel(
    const int8_t input_vec[INPUT_SIZE],
    int8_t output_vec[INPUT_SIZE],
    int32_t threshold,
    const AccelConfig *cfg,
    AccelMetrics *metrics
);

#endif /* AUTOENCODER_ACCEL_H */