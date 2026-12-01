/**
 * @file autoencoder_accel.c
 * @brief Syntezowalna implementacja w języku C skwantyzowanego autoenkodera (10 warstw)
 *        dla układu FPGA Zynq-7020 wraz z profilowaniem DSE (Design-Space Exploration).
 *
 * Architektura sieci (MLPerf Tiny Anomaly Detection):
 *   Wejście (640) -> [Enkoder: 128 -> 128 -> 128 -> 128 -> 8 (bottleneck)]
 *                 -> [Dekoder: 128 -> 128 -> 128 -> 128 -> 640 (wyjście)]
 *                 -> [Moduł błędu MSE i komparator progu w logice FPGA]
 */

#include "autoencoder_accel.h"
#include "weights_model.h"  /* Wygenerowane z TFLite: wagi int8, biasy int32, mnożniki M0 i przesunięcia SHIFT */

/**
 * @brief Rozpakowanie wagi 4-bitowej (int4) z 8-bitowego bajtu w pamięci BRAM (Ulepszenie 3).
 *
 * W fizycznej pamięci BRAM dwie wagi 4-bitowe pakuje się w jeden bajt (oszczędność 50% pamięci).
 * W symulacji programowej symulujemy utratę precyzji 4-bitowej poprzez odrzucenie
 * 4 młodszych bitów (przesunięcie w prawo o 4, obcięcie do zakresu [-8, 7] i powrót na pozycję).
 */
static inline int8_t unpack_int4_weight(int8_t w8) {
    int8_t nibble = (int8_t)(w8 >> 4); /* Pobierz 4 starsze bity (ze znakiem) */
    if (nibble < -8) nibble = -8;      /* Saturacja dolna dla liczby 4-bitowej ze znakiem (U2) */
    if (nibble > 7)  nibble = 7;       /* Saturacja górna dla liczby 4-bitowej ze znakiem (U2) */
    return (int8_t)(nibble << 4);      /* Przywróć skalę oryginalnej wagi int8 (4 młodsze bity = 0) */
}

/**
 * @brief Sprzętowa realizacja pojedynczej warstwy w pełni połączonej (Fully Connected / Dense).
 *
 * Wykonuje operację: Y = Activation( Requantize( X * W^T + Bias_folded ) )
 * Całość działa wyłącznie na liczbach całkowitych (zero operacji zmiennoprzecinkowych float).
 *
 * @return Szacowana liczba taktów zegara potrzebna do obliczenia całej warstwy.
 */
static uint64_t dense_layer_hw(
    const int8_t *in_data,    /* Wektor wejściowy do warstwy (aktywacje z poprzedniej warstwy) */
    int8_t *out_data,         /* Wektor wyjściowy z warstwy (zapisywany do kolejnego bufora) */
    int in_dim,               /* Liczba wejść warstwy (np. 640 w L0, 128 w L1..L3, 8 w L5) */
    int out_dim,              /* Liczba neuronów wyjściowych warstwy (np. 128 w L0..L3, 8 w L4) */
    const int8_t *weights,    /* Spłaszczona macierz wag [out_dim x in_dim] w pamięci ROM/BRAM */
    const int32_t *bias,      /* Wektor biasów z wchłoniętym przesunięciem zero-point wejścia (-zp_in * sum(W)) */
    const int32_t *m0,        /* Stałoprzecinkowa mantysa mnożnika skali (format Q31) dla każdego neuronu */
    const int8_t *shift,      /* Liczba bitów przesunięcia w prawo dla rekwantyzacji każdego neuronu */
    int32_t zp_out,           /* Punkt zerowy (zero-point) wyjścia warstwy (odpowiednik 0.0 w int8) */
    int apply_relu,           /* 1 = aktywacja ReLU (warstwy L0..L8), 0 = warstwa liniowa (wyjście L9) */
    int use_int4,             /* 1 = rozpakuj wagi 4-bitowe, 0 = użyj pełnych wag 8-bitowych */
    int p_units               /* Współczynnik zrównoleglenia P (liczba równoległych mnożarek MAC: 1, 4 lub 8) */
) {
/* INLINE off: zabrania kompilatorowi HLS "wklejania" kodu funkcji w miejsce wywołania.
 * Dzięki temu każda z 10 warstw staje się osobnym modułem sprzętowym w potoku DATAFLOW. */
#pragma HLS INLINE off

    int o, i;
    /* W arytmetyce skwantyzowanej int8 wartość 0.0 odpowiada liczbie zp_out.
     * Zatem funkcja ReLU: max(0, x) sprowadza się do przycięcia wartości od dołu do zp_out.
     * Dla ostatniej warstwy (liniowej, brak ReLU) dolną granicą jest minimum typu int8 (-128). */
    int32_t min_val = apply_relu ? zp_out : -128;

/* ARRAY_PARTITION: Fizyczna pamięć BRAM w FPGA ma tylko 2 porty odczytu na takt zegara.
 * Gdybyśmy rozwinęli pętlę 8-krotnie (UNROLL=8) bez podziału pamięci, 8 mnożarek musiałoby
 * czekać w kolejce na odczyt danych. Cykliczny podział (cyclic) rozrzuca kolejne elementy
 * tablicy po P osobnych małych bankach pamięci, umożliwiając odczyt P danych w 1 takcie! */
#pragma HLS ARRAY_PARTITION variable=in_data cyclic factor=MAX_HLS_UNROLL_P dim=1
#pragma HLS ARRAY_PARTITION variable=weights cyclic factor=MAX_HLS_UNROLL_P dim=1

    /* PĘTLA ZEWNĘTRZNA: Iteruje po kolejnych neuronach wyjściowych warstwy (od 0 do out_dim - 1) */
    for (o = 0; o < out_dim; o++) {
        /* Inicjalizujemy 32-bitowy akumulator wartością biasu.
         * Uwaga: bias ma już w sobie zakodowaną korektę za zp_in (zrobiliśmy to w Pythonie),
         * dzięki czemu w pętli wewnętrznej nie musimy odejmować zp_in przy każdym mnożeniu! */
        int32_t acc = bias[o];

        /* PĘTLA WEWNĘTRZNA (MAC - Multiply-Accumulate): Iloczyn skalarny wejścia i wag neuronu */
        for (i = 0; i < in_dim; i++) {
/* PIPELINE II=1: Nakazuje uruchamianie kolejnej iteracji pętli w każdym pojedynczym takcie zegara
 * (Initiation Interval = 1), tworząc linię produkcyjną wewnątrz jednostki MAC. */
#pragma HLS PIPELINE II=1
/* UNROLL: Powiela sprzętowe bloki mnożąco-dodające (DSP48E1) w układzie FPGA (Ulepszenie 1),
 * dzięki czemu P sąsiednich mnożeń wykonuje się równocześnie w tym samym takcie zegara. */
#pragma HLS UNROLL factor=MAX_HLS_UNROLL_P

            int8_t w = weights[o * in_dim + i];
            if (use_int4) {
                w = unpack_int4_weight(w);
            }
            /* Mnożenie dwóch liczb 8-bitowych (int8 * int8) i dodanie wyniku do 32-bitowego akumulatora.
             * Akumulator 32-bitowy gwarantuje brak przepełnienia nawet przy sumowaniu 640 elementów. */
            acc += (int32_t)in_data[i] * (int32_t)w;
        }

        /* --- ETAP REKWANTYZACJI STAŁOPRZECINKOWEJ (Q31) ---
         * Musimy przeskalować 32-bitowy wynik akumulatora z powrotem do skali 8-bitowej wyjścia:
         * wzór matematyczny: round( acc * (s_in * s_w / s_out) ) + zp_out
         * Zamiast kosztownego dzielenia zmiennoprzecinkowego mnożymy w rejestrze 64-bitowym
         * przez stałą całkowitą M0 (mantysa w formacie Q31) i przesuwamy bitowo w prawo o SHIFT. */
        int64_t prod = (int64_t)acc * (int64_t)m0[o];
        int64_t rounding = (shift[o] > 0) ? ((int64_t)1 << (shift[o] - 1)) : 0; /* Dodanie 0.5 przed obcięciem bitów */
        int32_t scaled = (int32_t)((prod + rounding) >> shift[o]) + zp_out;

        /* --- AKTYWACJA ReLU I SATURACJA DO ZAKRESU INT8 ---
         * Przycinamy wynik, aby na pewno zmieścił się w jednym bajcie (int8_t) */
        if (scaled < min_val) {
            scaled = min_val;
        } else if (scaled > 127) {
            scaled = 127;
        }

        /* Zapisujemy gotowe, 8-bitowe wyjście neuronu do bufora wyjściowego */
        out_data[o] = (int8_t)scaled;
    }

    /* --- ANALITYCZNY MODEL CZASU WYKONANIA WARSTWY (DLA PROFILOWANIA DSE) ---
     * Liczba taktów na jeden neuron = ceil(in_dim / P) taktów MAC + 2 takty narzutu na rekwantyzację i zapis.
     * Cała warstwa wykonuje to dla każdego z out_dim neuronów. */
    uint64_t mac_cycles_per_neuron = (uint64_t)((in_dim + p_units - 1) / p_units);
    return (uint64_t)out_dim * (mac_cycles_per_neuron + 2);
}

/**
 * @brief Główna funkcja najwyższego poziomu (Top-Level IP Core) syntezowana do sprzętu w Vitis HLS.
 *
 * Łączy 10 warstw sieci neuronowej w potok przetwarzania, oblicza błąd rekonstrukcji (MSE)
 * bezpośrednio w układzie FPGA i wystawia decyzję alarmową.
 */
void autoencoder_accel(
    const int8_t input_vec[INPUT_SIZE], /* Wejściowy wektor cech dźwięku (640 liczb int8: 5 ramek x 128 pasm Mel) */
    int8_t output_vec[INPUT_SIZE],      /* Zrekonstruowany przez autoenkoder wektor wyjściowy (640 liczb int8) */
    int32_t threshold,                  /* Sprzętowy próg detekcji anomalii (wyznaczony na zbiorze uczącym) */
    const AccelConfig *cfg,             /* Parametry badanej konfiguracji (P, Dataflow, int4) */
    AccelMetrics *metrics               /* Struktura wyjściowa z raportem taktów, BRAM, MSE i alarmem */
) {
/* DATAFLOW (Ulepszenie 2 - Blok na warstwę):
 * Kluczowa dyrektywa architektoniczna. Zamiast uruchamiać warstwy L0 -> L1 -> ... -> L9 po kolei,
 * Vitis HLS tworzy 10 niezależnych bloków sprzętowych połączonych kanałami FIFO (buf_0..buf_8).
 * Gdy warstwa L1 liczy ramkę nr N, warstwa L0 w tym samym czasie pobiera i liczy już ramkę nr N+1.
 * Przepustowość całego akceleratora przestaje być sumą warstw, a zależy tylko od najwolniejszej z nich (L0)! */
#pragma HLS DATAFLOW

    /* Wewnętrzne bufory międzywarstwowe (w Vitis HLS syntezowane jako kanały FIFO lub pamięci ping-pong) */
    int8_t buf_0[128], buf_1[128], buf_2[128], buf_3[128], buf_4[8]; /* buf_4 to wąskie gardło (8 neuronów) */
    int8_t buf_5[128], buf_6[128], buf_7[128], buf_8[128];

    uint64_t layer_cycles[10];
    int p = cfg->p_macs;
    int int4_mid = cfg->enable_int4;

    /* =========================================================================
     * 1. ENKODER (Kompresja wektora 640 cech do 8-elementowej reprezentacji ukrytej)
     * Warstwa wejściowa L0 zawsze zostaje w pełnym int8 (argument 0), aby nie tracić
     * informacji już na samym wejściu do sieci.
     * ========================================================================= */
    layer_cycles[0] = dense_layer_hw(input_vec, buf_0, L0_IN_DIM, L0_OUT_DIM, &L0_WEIGHTS[0][0], L0_BIAS, L0_M0, L0_SHIFT, L0_ZP_OUT, L0_RELU, 0,        p);
    layer_cycles[1] = dense_layer_hw(buf_0,     buf_1, L1_IN_DIM, L1_OUT_DIM, &L1_WEIGHTS[0][0], L1_BIAS, L1_M0, L1_SHIFT, L1_ZP_OUT, L1_RELU, int4_mid, p);
    layer_cycles[2] = dense_layer_hw(buf_1,     buf_2, L2_IN_DIM, L2_OUT_DIM, &L2_WEIGHTS[0][0], L2_BIAS, L2_M0, L2_SHIFT, L2_ZP_OUT, L2_RELU, int4_mid, p);
    layer_cycles[3] = dense_layer_hw(buf_2,     buf_3, L3_IN_DIM, L3_OUT_DIM, &L3_WEIGHTS[0][0], L3_BIAS, L3_M0, L3_SHIFT, L3_ZP_OUT, L3_RELU, int4_mid, p);
    layer_cycles[4] = dense_layer_hw(buf_3,     buf_4, L4_IN_DIM, L4_OUT_DIM, &L4_WEIGHTS[0][0], L4_BIAS, L4_M0, L4_SHIFT, L4_ZP_OUT, L4_RELU, int4_mid, p);

    /* =========================================================================
     * 2. DEKODER (Rekonstrukcja oryginalnych 640 cech z 8 liczb z warstwy L4)
     * Warstwa wyjściowa L9 zawsze zostaje w pełnym int8 (argument 0) i bez ReLU,
     * aby precyzyjnie odtworzyć pełny zakres dynamiki sygnału wejściowego.
     * ========================================================================= */
    layer_cycles[5] = dense_layer_hw(buf_4,     buf_5,      L5_IN_DIM, L5_OUT_DIM, &L5_WEIGHTS[0][0], L5_BIAS, L5_M0, L5_SHIFT, L5_ZP_OUT, L5_RELU, int4_mid, p);
    layer_cycles[6] = dense_layer_hw(buf_5,     buf_6,      L6_IN_DIM, L6_OUT_DIM, &L6_WEIGHTS[0][0], L6_BIAS, L6_M0, L6_SHIFT, L6_ZP_OUT, L6_RELU, int4_mid, p);
    layer_cycles[7] = dense_layer_hw(buf_6,     buf_7,      L7_IN_DIM, L7_OUT_DIM, &L7_WEIGHTS[0][0], L7_BIAS, L7_M0, L7_SHIFT, L7_ZP_OUT, L7_RELU, int4_mid, p);
    layer_cycles[8] = dense_layer_hw(buf_7,     buf_8,      L8_IN_DIM, L8_OUT_DIM, &L8_WEIGHTS[0][0], L8_BIAS, L8_M0, L8_SHIFT, L8_ZP_OUT, L8_RELU, int4_mid, p);
    layer_cycles[9] = dense_layer_hw(buf_8,     output_vec, L9_IN_DIM, L9_OUT_DIM, &L9_WEIGHTS[0][0], L9_BIAS, L9_M0, L9_SHIFT, L9_ZP_OUT, L9_RELU, 0,        p);

    /* =========================================================================
     * 3. SPRZĘTOWY MODUŁ BŁĘDU MSE I KOMPARATOR PROGU (Ulepszenie 4)
     * Zamiast odsyłać 640 liczb z powrotem do procesora ARM, układ FPGA sam liczy
     * błąd średniokwadratowy między wejściem a rekonstrukcją i wystawia flagę alarmu.
     * Zasada działania: sieć była uczona wyłącznie na sprawnych maszynach, więc dla
     * anomalii nie potrafi dobrze odtworzyć dźwięku -> błąd MSE gwałtownie rośnie.
     * ========================================================================= */
    int64_t sq_err_sum = 0; /* 64-bitowy akumulator sumy kwadratów różnic */
    int k;
    for (k = 0; k < INPUT_SIZE; k++) {
#pragma HLS PIPELINE II=1  /* Obliczanie 1 elementu błędu w każdym takcie zegara (640 taktów łącznie) */
        int32_t diff = (int32_t)input_vec[k] - (int32_t)output_vec[k];
        sq_err_sum += (int64_t)diff * (int64_t)diff;
    }
    int32_t mse = (int32_t)(sq_err_sum / INPUT_SIZE); /* Średni błąd kwadratowy (MSE) dla całej ramki */
    uint8_t is_anomaly = (mse > threshold) ? 1 : 0;   /* Sprzętowy komparator progu (1 = Usterka, 0 = Norma) */

    /* =========================================================================
     * 4. ESTYMACJA ZASOBÓW SPRZĘTOWYCH I CZASU WYKONANIA (PROFILOWANIE DSE)
     * Ten blok służy wyłącznie podczas symulacji C do zbierania metryk do CSV
     * (w syntezie sprzętowej pomijany, gdyż wskaźnik metrics jest używany w testbenchu).
     * ========================================================================= */
    if (metrics != 0) {
        uint64_t total_cycles = 0;
        int l;

        if (cfg->enable_dataflow) {
            /* W trybie potokowym (DATAFLOW) wszystkie warstwy pracują równolegle.
             * Odstęp między kolejnymi ramkami (Initiation Interval całego akceleratora)
             * wyznacza najwolniejszy etap potoku (warstwa L0: 640x128) + 640 taktów modułu MSE. */
            uint64_t max_stage = 0;
            for (l = 0; l < 10; l++) {
                if (layer_cycles[l] > max_stage) max_stage = layer_cycles[l];
            }
            total_cycles = max_stage + INPUT_SIZE;
        } else {
            /* W trybie sekwencyjnym warstwy czekają na siebie kolejno jedna po drugiej,
             * więc całkowity czas to suma taktów wszystkich 10 warstw + modułu MSE. */
            for (l = 0; l < 10; l++) {
                total_cycles += layer_cycles[l];
            }
            total_cycles += INPUT_SIZE;
        }

        /* Obliczenie zapotrzebowania na pamięć BRAM układu Zynq-7020 (w bajtach):
         * - outer_weights: warstwy L0 (128x640) i L9 (640x128) = 163 840 B (zawsze int8)
         * - mid_weights:   6 warstw (128x128) + 2 warstwy (8x128) = 100 352 B (w int8)
         * - bias_m0_bytes: dla każdego neuronu w sieci (1416 neuronów) przechowujemy:
         *                  bias (4 B) + mnożnik M0 (4 B) + przesunięcie SHIFT (1 B) = 9 B */
        uint32_t outer_weights = (L0_OUT_DIM * L0_IN_DIM) + (L9_OUT_DIM * L9_IN_DIM);
        uint32_t mid_weights   = 6 * (128 * 128) + 2 * (8 * 128);
        uint32_t bias_m0_bytes = (6 * 128 + 8 + 640) * (4 + 4 + 1);

        if (cfg->enable_int4) {
            mid_weights /= 2; /* Pakowanie dwóch wag int4 w 1 bajt redukuje pamięć warstw L1-L8 o połowę */
        }

        metrics->total_cycles      = total_cycles;
        metrics->bram_weight_bytes = outer_weights + mid_weights + bias_m0_bytes;
        /* Bufory pośrednie:
         * - DATAFLOW wymaga osobnych kanałów między wszystkimi warstwami (7x128 + 8 + 2x640 = 2184 B)
         * - Tryb sekwencyjny współdzieli tylko dwa bufory ping-pong (2x128 + 2x640 = 1536 B) */
        metrics->bram_buffer_bytes = cfg->enable_dataflow ? (7 * 128 + 8 + 2 * 640) : (2 * 128 + 2 * 640);
        metrics->mse               = mse;
        metrics->is_anomaly        = is_anomaly;
    }
}