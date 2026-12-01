import numpy as np
import tensorflow.keras as keras


def extract_folded_layers(model):
    """Wyciąga wagi z modelu Kerasa i zwija BatchNormalization w warstwę Dense."""
    folded_layers = []
    layers = model.layers
    i = 0
    while i < len(layers):
        layer = layers[i]
        if isinstance(layer, keras.layers.Dense):
            weights = layer.get_weights()
            W = weights[0].astype(np.float32)
            b = weights[1].astype(np.float32) if len(weights) > 1 else np.zeros(W.shape[1], dtype=np.float32)
            apply_relu = False

            if i + 1 < len(layers) and isinstance(layers[i + 1], keras.layers.BatchNormalization):
                bn = layers[i + 1]
                gamma, beta, moving_mean, moving_var = [w.astype(np.float32) for w in bn.get_weights()]
                scale = gamma / np.sqrt(moving_var + bn.epsilon)
                W = W * scale
                b = (b - moving_mean) * scale + beta
                i += 1

            if i + 1 < len(layers) and isinstance(layers[i + 1], keras.layers.Activation):
                apply_relu = True
                i += 1

            folded_layers.append((W, b, apply_relu))
        i += 1
    return folded_layers


def fake_quantize_symmetric(W, bits):
    """
    Kwantyzacja symetryczna per-channel dla dowolnej liczby bitów:
      - bits=8 -> zakres [-127, 127]
      - bits=4 -> zakres [-8, 7]
    """
    qmin = -(1 << (bits - 1))
    qmax = (1 << (bits - 1)) - 1
    max_val = np.max(np.abs(W), axis=0, keepdims=True)
    scale = np.where(max_val == 0.0, 1.0, max_val / float(qmax)).astype(np.float32)
    W_q = np.clip(np.round(W / scale), qmin, qmax)
    return (W_q * scale).astype(np.float32)


def forward_accelerator(x, folded_layers, bit_widths=None, threshold=None):
    """
    Model referencyjny akceleratora sprzętowego:
      - bit_widths: lista 10 wartości (np. 32, 8 lub 4) dla każdej warstwy Dense
      - oblicza rekonstrukcję, błąd MSE (błąd w układzie) oraz opcjonalnie decyzję wg progu.
    """
    out = x.astype(np.float32)
    for idx, (W, b, apply_relu) in enumerate(folded_layers):
        if bit_widths is not None and bit_widths[idx] < 32:
            W = fake_quantize_symmetric(W, bits=bit_widths[idx])
        out = out @ W + b
        if apply_relu:
            out = np.maximum(0.0, out)

    # Błąd rekonstrukcji liczony w układzie (MSE na ramkę wejściową 640 elementów)
    frame_errors = np.mean(np.square(x - out), axis=1)
    is_anomaly = (frame_errors > threshold) if threshold is not None else None
    return out, frame_errors, is_anomaly


def calc_bram_stats(folded_layers, bit_widths):
    """Zwraca rozmiar wag w KB oraz % zajętości BRAM układu Zynq Z-7020 (630 KB)."""
    total_bits = 0
    total_macs = 0
    for idx, (W, b, _) in enumerate(folded_layers):
        bits = bit_widths[idx] if bit_widths is not None else 32
        total_macs += W.size
        total_bits += W.size * bits + b.size * 32 + W.shape[1] * 32  # wagi + biasy + skale
    size_kb = total_bits / 8.0 / 1024.0
    bram_pct = (size_kb / 630.0) * 100.0
    return size_kb, bram_pct, total_macs


if __name__ == "__main__":
    model = keras.models.load_model("model/model_ToyCar.hdf5", compile=False)
    folded = extract_folded_layers(model)

    configs = {
        "fp32 (baseline)":       [32] * 10,
        "int8 (cała sieć)":      [8] * 10,
        "int8 + int4 (środek)":  [8, 4, 4, 4, 4, 4, 4, 4, 4, 8],
    }

    for name, bw in configs.items():
        kb, pct, macs = calc_bram_stats(folded, bw)
        print(f"{name:22s} | Wagi+skale: {kb:6.1f} KB ({pct:4.1f}% BRAM Z-7020) | MACs: {macs}")
