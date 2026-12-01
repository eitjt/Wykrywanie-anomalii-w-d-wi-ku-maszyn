import numpy as np
import librosa
import tensorflow as tf
from sklearn.metrics import roc_auc_score
import os


"""
Converts a single .wav audio file into a matrix of sliding-window log-mel feature vectors.
Each 10-second recording is transformed into ~309 vectors of 640 floating-point numbers.

@param file_path (str): Full path to the .wav audio file on disk.
@param config (dict): Audio preprocessing parameters loaded from baseline.yaml (n_mels, frames, n_fft, hop_length, power).
@return np.ndarray: 2D array of shape (N_vectors, 640) and type float32, ready for the neural network.
"""
def wav_to_vectors(file_path, config):
    # 1. Load raw audio waveform (y) and original sampling rate (sr = 16000 Hz)
    # sr=None prevents librosa from resampling the audio to 22050 Hz
    y, sr = librosa.load(file_path, sr=None, mono=False)

    # 2. Compute Mel-spectrogram (splits audio into overlapping windows and groups frequencies into 128 Mel bands)
    mel_spec = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_fft=config["n_fft"],
        hop_length=config["hop_length"],
        n_mels=config["n_mels"],
        power=config["power"]
    )

    # 3. Convert signal energy to logarithmic scale (decibels)
    # np.finfo(float).eps adds a tiny number (2.22e-16) to avoid log10(0) errors
    log_mel = 20.0 / config["power"] * np.log10(mel_spec + np.finfo(float).eps)

    # 4. Prepare dimensions for the sliding context window
    n_mels = config["n_mels"]           # 128 frequency bands per frame
    frames = config["frames"]           # 5 consecutive frames concatenated together
    n_vectors = log_mel.shape[1] - frames + 1  # Total number of sliding windows (313 - 5 + 1 = 309)
    dims = n_mels * frames              # Input vector size for the autoencoder (128 * 5 = 640)

    # Create an empty output matrix filled with zeros
    vectors = np.zeros((n_vectors, dims), dtype=np.float32)

    # 5. Slide the 5-frame window across the spectrogram and flatten each window into a 640-element row
    for t in range(frames):
        vectors[:, n_mels * t : n_mels * (t + 1)] = log_mel[:, t : t + n_vectors].T

    return vectors


"""
Evaluates a TFLite autoencoder model (float32 or int8) on the test dataset and computes the AUC score.
For each audio file, it calculates the average reconstruction error (MSE) across all sliding windows.

@param model_path (str): Path to the .tflite model file (ad01_fp32.tflite or ad01_int8.tflite).
@param wav_files (list[str]): Sorted list of paths to all test .wav files.
@param labels (np.ndarray): Ground truth labels for each file (0 = normal, 1 = anomaly).
@param config (dict): Audio preprocessing parameters loaded from baseline.yaml.
@param is_int8 (bool): Set to True for the quantized int8 model, False for the float32 model.
@return float: Area Under the ROC Curve (AUC) metric ranging from 0.0 to 1.0 (higher is better).
"""
def evaluate_tflite(model_path, wav_files, labels, config, is_int8=False):
    # 1. Load the TFLite model into memory and allocate tensor buffers
    interpreter = tf.lite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()

    # Get metadata (indices, shapes, quantization parameters) for input and output layers
    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]

    # Extract scale and zero_point needed to convert between float32 and int8 numbers
    in_scale, in_zp = input_details["quantization"]
    out_scale, out_zp = output_details["quantization"]

    # List to store one average anomaly score (MSE) per audio file
    y_scores = []
    total_files = len(wav_files)

    # 2. Loop through every audio recording in the test set
    for idx, file_path in enumerate(wav_files):
        # Print progress every 500 files so you know the script is running smoothly
        if (idx + 1) % 500 == 0 or (idx + 1) == total_files:
            print(f"  Processed {idx + 1}/{total_files} files...")

        # Convert the .wav file into ~309 vectors of length 640
        vectors = wav_to_vectors(file_path, config)
        window_errors = []

        # 3. Run neural network inference on each 640-element vector
        for vec in vectors:
            if is_int8:
                # Quantize float32 input vector into int8 range [-128, 127]
                vec_q = np.clip(np.round(vec / in_scale + in_zp), -128, 127).astype(np.int8)
                
                # Feed quantized vector into the model (np.newaxis adds batch dimension: (640,) -> (1, 640))
                interpreter.set_tensor(input_details["index"], vec_q[np.newaxis, :])
                interpreter.invoke()  # Execute the neural network
                
                # Read int8 output and dequantize it back to float32 to compare with the original input
                out_q = interpreter.get_tensor(output_details["index"])[0]
                out_f = (out_q.astype(np.float32) - out_zp) * out_scale
            else:
                # Feed float32 vector directly into the model
                interpreter.set_tensor(input_details["index"], vec[np.newaxis, :])
                interpreter.invoke()  # Execute the neural network
                
                # Read float32 reconstructed output
                out_f = interpreter.get_tensor(output_details["index"])[0]

            # 4. Compute Mean Squared Error (MSE) between original input and reconstructed output
            # High error means the autoencoder struggled to reconstruct the sound -> likely an anomaly
            mse = np.mean((vec - out_f) ** 2)
            window_errors.append(mse)

        # Average the errors across all ~309 windows to get a single anomaly score for the whole recording
        file_score = np.mean(window_errors)
        y_scores.append(file_score)

    # 5. Compare ground truth labels (0/1) with predicted anomaly scores to compute final AUC
    auc = roc_auc_score(labels, y_scores)
    return auc


"""
Simulates the quantized neural network with middle layers (1..8) compressed to 4-bit weights (int4),
while keeping input/output layers (0 and 9) in int8. Computes the AUC score on the test dataset.

@param model_path (str): Path to the quantized ad01_int8.tflite model file.
@param wav_files (list[str]): Sorted list of paths to all test .wav files.
@param labels (np.ndarray): Ground truth labels for each file (0 = normal, 1 = anomaly).
@param config (dict): Audio preprocessing parameters loaded from baseline.yaml.
@return float: Area Under the ROC Curve (AUC) for the hybrid int8/int4 model.
"""
def evaluate_int4(model_path, wav_files, labels, config):
    # 1. Load TFLite model to extract weights, biases, and quantization scales
    interpreter = tf.lite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    tensor_details = interpreter.get_tensor_details()
    ops = interpreter._get_ops_details()

    in_det = interpreter.get_input_details()[0]
    out_det = interpreter.get_output_details()[0]
    in_scale, in_zp = in_det["quantization"]
    out_scale, out_zp = out_det["quantization"]

    # 2. Extract all 10 Fully Connected layers and apply int4 weight compression to middle layers
    layers = []
    layer_idx = 0
    for op in ops:
        if op["op_name"] != "FULLY_CONNECTED":
            continue

        in_t = tensor_details[op["inputs"][0]]
        w_t = tensor_details[op["inputs"][1]]
        b_t = tensor_details[op["inputs"][2]]
        out_t = tensor_details[op["outputs"][0]]

        W = interpreter.get_tensor(w_t["index"]).astype(np.int32)  # Shape: [out_dim, in_dim]
        B = interpreter.get_tensor(b_t["index"]).astype(np.int32)  # Shape: [out_dim]

        s_in, zp_in = in_t["quantization"]
        s_out, zp_out = out_t["quantization"]
        # Handle both per-tensor and per-channel weight scales
        s_w = w_t["quantization_parameters"]["scales"]

        # Compress middle layers (1..8) to 4-bit signed integers [-8, 7]
        if 1 <= layer_idx <= 8:
            W_int4 = np.clip(np.round(W / 16.0), -8, 7).astype(np.int32)
            W_eff = W_int4 * 16  # Effective weight value after unpacking in hardware
        else:
            W_eff = W            # Keep first and last layer in full int8

        # Precompute combined multiplier: (s_in * s_w) / s_out
        mult = (s_in * s_w) / s_out
        has_relu = (layer_idx < 9)  # Layers 0..8 use ReLU activation; layer 9 is linear

        layers.append((W_eff, B, zp_in, zp_out, mult, has_relu))
        layer_idx += 1

    # 3. Run fast matrix inference across all test .wav files
    y_scores = []
    total_files = len(wav_files)

    for idx, file_path in enumerate(wav_files):
        if (idx + 1) % 500 == 0 or (idx + 1) == total_files:
            print(f"  Processed {idx + 1}/{total_files} files...")

        # Extract all ~309 vectors for the recording and quantize them to int8 at once
        vectors = wav_to_vectors(file_path, config)
        act = np.clip(np.round(vectors / in_scale + in_zp), -128, 127).astype(np.int32)

        # Forward pass through all 10 layers
        for W_eff, B, zp_in, zp_out, mult, has_relu in layers:
            # Integer matrix multiplication: (N_vectors, in_dim) @ (in_dim, out_dim) + bias
            acc = (act - zp_in) @ W_eff.T + B
            # Rescale back to int8 activation range
            act = np.round(acc * mult) + zp_out
            # Apply ReLU (clip minimum to zp_out) or standard int8 clipping
            min_val = zp_out if has_relu else -128
            act = np.clip(act, min_val, 127).astype(np.int32)

        # Dequantize final output back to float32 and compute MSE per window
        out_f = (act.astype(np.float32) - out_zp) * out_scale
        file_score = np.mean((vectors - out_f) ** 2)
        y_scores.append(file_score)

    return roc_auc_score(labels, y_scores)


"""
Converts a floating-point quantization multiplier into an integer-only fixed-point pair
(M0 and right-shift) compatible with TFLite and C hardware accelerators on FPGA.

@param mult (float): Floating-point scale multiplier (s_in * s_w) / s_out.
@return tuple[int, int]: (M0 as a 32-bit signed integer, total right-shift bit count).
"""
def _quantize_multiplier(mult):
    if mult <= 0.0:
        return 0, 0

    # Split float into normalized mantissa in [0.5, 1.0) and base-2 exponent
    mantissa, exp = np.frexp(mult)

    # Convert mantissa into a 31-bit integer (Q31 fixed-point format)
    m0 = int(round(mantissa * (1 << 31)))
    if m0 == (1 << 31):
        m0 //= 2
        exp += 1

    # Total bit-shift combines 31 bits from Q31 and the negative exponent
    right_shift = 31 - exp
    return m0, right_shift


"""
Extracts all int8 weights, int32 biases, and integer-only quantization multipliers from ad01_int8.tflite,
and generates two pure C header files ('weights_model.h' and 'test_data.h') for Vitis HLS.

@param model_path (str): Path to the quantized ad01_int8.tflite model file.
@param wav_files (list[str]): Sorted list of paths to test .wav files (used to export sample test vectors).
@param labels (np.ndarray): Ground truth labels (0 = normal, 1 = anomaly) to pick one sample of each class.
@param config (dict): Audio preprocessing parameters loaded from baseline.yaml.
@param out_dir (str): Destination folder where the .h files will be saved (e.g., workspace/5_kod_hls).
@return None
"""
def export_hls_headers(model_path, wav_files, labels, config, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    # 1. Load the quantized TFLite model and inspect all layers
    interpreter = tf.lite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    tensor_details = interpreter.get_tensor_details()
    ops = interpreter._get_ops_details()

    # Get input and output quantization parameters (scale and zero_point)
    in_det = interpreter.get_input_details()[0]
    out_det = interpreter.get_output_details()[0]
    in_scale, in_zp = in_det["quantization"]
    out_scale, out_zp = out_det["quantization"]

    weights_path = os.path.join(out_dir, "weights_model.h")

    # 2. Write model weights, biases, and quantization constants to weights_model.h
    with open(weights_path, "w") as f:
        f.write("#ifndef WEIGHTS_MODEL_H\n#define WEIGHTS_MODEL_H\n\n")
        f.write("#include <stdint.h>\n\n")
        f.write("/* Auto-generated int8 model parameters for Vitis HLS (pure C compatible) */\n\n")

        layer_idx = 0
        for op in ops:
            # Skip non-dense operations (e.g., Reshape/Quantize wrappers if present)
            if op["op_name"] != "FULLY_CONNECTED":
                continue

            in_t = tensor_details[op["inputs"][0]]
            w_t = tensor_details[op["inputs"][1]]
            b_t = tensor_details[op["inputs"][2]]
            out_t = tensor_details[op["outputs"][0]]

            # Extract weight matrix [out_dim, in_dim] and bias vector [out_dim]
            W = interpreter.get_tensor(w_t["index"]).astype(np.int8)
            B = interpreter.get_tensor(b_t["index"]).astype(np.int32)

            s_in, zp_in = in_t["quantization"]
            s_out, zp_out = out_t["quantization"]
            s_w = w_t["quantization_parameters"]["scales"]

            out_dim, in_dim = W.shape

            # Optimization for FPGA: fold (-zp_in * sum_of_weights) directly into the bias
            # Thanks to this, the C loop does not need to subtract zp_in on every single multiplication
            zp_offset = -int(zp_in) * np.sum(W.astype(np.int32), axis=1)
            B_folded = B + zp_offset

            # Ensure weight scales array matches out_dim (handles both per-tensor and per-channel)
            if len(s_w) == 1:
                s_w = np.repeat(s_w, out_dim)

            # Convert floating-point scale multipliers into integer (M0, SHIFT) pairs
            m0_list = []
            shift_list = []
            for c in range(out_dim):
                mult = float((s_in * s_w[c]) / s_out)
                m0, rshift = _quantize_multiplier(mult)
                m0_list.append(m0)
                shift_list.append(rshift)

            # Write layer dimensions and flags
            f.write(f"/* --- LAYER {layer_idx}: {in_dim} -> {out_dim} --- */\n")
            f.write(f"const int L{layer_idx}_IN_DIM = {in_dim};\n")
            f.write(f"const int L{layer_idx}_OUT_DIM = {out_dim};\n")
            f.write(f"const int32_t L{layer_idx}_ZP_OUT = {int(zp_out)};\n")
            f.write(f"const int L{layer_idx}_RELU = {1 if layer_idx < 9 else 0};\n\n")

            # Write folded biases
            f.write(f"const int32_t L{layer_idx}_BIAS[{out_dim}] = {{\n    ")
            f.write(", ".join(str(x) for x in B_folded))
            f.write("\n};\n\n")

            # Write integer multipliers M0 and bit-shifts
            f.write(f"const int32_t L{layer_idx}_M0[{out_dim}] = {{\n    ")
            f.write(", ".join(str(x) for x in m0_list))
            f.write("\n};\n\n")

            f.write(f"const int8_t L{layer_idx}_SHIFT[{out_dim}] = {{\n    ")
            f.write(", ".join(str(x) for x in shift_list))
            f.write("\n};\n\n")

            # Write 2D int8 weight matrix
            f.write(f"const int8_t L{layer_idx}_WEIGHTS[{out_dim}][{in_dim}] = {{\n")
            for r in range(out_dim):
                row_str = ", ".join(str(int(val)) for val in W[r])
                comma = "," if r < out_dim - 1 else ""
                f.write(f"    {{{row_str}}}{comma}\n")
            f.write("};\n\n")

            layer_idx += 1

        f.write("#endif /* WEIGHTS_MODEL_H */\n")

    # 3. Export ALL sliding-window frames (309 frames) for 1 normal and 1 anomaly recording
    normal_idx = int(np.where(labels == 0)[0][0])
    anomaly_idx = int(np.where(labels == 1)[0][0])

    test_path = os.path.join(out_dir, "test_data.h")
    rec_mses = {}

    with open(test_path, "w") as f:
        f.write("#ifndef TEST_DATA_H\n#define TEST_DATA_H\n\n")
        f.write("#include <stdint.h>\n\n")

        for tag, file_idx in [("NORMAL", normal_idx), ("ANOMALY", anomaly_idx)]:
            vecs_f = wav_to_vectors(wav_files[file_idx], config)
            num_frames = vecs_f.shape[0]
            vecs_q = np.clip(np.round(vecs_f / in_scale + in_zp), -128, 127).astype(np.int8)

            golden_list = []
            frame_mses = []
            for frame_i in range(num_frames):
                interpreter.set_tensor(in_det["index"], vecs_q[frame_i : frame_i + 1])
                interpreter.invoke()
                g_out = interpreter.get_tensor(out_det["index"])[0].astype(np.int8)
                golden_list.append(g_out)
                frame_mses.append(np.mean((vecs_q[frame_i].astype(np.int32) - g_out.astype(np.int32)) ** 2))

            mean_mse = int(round(np.mean(frame_mses)))
            rec_mses[tag] = mean_mse

            if tag == "NORMAL":
                f.write(f"#define NUM_TEST_FRAMES {num_frames}\n\n")

            f.write(f"/* Source: {os.path.basename(wav_files[file_idx])} | Mean int8 MSE across {num_frames} frames: {mean_mse} */\n")
            f.write(f"const int8_t TEST_INPUT_{tag}[{num_frames}][640] = {{\n")
            for r in range(num_frames):
                row_str = ", ".join(str(int(x)) for x in vecs_q[r])
                comma = "," if r < num_frames - 1 else ""
                f.write(f"    {{{row_str}}}{comma}\n")
            f.write("};\n\n")

            f.write(f"const int8_t GOLDEN_OUTPUT_{tag}[{num_frames}][640] = {{\n")
            for r in range(num_frames):
                row_str = ", ".join(str(int(x)) for x in golden_list[r])
                comma = "," if r < num_frames - 1 else ""
                f.write(f"    {{{row_str}}}{comma}\n")
            f.write("};\n\n")

        # Set recommended threshold halfway between Normal and Anomaly mean MSE
        rec_thresh = (rec_mses["NORMAL"] + rec_mses["ANOMALY"]) // 2
        f.write(f"#define RECOMMENDED_THRESHOLD {rec_thresh}\n\n")
        f.write("#endif /* TEST_DATA_H */\n")

    print(f"Successfully exported HLS headers ({num_frames} frames per class, threshold={rec_thresh}) to:\n  - {weights_path}\n  - {test_path}")