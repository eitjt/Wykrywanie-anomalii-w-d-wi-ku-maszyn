import os          # File and directory path manipulation
import glob        # Finding all .wav audio files matching a pattern in a folder
import yaml        # Loading audio preprocessing parameters from baseline.yaml
import numpy as np # Matrix operations, sliding window framing, and int8 quantization
import librosa     # Loading .wav audio files and computing log-mel spectrograms
import tensorflow as tf  # Running TFLite models (fp32/int8) and extracting weights/quantization params
from sklearn.metrics import roc_auc_score  # Computing the final AUC evaluation metric
from libraries.audio_utils import wav_to_vectors, evaluate_tflite, evaluate_int4, export_hls_headers

# --- PATHS SETUP ---
# Resolve project root directory (one level up from VSCode/)
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
WORKSPACE_DIR = os.path.join(BASE_DIR, "workspace")

MODEL_FP32_PATH = os.path.join(WORKSPACE_DIR, "1_modele_tflite", "ad01_fp32.tflite")
MODEL_INT8_PATH = os.path.join(WORKSPACE_DIR, "1_modele_tflite", "ad01_int8.tflite")
YAML_PATH       = os.path.join(WORKSPACE_DIR, "2_skrypty_wzorcowe", "baseline.yaml")
AUDIO_DIR       = os.path.join(WORKSPACE_DIR, "4_nagrania_testowe")
OUTPUT_HLS_DIR  = os.path.join(WORKSPACE_DIR, "5_kod_hls")

# Create output dir
os.makedirs(OUTPUT_HLS_DIR, exist_ok=True)

# --- Load audio parameters from baseline.yaml ---
with open(YAML_PATH, "r") as f:
    config = yaml.safe_load(f)

FEAT_CONFIG = config["feature"]

## FEAT_CONFIG
# n_mels = 128
# frames = 5
# n_fft = 1024
# hop_length = 512
# power = 2.0
##

# Find and store wav files
wav_files = sorted(glob.glob(os.path.join(AUDIO_DIR, "*.wav")))
# Find if wav file contains anomaly or normal
labels = np.array([1 if "anomaly" in os.path.basename(p) else 0 for p in wav_files], dtype=np.int32)

# Verify if everything was found
print(f"Loaded config: n_mels={FEAT_CONFIG['n_mels']}, frames={FEAT_CONFIG['frames']}, input_dim={FEAT_CONFIG['n_mels'] * FEAT_CONFIG['frames']}")
print(f"Found {len(wav_files)} test files: {np.sum(labels == 0)} normal, {np.sum(labels == 1)} anomaly")

# --- AT THIS POINT WE HAVE ACCESS TO ALL WAV FILES AND PARAMETERS ---

# --- EXTRACT LOG-MEL VECTORS FROM A SINGLE .WAV FILE ---
# print("\n--- EVALUATING BASELINE MODELS ---")
# auc_fp32 = evaluate_tflite(MODEL_FP32_PATH, wav_files, labels, FEAT_CONFIG, is_int8=False)
# print(f"Baseline AUC (float32): {auc_fp32:.4f}")

# auc_int8 = evaluate_tflite(MODEL_INT8_PATH, wav_files, labels, FEAT_CONFIG, is_int8=True)
# print(f"Baseline AUC (int8):    {auc_int8:.4f}")

# auc_int4 = evaluate_int4(MODEL_INT8_PATH, wav_files, labels, FEAT_CONFIG)
# print(f"Compressed AUC (int4):  {auc_int4:.4f}")

# --- EXPORT WEIGHTS AND TEST VECTORS TO C HEADERS ---
export_hls_headers(MODEL_INT8_PATH, wav_files, labels, FEAT_CONFIG, OUTPUT_HLS_DIR)