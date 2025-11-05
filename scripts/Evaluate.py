import numpy as np
import librosa
import soundfile as sf
import scipy.signal
from pesq import pesq
from pystoi import stoi


def compute_audio_similarity(ref_wav, deg_wav, target_sr=8000):
    """
    Compare two audio files numerically using multiple similarity metrics.
    Returns: dict with Correlation, RMSE, LSD, PESQ, STOI.
    """

    # --- Load both files ---
    ref, sr_ref = sf.read(ref_wav)
    deg, sr_deg = sf.read(deg_wav)

    # --- Convert to mono ---
    if ref.ndim > 1:
        ref = np.mean(ref, axis=1)
    if deg.ndim > 1:
        deg = np.mean(deg, axis=1)

    # --- Resample both to same sample rate ---
    if sr_ref != target_sr:
        ref = scipy.signal.resample_poly(ref, target_sr, sr_ref)
    if sr_deg != target_sr:
        deg = scipy.signal.resample_poly(deg, target_sr, sr_deg)

    # --- Truncate to same length ---
    min_len = min(len(ref), len(deg))
    ref, deg = ref[:min_len], deg[:min_len]

    # --- Normalize both signals ---
    ref = ref / (np.max(np.abs(ref)) + 1e-9)
    deg = deg / (np.max(np.abs(deg)) + 1e-9)

    # --- Correlation ---
    correlation = np.corrcoef(ref, deg)[0, 1]

    # --- RMSE ---
    rmse = np.sqrt(np.mean((ref - deg) ** 2))

    # --- Log-Spectral Distance (LSD) ---
    def log_spectral_distance(x, y):
        Sx = np.abs(librosa.stft(x, n_fft=512))
        Sy = np.abs(librosa.stft(y, n_fft=512))
        min_frames = min(Sx.shape[1], Sy.shape[1])
        Sx, Sy = Sx[:, :min_frames], Sy[:, :min_frames]
        return np.mean(np.sqrt(np.mean((20 * np.log10(Sx + 1e-6) - 20 * np.log10(Sy + 1e-6)) ** 2, axis=0)))

    lsd = log_spectral_distance(ref, deg)

    # --- PESQ (Wideband) ---
    try:
        pesq_score = pesq(target_sr, ref, deg, 'wb')
    except Exception:
        pesq_score = None  # PESQ can fail on silence or codec artifacts

    # --- STOI ---
    try:
        stoi_score = stoi(ref, deg, target_sr, extended=False)
    except Exception:
        stoi_score = None

    # --- Collect results ---
    results = {
        "Correlation": correlation,
        "RMSE": rmse,
        "LSD (dB)": lsd,
        "PESQ": pesq_score,
        "STOI": stoi_score
    }

    print("\n=== Audio Similarity Metrics (resampled to 8 kHz) ===")
    for k, v in results.items():
        print(f"{k:15s}: {v:.4f}" if v is not None else f"{k:15s}: N/A")

    return results


if __name__ == "__main__":
    # Example usage
    ref_file = "./phone_Recorded_final.wav"
    deg_file = "./aug_data/20251105_143952/telephonic_plc_noise5dB.wav"
    compute_audio_similarity(ref_file, deg_file)
