import os
import sys
import json
import datetime
import tempfile
import numpy as np
import soundfile as sf
import librosa
import scipy.signal
import matplotlib.pyplot as plt
import ffmpeg
import glob

# -----------------------------
# 0. Utility Functions
# -----------------------------
def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)
    return path


def crossfade_append(track1, track2, fade_samples):
    if track1.size == 0:
        return track2
    fade_samples = min(fade_samples, track1.size, track2.size)
    if fade_samples == 0:
        return np.concatenate((track1, track2))
    fade_out = np.linspace(1, 0, fade_samples)
    fade_in = np.linspace(0, 1, fade_samples)
    crossfaded_region = track1[-fade_samples:] * fade_out + track2[:fade_samples] * fade_in
    return np.concatenate((track1[:-fade_samples], crossfaded_region, track2[fade_samples:]))


# -----------------------------
# 1. AMR-WB Codec Simulation
# -----------------------------
def amrwb_augment(input_wav, output_wav, bitrate='6.6k'):
    amr_path = tempfile.NamedTemporaryFile(suffix=".amr", delete=False).name
    try:
        data, sr = sf.read(input_wav)
        data = np.clip(data, -1.0, 1.0)
        sf.write(input_wav, data, sr)
        ffmpeg.input(input_wav).output(
            amr_path, acodec='amr_wb', ar='16000', ac=1, ab=bitrate
        ).overwrite_output().run(quiet=True)
        ffmpeg.input(amr_path).output(output_wav, ar='16000').overwrite_output().run(quiet=True)
    except ffmpeg.Error as e:
        print(f"AMR-WB Augment Error: {e.stderr.decode()}", file=sys.stderr)
        return None
    finally:
        if os.path.exists(amr_path):
            os.remove(amr_path)
    return output_wav


# -----------------------------
# 2. Packet Loss + PLC Simulation
# -----------------------------
def simulate_plc_opus(input_wav, output_wav, packet_loss_percent=15):
    opus_path = tempfile.NamedTemporaryFile(suffix=".opus", delete=False).name
    try:
        ffmpeg.input(input_wav).output(
            opus_path,
            acodec='libopus',
            ar='16000',
            ac=1,
            packet_loss=str(packet_loss_percent)
        ).overwrite_output().run(quiet=True)
        ffmpeg.input(opus_path).output(output_wav, ar='16000').overwrite_output().run(quiet=True)
    except ffmpeg.Error as e:
        print(f"PLC Simulate Error: {e.stderr.decode()}", file=sys.stderr)
        return None
    finally:
        if os.path.exists(opus_path):
            os.remove(opus_path)
    return output_wav


# -----------------------------
# 3. Add Channel Noise
# -----------------------------
def add_channel_noise(input_wav, noise_wav, snr_db=20, output_wav=None):
    clean, sr = sf.read(input_wav)
    noise, sr_noise = sf.read(noise_wav)
    if sr != sr_noise:
        noise = librosa.resample(y=noise, orig_sr=sr_noise, target_sr=sr)
    if clean.ndim > 1: clean = np.mean(clean, axis=1)
    if noise.ndim > 1: noise = np.mean(noise, axis=1)
    if len(noise) < len(clean):
        noise = np.tile(noise, int(np.ceil(len(clean) / len(noise))))
    noise = noise[:len(clean)]
    rms_clean = np.sqrt(np.mean(clean ** 2))
    rms_noise = np.sqrt(np.mean(noise ** 2))
    desired_rms_noise = rms_clean / (10 ** (snr_db / 20))
    noise_scaled = noise * (desired_rms_noise / (rms_noise + 1e-9))
    noisy_signal = np.clip(clean + noise_scaled, -1.0, 1.0).astype(np.float32)
    if output_wav is None:
        base, ext = os.path.splitext(input_wav)
        output_wav = f"{base}_noisy.wav"
    sf.write(output_wav, noisy_signal, sr)
    return output_wav


# -----------------------------
# 4. Spectrogram + PSD Plot
# -----------------------------
def plot_log_spectrogram_and_psd_diff(original_wav, augmented_wav, title_suffix=""):
    orig, sr1 = sf.read(original_wav)
    aug, sr2 = sf.read(augmented_wav)
    if orig.ndim > 1: orig = np.mean(orig, axis=1)
    if aug.ndim > 1: aug = np.mean(aug, axis=1)
    orig *= np.sqrt(np.mean(aug ** 2)) / np.sqrt(np.mean(orig ** 2))
    if sr1 != sr2:
        target_sr = min(sr1, sr2)
        orig = scipy.signal.resample_poly(orig, target_sr, sr1)
        aug = scipy.signal.resample_poly(aug, target_sr, sr2)
        sr1 = sr2 = target_sr
    f1, t1, Sxx1 = scipy.signal.spectrogram(orig, sr1, nperseg=400, noverlap=240)
    f2, t2, Sxx2 = scipy.signal.spectrogram(aug, sr2, nperseg=400, noverlap=240)

    min_len = min(Sxx1.shape[1], Sxx2.shape[1])
    Sxx1, Sxx2 = Sxx1[:, :min_len], Sxx2[:, :min_len]
    t1, t2 = t1[:min_len], t2[:min_len]

    Sxx1_db = 10 * np.log10(Sxx1 + 1e-10)
    Sxx2_db = 10 * np.log10(Sxx2 + 1e-10)
    diff_db = Sxx2_db - Sxx1_db
    vmin, vmax = np.percentile(diff_db, 5), np.percentile(diff_db, 95)

    plt.figure(figsize=(12, 12))
    plt.subplot(4, 1, 1)
    plt.pcolormesh(t1, f1, Sxx1_db, shading='gouraud')
    plt.yscale('log')
    plt.title(f"Original Audio – Spectrogram {title_suffix}")
    plt.colorbar(label="Power (dB)")

    plt.subplot(4, 1, 2)
    plt.pcolormesh(t2, f2, Sxx2_db, shading='gouraud')
    plt.yscale('log')
    plt.title(f"Augmented Audio – Spectrogram {title_suffix}")
    plt.colorbar(label="Power (dB)")

    plt.subplot(4, 1, 3)
    plt.pcolormesh(t1, f1, diff_db, shading='gouraud', cmap='coolwarm', vmin=vmin, vmax=vmax)
    plt.yscale('log')
    plt.title("Spectrogram Difference (Augmented - Original)")
    plt.colorbar(label="Δ Power (dB)")

    f_orig, Pxx_orig = scipy.signal.welch(orig, sr1, nperseg=2048)
    f_aug, Pxx_aug = scipy.signal.welch(aug, sr2, nperseg=2048)
    Pxx_orig_db = 10 * np.log10(Pxx_orig + 1e-12)
    Pxx_aug_db = 10 * np.log10(Pxx_aug + 1e-12)
    Pxx_diff_db = Pxx_aug_db - Pxx_orig_db
    plt.subplot(4, 1, 4)
    plt.semilogx(f_orig, Pxx_orig_db, label="Original", alpha=0.8)
    plt.semilogx(f_aug, Pxx_aug_db, label="Augmented", alpha=0.8)
    plt.semilogx(f_orig, Pxx_diff_db, label="Δ (Aug - Orig)", color='red', linewidth=1.2)
    plt.legend()
    plt.tight_layout()
    plt.show()


# -----------------------------
# 5. Full Telephonic Pipeline
# -----------------------------
def telephonic_pipeline(input_wav, out_root="aug_data", packet_loss=25, noise_wav=None, snr_db=20, bitrate='6.6k'):
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = ensure_dir(os.path.join(out_root, timestamp))

    amr_path = os.path.join(out_dir, "telephonic_amrwb.wav")
    plc_path = os.path.join(out_dir, f"telephonic_plc{packet_loss}.wav")
    noisy_path = os.path.join(out_dir, f"telephonic_plc_noise{snr_db}dB.wav")

    # 1. AMR-WB compression
    amr_out = amrwb_augment(input_wav, amr_path, bitrate=bitrate)
    if not amr_out:
        raise RuntimeError("AMR-WB augmentation failed")

    # 2. Packet loss
    plc_out = simulate_plc_opus(amr_out, plc_path, packet_loss)
    if not plc_out:
        raise RuntimeError("PLC simulation failed")

    # 3. Add channel noise
    noisy_out = add_channel_noise(plc_out, noise_wav, snr_db, noisy_path) if noise_wav else None

    # Metadata
    meta = {
        "source_file": input_wav,
        "amr_codec": "amr_wb",
        "bitrate": bitrate,
        "opus_loss_percent": packet_loss,
        "channel_noise_file": noise_wav,
        "snr_db": snr_db,
        "sample_rate": 16000,
        "timestamp": timestamp
    }
    with open(os.path.join(out_dir, "metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"✅ All augmented files saved in: {out_dir}")
    return out_dir, amr_out, plc_out, noisy_out


# -----------------------------
# 6. Main Execution
# -----------------------------
if __name__ == "__main__":
    
    # 1. Define the folder containing your clean audio files
    CLEAN_FILES_DIR = "./clean_audio_folder"  # 👈 Change this to your folder's path
    
    # Define the noise file (can be the same for all)
    NOISE_FILE = "./Noise_file/extracted_channel_noise_SMOOTH1.wav"  # optional

    # 2. Find all .wav files in the specified directory
    # Using os.path.join for better path compatibility (e.g., CLEAN_FILES_DIR + '/*.wav')
    CLEAN_FILES_LIST = glob.glob(os.path.join(CLEAN_FILES_DIR, "*.wav"))
    
    # You could also search for multiple types, e.g.:
    # CLEAN_FILES_LIST = glob.glob(os.path.join(CLEAN_FILES_DIR, "*.wav"))
    # CLEAN_FILES_LIST.extend(glob.glob(os.path.join(CLEAN_FILES_DIR, "*.flac")))

    if not CLEAN_FILES_LIST:
        print(f"No .wav files found in directory: {CLEAN_FILES_DIR}")
        sys.exit() # Exit the script if no files are found

    print(f"Found {len(CLEAN_FILES_LIST)} audio files to process...")

    # 3. Loop through the list and process each file
    for clean_file_path in CLEAN_FILES_LIST:
        print(f"\n--- Processing: {clean_file_path} ---")
        
        # Check if the file exists (glob should ensure this, but good practice)
        if not os.path.exists(clean_file_path):
            print(f"Warning: File not found, skipping: {clean_file_path}")
            continue # Skip to the next file

        try:
            # Each call to telephonic_pipeline creates a new, unique output folder
            out_dir, amr_file, plc_file, noisy_file = telephonic_pipeline(
                clean_file_path, 
                out_root="aug_data", 
                packet_loss=10, 
                noise_wav=NOISE_FILE, 
                snr_db=5, 
                bitrate='4.75k'
            )

            # --- Optional Plotting ---
            # As noted before, this will pause the script for each file.
            # Comment out the lines below if you want to run the full batch unattended.
            #plot_log_spectrogram_and_psd_diff(clean_file_path, plc_file, title_suffix=f"(AMR-WB + PLC) - {os.path.basename(clean_file_path)}")
            #if noisy_file:
            #    plot_log_spectrogram_and_psd_diff(clean_file_path, noisy_file, title_suffix=f"(AMR-WB + PLC + Noise) - {os.path.basename(clean_file_path)}")
        
        except Exception as e:
            print(f"Error processing {clean_file_path}: {e}")
            # Continue to the next file even if one fails
    
    print("\n--- Batch processing complete. ---")
