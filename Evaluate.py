import numpy as np
import soundfile as sf
import scipy.signal as sg
import matplotlib.pyplot as plt

# ============================
# Utility Functions
# ============================

def load_audio(path):
    sig, sr = sf.read(path)
    if sig.ndim > 1:
        sig = np.mean(sig, axis=1)
    return sig, sr

def magnitude_spectrum(sig, sr):
    fft = np.abs(np.fft.rfft(sig))
    freqs = np.fft.rfftfreq(len(sig), 1/sr)
    return freqs, fft

def compute_snr(clean, noisy):
    L = min(len(clean), len(noisy))
    clean = clean[:L]
    noisy = noisy[:L]
    noise = noisy - clean
    return 10 * np.log10(np.sum(clean**2) / np.sum(noise**2))

def spectral_distance(sig1, sig2, sr):
    f1, S1 = magnitude_spectrum(sig1, sr)
    f2, S2 = magnitude_spectrum(sig2, sr)
    m = min(len(S1), len(S2))
    return np.linalg.norm(S1[:m] - S2[:m])

# ============================
# Plotting
# ============================

def plot_waveform(sig, sr, title):
    plt.figure(figsize=(10, 3))
    t = np.linspace(0, len(sig)/sr, len(sig))
    plt.plot(t, sig)
    plt.title(title)
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.tight_layout()
    plt.show()

def plot_spectrogram(sig, sr, title):
    f, t, Sxx = sg.spectrogram(sig, sr, nperseg=512, noverlap=256)
    plt.figure(figsize=(10, 4))
    plt.pcolormesh(t, f, 10*np.log10(Sxx+1e-10), shading="gouraud")
    plt.title(title)
    plt.ylabel("Frequency (Hz)")
    plt.xlabel("Time (s)")
    plt.colorbar(label="Power (dB)")
    plt.tight_layout()
    plt.show()

# ============================
# Load your audio files
# ============================
clean_path = "/clean_recording_final.wav"        # <<< REPLACE
real_path = "/phone_Recorded_final.wav"     # <<< REPLACE
sim_path = "/aug_data/20251105_143952/telephonic_plc_noise5dB.wav"      # <<< REPLACE

clean, sr = load_audio(clean_path)
real_call, _ = load_audio(real_path)
sim, _ = load_audio(sim_path)

print("✅ Audio files loaded successfully")

# ============================
# Produce Plots
# ============================

plot_waveform(clean, sr, "Clean Audio Waveform")
plot_waveform(real_call, sr, "Real Phone-Call Waveform")
plot_waveform(sim, sr, "Simulated Phone-Call Waveform")

plot_spectrogram(clean, sr, "Clean Audio Spectrogram")
plot_spectrogram(real_call, sr, "Real Phone-Call Spectrogram")
plot_spectrogram(sim, sr, "Simulated Phone-Call Spectrogram")

# ============================
# Compute Evaluation Metrics
# ============================

snr_real = compute_snr(clean, real_call)
snr_sim = compute_snr(clean, sim)

spec_dist_real = spectral_distance(clean, real_call, sr)
spec_dist_sim = spectral_distance(clean, sim, sr)

print("====== RESULTS ======")
print(f"SNR (Clean vs Real Call)     : {snr_real:.2f} dB")
print(f"SNR (Clean vs Simulated)     : {snr_sim:.2f} dB")
print(f"Spectral Distance (Clean vs Real Call): {spec_dist_real:.2f}")
print(f"Spectral Distance (Clean vs Simulated): {spec_dist_sim:.2f}")

print("\n✅ Analysis complete. Share these values + screenshots of plots for LaTeX results section.")