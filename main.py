import ffmpeg
import tempfile
import os
import soundfile as sf
from pystoi import stoi  # <-- 1. IMPORT STOI
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

def amrwb_augment(input_wav, output_wav=None):
    """
    Simulates telephonic speech using AMR-WB codec compression/decompression.
    """
    if output_wav is None:
        output_wav = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name

    amr_path = tempfile.NamedTemporaryFile(suffix=".amr", delete=False).name
    try:
        ffmpeg.input(input_wav).output(amr_path, acodec='amr_wb', ar='16000', ac=1, ab='12.65k').overwrite_output().run(quiet=True)
        ffmpeg.input(amr_path).output(output_wav, ar='16000').overwrite_output().run(quiet=True)
    except ffmpeg.Error as e:
        print("FFmpeg Error:", e.stderr.decode())
        os.remove(amr_path)
        return None
    except FileNotFoundError:
        print(f"Error: The input file was not found at {input_wav}")
        os.remove(amr_path)
        return None

    os.remove(amr_path)
    return output_wav

def plot_comparison(ref_audio, ref_rate, deg_audio, deg_rate):
    """
    Generates side-by-side plots for waveform and spectrogram
    using Scipy and Matplotlib.
    """
    
    # --- 1. Plot Waveforms ---
    time_ref = np.linspace(0., len(ref_audio) / ref_rate, len(ref_audio))
    time_deg = np.linspace(0., len(deg_audio) / deg_rate, len(deg_audio))

    fig1, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(10, 6))
    
    ax1.plot(time_ref, ref_audio, label="Original")
    ax1.set_title("Original (16kHz Reference) Waveform")
    ax1.set_ylabel("Amplitude")
    ax1.legend()

    ax2.plot(time_deg, deg_audio, label="Augmented", color="orange")
    ax2.set_title("Augmented (AMR-WB) Waveform")
    ax2.set_xlabel("Time [s]")
    ax2.set_ylabel("Amplitude")
    ax2.legend()
    
    fig1.suptitle("Waveform Comparison", fontsize=16)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    # --- 2. Plot Spectrograms ---
    f_ref, t_ref, Sxx_ref = signal.spectrogram(ref_audio, ref_rate)
    f_deg, t_deg, Sxx_deg = signal.spectrogram(deg_audio, deg_rate)
    
    fig2, (ax3, ax4) = plt.subplots(2, 1, sharex=True, sharey=True, figsize=(10, 6))

    im1 = ax3.pcolormesh(t_ref, f_ref, 10 * np.log10(Sxx_ref + 1e-9), shading='gouraud')
    ax3.set_title("Original (16kHz Reference) Spectrogram")
    ax3.set_ylabel("Frequency [Hz]")
    fig2.colorbar(im1, ax=ax3, format='%+2.0f dB')

    im2 = ax4.pcolormesh(t_deg, f_deg, 10 * np.log10(Sxx_deg + 1e-9), shading='gouraud')
    ax4.set_title("Augmented (AMR-WB) Spectrogram")
    ax4.set_xlabel("Time [s]")
    ax4.set_ylabel("Frequency [Hz]")
    fig2.colorbar(im2, ax=ax4, format='%+2.0f dB')

    fig2.suptitle("Spectrogram Comparison", fontsize=16)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    plt.show()

# --- --- ---
#  Main Execution
# --- --- ---

original_file_path = "./01-01584-01.wav" # <-- Make sure this file exists!
telephonic_file = None
ref_16k_file = None

try:
    ref_16k_file = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
    print(f"Creating 16kHz reference file: {ref_16k_file}")
    ffmpeg.input(original_file_path).output(ref_16k_file, ar=16000, ac=1).run(quiet=True)

    print("Running AMR-WB augmentation...")
    telephonic_file = amrwb_augment(ref_16k_file)
    
    if telephonic_file:
        print(f"Telephonic-like file saved at: {telephonic_file}")

        print("Loading files for comparison...")
        ref_audio, ref_rate = sf.read(ref_16k_file)
        deg_audio, deg_rate = sf.read(telephonic_file)

        # --- Step 4: Calculate STOI Score ---
        # pystoi expects the reference (clean) audio first
        score = stoi(ref_audio, deg_audio, ref_rate)
        
        print("\n--- PERFORMANCE RESULT ---")
        print(f"STOI Score: {score:.3f} (Scale: 0.0 to 1.0)") # <-- 3. UPDATED PRINT
        print("----------------------------")
        
        print("Generating plots...")
        plot_comparison(ref_audio, ref_rate, deg_audio, deg_rate)

except FileNotFoundError:
    print(f"\nFATAL ERROR: Original file not found at '{original_file_path}'")
except Exception as e:
    print(f"\nAn error occurred: {e}")
finally:
    print("Cleaning up temporary files...")
    if telephonic_file and os.path.exists(telephonic_file):
        os.remove(telephonic_file)
    if ref_16k_file and os.path.exists(ref_16k_file):
        os.remove(ref_16k_file)