JMASKLDMASL# Neural Nexus - Telephonic Audio Quality Simulation & Evaluation

A comprehensive toolkit for simulating and analyzing telephonic audio degradation patterns, including codec compression, packet loss concealment (PLC), and channel noise effects. This project provides tools for audio augmentation, quality assessment, and visualization of telephonic communication artifacts.

## 🎯 Project Overview

This project simulates real-world telephonic audio degradation to create realistic training data for audio processing and machine learning models. It implements a complete pipeline that mimics the quality degradation experienced in actual phone calls, including:

- **AMR-WB/AMR-NB Codec Simulation**: Realistic compression artifacts
- **Packet Loss & PLC Effects**: Network-induced audio dropouts and concealment
- **Channel Noise Addition**: Background noise typical in telephonic communications 
- **Quality Assessment Metrics**: Comprehensive evaluation using PESQ, STOI, and spectral analysis
- **Visualization Tools**: Detailed spectrograms and power spectral density analysis

## 🔧 Features

### Core Functionality

- **Audio Recording**: Built-in recording capabilities for clean reference audio
- **Multi-Stage Degradation Pipeline**: Sequential application of realistic telephonic effects
- **Noise Extraction & Smoothing**: Extract and process noise profiles with crossfade capabilities
- **Comprehensive Analysis**: Multiple audio quality metrics and visual comparisons
- **Batch Processing**: Automated processing with timestamped output organization

### Audio Augmentation Techniques

1. **AMR Codec Simulation** (AMR-WB/AMR-NB)
   - Variable bitrates (4.75k, 6.6k, etc.)
   - Realistic compression artifacts
2. **Packet Loss Concealment (PLC)**
   - Configurable loss percentages
   - OPUS-based PLC simulation
3. **Channel Noise Addition**
   - SNR-controlled noise mixing
   - Support for custom noise profiles
   - Realistic telephonic background noise

### Quality Assessment Metrics

- **PESQ** (Perceptual Evaluation of Speech Quality)
- **STOI** (Short-Time Objective Intelligibility)
- **Log-Spectral Distance (LSD)**
- **Correlation Analysis**
- **RMSE** (Root Mean Square Error)

## 📁 Project Structure

```
Channel_101/
├── scripts/
│   ├── main.py              # Main processing pipeline
│   └── Evaluate.py          # Audio quality evaluation tools
├── final.ipynb              # Complete pipeline with recording capabilities
├── main.ipynb               # Core processing workflows
├── main2.ipynb              # Additional analysis notebooks
├── aug_data/                # Generated augmented audio files
│   └── [timestamp]/         # Organized by processing timestamp
├── Noise_file/              # Channel noise samples
│   ├── extracted_channel_noise_SMOOTH1.wav
│   └── extracted_channel_noise_SMOOTH2.wav
├── requirements.txt         # Python dependencies
└── README.md               # This file
```

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- FFmpeg (for audio codec operations)
- Linux/macOS (Windows may require additional setup)

### Installation

1. **Clone the repository:**

   ```bash
   git clone https://github.com/VardanMittal/Neural_Nexus.git
   cd Channel_101
   ```

2. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

3. **Install FFmpeg:**

   ```bash
   # Ubuntu/Debian
   sudo apt install ffmpeg
   ```

### Quick Start

#### Option 1: Using the Complete Pipeline (Jupyter Notebook)

```bash
jupyter notebook final.ipynb
```

#### Option 2: Using the Script Interface

```python
from scripts.main import telephonic_pipeline

# Process existing audio file
output_dir, amr_file, plc_file, noisy_file = telephonic_pipeline(
    input_wav="your_audio.wav",
    packet_loss=15,
    noise_wav="./Noise_file/extracted_channel_noise_SMOOTH1.wav",
    snr_db=10,
    bitrate='6.6k'
)
```

#### Option 3: Record and Process New Audio

```python
from scripts.main import record_audio, telephonic_pipeline

# Record new audio
clean_file = record_audio("my_recording.wav", duration=10)

# Apply telephonic degradation
telephonic_pipeline(clean_file, packet_loss=20, snr_db=5)
```

## 📊 Usage Examples

### 1. Basic Audio Degradation

```python
# Apply complete telephonic pipeline
output_dir, amr_file, plc_file, noisy_file = telephonic_pipeline(
    input_wav="clean_audio.wav",
    out_root="augmented_data",
    packet_loss=25,
    noise_wav="background_noise.wav",
    snr_db=15,
    bitrate='4.75k'
)
```

### 2. Quality Assessment

```python
from scripts.Evaluate import compute_audio_similarity

# Compare original and degraded audio
metrics = compute_audio_similarity(
    ref_wav="original.wav",
    deg_wav="degraded.wav"
)
print(f"PESQ Score: {metrics['PESQ']:.3f}")
print(f"STOI Score: {metrics['STOI']:.3f}")
```

### 3. Visualization and Analysis

```python
from scripts.main import plot_log_spectrogram_and_psd_diff

# Generate detailed spectral analysis
plot_log_spectrogram_and_psd_diff(
    original_wav="clean.wav",
    augmented_wav="degraded.wav",
    title_suffix="(AMR-WB + PLC + Noise)"
)
```

### 4. Custom Noise Extraction

```python
# Extract smooth noise profile from directory
noise_file = extract_noise_from_directory_smooth(
    audio_dir="./raw_noise_samples/",
    output_path="extracted_noise.wav",
    fade_ms=50
)
```

## 📈 Output Analysis

Each processing run generates:

### Audio Files

- **`telephonic_amrwb.wav`**: AMR-WB compressed audio
- **`telephonic_plc[X].wav`**: PLC-affected audio (X = loss percentage)
- **`telephonic_plc_noise[Y]dB.wav`**: Final output with channel noise (Y = SNR)

### Metadata

```json
{
  "source_file": "input.wav",
  "amr_codec": "amr_wb",
  "bitrate": "6.6k",
  "opus_loss_percent": 15,
  "channel_noise_file": "noise.wav",
  "snr_db": 10,
  "sample_rate": 16000,
  "timestamp": "20251105_143952"
}
```

### Quality Metrics

- **Correlation**: Signal correlation coefficient
- **RMSE**: Root mean square error
- **LSD**: Log-spectral distance (dB)
- **PESQ**: Wideband PESQ score (1.0-4.5)
- **STOI**: Short-time intelligibility (0.0-1.0)

## 🔬 Research Applications

This toolkit is designed for:

- **Speech Enhancement Research**: Generate realistic degraded speech for training
- **Codec Development**: Evaluate and compare audio codecs
- **Telephonic AI Systems**: Train models robust to phone call quality
- **Quality Assessment**: Benchmark audio processing algorithms
- **Network Analysis**: Study impact of packet loss on audio quality

## 📋 Configuration Options

### AMR Codec Settings

- Bitrates: `'4.75k'`, `'6.6k'`, `'8.85k'`, `'12.2k'`
- Codecs: AMR-WB (wideband), AMR-NB (narrowband)

### Packet Loss Simulation

- Loss percentages: 0-50% (recommended: 5-25%)
- PLC method: OPUS-based concealment

### Noise Parameters

- SNR range: -10dB to 30dB
- Noise types: Custom WAV files supported
- Fade parameters: Crossfade duration for smooth concatenation

## 🤝 Contributing

We welcome contributions! Please see our contribution guidelines:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request
