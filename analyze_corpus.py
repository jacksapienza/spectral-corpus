from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf

from scipy.signal import stft, find_peaks
from tqdm import tqdm


# ============================================================
# CONFIG
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

INVENTORY_CSV = PROJECT_ROOT / "corpus_inventory.csv"
OUTPUT_CSV = PROJECT_ROOT / "corpus_analysis.csv"

N_PEAKS = 10

# Frequenze che prendiamo in considerazione
MIN_FREQ = 20.0
MAX_FREQ = 20000.0

# Evitiamo che più bin vicini vengano considerati
# come picchi differenti.
MIN_PEAK_DISTANCE_HZ = 30.0

# Rolloff spettrale
ROLLOFF_PERCENT = 0.85

# Per file molto lunghi analizziamo al massimo
# una finestra centrale di questa durata.
MAX_ANALYSIS_SECONDS = 30.0

# STFT
N_FFT = 4096
HOP_LENGTH = 1024


# ============================================================
# AUDIO LOADING
# ============================================================

def load_audio(path):
    """
    Legge il file audio.

    - converte a float32
    - converte stereo/multicanale in mono
    - per file > MAX_ANALYSIS_SECONDS prende una finestra centrale
    """

    info = sf.info(path)

    samplerate = info.samplerate
    total_frames = info.frames

    max_frames = int(MAX_ANALYSIS_SECONDS * samplerate)

    if total_frames > max_frames:

        start_frame = (total_frames - max_frames) // 2

        audio, sr = sf.read(
            path,
            start=start_frame,
            frames=max_frames,
            dtype="float32",
            always_2d=True
        )

        truncated = True

    else:

        audio, sr = sf.read(
            path,
            dtype="float32",
            always_2d=True
        )

        truncated = False

    # stereo/multichannel -> mono
    audio = np.mean(audio, axis=1)

    return audio, sr, truncated


# ============================================================
# SPECTRAL ANALYSIS
# ============================================================

def calculate_average_spectrum(audio, sr):

    if len(audio) < 32:
        raise ValueError("Audio too short for spectral analysis")

    nperseg = min(N_FFT, len(audio))

    noverlap = min(
        nperseg - 1,
        nperseg - min(HOP_LENGTH, nperseg)
    )

    frequencies, times, Zxx = stft(
        audio,
        fs=sr,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        boundary=None,
        padded=False
    )

    magnitude = np.abs(Zxx)

    # Spettro medio nel tempo
    spectrum = np.mean(magnitude, axis=1)

    return frequencies, spectrum


# ============================================================
# DESCRIPTORS
# ============================================================

def spectral_descriptors(frequencies, spectrum):

    eps = 1e-12

    # Limitiamo lo spettro alla zona interessante
    max_freq = min(MAX_FREQ, frequencies[-1])

    mask = (
        (frequencies >= MIN_FREQ)
        & (frequencies <= max_freq)
    )

    f = frequencies[mask]
    mag = spectrum[mask]

    if len(mag) == 0 or np.sum(mag) <= eps:
        raise ValueError("Empty or silent spectrum")

    # --------------------------------------------------------
    # CENTROID
    # --------------------------------------------------------

    total_mag = np.sum(mag)

    centroid = np.sum(
        f * mag
    ) / total_mag

    # --------------------------------------------------------
    # SPREAD
    # --------------------------------------------------------

    spread = np.sqrt(
        np.sum(
            ((f - centroid) ** 2) * mag
        ) / total_mag
    )

    # --------------------------------------------------------
    # FLATNESS
    # --------------------------------------------------------

    geometric_mean = np.exp(
        np.mean(
            np.log(mag + eps)
        )
    )

    arithmetic_mean = np.mean(mag)

    flatness = geometric_mean / (
        arithmetic_mean + eps
    )

    # --------------------------------------------------------
    # ENTROPY
    # --------------------------------------------------------

    power = mag ** 2

    probability = power / (
        np.sum(power) + eps
    )

    entropy = -np.sum(
        probability
        * np.log2(probability + eps)
    )

    # Normalizziamo 0–1
    if len(probability) > 1:
        entropy /= np.log2(len(probability))

    # --------------------------------------------------------
    # ROLLOFF
    # --------------------------------------------------------

    cumulative = np.cumsum(power)

    threshold = (
        ROLLOFF_PERCENT
        * cumulative[-1]
    )

    rolloff_index = np.searchsorted(
        cumulative,
        threshold
    )

    rolloff_index = min(
        rolloff_index,
        len(f) - 1
    )

    rolloff = f[rolloff_index]

    # --------------------------------------------------------
    # CREST
    # --------------------------------------------------------

    crest = np.max(mag) / (
        np.mean(mag) + eps
    )

    return {
        "centroid": centroid,
        "spread": spread,
        "flatness": flatness,
        "entropy": entropy,
        "rolloff": rolloff,
        "crest": crest,
    }


# ============================================================
# PEAK DETECTION
# ============================================================

def extract_peaks(frequencies, spectrum):

    eps = 1e-12

    max_freq = min(
        MAX_FREQ,
        frequencies[-1]
    )

    mask = (
        (frequencies >= MIN_FREQ)
        & (frequencies <= max_freq)
    )

    f = frequencies[mask]
    mag = spectrum[mask]

    if len(f) < 2:
        return []

    bin_width = f[1] - f[0]

    min_distance_bins = max(
        1,
        int(
            MIN_PEAK_DISTANCE_HZ
            / bin_width
        )
    )

    peak_indices, properties = find_peaks(
        mag,
        distance=min_distance_bins,
        prominence=np.max(mag) * 0.001
    )

    if len(peak_indices) == 0:
        return []

    peak_frequencies = f[peak_indices]
    peak_amplitudes = mag[peak_indices]

    # Ordiniamo per AMPIEZZA, non per frequenza.
    order = np.argsort(
        peak_amplitudes
    )[::-1]

    order = order[:N_PEAKS]

    peak_frequencies = peak_frequencies[order]
    peak_amplitudes = peak_amplitudes[order]

    # Normalizzazione rispetto al picco più forte
    maximum = np.max(
        peak_amplitudes
    )

    normalized_amplitudes = (
        peak_amplitudes
        / (maximum + eps)
    )

    peaks = []

    for freq, amp in zip(
        peak_frequencies,
        normalized_amplitudes
    ):

        peaks.append(
            (
                float(freq),
                float(amp)
            )
        )

    return peaks


# ============================================================
# SINGLE FILE
# ============================================================

def analyze_file(path):

    audio, sr, truncated = load_audio(path)

    if len(audio) == 0:
        raise ValueError("Empty audio file")

    # --------------------------------------------------------
    # RMS
    # --------------------------------------------------------

    rms = np.sqrt(
        np.mean(
            audio.astype(np.float64) ** 2
        )
    )

    # --------------------------------------------------------
    # SPECTRUM
    # --------------------------------------------------------

    frequencies, spectrum = calculate_average_spectrum(
        audio,
        sr
    )

    descriptors = spectral_descriptors(
        frequencies,
        spectrum
    )

    peaks = extract_peaks(
        frequencies,
        spectrum
    )

    # --------------------------------------------------------
    # RESULT
    # --------------------------------------------------------

    result = {
        "path": str(path),
        "rms": rms,
        "centroid": descriptors["centroid"],
        "spread": descriptors["spread"],
        "flatness": descriptors["flatness"],
        "entropy": descriptors["entropy"],
        "rolloff": descriptors["rolloff"],
        "crest": descriptors["crest"],
        "analysis_seconds": len(audio) / sr,
        "truncated": truncated,
        "analysis_error": ""
    }

    # Pre-compiliamo tutti i 10 picchi
    for i in range(1, N_PEAKS + 1):

        result[
            f"peak_{i:02d}_freq"
        ] = np.nan

        result[
            f"peak_{i:02d}_amp"
        ] = np.nan

    # Inseriamo quelli trovati
    for i, (freq, amp) in enumerate(
        peaks,
        start=1
    ):

        result[
            f"peak_{i:02d}_freq"
        ] = freq

        result[
            f"peak_{i:02d}_amp"
        ] = amp

    return result


# ============================================================
# CHECKPOINT
# ============================================================

def load_completed_paths():

    if not OUTPUT_CSV.exists():
        return set()

    try:

        previous = pd.read_csv(
            OUTPUT_CSV,
            usecols=["path"]
        )

        return set(
            previous["path"]
            .dropna()
            .astype(str)
        )

    except Exception:
        return set()


def append_result(result):

    row = pd.DataFrame(
        [result]
    )

    write_header = (
        not OUTPUT_CSV.exists()
        or OUTPUT_CSV.stat().st_size == 0
    )

    row.to_csv(
        OUTPUT_CSV,
        mode="a",
        header=write_header,
        index=False
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("====================================")
    print("SPECTRAL CORPUS ANALYSIS")
    print("====================================")
    print()

    if not INVENTORY_CSV.exists():

        print(
            f"Inventory not found:\n"
            f"{INVENTORY_CSV}"
        )

        return

    inventory = pd.read_csv(
        INVENTORY_CSV
    )

    # Solo file leggibili nello scan precedente
    inventory = inventory[
        inventory["error"].fillna("") == ""
    ]

    completed = load_completed_paths()

    pending = inventory[
        ~inventory["path"]
        .astype(str)
        .isin(completed)
    ]

    print(
        f"Files in inventory: {len(inventory)}"
    )

    print(
        f"Already analyzed:   {len(completed)}"
    )

    print(
        f"Remaining:          {len(pending)}"
    )

    print()

    success = 0
    errors = 0

    for _, row in tqdm(
        pending.iterrows(),
        total=len(pending),
        desc="Spectral analysis"
    ):

        path = Path(
            row["path"]
        )

        try:

            result = analyze_file(
                path
            )

            success += 1

        except Exception as e:

            result = {
                "path": str(path),
                "rms": np.nan,
                "centroid": np.nan,
                "spread": np.nan,
                "flatness": np.nan,
                "entropy": np.nan,
                "rolloff": np.nan,
                "crest": np.nan,
                "analysis_seconds": np.nan,
                "truncated": False,
                "analysis_error": str(e)
            }

            for i in range(
                1,
                N_PEAKS + 1
            ):

                result[
                    f"peak_{i:02d}_freq"
                ] = np.nan

                result[
                    f"peak_{i:02d}_amp"
                ] = np.nan

            errors += 1

        # checkpoint dopo OGNI file
        append_result(
            result
        )

    print()
    print("====================================")
    print("DONE")
    print("====================================")

    print(
        f"Successfully analyzed: {success}"
    )

    print(
        f"Analysis errors:       {errors}"
    )

    print(
        f"\nDatabase:\n{OUTPUT_CSV}"
    )


if __name__ == "__main__":
    main()