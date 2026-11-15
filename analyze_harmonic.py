from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

import essentia.standard as es

from tqdm import tqdm


# ============================================================
# CONFIG
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

INVENTORY_CSV = PROJECT_ROOT / "corpus_inventory.csv"
OUTPUT_CSV = PROJECT_ROOT / "corpus_harmonic_analysis.csv"

N_HARMONICS = 10

FRAME_SIZE = 4096
HOP_SIZE = 2048

MIN_FREQ = 20.0
MAX_FREQ = 20000.0

PITCH_MIN_FREQ = 40.0
PITCH_MAX_FREQ = 5000.0

# Sotto questa confidence non consideriamo affidabile l'F0
MIN_PITCH_CONFIDENCE = 0.50

# Per non analizzare interamente file molto lunghi
MAX_ANALYSIS_SECONDS = 30.0


# ============================================================
# AUDIO LOADING
# ============================================================

def load_audio(path):

    info = sf.info(path)

    sr = info.samplerate
    total_frames = info.frames

    max_frames = int(
        MAX_ANALYSIS_SECONDS * sr
    )

    if total_frames > max_frames:

        start_frame = (
            total_frames - max_frames
        ) // 2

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

    # stereo / multichannel -> mono
    audio = np.mean(
        audio,
        axis=1
    ).astype(np.float32)

    return audio, sr, truncated


# ============================================================
# ESSENTIA ALGORITHMS
# ============================================================

def create_algorithms(sr):

    window = es.Windowing(
        type="hann",
        zeroPadding=0
    )

    spectrum = es.Spectrum(
        size=FRAME_SIZE
    )

    pitch = es.PitchYinFFT(
        frameSize=FRAME_SIZE,
        sampleRate=sr,
        minFrequency=PITCH_MIN_FREQ,
        maxFrequency=min(
            PITCH_MAX_FREQ,
            sr / 2.0
        )
    )

    spectral_peaks = es.SpectralPeaks(
        sampleRate=sr,
        minFrequency=MIN_FREQ,
        maxFrequency=min(
            MAX_FREQ,
            sr / 2.0
        ),
        maxPeaks=100,
        orderBy="frequency",
        magnitudeThreshold=0
    )

    harmonic_peaks = es.HarmonicPeaks(
        maxHarmonics=N_HARMONICS,
        tolerance=0.20
    )

    inharmonicity = es.Inharmonicity()

    return (
        window,
        spectrum,
        pitch,
        spectral_peaks,
        harmonic_peaks,
        inharmonicity
    )


# ============================================================
# UTILITY
# ============================================================

def safe_median(values):

    if len(values) == 0:
        return np.nan

    return float(
        np.median(values)
    )


def safe_mean(values):

    if len(values) == 0:
        return np.nan

    return float(
        np.mean(values)
    )


# ============================================================
# SINGLE FILE ANALYSIS
# ============================================================

def analyze_file(path):

    audio, sr, truncated = load_audio(
        path
    )

    if len(audio) < FRAME_SIZE:
        raise ValueError(
            "Audio shorter than one analysis frame"
        )

    (
        window,
        spectrum_algorithm,
        pitch_algorithm,
        spectral_peaks_algorithm,
        harmonic_peaks_algorithm,
        inharmonicity_algorithm
    ) = create_algorithms(sr)

    # --------------------------------------------------------
    # AGGREGATED VALUES
    # --------------------------------------------------------

    pitch_values = []
    confidence_values = []

    inharmonicity_values = []
    harmonic_ratio_values = []

    total_frames = 0
    pitched_frames = 0

    # Il frame più affidabile servirà per salvare
    # i 10 harmonic peaks rappresentativi
    best_confidence = -1.0

    best_pitch = np.nan
    best_inharmonicity = np.nan
    best_harmonic_ratio = np.nan

    best_harmonic_freqs = None
    best_harmonic_mags = None

    # --------------------------------------------------------
    # FRAME LOOP
    # --------------------------------------------------------

    for frame in es.FrameGenerator(
        audio,
        frameSize=FRAME_SIZE,
        hopSize=HOP_SIZE,
        startFromZero=True
    ):

        total_frames += 1

        # Hann window
        windowed = window(frame)

        # Magnitude spectrum
        spectrum = spectrum_algorithm(
            windowed
        )

        # ----------------------------------------------------
        # PITCH
        # ----------------------------------------------------

        pitch_hz, confidence = (
            pitch_algorithm(
                spectrum
            )
        )

        confidence = float(
            confidence
        )

        # PitchYinFFT can output a numerical pitch even
        # when confidence is zero, so confidence must
        # always be checked.
        if (
            confidence < MIN_PITCH_CONFIDENCE
            or pitch_hz <= 0
            or not np.isfinite(pitch_hz)
        ):
            continue

        pitched_frames += 1

        pitch_hz = float(
            pitch_hz
        )

        pitch_values.append(
            pitch_hz
        )

        confidence_values.append(
            confidence
        )

        # ----------------------------------------------------
        # SPECTRAL PEAKS
        # ----------------------------------------------------

        peak_freqs, peak_mags = (
            spectral_peaks_algorithm(
                spectrum
            )
        )

        peak_freqs = np.asarray(
            peak_freqs,
            dtype=np.float32
        )

        peak_mags = np.asarray(
            peak_mags,
            dtype=np.float32
        )

        if len(peak_freqs) == 0:
            continue

        # ----------------------------------------------------
        # HARMONIC PEAKS
        # ----------------------------------------------------

        harmonic_freqs, harmonic_mags = (
            harmonic_peaks_algorithm(
                peak_freqs,
                peak_mags,
                pitch_hz
            )
        )

        harmonic_freqs = np.asarray(
            harmonic_freqs,
            dtype=np.float32
        )

        harmonic_mags = np.asarray(
            harmonic_mags,
            dtype=np.float32
        )

        if (
            len(harmonic_freqs) == 0
            or len(harmonic_mags) == 0
        ):
            continue

        # ----------------------------------------------------
        # HARMONIC ENERGY RATIO
        # ----------------------------------------------------

        total_peak_energy = np.sum(
            peak_mags ** 2
        )

        harmonic_energy = np.sum(
            harmonic_mags ** 2
        )

        if total_peak_energy > 0:

            harmonic_ratio = (
                harmonic_energy
                / total_peak_energy
            )

        else:

            harmonic_ratio = np.nan

        if np.isfinite(
            harmonic_ratio
        ):

            harmonic_ratio_values.append(
                float(harmonic_ratio)
            )

        # ----------------------------------------------------
        # INHARMONICITY
        # ----------------------------------------------------

        frame_inharmonicity = np.nan

        # Richiediamo almeno la fondamentale rilevata
        if (
            len(harmonic_mags) > 0
            and harmonic_mags[0] > 0
            and harmonic_freqs[0] > 0
        ):

            try:

                frame_inharmonicity = float(
                    inharmonicity_algorithm(
                        harmonic_freqs,
                        harmonic_mags
                    )
                )

                if np.isfinite(
                    frame_inharmonicity
                ):

                    inharmonicity_values.append(
                        frame_inharmonicity
                    )

            except Exception:
                pass

        # ----------------------------------------------------
        # BEST FRAME
        # ----------------------------------------------------

        if confidence > best_confidence:

            best_confidence = confidence

            best_pitch = pitch_hz

            best_harmonic_freqs = (
                harmonic_freqs.copy()
            )

            best_harmonic_mags = (
                harmonic_mags.copy()
            )

            best_inharmonicity = (
                frame_inharmonicity
            )

            best_harmonic_ratio = (
                harmonic_ratio
            )

    # ========================================================
    # RESULT
    # ========================================================

    result = {
        "path": str(path),

        "sample_rate": sr,

        "analysis_seconds": (
            len(audio) / sr
        ),

        "truncated": truncated,

        "total_frames": total_frames,

        "pitched_frames": pitched_frames,

        "pitched_frame_ratio": (
            pitched_frames / total_frames
            if total_frames > 0
            else 0.0
        ),

        # Pitch statistics
        "pitch_median_hz":
            safe_median(
                pitch_values
            ),

        "pitch_mean_hz":
            safe_mean(
                pitch_values
            ),

        "pitch_confidence_median":
            safe_median(
                confidence_values
            ),

        "pitch_confidence_max":
            (
                best_confidence
                if best_confidence >= 0
                else np.nan
            ),

        # Best frame
        "best_pitch_hz":
            best_pitch,

        # Inharmonicity
        "inharmonicity_median":
            safe_median(
                inharmonicity_values
            ),

        "inharmonicity_mean":
            safe_mean(
                inharmonicity_values
            ),

        "best_inharmonicity":
            best_inharmonicity,

        # Harmonic energy
        "harmonic_ratio_median":
            safe_median(
                harmonic_ratio_values
            ),

        "harmonic_ratio_mean":
            safe_mean(
                harmonic_ratio_values
            ),

        "best_harmonic_ratio":
            best_harmonic_ratio,

        "analysis_error": ""
    }

    # ========================================================
    # PREPARE 10 HARMONIC COLUMNS
    # ========================================================

    for i in range(
        1,
        N_HARMONICS + 1
    ):

        result[
            f"harmonic_{i:02d}_freq"
        ] = np.nan

        result[
            f"harmonic_{i:02d}_amp"
        ] = np.nan

        result[
            f"harmonic_{i:02d}_ratio"
        ] = np.nan

    # ========================================================
    # SAVE BEST FRAME HARMONICS
    # ========================================================

    if (
        best_harmonic_freqs is not None
        and best_harmonic_mags is not None
        and np.isfinite(best_pitch)
        and best_pitch > 0
    ):

        max_magnitude = np.max(
            best_harmonic_mags
        )

        for i in range(
            min(
                N_HARMONICS,
                len(best_harmonic_freqs)
            )
        ):

            freq = float(
                best_harmonic_freqs[i]
            )

            mag = float(
                best_harmonic_mags[i]
            )

            result[
                f"harmonic_{i + 1:02d}_freq"
            ] = freq

            # Normalized amplitude
            if max_magnitude > 0:

                result[
                    f"harmonic_{i + 1:02d}_amp"
                ] = (
                    mag
                    / max_magnitude
                )

            # Ratio relative to F0
            result[
                f"harmonic_{i + 1:02d}_ratio"
            ] = (
                freq
                / best_pitch
            )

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
# ERROR RESULT
# ============================================================

def make_error_result(
    path,
    error
):

    result = {
        "path": str(path),

        "sample_rate": np.nan,
        "analysis_seconds": np.nan,
        "truncated": False,

        "total_frames": 0,
        "pitched_frames": 0,
        "pitched_frame_ratio": 0,

        "pitch_median_hz": np.nan,
        "pitch_mean_hz": np.nan,

        "pitch_confidence_median":
            np.nan,

        "pitch_confidence_max":
            np.nan,

        "best_pitch_hz":
            np.nan,

        "inharmonicity_median":
            np.nan,

        "inharmonicity_mean":
            np.nan,

        "best_inharmonicity":
            np.nan,

        "harmonic_ratio_median":
            np.nan,

        "harmonic_ratio_mean":
            np.nan,

        "best_harmonic_ratio":
            np.nan,

        "analysis_error":
            str(error)
    }

    for i in range(
        1,
        N_HARMONICS + 1
    ):

        result[
            f"harmonic_{i:02d}_freq"
        ] = np.nan

        result[
            f"harmonic_{i:02d}_amp"
        ] = np.nan

        result[
            f"harmonic_{i:02d}_ratio"
        ] = np.nan

    return result


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print(
        "===================================="
    )
    print(
        "ESSENTIA HARMONIC ANALYSIS"
    )
    print(
        "===================================="
    )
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

    # Only files successfully read
    # in the original inventory scan
    inventory = inventory[
        inventory[
            "error"
        ].fillna("") == ""
    ]

    completed = (
        load_completed_paths()
    )

    pending = inventory[
        ~inventory[
            "path"
        ]
        .astype(str)
        .isin(completed)
    ]

    print(
        f"Files in inventory: "
        f"{len(inventory)}"
    )

    print(
        f"Already analyzed:   "
        f"{len(completed)}"
    )

    print(
        f"Remaining:          "
        f"{len(pending)}"
    )

    print()

    success = 0
    errors = 0

    for _, row in tqdm(
        pending.iterrows(),
        total=len(pending),
        desc="Harmonic analysis"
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

            result = (
                make_error_result(
                    path,
                    e
                )
            )

            errors += 1

        # checkpoint after every file
        append_result(
            result
        )

    print()
    print(
        "===================================="
    )
    print(
        "DONE"
    )
    print(
        "===================================="
    )

    print(
        f"Successfully analyzed: "
        f"{success}"
    )

    print(
        f"Analysis errors:       "
        f"{errors}"
    )

    print()
    print(
        f"Database:\n"
        f"{OUTPUT_CSV}"
    )


if __name__ == "__main__":
    main()