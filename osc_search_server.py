from pathlib import Path
from itertools import combinations
import re
import shutil
import subprocess

import numpy as np
import pandas as pd
import soundfile as sf

from scipy.optimize import linear_sum_assignment
from scipy.signal import stft, istft

from pythonosc.dispatcher import Dispatcher
from pythonosc.osc_server import ThreadingOSCUDPServer
from pythonosc.udp_client import SimpleUDPClient


# ============================================================
# CONFIG
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

ANALYSIS_CSV = (
    PROJECT_ROOT
    / "corpus_analysis.csv"
)

HARMONIC_CSV = (
    PROJECT_ROOT
    / "corpus_harmonic_analysis.csv"
)

PHYSICAL_CSV = (
    PROJECT_ROOT
    / "physical_modes.csv"
)

RESULTS_ROOT = (
    PROJECT_ROOT
    / "results"
)

ESSENTIA_RENDER_DIR = (
    RESULTS_ROOT
    / "current_essentia"
)

SPECTRAL_PREVIEW_DIR = (
    RESULTS_ROOT
    / "current_spectral"
)


# Max -> Python
HOST = "127.0.0.1"
PORT = 9988


# Python -> Max
MAX_HOST = "127.0.0.1"
MAX_PORT = 9990


# ============================================================
# STANDARD SEARCH SETTINGS
# ============================================================

N_PEAKS = 10
TOP_N = 10

AMPLITUDE_WEIGHT = 0.10


# ============================================================
# PHYSICAL MODEL SETTINGS
# ============================================================

PHYSICAL_TOP_N = 10

# We can now use up to all 20 modes in the physical database
PHYSICAL_MATCH_MODES = 12

# Number of modes returned to Max
PHYSICAL_OUTPUT_MODES = 10


# ============================================================
# TRANSFORMATION SETTINGS
# ============================================================

TRANSFORM_MODE = "pitch_shift"

WARP_STRENGTH = 0.75
MAX_WARP_CENTS = 200.0

EXAGGERATE_STRENGTH = 1.5
EXAGGERATE_MAX_CENTS = 700.0

WARP_FFT_SIZE = 4096
WARP_HOP_SIZE = 1024


# ============================================================
# RUBBER BAND
# ============================================================

RUBBERBAND = shutil.which(
    "rubberband"
)

if RUBBERBAND is None:

    raise RuntimeError(
        "Rubber Band not found. "
        "Install it with: brew install rubberband"
    )


# ============================================================
# OSC CLIENT TO MAX
# ============================================================

max_client = SimpleUDPClient(
    MAX_HOST,
    MAX_PORT
)


# ============================================================
# LOAD DATABASES
# ============================================================

print()
print("====================================")
print("LOADING DATABASES")
print("====================================")


# ------------------------------------------------------------
# SPECTRAL DATABASE
# ------------------------------------------------------------

print()
print("Loading spectral database...")

DF = pd.read_csv(
    ANALYSIS_CSV
)

print(
    f"Loaded {len(DF)} spectral samples."
)


# ------------------------------------------------------------
# ESSENTIA DATABASE
# ------------------------------------------------------------

print()
print("Loading Essentia harmonic database...")

HDF = pd.read_csv(
    HARMONIC_CSV
)

print(
    f"Loaded {len(HDF)} harmonic samples."
)


# ------------------------------------------------------------
# PHYSICAL DATABASE
# ------------------------------------------------------------

print()
print("Loading physical modes database...")

PHYS_DF = pd.read_csv(
    PHYSICAL_CSV
)

print(
    f"Loaded {len(PHYS_DF)} physical configurations."
)


PHYSICAL_MODE_COLS = sorted(
    [
        column
        for column in PHYS_DF.columns
        if column.startswith("mode_")
    ]
)

print(
    f"Detected {len(PHYSICAL_MODE_COLS)} "
    f"physical mode columns."
)


# ============================================================
# ESSENTIA HARMONIC FREQUENCY COLUMNS
# ============================================================

def find_harmonic_freq_columns(df):

    found = []

    for column in df.columns:

        name = column.lower()

        if (
            "harmonic" in name
            and "freq" in name
        ):

            match = re.search(
                r"(\d+)",
                name
            )

            if match:

                index = int(
                    match.group(1)
                )

            else:

                index = 999

            found.append(
                (
                    index,
                    column
                )
            )

    found.sort(
        key=lambda x:
        x[0]
    )

    return [
        column
        for _, column in found
    ]


HARMONIC_FREQ_COLS = (
    find_harmonic_freq_columns(
        HDF
    )
)


print()
print(
    "Detected Essentia harmonic frequency columns:"
)

for column in HARMONIC_FREQ_COLS:

    print(
        " ",
        column
    )


if len(HARMONIC_FREQ_COLS) == 0:

    raise RuntimeError(
        "No harmonic frequency columns detected."
    )


# ============================================================
# CONVERSIONS
# ============================================================

def hz_to_cents(freq):

    freq = np.asarray(
        freq,
        dtype=float
    )

    return (
        1200.0
        * np.log2(freq)
    )


def hz_to_midicents(freq):

    freq = np.asarray(
        freq,
        dtype=float
    )

    return (
        6900.0
        +
        1200.0
        * np.log2(
            freq / 440.0
        )
    )


def midicents_to_hz(midicents):

    midicents = np.asarray(
        midicents,
        dtype=float
    )

    return (
        440.0
        *
        2.0 ** (
            (midicents - 6900.0)
            / 1200.0
        )
    )


# ============================================================
# CONFIDENCE
# ============================================================

def spectral_score_to_confidence(
    score
):

    return (
        1.0
        /
        (
            1.0
            +
            float(score)
        )
    )


def cents_to_confidence(
    rms_cents
):

    return (
        1.0
        /
        (
            1.0
            +
            float(rms_cents)
            / 100.0
        )
    )


# ============================================================
# SPECTRAL RELATIVE SEARCH
# ============================================================

def get_peaks(row):

    peaks = []

    for i in range(
        1,
        N_PEAKS + 1
    ):

        freq = row.get(
            f"peak_{i:02d}_freq"
        )

        amp = row.get(
            f"peak_{i:02d}_amp"
        )

        if (
            pd.notna(freq)
            and pd.notna(amp)
            and float(freq) > 0
        ):

            peaks.append(
                (
                    float(freq),
                    float(amp)
                )
            )

    peaks.sort(
        key=lambda x:
        x[0]
    )

    return peaks


def prepare_target_relative(
    midicents
):

    values = np.array(
        sorted(midicents),
        dtype=float
    )

    return (
        values
        - values[0]
    )


def score_combination(
    target,
    combination
):

    freqs = np.array(
        [
            x[0]
            for x in combination
        ],
        dtype=float
    )

    amps = np.array(
        [
            x[1]
            for x in combination
        ],
        dtype=float
    )


    candidate_cents = (
        hz_to_cents(
            freqs
        )
    )


    candidate_cents = (
        candidate_cents
        - candidate_cents[0]
    )


    errors = (
        candidate_cents
        - target
    )


    rms_cents = np.sqrt(
        np.mean(
            errors ** 2
        )
    )


    interval_score = (
        rms_cents
        / 1200.0
    )


    amplitude_penalty = np.mean(
        1.0
        - amps
    )


    total_score = (
        interval_score
        +
        AMPLITUDE_WEIGHT
        * amplitude_penalty
    )


    return (
        float(total_score),
        float(rms_cents)
    )


def note_set_distance(
    target,
    row
):

    peaks = get_peaks(
        row
    )

    n_notes = len(
        target
    )


    if len(peaks) < n_notes:

        return None


    best = None


    for combo in combinations(
        peaks,
        n_notes
    ):

        (
            score,
            rms_cents
        ) = score_combination(
            target,
            combo
        )


        if (
            best is None
            or score < best["score"]
        ):

            best = {
                "score":
                    score,

                "rms_cents":
                    rms_cents
            }


    return best


def search_notes(
    midicents
):

    target = (
        prepare_target_relative(
            midicents
        )
    )


    results = []


    for _, row in DF.iterrows():

        error = row.get(
            "analysis_error",
            ""
        )


        if (
            pd.notna(error)
            and str(error).strip()
        ):

            continue


        result = note_set_distance(
            target,
            row
        )


        if result is None:

            continue


        confidence = (
            spectral_score_to_confidence(
                result["score"]
            )
        )


        results.append(
            {
                "path":
                    row["path"],

                "score":
                    result["score"],

                "confidence":
                    confidence
            }
        )


    results.sort(
        key=lambda x:
        x["score"]
    )


    return results[:TOP_N]


# ============================================================
# ESSENTIA ABSOLUTE SEARCH
# ============================================================

def get_essentia_harmonics(
    row
):

    frequencies = []


    for column in HARMONIC_FREQ_COLS:

        value = row.get(
            column
        )


        if pd.isna(value):

            continue


        try:

            value = float(
                value
            )

        except Exception:

            continue


        if (
            value > 0
            and value < 20000
        ):

            frequencies.append(
                value
            )


    frequencies.sort()


    return frequencies


def essentia_absolute_distance(
    target_midicents,
    row
):

    frequencies = (
        get_essentia_harmonics(
            row
        )
    )


    if (
        len(frequencies)
        <
        len(target_midicents)
    ):

        return None


    target = np.array(
        target_midicents,
        dtype=float
    )


    candidate_midicents = (
        hz_to_midicents(
            np.array(
                frequencies,
                dtype=float
            )
        )
    )


    cost_matrix = np.abs(
        target[:, None]
        -
        candidate_midicents[
            None,
            :
        ]
    )


    (
        target_indices,
        candidate_indices
    ) = linear_sum_assignment(
        cost_matrix
    )


    matched_target = (
        target[
            target_indices
        ]
    )


    matched_candidate = (
        candidate_midicents[
            candidate_indices
        ]
    )


    matched_source_freqs = (
        np.array(
            frequencies,
            dtype=float
        )[
            candidate_indices
        ]
    )


    matched_target_freqs = (
        midicents_to_hz(
            matched_target
        )
    )


    errors = (
        matched_candidate
        -
        matched_target
    )


    rms_cents = np.sqrt(
        np.mean(
            errors ** 2
        )
    )


    shift_cents = np.mean(
        matched_target
        -
        matched_candidate
    )


    return {
        "rms_cents":
            float(
                rms_cents
            ),

        "shift_cents":
            float(
                shift_cents
            ),

        "source_freqs":
            matched_source_freqs.tolist(),

        "target_freqs":
            matched_target_freqs.tolist()
    }


def search_notes_essentia(
    midicents,
    candidate_paths=None,
    top_n=TOP_N
):

    results = []

    # candidate_paths: limita la ricerca (es. filtro per etichetta PANNs)
    rows = (
        HDF
        if candidate_paths is None
        else HDF[HDF["path"].isin(candidate_paths)]
    )


    for _, row in rows.iterrows():

        result = (
            essentia_absolute_distance(
                midicents,
                row
            )
        )


        if result is None:

            continue


        confidence = (
            cents_to_confidence(
                result[
                    "rms_cents"
                ]
            )
        )


        results.append(
            {
                "path":
                    row["path"],

                "rms_cents":
                    result[
                        "rms_cents"
                    ],

                "shift_cents":
                    result[
                        "shift_cents"
                    ],

                "source_freqs":
                    result[
                        "source_freqs"
                    ],

                "target_freqs":
                    result[
                        "target_freqs"
                    ],

                "confidence":
                    confidence
            }
        )


    results.sort(
        key=lambda x:
        x["rms_cents"]
    )


    return results[:top_n]


# ============================================================
# PHYSICAL SEARCH
# ============================================================

def get_physical_modes(
    row
):

    modes = []


    for column in PHYSICAL_MODE_COLS:

        value = row.get(
            column
        )


        if pd.isna(value):

            continue


        try:

            value = float(
                value
            )

        except Exception:

            continue


        if value > 0:

            modes.append(
                value
            )


    modes = sorted(
        modes
    )


    return np.array(
        modes,
        dtype=float
    )


def find_best_physical_match(
    target_relative,
    modes
):

    n_notes = len(
        target_relative
    )


    search_modes = modes[
        :PHYSICAL_MATCH_MODES
    ]


    if len(search_modes) < n_notes:

        return None


    best = None


    indices = range(
        len(search_modes)
    )


    for combo_indices in combinations(
        indices,
        n_notes
    ):

        combo_indices = np.array(
            combo_indices,
            dtype=int
        )


        combo_freqs = (
            search_modes[
                combo_indices
            ]
        )


        combo_cents = (
            1200.0
            * np.log2(
                combo_freqs
                / combo_freqs[0]
            )
        )


        errors = (
            combo_cents
            -
            target_relative
        )


        rms_cents = np.sqrt(
            np.mean(
                errors ** 2
            )
        )


        if (
            best is None
            or rms_cents
            <
            best[
                "rms_cents"
            ]
        ):

            best = {
                "rms_cents":
                    float(
                        rms_cents
                    ),

                "combo_indices":
                    combo_indices.tolist()
            }


    return best


def build_physical_spectrum(
    bach_root,
    modes,
    anchor_index
):

    anchor_freq = (
        modes[
            anchor_index
        ]
    )


    output_freqs = (
        modes[
            anchor_index:
            anchor_index
            +
            PHYSICAL_OUTPUT_MODES
        ]
    )


    relative_cents = (
        1200.0
        * np.log2(
            output_freqs
            / anchor_freq
        )
    )


    output_midicents = (
        float(
            bach_root
        )
        +
        relative_cents
    )


    return (
        output_midicents.tolist()
    )


def search_physical_chords(
    midicents
):

    sorted_target = np.array(
        sorted(midicents),
        dtype=float
    )


    bach_root = float(
        sorted_target[0]
    )


    target_relative = (
        sorted_target
        -
        bach_root
    )


    results = []


    for _, row in PHYS_DF.iterrows():

        modes = get_physical_modes(
            row
        )


        if len(modes) < len(
            target_relative
        ):

            continue


        match = (
            find_best_physical_match(
                target_relative,
                modes
            )
        )


        if match is None:

            continue


        anchor_index = (
            match[
                "combo_indices"
            ][0]
        )


        spectrum = (
            build_physical_spectrum(
                bach_root,
                modes,
                anchor_index
            )
        )


        results.append(
            {
                "object_id":
                    str(
                        row[
                            "object_id"
                        ]
                    ),

                "material":
                    str(
                        row[
                            "material"
                        ]
                    ),

                "rms_cents":
                    match[
                        "rms_cents"
                    ],

                "spectrum":
                    spectrum,

                "anchor_index":
                    anchor_index
            }
        )


    results.sort(
        key=lambda x:
        x["rms_cents"]
    )


    return (
        results[
            :PHYSICAL_TOP_N
        ]
    )


# ============================================================
# RUBBER BAND PITCH SHIFT
# ============================================================

def render_pitch_shift(
    source_path,
    output_path,
    shift_cents
):

    source_path = Path(
        source_path
    )

    output_path = Path(
        output_path
    )


    if not source_path.exists():

        print(
            "Source file missing:",
            source_path
        )

        return False


    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )


    if abs(
        shift_cents
    ) < 0.01:

        try:

            shutil.copy2(
                source_path,
                output_path
            )

            return True

        except Exception as e:

            print(
                "Copy error:",
                e
            )

            return False


    shift_semitones = (
        shift_cents
        / 100.0
    )


    command = [
        RUBBERBAND,
        "-3",
        "-q",
        "-p",
        str(
            shift_semitones
        ),
        str(
            source_path
        ),
        str(
            output_path
        )
    ]


    try:

        subprocess.run(
            command,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            timeout=20
        )

    except subprocess.TimeoutExpired:

        print()
        print(
            "Rubber Band TIMEOUT:"
        )

        print(
            source_path
        )

        return False

    except subprocess.CalledProcessError as e:

        print()
        print(
            "Rubber Band error:"
        )

        print(
            source_path
        )

        print(
            e.stderr
        )

        return False


    return (
        output_path.exists()
        and output_path.stat().st_size > 0
    )


# ============================================================
# SPECTRAL WARP
# ============================================================

def render_spectral_warp(
    source_path,
    output_path,
    source_freqs,
    target_freqs,
    strength=WARP_STRENGTH,
    max_cents=MAX_WARP_CENTS
):

    source_path = Path(
        source_path
    )

    output_path = Path(
        output_path
    )


    if not source_path.exists():

        print(
            "Source missing:",
            source_path
        )

        return False


    try:

        audio, sr = sf.read(
            source_path,
            always_2d=True
        )

    except Exception as e:

        print(
            "SoundFile read error:",
            e
        )

        return False


    nyquist = (
        sr / 2.0
    )


    source_freqs = np.asarray(
        source_freqs,
        dtype=float
    )

    target_freqs = np.asarray(
        target_freqs,
        dtype=float
    )


    order = np.argsort(
        source_freqs
    )


    source_freqs = (
        source_freqs[
            order
        ]
    )

    target_freqs = (
        target_freqs[
            order
        ]
    )


    warp_cents = (
        1200.0
        *
        np.log2(
            target_freqs
            /
            source_freqs
        )
    )


    warp_cents *= strength

    warp_cents = np.clip(
        warp_cents,
        -max_cents,
        max_cents
    )


    warped_target_freqs = (
        source_freqs
        *
        2.0 ** (
            warp_cents
            /
            1200.0
        )
    )


    valid = (
        (source_freqs > 0)
        &
        (source_freqs < nyquist)
        &
        (warped_target_freqs > 0)
        &
        (warped_target_freqs < nyquist)
    )


    source_freqs = (
        source_freqs[
            valid
        ]
    )


    warped_target_freqs = (
        warped_target_freqs[
            valid
        ]
    )


    if len(
        source_freqs
    ) < 2:

        print(
            "Not enough warp control points."
        )

        return False


    source_ctrl = np.concatenate(
        (
            [0.0],
            source_freqs,
            [nyquist]
        )
    )


    target_ctrl = np.concatenate(
        (
            [0.0],
            warped_target_freqs,
            [nyquist]
        )
    )


    # Enforce monotonicity

    for i in range(
        1,
        len(
            target_ctrl
        )
    ):

        if (
            target_ctrl[i]
            <=
            target_ctrl[
                i - 1
            ]
        ):

            target_ctrl[i] = (
                target_ctrl[
                    i - 1
                ]
                +
                0.01
            )


    target_ctrl[-1] = (
        nyquist
    )


    print(
        "    warp controls:"
    )


    for src, dst in zip(
        source_ctrl,
        target_ctrl
    ):

        if (
            src <= 0
            or src >= nyquist
        ):

            continue


        cents = (
            1200.0
            *
            np.log2(
                dst / src
            )
        )


        print(
            f"      "
            f"{src:.1f} Hz "
            f"-> "
            f"{dst:.1f} Hz "
            f"({cents:+.1f} cents)"
        )


    output_channels = []


    for channel in range(
        audio.shape[1]
    ):

        x = audio[
            :,
            channel
        ]


        frequencies, times, spectrum = (
            stft(
                x,
                fs=sr,
                nperseg=WARP_FFT_SIZE,
                noverlap=(
                    WARP_FFT_SIZE
                    -
                    WARP_HOP_SIZE
                ),
                boundary="zeros",
                padded=True
            )
        )


        source_lookup = np.interp(
            frequencies,
            target_ctrl,
            source_ctrl
        )


        warped_spectrum = np.zeros_like(
            spectrum
        )


        for frame in range(
            spectrum.shape[1]
        ):

            real_part = np.interp(
                source_lookup,
                frequencies,
                spectrum[
                    :,
                    frame
                ].real
            )


            imag_part = np.interp(
                source_lookup,
                frequencies,
                spectrum[
                    :,
                    frame
                ].imag
            )


            warped_spectrum[
                :,
                frame
            ] = (
                real_part
                +
                1j
                * imag_part
            )


        _, y = istft(
            warped_spectrum,
            fs=sr,
            nperseg=WARP_FFT_SIZE,
            noverlap=(
                WARP_FFT_SIZE
                -
                WARP_HOP_SIZE
            )
        )


        if len(y) > len(x):

            y = y[
                :len(x)
            ]


        elif len(y) < len(x):

            y = np.pad(
                y,
                (
                    0,
                    len(x)
                    -
                    len(y)
                )
            )


        output_channels.append(
            y
        )


    output_audio = np.stack(
        output_channels,
        axis=1
    )


    peak = np.max(
        np.abs(
            output_audio
        )
    )


    if peak > 0.999:

        output_audio = (
            output_audio
            /
            peak
            *
            0.999
        )


    try:

        sf.write(
            output_path,
            output_audio,
            sr,
            subtype="PCM_24"
        )

    except Exception as e:

        print(
            "SoundFile write error:",
            e
        )

        return False


    return (
        output_path.exists()
        and output_path.stat().st_size > 0
    )


# ============================================================
# ESSENTIA OUTPUT DIRECTORY
# ============================================================

def prepare_essentia_render_dir():

    ESSENTIA_RENDER_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


    for path in ESSENTIA_RENDER_DIR.iterdir():

        if path.is_file():

            try:

                path.unlink()

            except Exception as e:

                print(
                    "Could not remove:",
                    path,
                    e
                )


# ============================================================
# RENDER ESSENTIA RESULTS
# ============================================================

def render_essentia_results(
    results
):

    prepare_essentia_render_dir()


    rendered_results = []


    print()
    print(
        "Rendering candidates..."
    )

    print(
        "Transform:",
        TRANSFORM_MODE
    )


    for rank, result in enumerate(
        results,
        start=1
    ):

        source_path = Path(
            result["path"]
        )


        output_path = (
            ESSENTIA_RENDER_DIR
            /
            f"{rank:02d}.wav"
        )


        print()
        print(
            f"{rank:02d}"
        )


        # ----------------------------------------------------
        # GLOBAL PITCH SHIFT
        # ----------------------------------------------------

        if (
            TRANSFORM_MODE
            ==
            "pitch_shift"
        ):

            shift_cents = float(
                result[
                    "shift_cents"
                ]
            )


            print(
                f"    pitch shift: "
                f"{shift_cents:+.2f} cents"
            )


            success = (
                render_pitch_shift(
                    source_path,
                    output_path,
                    shift_cents
                )
            )


        # ----------------------------------------------------
        # SPECTRAL WARP
        # ----------------------------------------------------

        elif (
            TRANSFORM_MODE
            ==
            "spectral_warp"
        ):

            success = (
                render_spectral_warp(
                    source_path,
                    output_path,
                    result[
                        "source_freqs"
                    ],
                    result[
                        "target_freqs"
                    ]
                )
            )

        elif (
            TRANSFORM_MODE
            ==
            "spectral_exaggerate"
    ):

            success = (
                render_spectral_warp(
                    source_path,
                    output_path,
                    result[
                    "source_freqs"
                    ],
                    result[
                    "target_freqs"
                    ],
                    strength=EXAGGERATE_STRENGTH,
                    max_cents=EXAGGERATE_MAX_CENTS
            )
        )


        else:

            success = False


        if not success:

            print(
                "    RENDER FAILED"
            )

            continue


        rendered_results.append(
            {
                "path":
                    str(
                        output_path
                    ),

                "confidence":
                    result[
                        "confidence"
                    ]
            }
        )


    return rendered_results

# ============================================================
# SPECTRAL PREVIEW DIRECTORY
# ============================================================

def prepare_spectral_preview_dir():

    SPECTRAL_PREVIEW_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    for path in SPECTRAL_PREVIEW_DIR.iterdir():

        if path.is_file() or path.is_symlink():

            try:
                path.unlink()

            except Exception as e:

                print(
                    "Could not remove:",
                    path,
                    e
                )


def save_spectral_preview(
    results
):

    prepare_spectral_preview_dir()

    print()
    print(
        "Saving spectral preview..."
    )

    for rank, result in enumerate(
        results,
        start=1
    ):

        source_path = Path(
            result["path"]
        )

        if not source_path.exists():

            print(
                "Missing source:",
                source_path
            )

            continue

        output_path = (
            SPECTRAL_PREVIEW_DIR
            /
            f"{rank:02d}{source_path.suffix}"
        )

        try:

            output_path.symlink_to(
                source_path
            )

        except Exception as e:

            print(
                "Could not create symlink:",
                source_path,
                e
            )

    print(
        "Spectral preview:",
        SPECTRAL_PREVIEW_DIR
    )

# ============================================================
# SAMPLE RESULTS -> MAX
# ============================================================

def send_results_to_max(
    results
):

    max_client.send_message(
        "/results_start",
        len(results)
    )


    for rank, result in enumerate(
        results,
        start=1
    ):

        max_client.send_message(
            "/result",
            [
                rank,

                str(
                    result[
                        "path"
                    ]
                ),

                float(
                    result[
                        "confidence"
                    ]
                )
            ]
        )


    max_client.send_message(
        "/results_done",
        len(results)
    )


# ============================================================
# PHYSICAL RESULTS -> MAX
# ============================================================

def send_physical_results_to_max(
    results
):

    max_client.send_message(
        "/physical_results_start",
        len(results)
    )


    for rank, result in enumerate(
        results,
        start=1
    ):

        message = [
            rank
        ]


        message.extend(
            [
                float(x)
                for x in result[
                    "spectrum"
                ]
            ]
        )


        max_client.send_message(
            "/physical_result",
            message
        )


    max_client.send_message(
        "/physical_results_done",
        len(results)
    )


# ============================================================
# SET TRANSFORM
# ============================================================

def handle_set_transform(
    address,
    *args
):

    global TRANSFORM_MODE


    if not args:

        return


    mode = str(
        args[0]
    ).lower()


    if mode not in [
        "pitch_shift",
        "spectral_warp",
        "spectral_exaggerate"
    ]:

        print(
            "Unknown transform:",
            mode
        )

        return


    TRANSFORM_MODE = mode


    print()
    print(
        "TRANSFORM MODE:",
        TRANSFORM_MODE
    )


# ============================================================
# SPECTRAL HANDLER
# ============================================================

def handle_search_notes(
    address,
    *args
):

    try:

        midicents = [
            float(x)
            for x in args
        ]

    except Exception:

        print(
            "Invalid spectral OSC arguments:",
            args
        )

        return


    if len(
        midicents
    ) < 2:

        print(
            "Need at least 2 notes."
        )

        return


    print()
    print(
        "===================================="
    )

    print(
        "SPECTRAL RELATIVE SEARCH"
    )

    print(
        "===================================="
    )


    print(
        "Received:",
        midicents
    )


    max_client.send_message(
        "/status",
        "searching"
    )


    results = search_notes(
    midicents
    )

    save_spectral_preview(
    results
    )

    send_results_to_max(
    results
    )


    max_client.send_message(
        "/status",
        "ready"
    )


# ============================================================
# ESSENTIA HANDLER
# ============================================================

def handle_search_notes_essentia(
    address,
    *args
):

    try:

        midicents = [
            float(x)
            for x in args
        ]

    except Exception:

        print(
            "Invalid Essentia OSC arguments:",
            args
        )

        return


    if len(
        midicents
    ) < 1:

        print(
            "Need at least 1 note."
        )

        return


    print()
    print(
        "===================================="
    )

    print(
        "ESSENTIA ABSOLUTE SEARCH"
    )

    print(
        "===================================="
    )


    print(
        "Received:",
        midicents
    )


    max_client.send_message(
        "/status",
        "searching"
    )


    results = (
        search_notes_essentia(
            midicents
        )
    )


    rendered_results = (
        render_essentia_results(
            results
        )
    )


    send_results_to_max(
        rendered_results
    )


    max_client.send_message(
        "/status",
        "ready"
    )


# ============================================================
# PHYSICAL CHORD HANDLER
# ============================================================

def handle_search_physical_chords(
    address,
    *args
):

    try:

        midicents = sorted(set(
        float(x)
        for x in args
    ))

    except Exception:

        print(
            "Invalid physical OSC arguments:",
            args
        )

        return


    if len(
        midicents
    ) < 2:

        print(
            "Need at least 2 notes."
        )

        return


    print()
    print(
        "===================================="
    )

    print(
        "PHYSICAL CHORD SEARCH"
    )

    print(
        "===================================="
    )


    print(
        "Received:",
        midicents
    )


    print(
        "Relative target:",
        prepare_target_relative(
            midicents
        ).tolist()
    )


    max_client.send_message(
        "/status",
        "searching"
    )


    results = (
        search_physical_chords(
            midicents
        )
    )


    print()
    print(
        f"Found "
        f"{len(results)} "
        f"physical spectra."
    )


    for rank, result in enumerate(
        results,
        start=1
    ):

        print()
        print(
            f"{rank:02d} "
            f"object="
            f"{result['object_id']} "
            f"material="
            f"{result['material']} "
            f"rms="
            f"{result['rms_cents']:.2f} "
            f"anchor="
            f"{result['anchor_index']}"
        )

        print(
            "   spectrum:",
            [
                round(
                    x,
                    2
                )
                for x in result[
                    "spectrum"
                ]
            ]
        )


    send_physical_results_to_max(
        results
    )


    max_client.send_message(
        "/status",
        "ready"
    )


# ============================================================
# PANNS + RICERCA UNIFICATA /search
# ============================================================
#
#   /search essentia mc1 mc2 ...            note (midicents), come /search_notes_essentia
#   /search panns <path>                    sample più simili a un file audio
#   /search tag <etichetta>                 sample con la probabilità più alta per l'etichetta
#   /search hybrid <path> mc1 mc2 ...       candidati Essentia riordinati per somiglianza PANNs
#
# A essentia, panns e hybrid si può aggiungere in fondo:  tag <etichetta>
# per limitare la ricerca ai sample di quell'etichetta. Le etichette con
# spazi si possono scrivere con _ (Drum_machine) o così come sono.
#
# Risposte a Max: le stesse delle altre ricerche
# (/results_start, /result rank path confidence, /results_done, /status).
# essentia e hybrid: file renderizzati in results/current_essentia/ (con /set_transform).
# panns e tag: path originali, preview (symlink) in results/current_panns/.

PANNS_DIR = (
    PROJECT_ROOT
    / "panns"
)

PANNS_PREVIEW_DIR = (
    RESULTS_ROOT
    / "current_panns"
)

# Quanti sample tiene un filtro per etichetta (i più probabili)
TAG_POOL = 2000

# Modalità hybrid: candidati Essentia da riordinare e peso della somiglianza PANNs
HYBRID_POOL = 200
HYBRID_PANNS_WEIGHT = 0.5


print()
print("Loading PANNs database...")

try:
    from panns_store import PannsStore

    PANNS = PannsStore(
        PANNS_DIR
    )

    print(
        f"Loaded {len(PANNS)} PANNs embeddings."
    )

except Exception as e:
    PANNS = None
    print(
        "PANNs non disponibile:",
        e
    )


# Modello per i file esterni (es. current_essentia/01.wav, registrazioni dal vivo).
# Gira in un processo separato (panns_worker.py): PyTorch usato dentro il
# server si bloccava. Se il worker non risponde entro PANNS_TIMEOUT secondi
# viene riavviato e la ricerca finisce con /status error.
PANNS_PRELOAD_MODEL = True
PANNS_TIMEOUT = 60
PANNS_WORKER_DEVICE = "auto"   # auto | mps | cpu

import json
import os
import queue
import sys
import threading


class PannsWorker:

    def __init__(self):
        self.lock = threading.Lock()
        self.proc = None
        self.replies = None

    def start(self):
        self.replies = queue.Queue()
        self.proc = subprocess.Popen(
            [sys.executable, "-u", str(PROJECT_ROOT / "panns_worker.py"), PANNS_WORKER_DEVICE],
            cwd=str(PROJECT_ROOT),
            env=dict(os.environ, MPLBACKEND="Agg"),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        threading.Thread(
            target=self._read,
            args=(self.proc, self.replies),
            daemon=True
        ).start()

        print("Loading PANNs model (worker)...")
        msg = self._wait(PANNS_TIMEOUT * 2)

        if msg is None or not msg.get("ready"):
            print("PANNs worker non pronto:", msg)
            self.stop()
            return False

        print(f"PANNs worker ready ({msg.get('device')}).")
        return True

    @staticmethod
    def _read(proc, replies):
        for line in proc.stdout:
            if line.startswith("@@"):
                replies.put(json.loads(line[2:]))
            else:
                print("[panns worker]", line.rstrip())
        replies.put(None)

    def _wait(self, timeout):
        try:
            return self.replies.get(timeout=timeout)
        except queue.Empty:
            return None

    def stop(self):
        if self.proc is not None:
            try:
                self.proc.kill()
            except Exception:
                pass
        self.proc = None

    def embedding(self, path):
        with self.lock:
            if self.proc is None or self.proc.poll() is not None:
                if not self.start():
                    raise RuntimeError("PANNs worker non disponibile")

            self.proc.stdin.write(json.dumps({"path": path}) + "\n")
            self.proc.stdin.flush()

            msg = self._wait(PANNS_TIMEOUT)

            if msg is None:
                print("PANNs worker non risponde: lo riavvio.")
                self.stop()
                raise TimeoutError(
                    f"PANNs: nessuna risposta in {PANNS_TIMEOUT} s per {path}"
                )

            if "error" in msg:
                raise RuntimeError(msg["error"])

            return np.asarray(msg["emb"], dtype=np.float32)


PANNS_WORKER = PannsWorker()


def external_embedding(path):
    return PANNS_WORKER.embedding(path)


def max_path_to_posix(path):
    # Max manda i path nel suo formato: "macintoshHD:/Users/..." per il disco
    # di avvio, "JACK:/samples_external/..." per gli altri volumi.
    # Qui diventano "/Users/..." e "/Volumes/JACK/samples_external/...".
    path = str(path)
    m = re.match(r"^([^/:]+):(/.*)$", path)
    if not m:
        return path
    volume, rest = m.groups()
    if Path(rest).exists():
        return rest
    return f"/Volumes/{volume}{rest}"


def panns_query_embedding(path):
    # File già analizzato: embedding dal database
    emb = PANNS.embedding(path)

    if emb is not None:
        return emb

    # File esterno: calcolato dal thread del modello
    return external_embedding(path)


def save_panns_preview(results):
    PANNS_PREVIEW_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    for path in PANNS_PREVIEW_DIR.iterdir():
        if path.is_file() or path.is_symlink():
            try:
                path.unlink()
            except Exception as e:
                print("Could not remove:", path, e)

    for rank, result in enumerate(results, start=1):
        source_path = Path(result["path"])

        if not source_path.exists():
            print("Missing source:", source_path)
            continue

        try:
            (
                PANNS_PREVIEW_DIR
                / f"{rank:02d}{source_path.suffix}"
            ).symlink_to(source_path)
        except Exception as e:
            print("Could not create symlink:", source_path, e)


if PANNS is not None and PANNS_PRELOAD_MODEL:
    PANNS_WORKER.start()


def print_results(results):
    print()
    for rank, r in enumerate(results, start=1):
        print(f"  {rank:02d}  {r['confidence']:.3f}  {Path(r['path']).name}")


def parse_search_args(args):
    """modalità, argomenti, etichetta (o None)."""
    words = [str(a) for a in args]
    mode = words[0].lower()
    rest = list(args[1:])
    tag = None

    lowered = [str(a).lower() for a in rest]
    if "tag" in lowered and mode != "tag":
        i = lowered.index("tag")
        tag = " ".join(str(a) for a in rest[i + 1:])
        rest = rest[:i]

    return mode, rest, tag


def handle_search(
    address,
    *args
):
    if not args:
        print("Uso: /search essentia|panns|tag|hybrid ...")
        return

    mode, rest, tag = parse_search_args(args)

    print()
    print("====================================")
    print(f"SEARCH: {mode}" + (f"  (tag: {tag})" if tag else ""))
    print("====================================")
    print("Received:", list(args))

    if mode in ("panns", "tag", "hybrid") or tag:
        if PANNS is None:
            print("PANNs non disponibile: lancia analyze_panns.py")
            max_client.send_message("/status", "no_panns")
            max_client.send_message("/status", "ready")
            return

    max_client.send_message("/status", "searching")

    try:
        # -------------------------------------------------
        # filtro per etichetta
        # -------------------------------------------------
        candidate_paths = None

        if tag:
            pool = PANNS.by_label(tag, top_n=TAG_POOL)

            if pool is None:
                print("Etichetta sconosciuta:", tag)
                max_client.send_message("/status", "unknown_tag")
                return

            candidate_paths = [p for p, _ in pool]
            print(f"Filtro '{tag}': {len(candidate_paths)} candidati")

        # -------------------------------------------------
        if mode == "essentia":

            midicents = [float(x) for x in rest]

            results = search_notes_essentia(
                midicents,
                candidate_paths=candidate_paths
            )

            send_results_to_max(
                render_essentia_results(results)
            )

        # -------------------------------------------------
        elif mode == "panns":

            query_path = max_path_to_posix(rest[0])
            emb = panns_query_embedding(query_path)

            candidates = (
                None
                if candidate_paths is None
                else [PANNS.path_to_ix[p] for p in candidate_paths]
            )

            hits = PANNS.similar(
                emb,
                TOP_N,
                exclude_path=query_path,
                candidates=candidates
            )

            results = [
                {"path": p, "confidence": c}
                for p, c in hits
            ]

            print_results(results)
            save_panns_preview(results)
            send_results_to_max(results)

        # -------------------------------------------------
        elif mode == "tag":

            label = " ".join(str(x) for x in rest)
            hits = PANNS.by_label(label, top_n=TOP_N)

            if hits is None:
                print("Etichetta sconosciuta:", label)
                max_client.send_message("/status", "unknown_tag")
                return

            results = [
                {"path": p, "confidence": c}
                for p, c in hits
            ]

            print_results(results)
            save_panns_preview(results)
            send_results_to_max(results)

        # -------------------------------------------------
        elif mode == "hybrid":

            query_path = max_path_to_posix(rest[0])
            midicents = [float(x) for x in rest[1:]]

            pool = search_notes_essentia(
                midicents,
                candidate_paths=candidate_paths,
                top_n=HYBRID_POOL
            )

            emb = panns_query_embedding(query_path)

            sims = PANNS.similarity_to(
                emb,
                [r["path"] for r in pool]
            )

            for r, sim in zip(pool, sims):
                r["confidence"] = (
                    (1.0 - HYBRID_PANNS_WEIGHT) * r["confidence"]
                    + HYBRID_PANNS_WEIGHT * sim
                )

            pool = [r for r in pool if r["path"] != query_path]
            pool.sort(key=lambda r: r["confidence"], reverse=True)

            send_results_to_max(
                render_essentia_results(pool[:TOP_N])
            )

        # -------------------------------------------------
        else:
            print("Modalità sconosciuta:", mode)
            max_client.send_message("/status", "unknown_mode")
            return

    except Exception:
        import traceback
        traceback.print_exc()
        max_client.send_message("/status", "error")

    finally:
        # Max aspetta sempre "ready" alla fine, anche dopo un errore
        max_client.send_message("/status", "ready")
        print()
        print("Search done.")


# ============================================================
# OSC SERVER
# ============================================================

dispatcher = Dispatcher()


dispatcher.map(
    "/search_notes",
    handle_search_notes
)


dispatcher.map(
    "/search_notes_essentia",
    handle_search_notes_essentia
)


dispatcher.map(
    "/search_physicalChords",
    handle_search_physical_chords
)


dispatcher.map(
    "/set_transform",
    handle_set_transform
)
dispatcher.map(
    "/search",
    handle_search
)


server = ThreadingOSCUDPServer(
    (
        HOST,
        PORT
    ),
    dispatcher
)


# ============================================================
# STARTUP
# ============================================================

print()
print(
    "===================================="
)

print(
    "OSC SEARCH SERVER"
)

print(
    "===================================="
)


print()
print(
    f"Max -> Python: "
    f"{HOST}:{PORT}"
)


print()
print(
    "INPUT MODES:"
)

print(
    "  /search_notes"
)

print(
    "  /search_notes_essentia"
)

print(
    "  /search_physicalChords"
)

print(
    "  /set_transform"
)

print(
    "  /search essentia|panns|tag|hybrid ...  [tag <etichetta>]"
)


print()
print(
    "TRANSFORMS:"
)

print(
    "  pitch_shift"
)

print(
    "  spectral_warp"
)

print(
    "  spectral_exaggerate"
)


print()
print(
    f"Current transform: "
    f"{TRANSFORM_MODE}"
)


print()
print(
    f"Python -> Max: "
    f"{MAX_HOST}:{MAX_PORT}"
)


print()
print(
    "SAMPLE OUTPUT:"
)

print(
    "  /status searching"
)

print(
    "  /results_start N"
)

print(
    "  /result rank path confidence"
)

print(
    "  /results_done N"
)

print(
    "  /status ready"
)


print()
print(
    "PHYSICAL OUTPUT:"
)

print(
    "  /physical_results_start N"
)

print(
    "  /physical_result rank mc1 mc2 ..."
)

print(
    "  /physical_results_done N"
)


print()
print(
    "Rubber Band:"
)

print(
    f"  {RUBBERBAND}"
)


print()
print(
    "Waiting for OSC..."
)

print()


server.serve_forever()