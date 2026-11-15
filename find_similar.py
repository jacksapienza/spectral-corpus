from pathlib import Path
import argparse

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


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

RESULTS_ROOT = (
    PROJECT_ROOT
    / "results"
)


# ============================================================
# RETRIEVAL CONFIG
# ============================================================

N_PEAKS = 10

# Base spectral distance
FREQ_WEIGHT = 1.0
AMP_WEIGHT = 0.25

MISSING_PEAK_PENALTY = 1.5
MIN_VALID_PEAKS = 3


# ============================================================
# HYBRID WEIGHTS
# ============================================================

SPECTRAL_WEIGHT = 0.65
INHARMONICITY_WEIGHT = 0.20
HARMONIC_RATIO_WEIGHT = 0.15


# ============================================================
# OPTIONAL HARMONIC FILTERS
# ============================================================

MIN_PITCHED_FRAME_RATIO = 0.0
MIN_PITCH_CONFIDENCE = 0.0


# ============================================================
# PEAK EXTRACTION
# ============================================================

def get_peaks(row):

    frequencies = []
    amplitudes = []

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

            frequencies.append(
                float(freq)
            )

            amplitudes.append(
                float(amp)
            )

    return (
        np.array(
            frequencies,
            dtype=float
        ),
        np.array(
            amplitudes,
            dtype=float
        )
    )


# ============================================================
# FREQUENCY REPRESENTATION
# ============================================================

def frequencies_to_cents(
    frequencies,
    mode="relative"
):

    if len(frequencies) == 0:
        return frequencies

    if mode == "relative":

        # peak_01 is the strongest peak
        reference = frequencies[0]

        return (
            1200.0
            * np.log2(
                frequencies
                / reference
            )
        )

    elif mode == "absolute":

        return (
            1200.0
            * np.log2(
                frequencies
            )
        )

    else:

        raise ValueError(
            f"Unknown mode: {mode}"
        )


# ============================================================
# SPECTRAL DISTANCE
# ============================================================

def spectral_distance(
    target_row,
    candidate_row,
    mode="relative"
):

    (
        target_freqs,
        target_amps
    ) = get_peaks(
        target_row
    )

    (
        candidate_freqs,
        candidate_amps
    ) = get_peaks(
        candidate_row
    )

    if (
        len(target_freqs)
        < MIN_VALID_PEAKS
        or
        len(candidate_freqs)
        < MIN_VALID_PEAKS
    ):
        return np.inf

    target_cents = (
        frequencies_to_cents(
            target_freqs,
            mode=mode
        )
    )

    candidate_cents = (
        frequencies_to_cents(
            candidate_freqs,
            mode=mode
        )
    )

    nt = len(
        target_cents
    )

    nc = len(
        candidate_cents
    )

    n = max(
        nt,
        nc
    )

    cost_matrix = np.full(
        (n, n),
        MISSING_PEAK_PENALTY,
        dtype=float
    )

    for i in range(nt):

        for j in range(nc):

            frequency_cost = (
                abs(
                    target_cents[i]
                    - candidate_cents[j]
                )
                / 1200.0
            )

            amplitude_cost = abs(
                target_amps[i]
                - candidate_amps[j]
            )

            cost_matrix[i, j] = (
                FREQ_WEIGHT
                * frequency_cost
                +
                AMP_WEIGHT
                * amplitude_cost
            )

    rows, cols = (
        linear_sum_assignment(
            cost_matrix
        )
    )

    score = np.mean(
        cost_matrix[
            rows,
            cols
        ]
    )

    return float(
        score
    )


# ============================================================
# NORMALIZED NUMERIC DISTANCES
# ============================================================

def normalized_scalar_distance(
    a,
    b,
    scale
):

    if (
        pd.isna(a)
        or pd.isna(b)
    ):
        return np.nan

    if scale <= 0:
        return np.nan

    return min(
        abs(
            float(a)
            - float(b)
        )
        / scale,
        1.0
    )


# ============================================================
# HARMONIC DISTANCE
# ============================================================

def harmonic_distance(
    target_row,
    candidate_row,
    inharm_scale,
    harmonic_ratio_scale
):

    target_inharm = target_row.get(
        "inharmonicity_median"
    )

    candidate_inharm = (
        candidate_row.get(
            "inharmonicity_median"
        )
    )

    target_ratio = target_row.get(
        "harmonic_ratio_median"
    )

    candidate_ratio = (
        candidate_row.get(
            "harmonic_ratio_median"
        )
    )

    inharm_distance = (
        normalized_scalar_distance(
            target_inharm,
            candidate_inharm,
            inharm_scale
        )
    )

    ratio_distance = (
        normalized_scalar_distance(
            target_ratio,
            candidate_ratio,
            harmonic_ratio_scale
        )
    )

    return (
        inharm_distance,
        ratio_distance
    )


# ============================================================
# COMBINED SCORE
# ============================================================

def combined_distance(
    target_row,
    candidate_row,
    mode,
    harmonic_mode,
    inharm_scale,
    harmonic_ratio_scale
):

    spectral = spectral_distance(
        target_row,
        candidate_row,
        mode=mode
    )

    if not np.isfinite(
        spectral
    ):
        return (
            np.inf,
            spectral,
            np.nan,
            np.nan
        )

    # ----------------------------------------
    # PURE SPECTRAL MODE
    # ----------------------------------------

    if not harmonic_mode:

        return (
            spectral,
            spectral,
            np.nan,
            np.nan
        )

    # ----------------------------------------
    # HYBRID MODE
    # ----------------------------------------

    (
        inharmonicity_distance,
        harmonic_ratio_distance
    ) = harmonic_distance(
        target_row,
        candidate_row,
        inharm_scale,
        harmonic_ratio_scale
    )

    components = []
    weights = []

    # spectral component always available
    components.append(
        spectral
    )

    weights.append(
        SPECTRAL_WEIGHT
    )

    # harmonic components only when valid
    if np.isfinite(
        inharmonicity_distance
    ):

        components.append(
            inharmonicity_distance
        )

        weights.append(
            INHARMONICITY_WEIGHT
        )

    if np.isfinite(
        harmonic_ratio_distance
    ):

        components.append(
            harmonic_ratio_distance
        )

        weights.append(
            HARMONIC_RATIO_WEIGHT
        )

    weights = np.array(
        weights,
        dtype=float
    )

    weights /= np.sum(
        weights
    )

    score = np.sum(
        np.array(
            components
        )
        * weights
    )

    return (
        float(score),
        float(spectral),
        inharmonicity_distance,
        harmonic_ratio_distance
    )


# ============================================================
# TARGET SEARCH
# ============================================================

def find_target(
    df,
    query
):

    query_lower = (
        query.lower()
    )

    exact = df[
        df["path"]
        .astype(str)
        .str.lower()
        == query_lower
    ]

    if len(exact) == 1:
        return exact.index[0]

    matches = df[
        df["path"]
        .astype(str)
        .str.lower()
        .str.contains(
            query_lower,
            regex=False
        )
    ]

    if len(matches) == 0:

        print()
        print(
            f"Nessun file trovato per:"
        )
        print(
            query
        )

        return None

    if len(matches) > 1:

        print()
        print(
            f"Trovati {len(matches)} "
            f"file compatibili:"
        )
        print()

        for idx, path in zip(
            matches.index[:20],
            matches["path"][:20]
        ):

            print(
                f"[{idx}] {path}"
            )

        print()
        print(
            "Usa una parte più specifica "
            "del nome."
        )

        return None

    return matches.index[0]


# ============================================================
# DATABASE LOADING
# ============================================================

def load_database(
    harmonic_mode
):

    print()
    print(
        "Loading spectral database..."
    )

    spectral_df = pd.read_csv(
        ANALYSIS_CSV
    )

    if not harmonic_mode:
        return spectral_df

    print(
        "Loading harmonic database..."
    )

    harmonic_df = pd.read_csv(
        HARMONIC_CSV
    )

    # Avoid duplicate columns
    harmonic_columns = [
        col
        for col in harmonic_df.columns
        if col != "path"
    ]

    merged = spectral_df.merge(
        harmonic_df[
            ["path"]
            + harmonic_columns
        ],
        on="path",
        how="left",
        suffixes=(
            "",
            "_harmonic"
        )
    )

    return merged


# ============================================================
# ROBUST SCALES
# ============================================================

def calculate_harmonic_scales(
    df
):

    valid_inharm = (
        df[
            "inharmonicity_median"
        ]
        .replace(
            [np.inf, -np.inf],
            np.nan
        )
        .dropna()
    )

    valid_ratio = (
        df[
            "harmonic_ratio_median"
        ]
        .replace(
            [np.inf, -np.inf],
            np.nan
        )
        .dropna()
    )

    # Robust scale:
    # 90th - 10th percentile
    if len(valid_inharm) > 0:

        inharm_scale = (
            valid_inharm.quantile(
                0.90
            )
            -
            valid_inharm.quantile(
                0.10
            )
        )

    else:
        inharm_scale = 1.0

    if len(valid_ratio) > 0:

        harmonic_ratio_scale = (
            valid_ratio.quantile(
                0.90
            )
            -
            valid_ratio.quantile(
                0.10
            )
        )

    else:
        harmonic_ratio_scale = 1.0

    if inharm_scale <= 0:
        inharm_scale = 1.0

    if harmonic_ratio_scale <= 0:
        harmonic_ratio_scale = 1.0

    return (
        float(inharm_scale),
        float(harmonic_ratio_scale)
    )


# ============================================================
# OPTIONAL HARMONIC FILTER
# ============================================================

def passes_harmonic_filter(
    row
):

    pitched_ratio = row.get(
        "pitched_frame_ratio"
    )

    confidence = row.get(
        "pitch_confidence_median"
    )

    if (
        MIN_PITCHED_FRAME_RATIO > 0
        and
        (
            pd.isna(pitched_ratio)
            or
            pitched_ratio
            < MIN_PITCHED_FRAME_RATIO
        )
    ):
        return False

    if (
        MIN_PITCH_CONFIDENCE > 0
        and
        (
            pd.isna(confidence)
            or
            confidence
            < MIN_PITCH_CONFIDENCE
        )
    ):
        return False

    return True


# ============================================================
# RETRIEVAL
# ============================================================

def find_similar(
    df,
    target_index,
    top_n=10,
    mode="relative",
    harmonic_mode=False
):

    target = df.loc[
        target_index
    ]

    if harmonic_mode:

        (
            inharm_scale,
            harmonic_ratio_scale
        ) = calculate_harmonic_scales(
            df
        )

    else:

        inharm_scale = 1.0
        harmonic_ratio_scale = 1.0

    results = []

    total = len(
        df
    )

    print()
    print(
        "Target:"
    )
    print(
        target["path"]
    )

    print()
    print(
        f"Mode: {mode}"
    )

    print(
        f"Harmonic mode: "
        f"{harmonic_mode}"
    )

    if harmonic_mode:

        print()
        print(
            "Hybrid weights:"
        )

        print(
            f"  spectral:      "
            f"{SPECTRAL_WEIGHT}"
        )

        print(
            f"  inharmonicity: "
            f"{INHARMONICITY_WEIGHT}"
        )

        print(
            f"  harmonic ratio:"
            f" {HARMONIC_RATIO_WEIGHT}"
        )

    print()
    print(
        "Searching..."
    )

    for count, (
        index,
        candidate
    ) in enumerate(
        df.iterrows(),
        start=1
    ):

        if index == target_index:
            continue

        spectral_error = (
            candidate.get(
                "analysis_error",
                ""
            )
        )

        if (
            pd.notna(
                spectral_error
            )
            and
            str(
                spectral_error
            ).strip()
        ):
            continue

        if (
            harmonic_mode
            and
            not passes_harmonic_filter(
                candidate
            )
        ):
            continue

        (
            total_score,
            spectral_score,
            inharmonicity_score,
            harmonic_ratio_score
        ) = combined_distance(
            target,
            candidate,
            mode,
            harmonic_mode,
            inharm_scale,
            harmonic_ratio_scale
        )

        if np.isfinite(
            total_score
        ):

            results.append(
                {
                    "total_score":
                        total_score,

                    "spectral_score":
                        spectral_score,

                    "inharmonicity_score":
                        inharmonicity_score,

                    "harmonic_ratio_score":
                        harmonic_ratio_score,

                    "path":
                        candidate[
                            "path"
                        ],

                    "inharmonicity":
                        candidate.get(
                            "inharmonicity_median",
                            np.nan
                        ),

                    "harmonic_ratio":
                        candidate.get(
                            "harmonic_ratio_median",
                            np.nan
                        ),

                    "pitched_frame_ratio":
                        candidate.get(
                            "pitched_frame_ratio",
                            np.nan
                        ),

                    "pitch_confidence":
                        candidate.get(
                            "pitch_confidence_median",
                            np.nan
                        )
                }
            )

        if count % 5000 == 0:

            print(
                f"{count} / {total}"
            )

    results.sort(
        key=lambda x:
        x["total_score"]
    )

    return results[
        :top_n
    ]


# ============================================================
# EXPORT
# ============================================================

def export_results(
    target_path,
    results,
    mode,
    harmonic_mode
):

    target_path = Path(
        target_path
    )

    safe_name = (
        target_path.stem
        .replace(
            " ",
            "_"
        )
    )

    suffix = (
        "_hybrid"
        if harmonic_mode
        else "_spectral"
    )

    output_dir = (
        RESULTS_ROOT
        /
        f"{safe_name}{suffix}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    rows = []

    for rank, result in enumerate(
        results,
        start=1
    ):

        source = Path(
            result["path"]
        )

        link_name = (
            f"{rank:02d}_"
            f"{source.stem}"
            f"{source.suffix}"
        )

        destination = (
            output_dir
            / link_name
        )

        if (
            destination.exists()
            or
            destination.is_symlink()
        ):

            destination.unlink()

        try:

            destination.symlink_to(
                source
            )

        except Exception as e:

            print(
                f"Could not create symlink:"
            )

            print(
                destination
            )

            print(
                e
            )

        row = {
            "rank":
                rank,

            "total_score":
                result[
                    "total_score"
                ],

            "spectral_score":
                result[
                    "spectral_score"
                ],

            "inharmonicity_score":
                result[
                    "inharmonicity_score"
                ],

            "harmonic_ratio_score":
                result[
                    "harmonic_ratio_score"
                ],

            "mode":
                mode,

            "harmonic_mode":
                harmonic_mode,

            "target":
                str(
                    target_path
                ),

            "source_path":
                str(
                    source
                ),

            "symlink":
                str(
                    destination
                ),

            "inharmonicity":
                result[
                    "inharmonicity"
                ],

            "harmonic_ratio":
                result[
                    "harmonic_ratio"
                ],

            "pitched_frame_ratio":
                result[
                    "pitched_frame_ratio"
                ],

            "pitch_confidence":
                result[
                    "pitch_confidence"
                ]
        }

        rows.append(
            row
        )

    results_df = pd.DataFrame(
        rows
    )

    csv_path = (
        output_dir
        / "results.csv"
    )

    results_df.to_csv(
        csv_path,
        index=False
    )

    print()
    print(
        "Results exported to:"
    )

    print(
        output_dir
    )


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Spectral / harmonic "
            "nearest-neighbour search"
        )
    )

    parser.add_argument(
        "query",
        help=(
            "Filename, substring "
            "or complete path"
        )
    )

    parser.add_argument(
        "--top",
        type=int,
        default=10,
        help=(
            "Number of results"
        )
    )

    parser.add_argument(
        "--mode",
        choices=[
            "relative",
            "absolute"
        ],
        default="relative",
        help=(
            "relative = spectral geometry; "
            "absolute = preserve pitch"
        )
    )

    parser.add_argument(
        "--harmonic",
        action="store_true",
        help=(
            "Add inharmonicity and "
            "harmonic-ratio distances"
        )
    )

    args = parser.parse_args()

    df = load_database(
        args.harmonic
    )

    target_index = (
        find_target(
            df,
            args.query
        )
    )

    if target_index is None:
        return

    results = find_similar(
        df,
        target_index,
        top_n=args.top,
        mode=args.mode,
        harmonic_mode=args.harmonic
    )

    target_path = df.loc[
        target_index,
        "path"
    ]

    export_results(
        target_path,
        results,
        args.mode,
        args.harmonic
    )

    print()
    print(
        "===================================="
    )

    print(
        "NEAREST NEIGHBOURS"
    )

    print(
        "===================================="
    )

    for rank, result in enumerate(
        results,
        start=1
    ):

        print()

        print(
            f"{rank:02d}  "
            f"total="
            f"{result['total_score']:.5f}"
        )

        print(
            f"    spectral="
            f"{result['spectral_score']:.5f}"
        )

        if args.harmonic:

            inharm = (
                result[
                    "inharmonicity_score"
                ]
            )

            ratio = (
                result[
                    "harmonic_ratio_score"
                ]
            )

            if np.isfinite(
                inharm
            ):

                print(
                    f"    inharmonicity="
                    f"{inharm:.5f}"
                )

            if np.isfinite(
                ratio
            ):

                print(
                    f"    harmonic_ratio="
                    f"{ratio:.5f}"
                )

        print(
            f"    {result['path']}"
        )


if __name__ == "__main__":
    main()