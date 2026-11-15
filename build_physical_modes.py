from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# CONFIG
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

from local_config import NISR_ROOT

TRAINING_ROOT = (
    NISR_ROOT
    / "training_dataset"
)

OUTPUT_CSV = (
    PROJECT_ROOT
    / "physical_modes.csv"
)

MAX_MODES = 20

MAX_VALID_FREQ = 19999.0


# ============================================================
# HELPERS
# ============================================================

def get_object_id(npz_path):

    # expected:
    #
    # training_dataset/123/feat/feat_Steel.npz

    try:
        return npz_path.parent.parent.name

    except Exception:
        return ""


def get_material(npz_path):

    # feat_Steel.npz
    # ->
    # Steel

    stem = npz_path.stem

    if stem.startswith(
        "feat_"
    ):

        return stem[
            len("feat_"):
        ]

    return stem


def clean_frequencies(freqs):

    freqs = np.asarray(
        freqs,
        dtype=float
    ).flatten()

    # remove NaN / Inf

    freqs = freqs[
        np.isfinite(freqs)
    ]

    # remove invalid frequencies

    freqs = freqs[
        freqs > 0
    ]

    # remove 20 kHz saturation / clipping values

    freqs = freqs[
        freqs < MAX_VALID_FREQ
    ]

    # sort

    freqs = np.sort(
        freqs
    )

    # remove exact duplicates

    freqs = np.unique(
        freqs
    )

    # limit number of modes

    freqs = freqs[
        :MAX_MODES
    ]

    return freqs


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print(
        "===================================="
    )

    print(
        "BUILD PHYSICAL MODE DATABASE"
    )

    print(
        "===================================="
    )

    print()
    print(
        "NISR root:"
    )

    print(
        NISR_ROOT
    )

    print()


    if not TRAINING_ROOT.exists():

        raise FileNotFoundError(
            f"Training dataset not found: "
            f"{TRAINING_ROOT}"
        )


    npz_files = sorted(
        TRAINING_ROOT.glob(
            "*/feat/feat_*.npz"
        )
    )


    print(
        f"Found {len(npz_files)} NPZ files."
    )

    print()


    rows = []

    errors = 0

    empty = 0


    for index, npz_path in enumerate(
        npz_files,
        start=1
    ):

        object_id = get_object_id(
            npz_path
        )

        material = get_material(
            npz_path
        )


        try:

            with np.load(
                npz_path,
                allow_pickle=False
            ) as data:

                if "freqs" not in data:

                    print(
                        f"[{index}/{len(npz_files)}] "
                        f"NO FREQS  "
                        f"{npz_path}"
                    )

                    errors += 1

                    continue


                raw_freqs = data[
                    "freqs"
                ]


            freqs = clean_frequencies(
                raw_freqs
            )


            if len(freqs) == 0:

                print(
                    f"[{index}/{len(npz_files)}] "
                    f"EMPTY     "
                    f"{object_id} "
                    f"{material}"
                )

                empty += 1

                continue


            row = {
                "object_id":
                    object_id,

                "material":
                    material,

                "n_modes":
                    len(freqs),

                "source_file":
                    str(
                        npz_path
                    )
            }


            for i in range(
                MAX_MODES
            ):

                column = (
                    f"mode_{i + 1:02d}"
                )


                if i < len(freqs):

                    row[column] = (
                        float(
                            freqs[i]
                        )
                    )

                else:

                    row[column] = (
                        np.nan
                    )


            rows.append(
                row
            )


            print(
                f"[{index}/{len(npz_files)}] "
                f"OK  "
                f"object={object_id}  "
                f"material={material}  "
                f"modes={len(freqs)}"
            )


        except Exception as e:

            errors += 1

            print(
                f"[{index}/{len(npz_files)}] "
                f"ERROR  "
                f"{npz_path}"
            )

            print(
                "   ",
                repr(e)
            )


    # ========================================================
    # DATAFRAME
    # ========================================================

    df = pd.DataFrame(
        rows
    )


    if len(df) == 0:

        print()
        print(
            "No valid physical modes found."
        )

        return


    # sort nicely

    df = df.sort_values(
        by=[
            "object_id",
            "material"
        ]
    )


    df.to_csv(
        OUTPUT_CSV,
        index=False
    )


    # ========================================================
    # SUMMARY
    # ========================================================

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

    print()

    print(
        f"Valid configurations: "
        f"{len(df)}"
    )

    print(
        f"Errors: "
        f"{errors}"
    )

    print(
        f"Empty configurations: "
        f"{empty}"
    )

    print()

    print(
        "Modes per configuration:"
    )

    print(
        df[
            "n_modes"
        ].describe()
    )

    print()

    print(
        "Materials:"
    )

    print(
        df[
            "material"
        ].value_counts()
    )

    print()

    print(
        "Saved to:"
    )

    print(
        OUTPUT_CSV
    )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    main()