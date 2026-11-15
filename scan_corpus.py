# Questo file fa solo lo scan del corpus di samples, senza fare alcuna analisi spettrale.
# Per l'analisi vera e propria vedi analyze_corpus.py e analyze_harmonic.py

from pathlib import Path
import soundfile as sf
import pandas as pd
from tqdm import tqdm

# ============================================================
# CONFIG
# ============================================================

from local_config import SAMPLE_ROOTS

PROJECT_ROOT = Path(__file__).resolve().parent

OUTPUT_CSV = PROJECT_ROOT / "corpus_inventory.csv"
OUTPUT_SUMMARY = PROJECT_ROOT / "corpus_summary.txt"

AUDIO_EXTENSIONS = {
    ".wav",
    ".wave",
    ".aif",
    ".aiff",
    ".flac",
    ".ogg",
}


# ============================================================
# SCAN
# ============================================================

def find_audio_files(root):
    files = []

    for path in root.rglob("*"):

        if (
            path.is_file()
            and not path.name.startswith("._")
            and path.suffix.lower() in AUDIO_EXTENSIONS
        ):

            files.append(path)

    return files


def analyze_file(path):

    try:

        info = sf.info(path)

        duration = (
            info.frames / info.samplerate
            if info.samplerate > 0
            else 0
        )

        return {
            "path": str(path.resolve()),
            "filename": path.name,
            "extension": path.suffix.lower(),
            "size_bytes": path.stat().st_size,
            "size_mb": path.stat().st_size / (1024 ** 2),

            "samplerate": info.samplerate,
            "channels": info.channels,
            "frames": info.frames,
            "duration_seconds": duration,

            "format": info.format,
            "subtype": info.subtype,

            "error": ""
        }

    except Exception as e:

        return {
            "path": str(path.resolve()),
            "filename": path.name,
            "extension": path.suffix.lower(),
            "size_bytes": path.stat().st_size,
            "size_mb": path.stat().st_size / (1024 ** 2),

            "samplerate": None,
            "channels": None,
            "frames": None,
            "duration_seconds": None,

            "format": None,
            "subtype": None,

            "error": str(e)
        }


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("====================================")
    print("SCANNING SAMPLE ROOTS")
    print("====================================")
    print()

    audio_files = []

    available_roots = []

    for root in SAMPLE_ROOTS:

        if not root.exists():

            print(
                f"Skipping unavailable root: {root}"
            )

            continue

        print(
            f"Scanning: {root}"
        )

        available_roots.append(
            root
        )

        root_files = find_audio_files(
            root
        )

        print(
            f"  Found {len(root_files)} audio files."
        )

        audio_files.extend(
            root_files
        )

    print()

    if len(available_roots) == 0:

        print(
            "No sample roots available."
        )

        return

    # --------------------------------------------------------
    # REMOVE DUPLICATES
    # --------------------------------------------------------

    audio_files = list(
        dict.fromkeys(
            audio_files
        )
    )

    print(
        f"Total audio files found: {len(audio_files)}"
    )

    print()

    results = []

    for path in tqdm(
        audio_files,
        desc="Reading metadata"
    ):

        results.append(
            analyze_file(
                path
            )
        )

    df = pd.DataFrame(
        results
    )

    # --------------------------------------------------------
    # SAVE DATABASE
    # --------------------------------------------------------

    df.to_csv(
        OUTPUT_CSV,
        index=False
    )

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    valid = df[
        df["error"] == ""
    ]

    total_files = len(
        df
    )

    valid_files = len(
        valid
    )

    error_files = (
        total_files
        -
        valid_files
    )

    total_size_gb = (
        df["size_bytes"].sum()
        /
        (1024 ** 3)
    )

    total_duration_seconds = (
        valid[
            "duration_seconds"
        ].sum()
    )

    total_duration_hours = (
        total_duration_seconds
        /
        3600
    )

    summary = []

    summary.append(
        "===================================="
    )

    summary.append(
        "SAMPLE CORPUS SUMMARY"
    )

    summary.append(
        "===================================="
    )

    summary.append("")

    summary.append(
        f"Total files:       {total_files}"
    )

    summary.append(
        f"Readable files:    {valid_files}"
    )

    summary.append(
        f"Errors:            {error_files}"
    )

    summary.append("")

    summary.append(
        f"Total size:        {total_size_gb:.2f} GB"
    )

    summary.append(
        f"Total duration:    {total_duration_hours:.2f} hours"
    )

    summary.append("")
    summary.append("ROOTS")
    summary.append("------------------------------------")

    for root in SAMPLE_ROOTS:

        if root.exists():

            summary.append(
                f"AVAILABLE : {root}"
            )

        else:

            summary.append(
                f"OFFLINE   : {root}"
            )

    if valid_files > 0:

        summary.append("")
        summary.append("DURATION")
        summary.append("------------------------------------")

        summary.append(
            f"Mean:    "
            f"{valid['duration_seconds'].mean():.2f} sec"
        )

        summary.append(
            f"Median:  "
            f"{valid['duration_seconds'].median():.2f} sec"
        )

        summary.append(
            f"Min:     "
            f"{valid['duration_seconds'].min():.2f} sec"
        )

        summary.append(
            f"Max:     "
            f"{valid['duration_seconds'].max():.2f} sec"
        )

        summary.append("")
        summary.append("SAMPLE RATES")
        summary.append("------------------------------------")

        sample_rates = (
            valid["samplerate"]
            .value_counts()
            .sort_index()
        )

        for sr, count in sample_rates.items():

            summary.append(
                f"{int(sr):>7} Hz : {count}"
            )

        summary.append("")
        summary.append("CHANNELS")
        summary.append("------------------------------------")

        channels = (
            valid["channels"]
            .value_counts()
            .sort_index()
        )

        for ch, count in channels.items():

            summary.append(
                f"{int(ch)} channels : {count}"
            )

        summary.append("")
        summary.append("FORMATS")
        summary.append("------------------------------------")

        formats = (
            valid["format"]
            .value_counts()
        )

        for fmt, count in formats.items():

            summary.append(
                f"{fmt} : {count}"
            )

        summary.append("")
        summary.append("BIT DEPTH / SUBTYPE")
        summary.append("------------------------------------")

        subtypes = (
            valid["subtype"]
            .value_counts()
        )

        for subtype, count in subtypes.items():

            summary.append(
                f"{subtype} : {count}"
            )

    summary_text = "\n".join(
        summary
    )

    print()
    print(
        summary_text
    )

    OUTPUT_SUMMARY.write_text(
        summary_text,
        encoding="utf-8"
    )

    print()
    print(
        "Files created:"
    )

    print(
        OUTPUT_CSV.resolve()
    )

    print(
        OUTPUT_SUMMARY.resolve()
    )


if __name__ == "__main__":
    main()