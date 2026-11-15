from pathlib import Path
import pandas as pd
import mido


CSV_FILE = Path("midi_corpus.csv")
OUTPUT_FILE = Path("midi_corpus_analyzed.csv")


df = pd.read_csv(CSV_FILE)

results = []

total = len(df)

for i, row in df.iterrows():

    path = Path(row["path"])

    n_notes = 0
    min_pitch = None
    max_pitch = None
    n_tracks = 0
    duration_sec = None
    error = None

    try:

        mid = mido.MidiFile(path)

        n_tracks = len(mid.tracks)
        duration_sec = mid.length

        pitches = []

        for track in mid.tracks:

            for msg in track:

                if (
                    msg.type == "note_on"
                    and msg.velocity > 0
                ):
                    n_notes += 1
                    pitches.append(msg.note)

        if pitches:
            min_pitch = min(pitches)
            max_pitch = max(pitches)

    except Exception as e:

        error = str(e)


    results.append({
        "id": row["id"],
        "filename": row["filename"],
        "path": row["path"],
        "extension": row["extension"],
        "size_bytes": row["size_bytes"],

        "n_notes": n_notes,
        "duration_sec": duration_sec,
        "min_pitch": min_pitch,
        "max_pitch": max_pitch,
        "n_tracks": n_tracks,

        "error": error
    })


    if (
        (i + 1) % 50 == 0
        or
        (i + 1) == total
    ):

        percent = (
            (i + 1) / total
        ) * 100

        print(
            f"\rAnalisi: {percent:.1f}% "
            f"({i + 1}/{total})",
            end="",
            flush=True
        )


result_df = pd.DataFrame(results)

result_df.to_csv(
    OUTPUT_FILE,
    index=False
)

print()
print()
print("Finito.")
print("CSV salvato in:")
print(OUTPUT_FILE.resolve())