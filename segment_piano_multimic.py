from pathlib import Path
import csv
import re

import numpy as np
import soundfile as sf
import librosa

# ============================================================
# PATH
# ============================================================

from local_config import PIANO_INPUT_DIR as INPUT_DIR

from local_config import PIANO_OUTPUT_DIR as OUTPUT_DIR

PREFIX = "gudajdolina_piano"

# Microfono usato per trovare i transienti (sottostringa del nome file).
# Il contatto è il più vicino alla sorgente: arriva per primo e ha
# attacchi netti, quindi i tagli cadono prima dell'attacco su tutti i mic.
REFERENCE_MIC = "06-Contatto"

METADATA_FILE = OUTPUT_DIR / f"{PREFIX}_metadata.csv"
LABELS_FILE = OUTPUT_DIR / f"{PREFIX}_onsets_audacity.txt"


# ============================================================
# SETTINGS
# ============================================================

# True = trova solo gli onset e scrive il file di label per Audacity,
# senza creare segmenti. Usalo per tarare i parametri.
DRY_RUN = False

HOP = 256                 # hop per onset detection
ONSET_DELTA = 0.07        # sensibilità: più alto = meno onset
MIN_GAP_SEC = 0.15        # onset più vicini di così vengono ignorati

PRE_ROLL_MS = 10.0        # taglio prima dell'onset
MIN_DUR_SEC = 0.25        # segmenti più corti vengono scartati
MAX_DUR_SEC = 8.0         # cap per le code lunghe del pianoforte

MIN_PEAK_DBFS = -50.0     # scarta eventi troppo deboli sul riferimento

FADE_IN_MS = 2.0
FADE_OUT_MS = 30.0


# ============================================================
# FILE
# ============================================================

def mic_name_from_path(path):
    # "03-Schoeops ansa-261102_0942.wav" -> "03-Schoeops_ansa"
    name = re.sub(r"-\d{6}_\d{4}$", "", path.stem)
    return re.sub(r"\s+", "_", name.strip())


wav_files = sorted(
    p for p in INPUT_DIR.rglob("*")
    if p.is_file()
    and p.suffix.lower() == ".wav"
    and not p.name.startswith("._")
    and OUTPUT_DIR not in p.parents
)

if not wav_files:
    raise FileNotFoundError(f"Nessun wav in {INPUT_DIR}")

mics = {mic_name_from_path(p): p for p in wav_files}

if len(mics) != len(wav_files):
    for p in wav_files:
        print("  ", p)
    raise ValueError(
        "Più file con lo stesso nome microfono (più take o copie?). "
        "Restringi INPUT_DIR alla cartella di una sola sessione."
    )

ref_matches = [m for m in mics if REFERENCE_MIC.replace(" ", "_") in m]

if len(ref_matches) != 1:
    raise ValueError(
        f"Riferimento '{REFERENCE_MIC}' non univoco: {ref_matches}"
    )

ref_mic = ref_matches[0]

print("Microfoni:")

infos = {}

for mic, path in mics.items():
    info = sf.info(path)
    infos[mic] = info
    print(
        f"  {mic:25s} sr={info.samplerate} ch={info.channels} "
        f"frames={info.frames} {info.subtype}"
        + ("   <- riferimento" if mic == ref_mic else "")
    )

sample_rates = {i.samplerate for i in infos.values()}

if len(sample_rates) != 1:
    raise ValueError(f"Sample rate diversi: {sample_rates}")

sr = sample_rates.pop()

frames_min = min(i.frames for i in infos.values())
frames_max = max(i.frames for i in infos.values())

print()
print(
    f"Differenza lunghezza tra file: {frames_max - frames_min} frame "
    f"({(frames_max - frames_min) / sr:.3f} s)"
)


# ============================================================
# ONSET DETECTION SUL RIFERIMENTO
# ============================================================

ref_audio, _ = sf.read(mics[ref_mic], dtype="float32", always_2d=True)
ref_mono = ref_audio[:frames_min].mean(axis=1)

onset_env = librosa.onset.onset_strength(
    y=ref_mono,
    sr=sr,
    hop_length=HOP
)

onsets = librosa.onset.onset_detect(
    onset_envelope=onset_env,
    sr=sr,
    hop_length=HOP,
    backtrack=True,
    delta=ONSET_DELTA,
    wait=max(1, int(MIN_GAP_SEC * sr / HOP)),
    units="samples"
)

onsets = np.unique(onsets)

print("Onset trovati:", len(onsets))


# ============================================================
# SEGMENTI
# ============================================================

pre_roll = int(PRE_ROLL_MS * sr / 1000)
max_len = int(MAX_DUR_SEC * sr)
min_len = int(MIN_DUR_SEC * sr)

segments = []

for k, onset in enumerate(onsets):

    start = max(0, int(onset) - pre_roll)

    if k + 1 < len(onsets):
        end = int(onsets[k + 1]) - pre_roll
    else:
        end = frames_min

    end = min(end, start + max_len, frames_min)

    if end - start < min_len:
        continue

    peak = np.max(np.abs(ref_mono[start:end]))
    peak_db = 20 * np.log10(peak + 1e-12)

    if peak_db < MIN_PEAK_DBFS:
        continue

    segments.append((start, end, int(onset), peak_db))

durations = np.array([(e - s) / sr for s, e, _, _ in segments])

print("Segmenti validi:", len(segments))

if len(segments):
    print(
        f"Durata: min {durations.min():.2f}s  "
        f"mediana {np.median(durations):.2f}s  "
        f"max {durations.max():.2f}s"
    )
    print(
        f"Segmenti al cap MAX_DUR: "
        f"{int(np.sum(durations >= MAX_DUR_SEC - 1e-3))}"
    )

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

with open(LABELS_FILE, "w") as f:
    for i, (s, e, _, _) in enumerate(segments, start=1):
        f.write(f"{s / sr:.6f}\t{e / sr:.6f}\tevt{i:04d}\n")

print("Label Audacity:", LABELS_FILE)

if DRY_RUN:
    print()
    print("DRY_RUN = True: nessun segmento scritto.")
    raise SystemExit


# ============================================================
# SCRITTURA
# ============================================================

existing = list(OUTPUT_DIR.glob("*/*.wav"))

if existing:
    raise RuntimeError(
        f"{OUTPUT_DIR} contiene già {len(existing)} wav. "
        "Usa una cartella nuova per non mescolare versioni."
    )

fade_in = int(FADE_IN_MS * sr / 1000)
fade_out = int(FADE_OUT_MS * sr / 1000)

metadata = []

for mic, path in mics.items():

    mic_dir = OUTPUT_DIR / mic
    mic_dir.mkdir(parents=True, exist_ok=True)

    subtype = infos[mic].subtype

    with sf.SoundFile(path, "r") as infile:

        for i, (start, end, onset, ref_peak_db) in enumerate(
            segments, start=1
        ):

            infile.seek(start)

            audio = infile.read(
                frames=end - start,
                dtype="float32",
                always_2d=True
            )

            n = len(audio)

            fi = min(fade_in, n // 2)
            fo = min(fade_out, n // 2)

            if fi > 0:
                audio[:fi] *= np.linspace(0, 1, fi)[:, None]
            if fo > 0:
                audio[-fo:] *= np.linspace(1, 0, fo)[:, None]

            filename = f"{PREFIX}_evt{i:04d}_{mic}.wav"

            sf.write(mic_dir / filename, audio, sr, subtype=subtype)

            metadata.append({
                "event_id": i,
                "mic": mic,
                "filename": filename,
                "rel_path": f"{mic}/{filename}",
                "source_file": path.name,
                "reference_mic": ref_mic,
                "onset_frame": onset,
                "start_frame": start,
                "end_frame": end,
                "start_sec": start / sr,
                "end_sec": end / sr,
                "duration_sec": (end - start) / sr,
                "ref_peak_dbfs": round(float(ref_peak_db), 2),
            })

    print(f"{mic}: {len(segments)} segmenti")


with open(METADATA_FILE, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(metadata[0].keys()))
    writer.writeheader()
    writer.writerows(metadata)

print()
print("DONE")
print("Eventi:", len(segments))
print("File scritti:", len(metadata))
print("Output:", OUTPUT_DIR)
print("Metadata:", METADATA_FILE)