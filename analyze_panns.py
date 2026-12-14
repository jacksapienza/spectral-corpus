# Analisi PANNs (CNN14, AudioSet) del corpus.
# Per ogni file: embedding a 2048 dimensioni e probabilità sulle 527 classi AudioSet.
#
# Incrementale come analyze_corpus.py: i file già presenti in panns/panns_index.csv
# vengono saltati. I risultati vengono salvati a blocchi (chunk), quindi se interrompi
# con Ctrl+C perdi al massimo l'ultimo blocco.
#
# Uso:
#   python3 analyze_panns.py --limit 500     # prova su 500 file presi a caso
#   python3 analyze_panns.py                 # tutto il resto del corpus

from pathlib import Path
import argparse
import csv
import time
import urllib.request

import numpy as np
import pandas as pd
import soundfile as sf
import librosa
from tqdm import tqdm


# ============================================================
# CONFIG
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

INVENTORY_CSV = PROJECT_ROOT / "corpus_inventory.csv"

PANNS_DIR = PROJECT_ROOT / "panns"
INDEX_CSV = PANNS_DIR / "panns_index.csv"
LABELS_TXT = PANNS_DIR / "labels.txt"

# Modello: stessa cartella usata da panns_inference
MODEL_DIR = Path.home() / "panns_data"
CHECKPOINT = MODEL_DIR / "Cnn14_mAP=0.431.pth"
LABELS_CSV = MODEL_DIR / "class_labels_indices.csv"

CHECKPOINT_URL = (
    "https://zenodo.org/record/3987831/files/"
    "Cnn14_mAP%3D0.431.pth?download=1"
)
LABELS_URL = (
    "http://storage.googleapis.com/us_audioset/"
    "youtube_corpus/v1/csv/class_labels_indices.csv"
)

MODEL_SR = 32000

# Come analyze_corpus.py: al massimo 30 s, presi al centro del file
MAX_ANALYSIS_SECONDS = 30.0

# Silenzio iniziale/finale tolto prima del modello (dB sotto il picco)
TRIM_TOP_DB = 60

# Durata minima in ingresso al modello. I suoni più corti vengono ripetuti
# (non completati con silenzio: il silenzio domina la media temporale di CNN14
# e tutti i one-shot finivano con la stessa uscita "Speech 0.04 / Vehicle").
MIN_SECONDS = 1.0

# Su mps ogni lunghezza diversa dell'input crea un nuovo grafo in memoria:
# con 100.000 file di durata diversa la memoria cresce fino a riempire il disco
# (swap). Le lunghezze vengono quindi arrotondate per difetto a multipli di
# BUCKET_SECONDS (al massimo ~60 forme diverse fino a 30 s).
BUCKET_SECONDS = 0.5

CHUNK_SIZE = 500
TOP_K = 5

# Etichette troppo generiche: restano nelle probabilità salvate (e quindi
# utilizzabili nella ricerca), ma non vengono scritte tra le TOP_K dell'indice.
SKIP_TAGS = {"Music"}

# Normalizzazione del picco prima del modello: i sample registrati piano
# altrimenti vengono letti come "Silence". Sotto PEAK_FLOOR (silenzio digitale
# o quasi) il file resta com'è.
NORMALIZE_PEAK = 0.9
PEAK_FLOOR = 1e-5


# ============================================================
# MODELLO
# ============================================================

def download_if_missing(url, path, min_bytes=0):
    # panns_inference scarica con wget, che su macOS di solito manca:
    # scarichiamo noi i file, così la libreria li trova già pronti.
    if path.exists() and path.stat().st_size > min_bytes:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Scarico {path.name} ...")
    tmp = path.with_suffix(path.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(path)


def load_model(device_name):
    download_if_missing(LABELS_URL, LABELS_CSV)
    download_if_missing(CHECKPOINT_URL, CHECKPOINT, min_bytes=3e8)

    import torch
    from panns_inference.models import Cnn14
    from panns_inference.config import labels

    if device_name == "auto":
        if torch.backends.mps.is_available():
            device_name = "mps"
        elif torch.cuda.is_available():
            device_name = "cuda"
        else:
            device_name = "cpu"

    model = Cnn14(
        sample_rate=MODEL_SR,
        window_size=1024,
        hop_size=320,
        mel_bins=64,
        fmin=50,
        fmax=14000,
        classes_num=len(labels),
    )

    checkpoint = torch.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=False,
    )
    model.load_state_dict(checkpoint["model"])
    model.eval()
    model.to(device_name)

    return model, list(labels), device_name


def infer(model, device_name, audio):
    import torch

    x = torch.from_numpy(audio[None, :]).to(device_name)

    with torch.no_grad():
        out = model(x, None)

    probs = out["clipwise_output"][0].float().cpu().numpy()
    emb = out["embedding"][0].float().cpu().numpy()

    return probs, emb


# ============================================================
# AUDIO
# ============================================================

def load_audio(path):
    info = sf.info(path)
    sr = info.samplerate
    max_frames = int(MAX_ANALYSIS_SECONDS * sr)

    truncated = info.frames > max_frames

    if truncated:
        start = (info.frames - max_frames) // 2
        audio, sr = sf.read(
            path, start=start, frames=max_frames,
            dtype="float32", always_2d=True
        )
    else:
        audio, sr = sf.read(path, dtype="float32", always_2d=True)

    audio = audio.mean(axis=1)

    if sr != MODEL_SR:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=MODEL_SR)

    seconds = len(audio) / MODEL_SR

    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    peak_dbfs = 20 * np.log10(max(peak, 1e-12))

    if peak > PEAK_FLOOR:
        audio = audio * (NORMALIZE_PEAK / peak)

    if peak > PEAK_FLOOR:
        trimmed, _ = librosa.effects.trim(audio, top_db=TRIM_TOP_DB)
        if len(trimmed) > 0:
            audio = trimmed

    min_len = int(MIN_SECONDS * MODEL_SR)
    if len(audio) == 0:
        audio = np.zeros(min_len, dtype=np.float32)
    elif len(audio) < min_len:
        reps = int(np.ceil(min_len / len(audio)))
        audio = np.tile(audio, reps)[:min_len]

    bucket = int(BUCKET_SECONDS * MODEL_SR)
    audio = audio[: max(min_len, (len(audio) // bucket) * bucket)]

    return audio.astype(np.float32), seconds, truncated, peak_dbfs


# ============================================================
# SALVATAGGIO
# ============================================================

INDEX_FIELDS = (
    ["path", "chunk", "row", "analysis_seconds", "truncated", "peak_dbfs"]
    + [f"tag_{i}" for i in range(1, TOP_K + 1)]
    + [f"score_{i}" for i in range(1, TOP_K + 1)]
    + ["analysis_error"]
)


def load_completed_paths():
    if not INDEX_CSV.exists():
        return set()
    done = pd.read_csv(INDEX_CSV, usecols=["path"])
    return set(done["path"].dropna())


def next_chunk_id():
    ids = [int(p.stem.split("_")[1]) for p in PANNS_DIR.glob("chunk_*.npz")]
    return max(ids, default=0) + 1


def flush(chunk_id, rows, embs, probs):
    # Prima il .npz, poi le righe dell'indice: se si interrompe nel mezzo,
    # al massimo resta un chunk senza righe, che viene ignorato.
    if embs:
        np.savez(
            PANNS_DIR / f"chunk_{chunk_id:05d}.npz",
            emb=np.stack(embs).astype(np.float16),
            probs=np.stack(probs).astype(np.float16),
        )

    write_header = not INDEX_CSV.exists()
    with open(INDEX_CSV, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=INDEX_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None,
                        help="analizza solo N file presi a caso (prova)")
    parser.add_argument("--device", default="auto",
                        help="auto | mps | cpu")
    args = parser.parse_args()

    PANNS_DIR.mkdir(exist_ok=True)

    inventory = pd.read_csv(INVENTORY_CSV, low_memory=False)
    inventory = inventory[inventory["error"].fillna("") == ""]

    completed = load_completed_paths()
    pending = inventory[~inventory["path"].isin(completed)]["path"].tolist()

    print()
    print(f"Files in inventory: {len(inventory)}")
    print(f"Already analyzed:   {len(completed)}")
    print(f"Remaining:          {len(pending)}")

    if args.limit:
        rng = np.random.default_rng(0)
        pending = [str(p) for p in rng.permutation(pending)[: args.limit]]
        print(f"Prova su:           {len(pending)} file")

    if not pending:
        return

    model, labels, device_name = load_model(args.device)
    print("Device:", device_name)

    LABELS_TXT.write_text("\n".join(labels) + "\n")

    chunk_id = next_chunk_id()
    rows, embs, probs_list = [], [], []
    errors = 0
    t0 = time.time()

    try:
        for path in tqdm(pending):
            row = {k: "" for k in INDEX_FIELDS}
            row["path"] = path

            try:
                audio, seconds, truncated, peak_dbfs = load_audio(path)

                try:
                    probs, emb = infer(model, device_name, audio)
                except RuntimeError:
                    if device_name == "cpu":
                        raise
                    # alcune operazioni possono non essere supportate da mps:
                    # si continua su CPU
                    print(f"\n{device_name} non funziona, passo a CPU")
                    device_name = "cpu"
                    model.to("cpu")
                    probs, emb = infer(model, device_name, audio)

                top = [
                    ix for ix in np.argsort(probs)[::-1]
                    if labels[ix] not in SKIP_TAGS
                ][:TOP_K]

                row["chunk"] = chunk_id
                row["row"] = len(embs)
                row["analysis_seconds"] = round(seconds, 3)
                row["truncated"] = truncated
                row["peak_dbfs"] = round(peak_dbfs, 1)
                for i, ix in enumerate(top, start=1):
                    row[f"tag_{i}"] = labels[ix]
                    row[f"score_{i}"] = round(float(probs[ix]), 4)

                embs.append(emb)
                probs_list.append(probs)

            except Exception as e:
                errors += 1
                row["chunk"] = -1
                row["row"] = -1
                row["analysis_error"] = str(e)[:300]

            rows.append(row)

            if len(rows) >= CHUNK_SIZE:
                flush(chunk_id, rows, embs, probs_list)
                chunk_id += 1
                rows, embs, probs_list = [], [], []

                if device_name == "mps":
                    import torch
                    torch.mps.empty_cache()

    except KeyboardInterrupt:
        print("\nInterrotto: salvo l'ultimo blocco.")

    finally:
        if rows:
            flush(chunk_id, rows, embs, probs_list)

    elapsed = time.time() - t0
    processed = len(load_completed_paths()) - len(completed)
    remaining_after = len(inventory) - len(completed) - processed

    print()
    print("DONE")
    print(f"Analizzati: {processed}  (errori: {errors})")
    print(f"Tempo:      {elapsed:.1f} s")

    if processed:
        speed = processed / elapsed
        print(f"Velocità:   {speed:.1f} file/s")
        print(
            f"Stima per i {remaining_after} file rimanenti: "
            f"{remaining_after / speed / 3600:.1f} h"
        )

    print(f"Output:     {PANNS_DIR}")


if __name__ == "__main__":
    main()
