# Copia questo file in local_config.py e inserisci i path della tua macchina.
# local_config.py è escluso da git.

from pathlib import Path

# Radici del corpus audio (scan_corpus.py)
SAMPLE_ROOTS = [
    Path("/percorso/ai/samples"),
    Path("/Volumes/HD_ESTERNO/samples_external"),
]

# Dataset NISR (download_nisr.py, build_physical_modes.py)
NISR_ROOT = Path("/Volumes/HD_ESTERNO/nisr-dataset")

# CSV MIDI analizzato (midi_browser.py)
MIDI_ANALYZED_CSV = Path("/percorso/midi_corpus_analyzed.csv")

# Segmentazione multimicrofono (segment_piano_multimic.py)
PIANO_INPUT_DIR = Path("/Volumes/HD_ESTERNO/registrazioni_raw")
PIANO_OUTPUT_DIR = Path("/Volumes/HD_ESTERNO/samples_external/pianoforte/segments")
