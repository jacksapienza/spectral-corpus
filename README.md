# Spectral Corpus

> **Stato: in lavorazione.** Il codice funziona nel mio setup, ma è ancora da consolidare. Interfacce, nomi delle colonne e parametri possono cambiare.

Strumenti per trasformare un archivio personale di sample audio (circa 100.000 file e 159 ore nella versione attuale) in una memoria interrogabile in tempo reale da Max/MSP via OSC. Il sistema:

- inventaria il corpus;
- ne estrae descrittori spettrali e armonici;
- risponde a richieste come "trovami suoni i cui picchi formano questi intervalli" o "questi modi fisici", restituendo i sample originali oppure versioni trasformate per avvicinarle al target.

Nasce dentro una pratica compositiva in cui il materiale già prodotto e accumulato nel tempo viene riassorbito nel lavoro nuovo (vedi [`docs/paper/`](docs/paper/)).

Brano / esibizione collegata: _link in arrivo_.

---

## Pipeline

```text
NUOVI SAMPLE
    ↓
scan_corpus.py          → corpus_inventory.csv, corpus_summary.txt
    ↓
analyze_corpus.py       → corpus_analysis.csv           (picchi STFT + descrittori)
    ↓
analyze_harmonic.py     → corpus_harmonic_analysis.csv  (Essentia: pitch, armoniche, inarmonicità)
    ↓
osc_search_server.py    ⇄ Max/MSP
```

Script accessori:

| Script | Cosa fa |
|---|---|
| `download_nisr.py`, `build_physical_modes.py` | scaricano il dataset NISR e ne estraggono i modi → `physical_modes.csv` |
| `find_similar.py` | ricerca da riga di comando, senza OSC |
| `midi_corpus.py`, `midi_browser.py` | analisi di un corpus MIDI e browser OSC per `bach.roll` |
| `segment_piano_multimic.py` | segmenta registrazioni multimicrofono sincrone usando gli onset di un canale di riferimento |

## Installazione

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp local_config.example.py local_config.py   # poi inserisci i tuoi path
```

Per la trasformazione `pitch_shift` serve anche [Rubber Band](https://breakfastquay.com/rubberband/) da riga di comando (`brew install rubberband`).

## Aggiornare il corpus

```bash
python3 scan_corpus.py
python3 analyze_corpus.py
python3 analyze_harmonic.py
```

- `corpus_inventory.csv` si sovrascrive: è lo stato corrente del corpus.
- `corpus_analysis.csv` e `corpus_harmonic_analysis.csv` sono **cumulativi**: non cancellarli, servono a saltare i file già analizzati.
- Prima di lasciar lavorare l'analisi controlla `Files in inventory / Already analyzed / Remaining`. Se `Already analyzed` torna a 0, fermati e controlla i path (volume non montato, radici cambiate).
- I file vengono identificati dal path assoluto: se sposti o rinomini, vengono trattati come nuovi.

## Server OSC

```bash
python3 osc_search_server.py
```

| Direzione | Indirizzo |
|---|---|
| Max → Python | `127.0.0.1:9988` |
| Python → Max | `127.0.0.1:9990` |

| Route in ingresso | Funzione |
|---|---|
| `/search_notes` | ricerca relativa: intervalli tra i picchi spettrali (`corpus_analysis.csv`) |
| `/search_notes_essentia` | ricerca assoluta: frequenze armoniche, assegnazione ottima (`linear_sum_assignment`), errore RMS in cents |
| `/search_physicalChords` | ricerca sui modi dei modelli fisici (`physical_modes.csv`) |
| `/set_transform` | `pitch_shift` \| `spectral_warp` \| `spectral_exaggerate` |

Risposte: `/status`, `/results_start N`, `/result rank path confidence`, `/results_done N`; per i modelli fisici `/physical_results_start`, `/physical_result`, `/physical_results_done`.

Output su disco:

- `results/current_spectral/`: symlink ai sample originali dell'ultima ricerca relativa.
- `results/current_essentia/`: file **renderizzati**, trasformati secondo `/set_transform`.

`midi_browser.py` usa porte separate: `1426` in ingresso, `1425` verso Max.

## Dati

I CSV generati non sono nel repository: sono grandi (40–70 MB) e contengono path e nomi di sample di librerie di terzi. Lo schema delle colonne è in [`data/schema/`](data/schema/).

## Licenza

Da definire.
