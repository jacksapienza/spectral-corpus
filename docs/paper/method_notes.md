# Note di metodo (stato al 2026-11-15, ricavate dal codice)

## Inventario
- `scan_corpus.py` percorre ricorsivamente le radici del corpus. Estensioni accettate: wav/wave/aif/aiff/flac/ogg. I metadati vengono letti con libsndfile.
- Corpus attuale (`corpus_summary.txt`): 150.760 file trovati, 103.246 leggibili, 128 GB, 159 h; durata mediana 3,5 s. Prevalgono 44,1 kHz (78k file) e 48 kHz (25k).
- Gli errori (47.514) erano quasi certamente file AppleDouble `._*` sul volume esterno. Dalla versione nel repository vengono esclusi: **rifare lo scan e aggiornare questi numeri.**

## Analisi spettrale (`analyze_corpus.py`)
- STFT con N=4096 e hop 1024, sui primi 30 s di ogni file.
- I 10 picchi spettrali principali (20 Hz–20 kHz, distanza minima 30 Hz) diventano un insieme di "note" del suono.
- Descrittori: rms, centroid, spread, flatness, entropy, rolloff 85%, crest.

## Analisi armonica (`analyze_harmonic.py`)
- Essentia: PitchYinFFT (40–5000 Hz, confidenza ≥ 0.5), SpectralPeaks, HarmonicPeaks, Inharmonicity.
- Per file: statistiche del pitch, inarmonicità, rapporto armonico, prime 10 armoniche.

## Ricerca
- **Relativa** (`/search_notes`): il target è un insieme di intervalli in cents. Per ogni combinazione di picchi del candidato, gli intervalli sono riferiti al primo picco.
  - `score = RMS_cents/1200 + 0.10 · mean(1 − amp)`
  - `confidence = 1/(1+score)`
- **Assoluta** (`/search_notes_essentia`): le frequenze target vengono assegnate alle armoniche del candidato con l'algoritmo ungherese (`linear_sum_assignment`).
  - `confidence = 1/(1 + RMS_cents/100)`
- **Modi fisici** (`/search_physicalChords`): confronto con i primi 12 modi di `physical_modes.csv` (dataset NISR); restituisce 10 modi.

## Trasformazioni (`/set_transform`)
- `pitch_shift`: Rubber Band, shift globale; copia diretta se |shift| < 0,01 cents.
- `spectral_warp`: deformazione per bande verso le frequenze target. Strength 0.75, max ±200 cents, FFT 4096 / hop 1024.
- `spectral_exaggerate`: stesso algoritmo con strength 1.5, max ±700 cents.

## Integrazione
- Server OSC (python-osc) ⇄ Max/MSP. I path originali vanno a Max (buffer). Le preview vengono scritte in `results/`.

## Segmentazione multimicrofono
- Onset (librosa, backtrack) calcolati su un canale di riferimento (microfono a contatto), poi applicati in modo identico a tutti i canali.
- Il risultato sono eventi allineati in N "viste" microfoniche.
