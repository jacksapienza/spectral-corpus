# Schema dei dati

I CSV vengono generati dagli script e non sono versionati. Questa pagina descrive le colonne principali. Le colonne sono state ricavate dal codice: da verificare sui file reali.

Chiave comune: `path`, il path assoluto del file audio. È la colonna che collega inventario e analisi.

## corpus_inventory.csv (`scan_corpus.py`)

| Colonna | Significato |
|---|---|
| `path`, `filename`, `extension` | identificazione del file |
| `size_bytes`, `size_mb` | dimensione |
| `samplerate`, `channels`, `frames`, `duration_seconds` | formato |
| `format`, `subtype` | contenitore e codifica (libsndfile) |
| `error` | messaggio se il file non è leggibile |

## corpus_analysis.csv (`analyze_corpus.py`)

STFT con `N_FFT = 4096` e `HOP = 1024`, analizzando al massimo i primi 30 s. Banda 20 Hz – 20 kHz.

| Colonna | Significato |
|---|---|
| `path` | chiave |
| `rms` | livello |
| `centroid`, `spread`, `flatness`, `entropy`, `rolloff` (85%), `crest` | descrittori spettrali |
| `peak_01_freq` … `peak_10_freq` | frequenze dei 10 picchi principali (distanza minima 30 Hz) |
| `peak_01_amp` … `peak_10_amp` | ampiezze relative dei picchi |
| `analysis_seconds`, `truncated` | durata analizzata, se il file è stato troncato |
| `analysis_error` | eventuale errore |

## corpus_harmonic_analysis.csv (`analyze_harmonic.py`)

Essentia: `PitchYinFFT`, `SpectralPeaks`, `HarmonicPeaks`, `Inharmonicity`. Frame 4096, hop 2048, pitch tra 40 e 5000 Hz, confidenza minima 0.5.

| Colonna | Significato |
|---|---|
| `path`, `sample_rate` | chiave e formato |
| `total_frames`, `pitched_frames`, `pitched_frame_ratio` | quanta parte del file ha un pitch affidabile |
| `pitch_median_hz`, `pitch_mean_hz`, `best_pitch_hz` | stime di f0 |
| `pitch_confidence_median`, `pitch_confidence_max` | confidenza |
| `inharmonicity_median`, `inharmonicity_mean`, `best_inharmonicity` | inarmonicità |
| `harmonic_ratio_median`, `harmonic_ratio_mean`, `best_harmonic_ratio` | rapporto armonico |
| `harmonic_01_freq` … `harmonic_10_freq`, `_amp`, `_ratio` | prime 10 armoniche |
| `analysis_seconds`, `truncated`, `analysis_error` | come sopra |

## physical_modes.csv (`build_physical_modes.py`)

Modi di risonanza estratti dal dataset NISR (oggetti × materiali).

| Colonna | Significato |
|---|---|
| `object_id`, `material` | oggetto e materiale (Ceramic, Glass, Wood…) |
| `n_modes` | numero di modi validi (fino a 20, sotto i 20 kHz) |
| `source_file` | file `.npz` di origine |
| `mode_01` … `mode_20` | frequenze dei modi in Hz |

> Prima di pubblicare `physical_modes.csv` va verificata la licenza del dataset NISR, e `source_file` va reso relativo.
