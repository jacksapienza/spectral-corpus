# Patch Max

`spectral_find.maxpat` è il client del server di ricerca. È stata salvata con Max 9.1.4.

## Dipendenze

- [bach](https://www.bachproject.net/) (package di Max): `bach.roll`, `bach.score`, `bach.playkeys` e altri.

Le subpatch (`masticaROLL`, `masticaSCORE`, `countingOnset`) sono incluse nella patch. Non servono altri file.

## Collegamenti OSC

| Oggetto | Verso |
|---|---|
| `udpsend 127.0.0.1 9988` | `osc_search_server.py` |
| `udpreceive 9990` | risposte di `osc_search_server.py` |
| `udpsend 127.0.0.1 1426` | `midi_browser.py` |
| `udpreceive 1425` | risposte di `midi_browser.py` |

Route usate: `/search_notes`, `/search_notes_essentia`, `/search_physicalChords`, `/set_transform`; per il MIDI `/random_midi`, `/next_midi`, `/prev_midi`, `/notes_min`, …

## Uso

1. Avvia `python3 osc_search_server.py` (e, se serve, `python3 midi_browser.py`).
2. Apri `spectral_find.maxpat`.
3. Scrivi le note in `bach.roll`/`bach.score`, oppure caricale da MIDI o MusicXML, e lancia la ricerca. I risultati vengono caricati nel `buffer~ candidateTest`.

La patch cerca `Stornellatrice1-Planoforte.musicxml` accanto a sé: il file non è nel repository. Puoi caricare un MusicXML qualsiasi.
