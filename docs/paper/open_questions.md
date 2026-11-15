# Domande aperte / da misurare prima di scrivere

## Dati
- [ ] Rifare lo scan dopo l'esclusione dei file `._*`: quanti errori restano davvero?
- [ ] Le confidence delle tre ricerche non sono sulla stessa scala: serve normalizzarle per poterle confrontare?
- [ ] Distribuzione dei descrittori sul corpus (figure): quanto è "armonico" l'archivio?
- [ ] Identità dei file = path assoluto: per la riproducibilità passare a path relativo alla radice + hash.

## Valutazione
- [ ] Accuratezza: dati target noti (es. sample di pianoforte con pitch noto), il sistema trova le note giuste? Con quale errore in cents?
- [ ] Latenza della ricerca e del rendering in funzione della dimensione del corpus.
- [ ] Effetto delle trasformazioni: errore in cents prima e dopo warp/exaggerate (misurato rianalizzando i file renderizzati).
- [ ] Copertura: per un insieme di accordi target, quanti hanno almeno un risultato sopra una soglia di confidenza?

## Licenze e diritti
- [ ] Licenza del dataset NISR.
- [ ] Il corpus contiene librerie commerciali: pubblicare solo statistiche aggregate, mai l'audio o elenchi di file.
- [ ] Licenza del codice di questo repository.

## Teoria
- [ ] Citazione precisa (pagina) di Sloterdijk, _Sfere II_, sull'autocoprofagia; edizione italiana usata.
- [ ] Ruolo di Gosse / _Omphalos_ nel titolo del progetto: renderlo esplicito nel paper.
