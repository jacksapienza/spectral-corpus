# Lettura dei risultati di analyze_panns.py.
# Non dipende da torch: lo usa il server OSC.
#
# Gli embedding sono tenuti in memoria in float16 già normalizzati
# (circa 420 MB per 100.000 file) e confrontati a blocchi in float32.

from pathlib import Path
import re

import numpy as np
import pandas as pd


BLOCK = 20000


def label_key(label):
    # Confronto senza maiuscole, spazi e punteggiatura:
    # "Gunshot, gunfire" = "Gunshot_gunfire" = "gunshot gunfire"
    return re.sub(r"[^a-z0-9]", "", str(label).lower())


class PannsStore:

    def __init__(self, panns_dir):
        panns_dir = Path(panns_dir)

        index = pd.read_csv(panns_dir / "panns_index.csv", low_memory=False)
        index = index[index["chunk"] >= 0]

        self.labels = (
            (panns_dir / "labels.txt").read_text().splitlines()
        )
        self.label_to_ix = {
            label_key(lb): i for i, lb in enumerate(self.labels)
        }

        embs, probs, paths = [], [], []

        for chunk_id, group in index.groupby("chunk", sort=True):
            data = np.load(panns_dir / f"chunk_{int(chunk_id):05d}.npz")
            rows = group["row"].astype(int).to_numpy()

            e = data["emb"][rows].astype(np.float32)
            e /= np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-12)

            embs.append(e.astype(np.float16))
            probs.append(data["probs"][rows])
            paths.extend(group["path"].tolist())

        self.paths = paths
        self.path_to_ix = {p: i for i, p in enumerate(paths)}
        self.emb = np.concatenate(embs)
        self.probs = np.concatenate(probs)

    def __len__(self):
        return len(self.paths)

    # --------------------------------------------------------

    def label_index(self, label):
        # Accetta "Drum machine", "Drum_machine", "drum machine"...
        return self.label_to_ix.get(label_key(label))

    def embedding(self, path):
        ix = self.path_to_ix.get(path)
        return None if ix is None else self.emb[ix].astype(np.float32)

    def _cosine(self, query_emb, idx=None):
        q = np.asarray(query_emb, dtype=np.float32)
        q = q / max(np.linalg.norm(q), 1e-12)

        n = len(self.paths) if idx is None else len(idx)
        out = np.empty(n, dtype=np.float32)

        for s in range(0, n, BLOCK):
            block = (
                self.emb[s:s + BLOCK]
                if idx is None
                else self.emb[idx[s:s + BLOCK]]
            )
            out[s:s + BLOCK] = block.astype(np.float32) @ q

        # Gli embedding CNN14 sono non negativi: il coseno sta già in [0, 1]
        return np.clip(out, 0.0, 1.0)

    # --------------------------------------------------------

    def similar(self, query_emb, top_n, exclude_path=None, candidates=None):
        """[(path, somiglianza 0-1)] ordinati per somiglianza coseno.
        candidates: indici a cui limitare la ricerca (es. filtro per etichetta)."""
        idx = None if candidates is None else np.asarray(candidates, dtype=int)
        cos = self._cosine(query_emb, idx)

        results = []
        for o in np.argsort(cos)[::-1]:
            ix = int(o) if idx is None else int(idx[o])
            path = self.paths[ix]
            if path == exclude_path:
                continue
            results.append((path, float(cos[o])))
            if len(results) >= top_n:
                break

        return results

    def similarity_to(self, query_emb, paths):
        """Somiglianza della query con una lista di path (0 se il path non è analizzato)."""
        ix = [self.path_to_ix.get(p, -1) for p in paths]
        known = [i for i in ix if i >= 0]
        sims = dict(zip(known, self._cosine(query_emb, np.asarray(known, dtype=int)))) if known else {}
        return [float(sims.get(i, 0.0)) for i in ix]

    def by_label(self, label, top_n=None):
        """[(path, probabilità)] ordinati per probabilità dell'etichetta, None se l'etichetta non esiste."""
        ix = self.label_index(label)
        if ix is None:
            return None
        p = self.probs[:, ix].astype(np.float32)
        order = np.argsort(p)[::-1]
        if top_n:
            order = order[:top_n]
        return [(self.paths[i], float(p[i])) for i in order]
