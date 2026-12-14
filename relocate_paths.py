# Aggiorna i CSV cumulativi dopo aver spostato o rinominato cartelle del corpus.
#
# I CSV di analisi riconoscono i file dal path assoluto. Se sposti una cartella,
# le righe vecchie puntano a file che non esistono più e quei file verrebbero
# rianalizzati da zero. Questo script:
#   1. sposta le righe dal vecchio prefisso al nuovo (solo per i file che
#      esistono davvero nel nuovo inventario): niente analisi da rifare;
#   2. con --prune toglie le righe che non corrispondono a nessun file
#      dell'inventario.
#
# Prima: rilancia scan_corpus.py, con tutte le radici del corpus disponibili.
#
# Uso:
#   python3 relocate_paths.py --old "/vecchio/percorso" --new "/nuovo/percorso" --prune
#       -> mostra cosa farebbe, senza modificare niente
#   python3 relocate_paths.py --old ... --new ... --prune --apply
#       -> modifica i CSV (con copia di sicurezza accanto)

from pathlib import Path
import argparse
import shutil
import time

import pandas as pd

from local_config import SAMPLE_ROOTS


PROJECT_ROOT = Path(__file__).resolve().parent

INVENTORY_CSV = PROJECT_ROOT / "corpus_inventory.csv"

CUMULATIVE_CSVS = [
    PROJECT_ROOT / "corpus_analysis.csv",
    PROJECT_ROOT / "corpus_harmonic_analysis.csv",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--old", help="vecchio prefisso dei path")
    parser.add_argument("--new", help="nuovo prefisso dei path")
    parser.add_argument("--prune", action="store_true",
                        help="togli le righe senza file corrispondente")
    parser.add_argument("--apply", action="store_true",
                        help="scrivi davvero le modifiche")
    args = parser.parse_args()

    if bool(args.old) != bool(args.new):
        raise SystemExit("--old e --new vanno dati insieme.")

    # Se una radice non è montata, l'inventario è incompleto e --prune
    # cancellerebbe righe buone.
    missing_roots = [r for r in SAMPLE_ROOTS if not Path(r).exists()]
    if missing_roots:
        raise SystemExit(
            "Radici non disponibili (volume non montato?): "
            + ", ".join(str(r) for r in missing_roots)
        )

    inventory_paths = set(
        pd.read_csv(INVENTORY_CSV, usecols=["path"])["path"].dropna()
    )

    print(f"File nell'inventario: {len(inventory_paths)}")
    print("Modalità:", "APPLY" if args.apply else "prova (nessuna modifica)")

    stamp = time.strftime("%Y%m%d-%H%M%S")

    for csv_path in CUMULATIVE_CSVS:

        print()
        print("==", csv_path.name)

        if not csv_path.exists():
            print("   non trovato, salto")
            continue

        df = pd.read_csv(csv_path, low_memory=False)
        n_before = len(df)
        paths = df["path"].astype(str)

        moved = 0
        duplicates = 0

        if args.old:
            old = args.old.rstrip("/") + "/"
            new = args.new.rstrip("/") + "/"

            has_old = paths.str.startswith(old)
            candidate = paths.where(
                ~has_old,
                new + paths.str.slice(len(old))
            )

            can_move = has_old & candidate.isin(inventory_paths)

            # Se il file è già stato rianalizzato al nuovo path,
            # la riga vecchia è un doppione
            already = can_move & candidate.isin(set(paths[~has_old]))
            duplicates = int(already.sum())

            df.loc[can_move, "path"] = candidate[can_move]
            df = df[~already]
            moved = int(can_move.sum()) - duplicates

        orphans = ~df["path"].isin(inventory_paths)
        n_orphans = int(orphans.sum())

        if args.prune:
            df = df[~orphans]

        # Doppioni rimasti (stesso path più volte): tieni l'ultimo
        dup_mask = df["path"].duplicated(keep="last")
        n_dup_left = int(dup_mask.sum())
        df = df[~dup_mask]

        print(f"   righe prima:              {n_before}")
        print(f"   spostate al nuovo path:   {moved}")
        print(f"   doppioni tolti:           {duplicates + n_dup_left}")
        print(
            f"   righe senza file:         {n_orphans}"
            + ("  -> tolte" if args.prune else "  (usa --prune per toglierle)")
        )
        print(f"   righe dopo:               {len(df)}")

        if args.apply:
            backup = csv_path.with_name(
                f"{csv_path.stem}_backup_{stamp}.csv"
            )
            shutil.copy2(csv_path, backup)

            tmp = csv_path.with_suffix(".csv.tmp")
            df.to_csv(tmp, index=False)
            tmp.replace(csv_path)

            print(f"   scritto. Copia di sicurezza: {backup.name}")

    print()
    if not args.apply:
        print("Nessun file modificato. Se i numeri tornano, rilancia con --apply.")


if __name__ == "__main__":
    main()
