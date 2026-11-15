from pathlib import Path
import urllib.request
import urllib.error
import time


# ============================================================
# CONFIG
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

from local_config import NISR_ROOT as OUTPUT_ROOT

BASE_URL = (
    "https://huggingface.co/datasets/"
    "BumsooKim00/nisr-dataset/resolve/main"
)

OBJECT_IDS = range(1, 1101)

MATERIALS = [
    "Ceramic",
    "Glass",
    "Wood",
    "Plastic",
    "Iron",
    "Polycarbonate",
    "Steel",
    "Tin",
]

RETRIES = 3
RETRY_DELAY = 2


# ============================================================
# DOWNLOAD
# ============================================================

def download_file(url, destination):

    destination.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # skip already downloaded files
    if destination.exists() and destination.stat().st_size > 0:
        return "exists"

    for attempt in range(
        1,
        RETRIES + 1
    ):

        try:

            urllib.request.urlretrieve(
                url,
                destination
            )

            return "downloaded"

        except urllib.error.HTTPError as e:

            # file genuinely absent
            if e.code == 404:
                return "missing"

            if attempt == RETRIES:
                return f"http_error_{e.code}"

        except Exception as e:

            if attempt == RETRIES:
                return f"error_{type(e).__name__}"

        time.sleep(
            RETRY_DELAY
        )

    return "failed"


# ============================================================
# MAIN
# ============================================================

def main():

    total_expected = (
        len(list(OBJECT_IDS))
        * len(MATERIALS)
    )

    downloaded = 0
    existed = 0
    missing = 0
    errors = 0

    processed = 0

    print()
    print("====================================")
    print("NISR FEAT DOWNLOADER")
    print("====================================")
    print()

    print(
        f"Target files: {total_expected}"
    )

    print(
        f"Output root: {OUTPUT_ROOT}"
    )

    print()

    for obj_id in OBJECT_IDS:

        for material in MATERIALS:

            processed += 1

            relative_path = (
                Path("training_dataset")
                / str(obj_id)
                / "feat"
                / f"feat_{material}.npz"
            )

            destination = (
                OUTPUT_ROOT
                / relative_path
            )

            url = (
                f"{BASE_URL}/"
                f"{relative_path.as_posix()}"
            )

            result = download_file(
                url,
                destination
            )

            if result == "downloaded":

                downloaded += 1

                print(
                    f"[{processed}/{total_expected}] "
                    f"DOWNLOADED  "
                    f"{relative_path}"
                )

            elif result == "exists":

                existed += 1

                print(
                    f"[{processed}/{total_expected}] "
                    f"EXISTS      "
                    f"{relative_path}"
                )

            elif result == "missing":

                missing += 1

                print(
                    f"[{processed}/{total_expected}] "
                    f"MISSING     "
                    f"{relative_path}"
                )

            else:

                errors += 1

                print(
                    f"[{processed}/{total_expected}] "
                    f"ERROR       "
                    f"{relative_path} "
                    f"({result})"
                )

    print()
    print("====================================")
    print("DONE")
    print("====================================")

    print(
        f"Downloaded: {downloaded}"
    )

    print(
        f"Already existed: {existed}"
    )

    print(
        f"Missing: {missing}"
    )

    print(
        f"Errors: {errors}"
    )


if __name__ == "__main__":
    main()