from pathlib import Path
import random

import pandas as pd

from pythonosc.dispatcher import Dispatcher
from pythonosc.osc_server import BlockingOSCUDPServer
from pythonosc.udp_client import SimpleUDPClient


# ============================================================
# CONFIG
# ============================================================

from local_config import MIDI_ANALYZED_CSV as CSV_FILE

PYTHON_IP = "127.0.0.1"
PYTHON_PORT = 1426

MAX_IP = "127.0.0.1"
MAX_PORT = 1425


# ============================================================
# OSC CLIENT -> MAX
# ============================================================

max_client = SimpleUDPClient(
    MAX_IP,
    MAX_PORT
)


# ============================================================
# LOAD CORPUS
# ============================================================

df = pd.read_csv(
    CSV_FILE
)


# teniamo solo MIDI analizzati correttamente
df = df[
    df["error"].fillna("") == ""
].copy()


# ============================================================
# DERIVED DATA
# ============================================================

df["notes_per_second"] = (
    df["n_notes"]
    /
    df["duration_sec"].replace(0, pd.NA)
)

df["pitch_span"] = (
    df["max_pitch"]
    -
    df["min_pitch"]
)


print()
print("==============================")
print("MIDI CORPUS")
print("==============================")
print()
print("Valid MIDI:", len(df))
print()


# ============================================================
# FILTER STATE
# ============================================================

filters = {

    "notes_min": None,
    "notes_max": None,

    "duration_min": None,
    "duration_max": None,

    "pitch_min": None,
    "pitch_max": None,

    "tracks_max": None,

    "density_min": None,
    "density_max": None
}


filtered_df = df.copy()

current_index = 0


# ============================================================
# APPLY FILTERS
# ============================================================

def apply_filters():

    global filtered_df
    global current_index

    result = df.copy()


    if filters["notes_min"] is not None:

        result = result[
            result["n_notes"]
            >=
            filters["notes_min"]
        ]


    if filters["notes_max"] is not None:

        result = result[
            result["n_notes"]
            <=
            filters["notes_max"]
        ]


    if filters["duration_min"] is not None:

        result = result[
            result["duration_sec"]
            >=
            filters["duration_min"]
        ]


    if filters["duration_max"] is not None:

        result = result[
            result["duration_sec"]
            <=
            filters["duration_max"]
        ]


    if filters["pitch_min"] is not None:

        result = result[
            result["min_pitch"]
            >=
            filters["pitch_min"]
        ]


    if filters["pitch_max"] is not None:

        result = result[
            result["max_pitch"]
            <=
            filters["pitch_max"]
        ]


    if filters["tracks_max"] is not None:

        result = result[
            result["n_tracks"]
            <=
            filters["tracks_max"]
        ]


    if filters["density_min"] is not None:

        result = result[
            result["notes_per_second"]
            >=
            filters["density_min"]
        ]


    if filters["density_max"] is not None:

        result = result[
            result["notes_per_second"]
            <=
            filters["density_max"]
        ]


    filtered_df = result.reset_index(
        drop=True
    )

    current_index = 0


    print(
        "Filtered MIDI:",
        len(filtered_df)
    )


# ============================================================
# SEND MIDI
# ============================================================

def send_current_midi():

    global current_index


    if len(filtered_df) == 0:

        print(
            "No MIDI match filters"
        )

        max_client.send_message(
            "/midi_empty",
            1
        )

        return


    row = filtered_df.iloc[
        current_index
    ]


    path = str(
        row["path"]
    )


    print()
    print(
        "MIDI:",
        current_index + 1,
        "/",
        len(filtered_df)
    )

    print(
        path
    )


    # path
    max_client.send_message(
        "/midi_result",
        path
    )


    # posizione nel corpus filtrato
    max_client.send_message(
        "/midi_index",
        [
            current_index + 1,
            len(filtered_df)
        ]
    )


    # qualche informazione utile
    max_client.send_message(
        "/midi_info",
        [
            int(row["n_notes"]),
            float(row["duration_sec"]),
            int(row["min_pitch"]),
            int(row["max_pitch"]),
            int(row["n_tracks"]),
            float(row["notes_per_second"])
        ]
    )


# ============================================================
# NAVIGATION
# ============================================================

def random_midi_handler(
    address,
    *args
):

    global current_index

    if len(filtered_df) == 0:
        send_current_midi()
        return

    current_index = random.randrange(
        len(filtered_df)
    )

    send_current_midi()


def next_midi_handler(
    address,
    *args
):

    global current_index

    if len(filtered_df) == 0:
        send_current_midi()
        return

    current_index += 1

    if current_index >= len(filtered_df):

        current_index = 0

    send_current_midi()


def prev_midi_handler(
    address,
    *args
):

    global current_index

    if len(filtered_df) == 0:
        send_current_midi()
        return

    current_index -= 1

    if current_index < 0:

        current_index = (
            len(filtered_df) - 1
        )

    send_current_midi()


# ============================================================
# FILTER HANDLERS
# ============================================================

def set_filter(
    name,
    value
):

    filters[name] = value

    print(
        name,
        "=",
        value
    )

    apply_filters()


def notes_min_handler(
    address,
    value
):

    set_filter(
        "notes_min",
        int(value)
    )


def notes_max_handler(
    address,
    value
):

    set_filter(
        "notes_max",
        int(value)
    )


def duration_min_handler(
    address,
    value
):

    set_filter(
        "duration_min",
        float(value)
    )


def duration_max_handler(
    address,
    value
):

    set_filter(
        "duration_max",
        float(value)
    )


def pitch_min_handler(
    address,
    value
):

    set_filter(
        "pitch_min",
        int(value)
    )


def pitch_max_handler(
    address,
    value
):

    set_filter(
        "pitch_max",
        int(value)
    )


def tracks_max_handler(
    address,
    value
):

    set_filter(
        "tracks_max",
        int(value)
    )


def density_min_handler(
    address,
    value
):

    set_filter(
        "density_min",
        float(value)
    )


def density_max_handler(
    address,
    value
):

    set_filter(
        "density_max",
        float(value)
    )


# ============================================================
# RESET FILTERS
# ============================================================

def reset_filters_handler(
    address,
    *args
):

    global filters

    for key in filters:

        filters[key] = None

    apply_filters()

    print(
        "Filters reset"
    )

    max_client.send_message(
        "/filters_reset",
        1
    )


# ============================================================
# CORPUS INFO
# ============================================================

def corpus_info_handler(
    address,
    *args
):

    max_client.send_message(
        "/corpus_info",
        [
            len(df),
            len(filtered_df)
        ]
    )


# ============================================================
# OSC DISPATCHER
# ============================================================

dispatcher = Dispatcher()


# navigation

dispatcher.map(
    "/random_midi",
    random_midi_handler
)

dispatcher.map(
    "/next_midi",
    next_midi_handler
)

dispatcher.map(
    "/prev_midi",
    prev_midi_handler
)


# filters

dispatcher.map(
    "/notes_min",
    notes_min_handler
)

dispatcher.map(
    "/notes_max",
    notes_max_handler
)

dispatcher.map(
    "/duration_min",
    duration_min_handler
)

dispatcher.map(
    "/duration_max",
    duration_max_handler
)

dispatcher.map(
    "/pitch_min",
    pitch_min_handler
)

dispatcher.map(
    "/pitch_max",
    pitch_max_handler
)

dispatcher.map(
    "/tracks_max",
    tracks_max_handler
)

dispatcher.map(
    "/density_min",
    density_min_handler
)

dispatcher.map(
    "/density_max",
    density_max_handler
)


# service

dispatcher.map(
    "/reset_filters",
    reset_filters_handler
)

dispatcher.map(
    "/corpus_info",
    corpus_info_handler
)


# ============================================================
# SERVER
# ============================================================

server = BlockingOSCUDPServer(
    (
        PYTHON_IP,
        PYTHON_PORT
    ),
    dispatcher
)


print(
    f"Listening on "
    f"{PYTHON_IP}:{PYTHON_PORT}"
)


server.serve_forever()