# Processo separato che calcola gli embedding PANNs dei file esterni al corpus
# (es. results/current_essentia/01.wav, registrazioni dal vivo salvate da Max).
#
# Lo avvia osc_search_server.py: usare PyTorch dentro il server si bloccava.
# Qui il modello vive nel thread principale di un processo tutto suo, sulla
# GPU del Mac (mps) come in analyze_panns.py.
#
# Protocollo (una riga per messaggio, JSON):
#   server -> worker:  {"path": "..."}
#   worker -> server:  @@{"ready": true, "device": "mps"}
#                      @@{"emb": [...]}   oppure   @@{"error": "..."}
# Le righe senza "@@" sono normali messaggi di log.

import json
import sys

import analyze_panns as AP


def reply(obj):
    sys.stdout.write("@@" + json.dumps(obj) + "\n")
    sys.stdout.flush()


def main():
    device = sys.argv[1] if len(sys.argv) > 1 else "auto"

    try:
        model, _, device_name = AP.load_model(device)
    except Exception as e:
        reply({"ready": False, "error": str(e)})
        return

    reply({"ready": True, "device": device_name})

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue

        try:
            path = json.loads(line)["path"]
            audio, *_ = AP.load_audio(path)

            try:
                _, emb = AP.infer(model, device_name, audio)
            except RuntimeError:
                if device_name == "cpu":
                    raise
                device_name = "cpu"
                model.to("cpu")
                _, emb = AP.infer(model, device_name, audio)

            reply({"emb": [float(x) for x in emb]})

        except Exception as e:
            reply({"error": f"{type(e).__name__}: {e}"})


if __name__ == "__main__":
    main()
