"""Local web app for the photo tool: photo -> foods -> grams, kcal and macros.

    uv run scripts/app.py            # http://127.0.0.1:7860, only this computer
    uv run scripts/app.py --lan      # also from the phone, on the same network (anyone on it can enter)

Server: food_nutrition/web/server.py (a small JSON API over food_nutrition.infer); page: web/static/.
The model is loaded once, at start (GPU if there is one). Nothing leaves the computer: the models load
from the local Hugging Face cache without asking the Hub (HF_HUB_OFFLINE=1; set HF_HUB_OFFLINE=0 the
first time, if they were never downloaded on this computer).
"""

import argparse
import os
import socket
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # before transformers/timm are imported

import uvicorn

from food_nutrition.infer import Estimator
from food_nutrition.model_b.text_queries import encode
from food_nutrition.web.server import create_app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lan", action="store_true", help="listen on the local network (to use it from the phone)")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--own", type=Path, default=Path("data/own"), help="own set folder (docs/SET_PROPIO.md)")
    args = ap.parse_args()

    print("Cargando el modelo (una sola vez)...", flush=True)
    est = Estimator()
    encode(["warm-up"])  # loads SigLIP 2 for the name search now, not on the first request
    print(f"Modelo y búsqueda en: {est.device}", flush=True)
    host = "0.0.0.0" if args.lan else "127.0.0.1"
    if args.lan:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.connect(("10.255.255.255", 1))  # UDP connect sends nothing: it only picks the LAN interface
                ip = s.getsockname()[0]
        except OSError:
            ip = "<la IP de esta computadora>"
        print(f"\n⚠️  ATENCIÓN: escuchando en la red local. CUALQUIERA en esta red puede entrar en "
              f"http://{ip}:{args.port} y ver/subir fotos y guardar en {args.own}/.\n", flush=True)
    print(f"Abrí http://{'127.0.0.1' if not args.lan else ip}:{args.port}", flush=True)
    uvicorn.run(create_app(est, args.own), host=host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
