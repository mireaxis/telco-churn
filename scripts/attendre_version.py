"""Attend que le cluster serve exactement le modèle construit par ce pipeline.

Usage : python scripts/attendre_version.py URL_INTERNE [DÉLAI_SECONDES]
"""

import json
import sys
import time
import urllib.request
from pathlib import Path

url = sys.argv[1].rstrip("/") + "/version"
limite = int(sys.argv[2]) if len(sys.argv) > 2 else 900

meta = json.loads(Path("artifacts/meta.json").read_text("utf-8"))
attendu = (meta["modele_sha256"], meta["commit"])

fin = time.monotonic() + limite
suite = 0
while time.monotonic() < fin:
    try:
        with urllib.request.urlopen(url, timeout=5) as r:
            recu = json.load(r)
        servi = (recu["modele_sha256"], recu["commit"])
    except (OSError, ValueError, KeyError) as e:
        servi = f"injoignable ({e})"
    # 5 réponses d'affilée : pendant un rollout, l'ancien pod répond encore
    suite = suite + 1 if servi == attendu else 0
    print(f"servi : {servi} | bonnes réponses d'affilée : {suite}/5", flush=True)
    if suite == 5:
        sys.exit(0)
    time.sleep(10 if suite == 0 else 2)

sys.exit("Délai dépassé : le nouveau modèle n'est pas servi. Aucune promotion.")
