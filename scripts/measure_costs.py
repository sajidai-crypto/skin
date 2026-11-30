"""Coûts de calcul des backbones : paramètres, GMACs, débit et latence (GPU et CPU).

Mesures séparées de l'entraînement (``run_backbones.py``) pour qu'elles soient faites
dans des conditions contrôlées : machine **sur secteur** (sur batterie, un portable bride
son GPU ; le script refuse de mesurer sauf ``--allow-battery``), aucun autre calcul en cours.

Mesures (médiane de ``--repeats`` répétitions, chacune elle-même médiane de passes
chronométrées après échauffement, voir ``src.backbones.time_inference``) :

- ``gpu_ms_per_image_b32`` : débit GPU, lots de 32 images, bfloat16 ;
- ``gpu_latency_ms_b1`` : latence GPU pour une image, bfloat16 ;
- ``cpu_latency_ms_b1`` : latence CPU pour une image, float32 (indicateur grossier pour
  un appareil sans GPU ; ce n'est pas une mesure sur smartphone).

Les poids n'ont pas d'influence sur ces mesures : les réseaux sont construits sans poids
pré-entraînés, avec une tête à 2 classes. Sortie : ``<run>/costs.json``.

Exemple (depuis ``psoriasis_surface_app``) :

    .venv\\Scripts\\python.exe scripts\\measure_costs.py --run outputs\\backbones\\v1
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
from datetime import UTC, datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch  # noqa: E402

from src.backbones import (  # noqa: E402
    BACKBONES,
    build_model,
    count_gflops,
    count_parameters,
    time_inference,
)


def power_on_ac() -> bool | None:
    """``True`` sur secteur, ``False`` sur batterie, ``None`` si inconnu (hors Windows)."""
    if sys.platform != "win32":
        return None
    import ctypes

    class SystemPowerStatus(ctypes.Structure):
        _fields_ = [("ACLineStatus", ctypes.c_ubyte), ("BatteryFlag", ctypes.c_ubyte),
                    ("BatteryLifePercent", ctypes.c_ubyte), ("SystemStatusFlag", ctypes.c_ubyte),
                    ("BatteryLifeTime", ctypes.c_ulong), ("BatteryFullLifeTime", ctypes.c_ulong)]

    status = SystemPowerStatus()
    if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)):
        return None
    return {0: False, 1: True}.get(status.ACLineStatus)


def cpu_name() -> str:
    if sys.platform == "win32":
        try:
            import winreg

            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                 r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    return platform.processor() or "unknown"


def median_of(fn, repeats: int) -> float:
    return round(statistics.median(fn() for _ in range(repeats)), 3)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Backbone computational costs")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--backbones", default=",".join(BACKBONES))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--allow-battery", action="store_true")
    args = parser.parse_args(argv)

    on_ac = power_on_ac()
    if on_ac is False and not args.allow_battery:
        print("Machine sur batterie : mesures refusées (GPU bridé). Branchez le secteur "
              "ou utilisez --allow-battery.", file=sys.stderr)
        return 2
    if not torch.cuda.is_available():
        print("CUDA indisponible : seules les mesures CPU seraient possibles.", file=sys.stderr)
        return 2
    gpu = torch.device("cuda")
    cpu = torch.device("cpu")
    result = {
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "gpu": torch.cuda.get_device_name(0), "cpu": cpu_name(),
        "cpu_threads": torch.get_num_threads(), "power_on_ac": on_ac,
        "torch": torch.__version__, "input_size": 224,
        "notes": "GPU: bfloat16 autocast; CPU: float32; median of repeated timings.",
        "backbones": {},
    }
    for name in args.backbones.split(","):
        model = build_model(name, 2, None)
        gflops = count_gflops(model)
        entry = {
            "label": BACKBONES[name].label, "family": BACKBONES[name].family,
            "params_million": round(count_parameters(model) / 1e6, 2),
            "gflops_224": round(gflops, 2), "gmacs_224": round(gflops / 2, 2),
            "gpu_ms_per_image_b32": median_of(
                lambda m=model: time_inference(m, gpu, batch_size=32, repeats=30), args.repeats),
            "gpu_latency_ms_b1": median_of(
                lambda m=model: time_inference(m, gpu, batch_size=1, repeats=100), args.repeats),
        }
        model = model.to(cpu)
        entry["cpu_latency_ms_b1"] = median_of(
            lambda m=model: time_inference(m, cpu, batch_size=1, repeats=20), args.repeats)
        result["backbones"][name] = entry
        print(f"{name:16s} {entry}", flush=True)
        del model
        torch.cuda.empty_cache()
    (args.run / "costs.json").write_text(json.dumps(result, indent=2, ensure_ascii=False),
                                         encoding="utf-8")
    print(f"Coûts : {args.run / 'costs.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
