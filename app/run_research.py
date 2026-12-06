"""Run the safrOn1.0 experiment sweeps against the local running API."""

import argparse
import json
from pathlib import Path
from urllib.request import Request, urlopen

from app.core.config import PROJECT_NAME, settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=f"http://127.0.0.1:{settings.PORT}")
    parser.add_argument("--track", choices=("all", "index", "inference"), default="all")
    parser.add_argument("--repetitions", type=int, choices=range(1, 31), default=1)
    parser.add_argument("--warmup", type=int, choices=range(6), default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--include-mixed", action="store_true")
    parser.add_argument("--output", type=Path, default=settings.DATA_DIR / f"{PROJECT_NAME}-experiments.json")
    args = parser.parse_args()
    plan = []
    if args.track in {"all", "index"}:
        plan.extend(("index", {"size": 100, "fraction": fraction}) for fraction in (0.01, 0.05, 0.20))
        if args.include_mixed:
            plan.append(("index", {"size": 20, "fraction": 0.1, "mutation": "mixed"}))
    if args.track in {"all", "inference"}:
        plan.extend(("inference", {"profile": profile, "warmup": args.warmup})
                    for profile in ("healthy", "battery", "thermal", "memory"))
    for track, payload in plan:
        request = Request(
            f"{args.url}/research/{track}", method="POST",
            data=json.dumps({"seed": args.seed, "repetitions": args.repetitions, **payload}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(request, timeout=3600) as response:
            result = json.load(response)
        print(track, payload, result["sample_count"], "completed", flush=True)
    with urlopen(f"{args.url}/research/experiments", timeout=30) as response:
        results = json.load(response)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(results, indent=2), encoding="utf-8")
    temporary.replace(args.output)
    print(f"Saved the latest recorded measurements to {args.output}", flush=True)


if __name__ == "__main__":
    main()
