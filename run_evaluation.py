from __future__ import annotations

import argparse
import csv
import hashlib
import json
import lzma
import os
import subprocess
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
DEFAULT_RATIOS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)

SCENARIOS: dict[str, dict[str, Any]] = {
    "closed_world": {
        "archive": "data/closed_world_test.arrow.xz",
        "arrow": ".cache/testsets/closed_world_test.arrow",
        "checkpoint": "checkpoints/closed_world/model.pth",
        "config": "checkpoints/closed_world/config.json",
        "unknown_label": None,
        "batch_size": 128,
    },
    "open_world": {
        "archive": "data/open_world_test.arrow.xz",
        "arrow": ".cache/testsets/open_world_test.arrow",
        "checkpoint": "checkpoints/open_world/model.pth",
        "config": "checkpoints/open_world/config.json",
        "unknown_label": 80,
        "batch_size": 48,
    },
    "wtfpad": {
        "archive": "data/defenses/wtfpad_test.arrow.xz",
        "arrow": ".cache/testsets/wtfpad_test.arrow",
        "checkpoint": "checkpoints/defenses/wtfpad/model.pth",
        "config": "checkpoints/defenses/wtfpad/config.json",
        "unknown_label": None,
        "batch_size": 128,
    },
    "front": {
        "archive": "data/defenses/front_test.arrow.xz",
        "arrow": ".cache/testsets/front_test.arrow",
        "checkpoint": "checkpoints/defenses/front/model.pth",
        "config": "checkpoints/defenses/front/config.json",
        "unknown_label": None,
        "batch_size": 128,
    },
    "tamaraw": {
        "archive": "data/defenses/tamaraw_test.arrow.xz",
        "arrow": ".cache/testsets/tamaraw_test.arrow",
        "checkpoint": "checkpoints/defenses/tamaraw/model.pth",
        "config": "checkpoints/defenses/tamaraw/config.json",
        "unknown_label": None,
        "batch_size": 128,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reproduce BurstMamba closed-world, open-world, and defense evaluation."
    )
    parser.add_argument(
        "--scenario",
        choices=["all", *SCENARIOS],
        default="all",
        help="Evaluation scenario. 'all' runs all five packaged test sets.",
    )
    parser.add_argument(
        "--ratios",
        nargs="+",
        type=float,
        default=list(DEFAULT_RATIOS),
        help="Elapsed-observation ratios to evaluate, each in (0, 1].",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override the paper's scenario-specific evaluation batch size.",
    )
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--output-dir", default="results")
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify packaged files and prepare the test sets without running inference.",
    )
    return parser.parse_args()


def validate_ratios(values: list[float]) -> list[float]:
    ratios: list[float] = []
    for value in values:
        ratio = float(value)
        if not 0.0 < ratio <= 1.0:
            raise ValueError(f"ratio must lie in (0, 1], got {ratio}")
        if ratio not in ratios:
            ratios.append(ratio)
    return ratios


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_checksums() -> dict[str, str]:
    result: dict[str, str] = {}
    checksum_file = ROOT / "SHA256SUMS"
    for line in checksum_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, relative = line.split(maxsplit=1)
        result[relative.strip()] = digest
    return result


def verify_file(path: Path, checksums: dict[str, str]) -> None:
    relative = path.relative_to(ROOT).as_posix()
    expected = checksums.get(relative)
    if expected is None:
        raise RuntimeError(f"missing checksum entry for {relative}")
    actual = sha256(path)
    if actual != expected:
        raise RuntimeError(f"checksum mismatch for {relative}: {actual} != {expected}")


def prepare_testset(spec: dict[str, Any], checksums: dict[str, str]) -> Path:
    archive = ROOT / str(spec["archive"])
    output = ROOT / str(spec["arrow"])
    if not archive.is_file():
        raise FileNotFoundError(archive)
    verify_file(archive, checksums)
    if output.is_file():
        return output

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with lzma.open(archive, "rb") as source, temporary.open("wb") as target:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            target.write(block)
    os.replace(temporary, output)
    return output


def ratio_name(ratio: float) -> str:
    return f"{int(round(ratio * 100)):03d}pct"


def run_scenario(
    name: str,
    spec: dict[str, Any],
    ratios: list[float],
    args: argparse.Namespace,
    checksums: dict[str, str],
) -> None:
    arrow = prepare_testset(spec, checksums)
    checkpoint = ROOT / str(spec["checkpoint"])
    config = ROOT / str(spec["config"])
    verify_file(checkpoint, checksums)
    verify_file(config, checksums)
    if args.verify_only:
        print(f"[verified] {name}: {arrow}")
        return

    scenario_output = (ROOT / args.output_dir / name).resolve()
    scenario_output.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    batch_size = int(spec["batch_size"] if args.batch_size is None else args.batch_size)
    for ratio in ratios:
        output = scenario_output / f"prefix_{ratio_name(ratio)}.json"
        command = [
            sys.executable,
            "-m",
            "burstmamba.eval",
            "--arrow",
            str(arrow),
            "--checkpoint",
            str(checkpoint),
            "--config",
            str(config),
            "--output",
            str(output),
            "--prefix-ratio",
            str(ratio),
            "--prefix-unit",
            "duration",
            "--no-cache",
            "--batch-size",
            str(batch_size),
            "--num-workers",
            str(args.num_workers),
            "--pad-to-multiple",
            "16",
            "--device",
            args.device,
        ]
        if spec["unknown_label"] is not None:
            command.extend(["--unknown-label", str(spec["unknown_label"])])
        print(f"[evaluate] scenario={name} ratio={ratio:.1f}", flush=True)
        subprocess.run(command, cwd=ROOT, check=True)
        row = json.loads(output.read_text(encoding="utf-8"))
        row = {"scenario": name, "observation_percent": int(round(ratio * 100)), **row}
        rows.append(row)

    summary_json = scenario_output / "summary.json"
    summary_json.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with (scenario_output / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError("This anonymous evaluation package requires CPython 3.12.")
    args = parse_args()
    ratios = validate_ratios(args.ratios)
    checksums = read_checksums()
    selected = list(SCENARIOS) if args.scenario == "all" else [args.scenario]
    for name in selected:
        run_scenario(name, SCENARIOS[name], ratios, args, checksums)


if __name__ == "__main__":
    main()
