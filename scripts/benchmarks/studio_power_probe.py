# python scripts/benchmarks/studio_power_probe.py --arm normal configs/studio.yml configs/service.yml --arm eco <studio.yml> <service.yml> --rounds 2 --soak_seconds 120 --out runs/outputs/power
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

import psutil

GPU_QUERY = "timestamp,utilization.gpu,power.draw,clocks.sm"


def gpu_sampler(samples: list[tuple[float, float, float]], stop: threading.Event) -> None:
    while not stop.is_set():
        line = subprocess.run(
            ["nvidia-smi", f"--query-gpu={GPU_QUERY}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.split(",")
        samples.append((time.time(), float(line[1]), float(line[2])))
        stop.wait(0.5)


def tree_cpu_sampler(root: psutil.Process, samples: list, stop: threading.Event) -> None:
    seen: dict[int, psutil.Process] = {}
    while not stop.is_set():
        studio, service = 0.0, 0.0
        service_pids = {proc.pid for proc in service_processes()}
        for proc in live_processes(root):
            if proc.pid not in seen:
                seen[proc.pid] = proc
                proc.cpu_percent(None)
                continue
            try:
                used = seen[proc.pid].cpu_percent(None) / psutil.cpu_count()
            except psutil.NoSuchProcess:
                seen.pop(proc.pid)
                continue
            if proc.pid in service_pids:
                service += used
            else:
                studio += used
        samples.append((time.time(), studio + service, studio, service))
        stop.wait(0.5)


def live_processes(root: psutil.Process) -> list[psutil.Process]:
    try:
        return [root, *root.children(recursive=True), *service_processes()]
    except psutil.NoSuchProcess:
        return service_processes()


def service_processes() -> list[psutil.Process]:
    found = []
    for proc in psutil.process_iter(["cmdline"]):
        cmdline = proc.info["cmdline"] or []
        if "serve" in cmdline and "text2motion.app.cli" in cmdline:
            found.append(proc)
    return found


def window(samples: list, start: float, end: float, column: int) -> list[float]:
    return [row[column] for row in samples if start <= row[0] <= end]


def summary(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    return {
        "mean": round(statistics.fmean(ordered), 2),
        "p95": round(ordered[int(0.95 * (len(ordered) - 1))], 2),
        "max": round(ordered[-1], 2),
        "n": len(ordered),
    }


def run_arm(args, name: str, studio: str, service: str, port: int) -> dict:
    command = [sys.executable, "-u", "scripts/qa/studio_human_test.py", "--visible"]
    command += [
        "--config",
        args.config,
        "--ckpt",
        args.ckpt,
        "--tokenizer_ckpt",
        args.tokenizer_ckpt,
    ]
    command += ["--backbone", args.backbone, "--studio_config", studio, "--service_config", service]
    command += [
        "--port",
        str(port),
        "--scenarios",
        "soak",
        "--soak_seconds",
        str(args.soak_seconds),
    ]
    command += ["--out", str(Path(args.out) / name)]
    gpu, cpu, stop = [], [], threading.Event()
    process = subprocess.Popen(command, stdout=subprocess.PIPE, text=True)
    threads = [
        threading.Thread(target=gpu_sampler, args=(gpu, stop), daemon=True),
        threading.Thread(
            target=tree_cpu_sampler, args=(psutil.Process(process.pid), cpu, stop), daemon=True
        ),
    ]
    for thread in threads:
        thread.start()
    marks = read_marks(process)
    stop.set()
    return arm_result(name, marks, gpu, cpu)


def read_marks(process: subprocess.Popen) -> dict[str, float]:
    marks = {}
    assert process.stdout is not None
    for line in process.stdout:
        print(line, end="", flush=True)
        if line.startswith("SOAK "):
            marks[line.split()[1].lower()] = float(line.split()[2])
    process.wait()
    if set(marks) != {"start", "end"}:
        raise RuntimeError(f"the soak run gave no start and end marks: {marks}")
    return marks


def arm_result(name: str, marks: dict, gpu: list, cpu: list) -> dict:
    start, end = marks["start"], marks["end"]
    burst_end = start + 5.0
    return {
        "arm": name,
        "seconds": round(end - start, 1),
        "gpu_util": summary(window(gpu, start, end, 1)),
        "gpu_watts": summary(window(gpu, start, end, 2)),
        "cpu_percent": summary(window(cpu, start, end, 1)),
        "cpu_studio": summary(window(cpu, start, end, 2)),
        "cpu_service": summary(window(cpu, start, end, 3)),
        "first_5s_gpu_watts": summary(window(gpu, start, burst_end, 2)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--arm", nargs=3, action="append", metavar=("NAME", "STUDIO", "SERVICE"), required=True
    )
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--soak_seconds", type=float, default=120.0)
    parser.add_argument("--config", default="configs/generator/a1/long_a1_120.yaml")
    parser.add_argument(
        "--ckpt", default="runs/checkpoints/generator/long_a1_120_mamba_check080.pt"
    )
    parser.add_argument(
        "--tokenizer_ckpt", default="runs/checkpoints/tokenizer/tgl_fsq_20fps_100ms.pt"
    )
    parser.add_argument("--backbone", default="mamba")
    parser.add_argument("--out", default="runs/outputs/power")
    args = parser.parse_args()
    results = []
    for round_index in range(args.rounds):
        for arm_index, (name, studio, service) in enumerate(args.arm):
            port = 8800 + 10 * round_index + arm_index
            results.append(run_arm(args, name, studio, service, port) | {"round": round_index})
            print(json.dumps(results[-1]), flush=True)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "power_probe.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
