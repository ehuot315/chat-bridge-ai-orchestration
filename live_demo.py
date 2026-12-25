"""Run the real local two-model demo with a conservative GPU temperature guard."""

import csv
import json
import math
import shutil
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from model_routing import LOCAL_MODELS
from workflow import Store


TEMPERATURE_LIMIT_C = 85
ROOT = Path(__file__).resolve().parent


def parse_gpu_sample(output):
    rows = []
    for fields in csv.reader(output.splitlines(), skipinitialspace=True):
        if len(fields) != 5:
            raise ValueError("Unexpected NVIDIA telemetry format")
        name, temperature, utilization, memory, power = fields
        temperature = float(temperature)
        if not math.isfinite(temperature) or not 0 < temperature < 120:
            raise ValueError("Invalid GPU temperature reading")
        rows.append({"gpu": name, "temperature_c": temperature, "utilization_percent": float(utilization),
                     "memory_used_mib": float(memory), "power_w": float(power)})
    if not rows:
        raise ValueError("No NVIDIA GPU telemetry available")
    return rows


def gpu_sample():
    result = subprocess.run(["nvidia-smi", "--query-gpu=name,temperature.gpu,utilization.gpu,memory.used,power.draw",
                             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5, check=True)
    return parse_gpu_sample(result.stdout)


def peak_temperature(samples):
    return max(gpu["temperature_c"] for sample in samples for gpu in sample["gpus"])


def stop_models():
    for name in LOCAL_MODELS:
        try:
            outcome = subprocess.run(["ollama", "stop", name], capture_output=True, timeout=10)
            if outcome.returncode:
                print(f"Could not confirm stop for {name}; close Ollama if necessary.", flush=True)
        except (OSError, subprocess.TimeoutExpired):
            print(f"Could not stop {name}; close Ollama if necessary.", flush=True)


def terminate_child(child):
    if child.poll() is None:
        child.terminate()
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()
    stop_models()


def main():
    if not shutil.which("nvidia-smi"):
        print("GPU monitor unavailable. Live demo not started.")
        return 1
    if not shutil.which("ollama"):
        print("Ollama command unavailable. Open a new PowerShell window and try again.")
        return 1
    samples, started = [], time.monotonic()
    workflow_id = f"live-{datetime.now(timezone.utc):%Y%m%dT%H%M%S}-{uuid.uuid4().hex[:6]}"
    child = None
    status = "not_started"
    try:
        baseline = gpu_sample()
        samples.append({"elapsed_s": 0.0, "gpus": baseline})
        if peak_temperature(samples) >= TEMPERATURE_LIMIT_C:
            print("GPU is already at or above the conservative temperature cutoff. Aborting.")
            return 1
        print(f"Starting {workflow_id}; GPU baseline {peak_temperature(samples):.0f} C; cutoff {TEMPERATURE_LIMIT_C} C.", flush=True)
        child = subprocess.Popen([sys.executable, str(ROOT / "workflow.py"), "--db", str(ROOT / "workflow.sqlite3"),
                                  "start", workflow_id, str(ROOT / "data" / "synthetic_prices.csv"), "--models", "ollama"], cwd=ROOT)
        while child.poll() is None:
            readings = gpu_sample()
            samples.append({"elapsed_s": round(time.monotonic()-started, 3), "gpus": readings})
            recent = max(g["temperature_c"] for g in readings)
            print(f"GPU {recent:.0f} C | peak {peak_temperature(samples):.0f} C | elapsed {time.monotonic()-started:.0f}s", flush=True)
            if recent >= TEMPERATURE_LIMIT_C:
                status = "thermal_cutoff"
                terminate_child(child)
                break
            time.sleep(1)
        if status != "thermal_cutoff":
            status = "complete" if child.returncode == 0 else "workflow_failed"
            if status != "complete":
                stop_models()
    except KeyboardInterrupt:
        status = "cancelled"
        if child is not None:
            terminate_child(child)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        status = "monitor_or_launch_failure"
        print(f"Stopped safely: {exc}", flush=True)
        if child is not None:
            terminate_child(child)
    finally:
        if samples:
            result = {"workflow_id": workflow_id, "status": status, "gpu_cutoff_c": TEMPERATURE_LIMIT_C,
                      "peak_sampled_gpu_temperature_c": peak_temperature(samples),
                      "elapsed_s": round(time.monotonic()-started, 3), "gpu_samples": samples}
            run_dir = ROOT / "runs"
            run_dir.mkdir(exist_ok=True)
            if status == "complete":
                state = Store(ROOT / "workflow.sqlite3").inspect(workflow_id)
                report = state["report"]
                result["committed_stages"] = state["revision"]
                result["financial_checks_passed"] = report["verification"]["passed"]
                result["model_review"] = report["model_review"]
            path = run_dir / f"{workflow_id}.json"
            path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            print(f"Status: {status}; peak sampled GPU temperature: {result['peak_sampled_gpu_temperature_c']:.0f} C; evidence: {path}", flush=True)
            if status == "complete":
                review = result["model_review"]
                print(f"Stages: {result['committed_stages']}; financial checks: {result['financial_checks_passed']}; draft: {review['draft']['provider']}; reviewer: {review['review']['provider']}", flush=True)
    return 0 if status == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
