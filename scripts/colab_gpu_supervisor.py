#!/usr/bin/env python3
"""Allocate, check and recover detached Colab jobs using one-shot systemd timers."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
from datetime import datetime
from pathlib import Path

COLAB = [shutil.which("colab") or str(Path.home() / ".local/bin/colab"), "--auth=oauth2"]


def call(args, *, input_text=None, timeout=45):
    result = subprocess.run(args, input=input_text, capture_output=True, text=True, timeout=timeout)
    if result.returncode:
        raise RuntimeError(f"{args[:3]} returned {result.returncode}: {result.stderr.strip()[-500:]}")
    return result.stdout


def read_json(path):
    return json.loads(path.read_text()) if path.exists() else {}


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def proxy_options():
    return [f"--setenv={key}={value}" for key, value in os.environ.items() if key.lower() in {
        "http_proxy", "https_proxy", "all_proxy", "no_proxy",
    }]


class Supervisor:
    def __init__(self, spec_path):
        self.spec_path = spec_path
        self.spec = read_json(spec_path)
        self.session = self.spec["session"]
        self.gpu = self.spec.get("gpu", "L4")
        self.output = spec_path.parent
        self.state_path = self.output / "supervisor.json"
        self.state = read_json(self.state_path)
        self.remote = "/content/" + self.session
        self.checkpoint = self.output / "checkpoint.tar.gz"

    def active(self):
        sessions = call(COLAB + ["sessions"])
        return any(line.strip().startswith(f"[{self.session}] ") for line in sessions.splitlines())

    def usage(self, filename):
        usage = call(COLAB + ["usage"])
        (self.output / filename).write_text(usage)
        match = re.search(r"Current balance:\s*([\d.]+)\s*compute units", usage)
        if not match:
            raise RuntimeError("Colab did not provide a usable CU balance")
        return float(match.group(1))

    def schedule(self, seconds):
        stamp = time.time_ns()
        unit = f"{self.session}-check-{stamp}"
        out = call([
            "systemd-run", "--user", "--collect", f"--unit={unit}", f"--on-active={seconds}s",
            "--timer-property=AccuracySec=1s",
            *proxy_options(), sys.executable, str(Path(__file__).resolve()), "check", str(self.spec_path),
        ])
        self.state.update(next_check_unit=unit, next_check_at=datetime.fromtimestamp(time.time() + seconds).isoformat())
        write_json(self.state_path, self.state)
        print(out.strip(), f"Next check {self.state['next_check_at']}", flush=True)

    def provision(self):
        floor = self.spec.get("min_cu", 50)
        delays = self.spec.get("allocation_retry_seconds", [45, 90, 150, 240, 300])
        for delay in [*delays, None]:
            if self.active():
                raise RuntimeError(f"Colab session {self.session} already exists")
            usage_path = "colab_usage_current.txt" if (self.output / "colab_usage_before.txt").exists() else "colab_usage_before.txt"
            balance = self.usage(usage_path)
            if balance < floor:
                raise RuntimeError(f"Colab balance {balance:.2f} CU is below floor {floor:.2f} CU")
            self.state.update(status="allocating", requested_gpu=self.gpu, balance_cu=balance, next_allocation_at=None)
            write_json(self.state_path, self.state)
            print(f"{datetime.now().isoformat()} Requesting {self.gpu}, balance {balance:.2f} CU", flush=True)
            try:
                out = call(["env", "COLAB_CLI_ASSIGN_RETRIES=0", "COLAB_CLI_MAX_RETRIES=1",
                            *COLAB, "new", "-s", self.session, "--gpu", self.gpu], timeout=95)
                print(out.strip(), flush=True)
                return
            except (RuntimeError, subprocess.TimeoutExpired) as exc:
                print(str(exc), flush=True)
                if self.active():
                    return
                if delay is None or any(marker in str(exc).lower() for marker in ("invalid_grant", "unauthorized")):
                    raise
                self.state.update(
                    allocation_error=str(exc), next_allocation_at=datetime.fromtimestamp(time.time() + delay).isoformat(),
                )
                write_json(self.state_path, self.state)
                print(f"Retry in {delay}s", flush=True)
                time.sleep(delay)

    def execute(self, snippet):
        return call(COLAB + ["exec", "-s", self.session, "--timeout", "25"], input_text=snippet)

    def upload(self, path, remote_path):
        call(COLAB + ["upload", "-s", self.session, str(path), remote_path], timeout=120)

    def launch(self):
        if self.state.get("status") == "complete":
            print("Results already complete.", flush=True)
            return
        try:
            self.provision()
        except Exception as exc:
            self.state.update(status="allocation_failed", error=str(exc))
            write_json(self.state_path, self.state)
            raise
        launch_started = False
        try:
            self.upload(self.output / self.spec["bundle"], "/content/colab_job_code.tar.gz")
            if self.checkpoint.is_file():
                self.upload(self.checkpoint, "/content/colab_job_resume.tar.gz")
            command = self.spec["command"]
            timeout = str(self.spec.get("timeout_minutes", 55)) + "m"
            out = self.execute(f"""
import os, subprocess, tarfile
from pathlib import Path
root = Path({self.remote!r})
root.mkdir(exist_ok=False)
with tarfile.open("/content/colab_job_code.tar.gz") as bundle:
    bundle.extractall(root, filter="data")
resume = Path("/content/colab_job_resume.tar.gz")
if resume.is_file():
    with tarfile.open(resume) as bundle:
        bundle.extractall(root, filter="data")
with (root / "run.log").open("wb") as log:
    proc = subprocess.Popen(
        ["timeout", "--kill-after=20s", {timeout!r}, *{command!r}], cwd=root,
        env={{**os.environ, "MPLBACKEND": "Agg"}}, start_new_session=True,
        stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
    )
(root / "job.pid").write_text(str(proc.pid))
print(f"COLAB_LAUNCHED {{proc.pid}}")
""")
            launch_started = "COLAB_LAUNCHED " in out
            if not launch_started:
                raise RuntimeError(f"Remote launch marker was missing: {out}")
            print(out.strip(), flush=True)
            self.state.update(
                status="submitted", submitted_at=datetime.now().isoformat(), error=None,
                launches=self.state.get("launches", 0) + 1, checks=0,
            )
            self.schedule(self.spec["first_check_seconds"])
        except Exception:
            if not launch_started:
                call(COLAB + ["stop", "-s", self.session], timeout=90)
            raise

    def probe(self, checkpoint_files):
        files = self.spec.get("checkpoint_files", [])
        prefixes = {name: (len(data), hashlib.sha256(data).hexdigest()) for name, data in checkpoint_files.items()}
        out = self.execute(f"""
import hashlib, io, json, tarfile
from pathlib import Path
root = Path({self.remote!r})
status = root / "status"
log = root / "run.log"
with log.open("rb") as stream:
    stream.seek(max(0, log.stat().st_size - 12000))
    tail = stream.read().decode(errors="replace").splitlines()[-12:]
pid = (root / "job.pid").read_text().strip()
process = Path("/proc") / pid / "stat"
try:
    alive = process.read_text().rsplit(")", 1)[1].split()[0] != "Z"
except FileNotFoundError:
    alive = False
archive = root / "results.tar.gz"
snapshot = root / "checkpoint.tar.gz"
new_chunks = {{}}
prefixes = {prefixes!r}
for name in {files!r}:
    if not (root / name).is_file():
        continue
    payload = (root / name).read_bytes()
    if name.endswith(".jsonl") and not payload.endswith(b"\\n"):
        payload = payload[:payload.rfind(b"\\n") + 1]
    size = 0
    if name in prefixes:
        size, digest = prefixes[name]
        if len(payload) < size or hashlib.sha256(payload[:size]).hexdigest() != digest:
            raise ValueError(f"Remote checkpoint no longer matches the saved prefix for {{name}}")
    if payload[size:]:
        new_chunks[name] = payload[size:]
if new_chunks:
    with tarfile.open(snapshot, "w:gz") as bundle:
        for name, payload in new_chunks.items():
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            bundle.addfile(info, io.BytesIO(payload))
print("COLAB_STATE " + json.dumps(dict(status=status.read_text().strip() if status.exists() else "starting",
      archive=archive.exists(), alive=alive, checkpoint=bool(new_chunks), tail=tail)))
""")
        line = next(line for line in out.splitlines() if line.startswith("COLAB_STATE "))
        return json.loads(line.removeprefix("COLAB_STATE "))

    def download(self, name, dest):
        tmp = dest.with_suffix(".part")
        call(COLAB + ["download", "-s", self.session, f"{self.remote}/{name}", str(tmp)], timeout=120)
        with tarfile.open(tmp) as bundle:
            if not bundle.getnames():
                raise RuntimeError(f"Empty archive from Colab: {name}")
        tmp.replace(dest)

    def checkpoint_files(self):
        if not self.checkpoint.exists():
            return {}
        with tarfile.open(self.checkpoint) as bundle:
            return {member.name: bundle.extractfile(member).read() for member in bundle.getmembers()}

    def sync_checkpoint(self, files):
        delta = self.output / "checkpoint_delta.tar.gz"
        self.download("checkpoint.tar.gz", delta)
        with tarfile.open(delta) as bundle:
            for member in bundle.getmembers():
                if member.name not in self.spec["checkpoint_files"]:
                    raise ValueError(f"Unexpected checkpoint file {member.name}")
                files[member.name] = files.get(member.name, b"") + bundle.extractfile(member).read()
        tmp = self.checkpoint.with_suffix(".part")
        with tarfile.open(tmp, "w:gz") as bundle:
            for name, payload in files.items():
                info = tarfile.TarInfo(name)
                info.size = len(payload)
                bundle.addfile(info, io.BytesIO(payload))
        tmp.replace(self.checkpoint)

    def check(self):
        if self.state.get("status") != "submitted":
            raise RuntimeError("No submitted job to check")
        self.state["checks"] += 1
        try:
            exists = self.active()
            if exists:
                saved = self.checkpoint_files()
                result = self.probe(saved)
                if result["checkpoint"]:
                    self.sync_checkpoint(saved)
        except (RuntimeError, subprocess.TimeoutExpired, StopIteration) as exc:
            print(f"Scheduled check failed: {exc}", flush=True)
            if self.state["checks"] < self.spec.get("max_checks", 12):
                self.schedule(self.spec["next_check_seconds"])
                return
            raise
        if not exists:
            if self.state["launches"] > self.spec.get("max_restarts", 2):
                self.state.update(status="preempted", error="Recovery attempts exhausted")
                write_json(self.state_path, self.state)
                raise RuntimeError(self.state["error"])
            print("Colab released the runtime. Restoring the last local checkpoint.", flush=True)
            self.launch()
            return
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
        self.state.update(last_probe=result, next_check_at=None)
        write_json(self.state_path, self.state)
        if not result["archive"] and result["alive"]:
            if self.state["checks"] < self.spec.get("max_checks", 12):
                self.schedule(self.spec["next_check_seconds"])
                return
            raise RuntimeError("Timed checks exhausted while the job is still active")

        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        dest = self.output / f"colab-{stamp}"
        dest.mkdir()
        if result["archive"]:
            self.download("results.tar.gz", dest / "results.tar.gz")
            with tarfile.open(dest / "results.tar.gz") as bundle:
                bundle.extractall(dest, filter="data")
        if result["status"] != "complete" or not result["archive"]:
            self.state.update(status="job_failed", diagnostics=str(dest), error=result["status"])
            write_json(self.state_path, self.state)
            self.release()
            raise RuntimeError(f"Remote job failed; evidence saved to {dest}")
        self.state["result"] = str(dest)
        try:
            verify = self.spec.get("verify_command")
            if verify:
                print(call([*verify, str(dest)], timeout=120), flush=True)
            self.state["status"] = "complete"
        except Exception as exc:
            self.state.update(status="verification_failed", error=str(exc))
            raise
        finally:
            write_json(self.state_path, self.state)
            self.release()
        print(f"Verified results at {dest} and released {self.session}.", flush=True)

    def release(self):
        call(COLAB + ["stop", "-s", self.session], timeout=90)
        if self.active():
            raise RuntimeError("Colab still lists the instance after stop")
        self.usage("colab_usage_after.txt")
        self.state["released_at"] = datetime.now().isoformat()
        write_json(self.state_path, self.state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("launch", "check"))
    parser.add_argument("spec", type=lambda value: Path(value).resolve())
    args = parser.parse_args()
    with (args.spec.parent / "supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        supervisor = Supervisor(args.spec)
        getattr(supervisor, args.action)()


if __name__ == "__main__":
    main()
