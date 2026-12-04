#!/usr/bin/env python3
"""Preemption-resilient WSL supervisor for Stage 04 extraction on Colab L4.

Uses colab upload (20 MiB chunked), colab exec (short probes + detached launch),
and colab download (no SSH port/permission required).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from extract_stage04_cache import CLIP_SPECS, DEFAULT_CLIPS, expected_clip_filenames  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REMOTE_ROOT = "/content/voice_final"
REMOTE_VENV = "/content/venv"
CHUNK_BYTES = 20 * 1024 * 1024  # 20 MiB safe limit for /api/contents


class SupervisorError(RuntimeError):
    """Unrecoverable supervisor error."""


class InsufficientBalanceError(SupervisorError):
    """Raised when Colab CU balance drops below safety floor."""


class FatalAuthError(SupervisorError):
    """Raised when Colab authentication fails."""


@dataclass(frozen=True)
class SupervisorConfig:
    session: str = "stage04"
    gpu: str = "L4"
    clips: tuple[str, ...] = tuple(DEFAULT_CLIPS)
    poll_interval: float = 45.0
    token_refresh_interval: float = 2400.0
    max_restarts: int = 6
    min_balance_ccu: float = 50.0
    keep_session: bool = False
    colab_bin: str = ""
    cache_dir: Path = PROJECT_ROOT / "outputs" / "stage04_cache"


def _log(msg: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def _colab_cmd(cfg: SupervisorConfig, *args: str) -> list[str]:
    return [cfg.colab_bin, "--auth=oauth2", *args]


def _run_cmd(
    argv: list[str],
    *,
    input_text: str | None = None,
    env: dict[str, str] | None = None,
    timeout: float | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        argv,
        input=input_text,
        text=True,
        capture_output=True,
        env=env,
        timeout=timeout,
    )


def _parse_usage_balance(stdout: str) -> float | None:
    m = re.search(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)\s*compute units", stdout, re.IGNORECASE)
    return float(m.group(1)) if m else None


def _session_exists(session_name: str, sessions_stdout: str) -> bool:
    prefix = f"[{session_name}] "
    return any(line.strip().startswith(prefix) for line in sessions_stdout.splitlines())


def _is_too_many_assignments(text: str) -> bool:
    if "Allocation refused (precondition failed)" in text:
        return True
    return any(line.lstrip().startswith("TooManyAssignmentsError:") for line in text.splitlines())


def _is_auth_failure(text: str) -> bool:
    lowered = text.lower()
    return any(
        marker in lowered
        for marker in (
            "invalid_grant",
            "unauthorized",
            "401 ",
            "403 ",
            "failed to refresh",
            "please re-authenticate",
            "no credentials",
        )
    )


def is_clip_synced_locally(cache_dir: Path, clip_id: str) -> bool:
    cdir = cache_dir / clip_id
    if not (cdir / "_DONE.json").is_file():
        return False
    for fn in expected_clip_filenames(clip_id):
        fp = cdir / fn
        if not fp.is_file() or fp.stat().st_size == 0:
            return False
    return True


def pending_clips(cfg: SupervisorConfig) -> list[str]:
    return [cid for cid in cfg.clips if not is_clip_synced_locally(cfg.cache_dir, cid)]


def stop_session(cfg: SupervisorConfig) -> None:
    _log(f"Stopping Colab session '{cfg.session}'...")
    try:
        res = _run_cmd(_colab_cmd(cfg, "stop", "-s", cfg.session), timeout=60)
        if res.returncode != 0:
            _log(f"colab stop rc={res.returncode}: {(res.stderr or res.stdout).strip()}")
        sess = _run_cmd(_colab_cmd(cfg, "sessions"), timeout=30)
        if sess.stdout.strip():
            _log(f"colab sessions after stop: {sess.stdout.strip()}")
    except subprocess.TimeoutExpired:
        _log("Warning: colab stop timed out.")


def check_balance(cfg: SupervisorConfig) -> float | None:
    res = _run_cmd(_colab_cmd(cfg, "usage"), timeout=30)
    if res.returncode != 0:
        combined = f"{res.stdout}\n{res.stderr}"
        if _is_auth_failure(combined):
            raise FatalAuthError(f"Colab auth failure on usage: {combined.strip()}")
        return None
    bal = _parse_usage_balance(res.stdout)
    if bal is not None:
        _log(f"Colab CU balance: {bal:.2f} (safety floor {cfg.min_balance_ccu:.2f})")
        if bal < cfg.min_balance_ccu:
            raise InsufficientBalanceError(f"CU balance {bal:.2f} < {cfg.min_balance_ccu:.2f}")
    return bal


def provision_session(cfg: SupervisorConfig) -> str:
    backoff = 30.0
    attempt = 0
    new_env = dict(os.environ, COLAB_CLI_ASSIGN_RETRIES="0", COLAB_CLI_MAX_RETRIES="0")
    while True:
        attempt += 1
        try:
            sess_res = _run_cmd(_colab_cmd(cfg, "sessions"), timeout=30)
            combined_sess = f"{sess_res.stdout}\n{sess_res.stderr}"
            if sess_res.returncode == 0 and _session_exists(cfg.session, sess_res.stdout):
                _log(f"Reusing active Colab session '{cfg.session}'.")
                return "EXISTING"
            if sess_res.returncode != 0 and _is_auth_failure(combined_sess):
                raise FatalAuthError(f"Colab auth failure: {combined_sess.strip()}")
            check_balance(cfg)
        except subprocess.TimeoutExpired:
            _log(f"Timeout checking sessions/usage (attempt {attempt}); retrying...")

        _log(f"Provisioning session '{cfg.session}' with --gpu {cfg.gpu} (attempt {attempt})...")
        try:
            res = _run_cmd(
                _colab_cmd(cfg, "new", "-s", cfg.session, "--gpu", cfg.gpu),
                env=new_env,
                timeout=90,
            )
            combined = f"{res.stdout}\n{res.stderr}"
            if res.returncode == 0:
                _log(f"Provisioned Colab session '{cfg.session}' on {cfg.gpu}.")
                return cfg.gpu
            if _is_auth_failure(combined):
                raise FatalAuthError(f"Colab auth error on new: {combined.strip()}")
            if _is_too_many_assignments(combined):
                check = _run_cmd(_colab_cmd(cfg, "sessions"), timeout=30)
                if check.returncode == 0 and _session_exists(cfg.session, check.stdout):
                    _log(f"Session '{cfg.session}' already active; reusing.")
                    return "EXISTING"
            last_line = next((ln.strip() for ln in reversed(combined.splitlines()) if ln.strip()), "")
            _log(f"colab new --gpu {cfg.gpu} failed (rc={res.returncode}): {last_line}")
        except subprocess.TimeoutExpired:
            _log("colab new timed out after 90s; checking sessions...")
            try:
                check = _run_cmd(_colab_cmd(cfg, "sessions"), timeout=30)
                if check.returncode == 0 and _session_exists(cfg.session, check.stdout):
                    _log(f"Session '{cfg.session}' active after timeout; reusing.")
                    return "EXISTING"
            except subprocess.TimeoutExpired:
                pass

        _log(f"Retrying GPU allocation in {backoff:.0f}s...")
        time.sleep(backoff)
        backoff = min(300.0, backoff * 1.5)


def _upload_with_retries(cfg: SupervisorConfig, local_path: Path, remote_path: str, timeout: float = 120.0) -> None:
    last_err = ""
    for attempt in range(1, 4):
        try:
            res = _run_cmd(
                _colab_cmd(cfg, "upload", "-s", cfg.session, str(local_path), remote_path),
                timeout=timeout,
            )
            if res.returncode == 0:
                return
            last_err = (res.stderr or res.stdout).strip()
        except subprocess.TimeoutExpired:
            last_err = f"upload timed out after {timeout}s"
        _log(f"Upload {local_path.name} -> {remote_path} attempt {attempt}/3 failed: {last_err}")
        time.sleep(4.0 * attempt)
    raise SupervisorError(f"Failed uploading {local_path} -> {remote_path}: {last_err}")


def _exec_snippet(cfg: SupervisorConfig, code: str, *, exec_timeout: int = 25, proc_timeout: float = 35.0) -> str:
    last_err = ""
    for attempt in range(1, 6):
        try:
            res = _run_cmd(
                _colab_cmd(cfg, "exec", "-s", cfg.session, "--timeout", str(exec_timeout)),
                input_text=code,
                timeout=proc_timeout,
            )
            if res.returncode == 0:
                return res.stdout
            last_err = (res.stderr or res.stdout).strip()
        except subprocess.TimeoutExpired:
            last_err = f"exec timed out after {proc_timeout}s"
        _log(f"colab exec attempt {attempt}/5 failed: {last_err[-400:]}")
        time.sleep(2.0 * attempt)
    raise SupervisorError(f"colab exec failed: {last_err}")


def _upload_and_extract_tar(cfg: SupervisorConfig, tar_path: Path, remote_dest_dir: str, label: str) -> None:
    """Upload arbitrary-sized tar archive in <=20 MiB chunks via colab upload, then extract via exec."""
    size_bytes = tar_path.stat().st_size
    if size_bytes <= CHUNK_BYTES:
        remote_tar = f"/content/.upload_{label}.tar"
        _upload_with_retries(cfg, tar_path, remote_tar, timeout=180.0)
        code = f"""
import tarfile
from pathlib import Path
dest = Path({remote_dest_dir!r})
dest.mkdir(parents=True, exist_ok=True)
arc = Path({remote_tar!r})
with tarfile.open(arc) as tf:
    tf.extractall(dest)
arc.unlink()
print("EXTRACTED_OK", {label!r}, flush=True)
"""
        out = _exec_snippet(cfg, code, exec_timeout=30, proc_timeout=45.0)
        if "EXTRACTED_OK" not in out:
            raise SupervisorError(f"Failed extracting {label}: {out}")
        return

    n_chunks = (size_bytes + CHUNK_BYTES - 1) // CHUNK_BYTES
    _log(f"Chunked upload '{label}': {size_bytes / (1024*1024):.1f} MiB in {n_chunks} chunks...")
    remote_parts: list[str] = []
    with tempfile.TemporaryDirectory(prefix="stage04-chunks-") as tmpd:
        with tar_path.open("rb") as f:
            for idx in range(n_chunks):
                chunk = f.read(CHUNK_BYTES)
                part_local = Path(tmpd) / f"{label}.part{idx:03d}"
                part_local.write_bytes(chunk)
                part_remote = f"/content/.upload_{label}.part{idx:03d}"
                _upload_with_retries(cfg, part_local, part_remote, timeout=180.0)
                remote_parts.append(part_remote)

    code = f"""
import tarfile
from pathlib import Path
parts = {remote_parts!r}
combined = Path("/content/.combined_{label}.tar")
with combined.open("wb") as out_f:
    for p in parts:
        pp = Path(p)
        out_f.write(pp.read_bytes())
        pp.unlink()
dest = Path({remote_dest_dir!r})
dest.mkdir(parents=True, exist_ok=True)
with tarfile.open(combined) as tf:
    tf.extractall(dest)
combined.unlink()
print("EXTRACTED_OK", {label!r}, flush=True)
"""
    out = _exec_snippet(cfg, code, exec_timeout=45, proc_timeout=60.0)
    if "EXTRACTED_OK" not in out:
        raise SupervisorError(f"Failed assembling/extracting {label}: {out}")


def sync_inputs_to_vm(cfg: SupervisorConfig, clips_to_run: list[str]) -> None:
    hf_token = Path.home() / ".cache" / "huggingface" / "token"
    if not hf_token.is_file():
        raise SupervisorError(f"Missing HF token at {hf_token}")

    # 1. Inspect what is already present on VM (helpful on reuse)
    probe = _exec_snippet(
        cfg,
        f"""
import json
from pathlib import Path
root = Path({REMOTE_ROOT!r})
sfd = root / "repos/LR-ASD/model/faceDetector/s3fd/sfd_face.pth"
present = [cid for cid in {clips_to_run!r} if (root / "data/benchmark_v1" / ("test" if cid.startswith("test_") else ("ext_emotiontalk" if cid.startswith("et_") else "ext_talkvid")) / cid / "reference.json").is_file()]
print("VM_STATE", json.dumps({{"sfd_ok": sfd.is_file() and sfd.stat().st_size > 80_000_000, "clips_present": present}}), flush=True)
""",
        exec_timeout=30,
        proc_timeout=45.0,
    )
    vm_state = {"sfd_ok": False, "clips_present": []}
    for ln in probe.splitlines():
        if ln.startswith("VM_STATE "):
            vm_state = json.loads(ln[len("VM_STATE "):])

    # 2. Upload HF token file safely (never via --env)
    _upload_with_retries(cfg, hf_token, "/content/.hf_tok_tmp", timeout=30.0)
    _exec_snippet(
        cfg,
        """
from pathlib import Path
src = Path("/content/.hf_tok_tmp")
dst = Path("/root/.cache/huggingface/token")
dst.parent.mkdir(parents=True, exist_ok=True)
dst.write_bytes(src.read_bytes())
dst.chmod(0o600)
src.unlink()
print("HF_TOK_OK", flush=True)
""",
        exec_timeout=20,
        proc_timeout=30.0,
    )

    with tempfile.TemporaryDirectory(prefix="stage04-sync-") as tmpd:
        tmp = Path(tmpd)

        # 3. Always refresh lightweight code, configs, and LR-ASD code/weights (excluding 86 MiB sfd_face.pth)
        code_tar = tmp / "code_and_lrasd.tar"
        with tarfile.open(code_tar, "w") as tf:
            for item in ("pyproject.toml", "configs", "src", "scripts"):
                p = PROJECT_ROOT / item
                tf.add(
                    p,
                    arcname=item,
                    filter=lambda ti: None if ("__pycache__" in ti.name or ti.name.endswith(".pyc")) else ti,
                )
            lrasd_root = PROJECT_ROOT / "repos" / "LR-ASD"
            tf.add(
                lrasd_root,
                arcname="repos/LR-ASD",
                filter=lambda ti: None if (
                    "__pycache__" in ti.name
                    or ti.name.endswith(".pyc")
                    or ti.name.endswith("sfd_face.pth")
                    or "/.git" in ti.name
                ) else ti,
            )
        _log(f"Uploading code + configs + LR-ASD (~{code_tar.stat().st_size / (1024*1024):.1f} MiB)...")
        _upload_and_extract_tar(cfg, code_tar, REMOTE_ROOT, "code")

        # 4. Upload 86 MiB S3FD weights only if missing on VM
        if not vm_state["sfd_ok"]:
            sfd_tar = tmp / "sfd_face.tar"
            with tarfile.open(sfd_tar, "w") as tf:
                tf.add(
                    PROJECT_ROOT / "repos/LR-ASD/model/faceDetector/s3fd/sfd_face.pth",
                    arcname="repos/LR-ASD/model/faceDetector/s3fd/sfd_face.pth",
                )
            _upload_and_extract_tar(cfg, sfd_tar, REMOTE_ROOT, "sfd_weights")
        else:
            _log("sfd_face.pth already present on VM; skipping weight upload.")

        # 5. Upload each missing clip directory individually (uncompressed tar, chunked <=20 MiB)
        for cid in clips_to_run:
            if cid in vm_state["clips_present"]:
                _log(f"[{cid}] data already present on VM; skipping upload.")
                continue
            rel_dir = str(CLIP_SPECS[cid]["dir"])
            clip_tar = tmp / f"{cid}.tar"
            with tarfile.open(clip_tar, "w") as tf:
                tf.add(PROJECT_ROOT / rel_dir, arcname=rel_dir)
            _upload_and_extract_tar(cfg, clip_tar, REMOTE_ROOT, f"clip_{cid}")

    _log("All inputs synced to VM.")


def bootstrap_vm_env(cfg: SupervisorConfig) -> None:
    _log("Bootstrapping Python 3.11 venv and verifying GPU + model imports on Colab L4 (detached + short probes)...")
    bootstrap_sh = r"""#!/usr/bin/env bash
set -euo pipefail
export MPLBACKEND=Agg
export PATH="$HOME/.local/bin:/root/.local/bin:/usr/local/bin:$PATH"

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:/root/.local/bin:/usr/local/bin:$PATH"
fi

if [ ! -x /content/venv/bin/python ]; then
  uv venv /content/venv --python 3.11
fi

if ! /content/venv/bin/python -c "import torch, torchaudio, qwen_asr, pyannote.audio, voice_final; from voice_final.asd_lrasd import _ensure_lrasd_imports; _ensure_lrasd_imports(); assert torch.cuda.is_available()" >/dev/null 2>&1; then
  CUDA_VER=$(nvidia-smi | sed -n 's/.*CUDA Version: \([0-9]*\.[0-9]*\).*/\1/p' | head -n1)
  CUDA_MAJ=$(echo "${CUDA_VER:-12.6}" | cut -d. -f1)
  CUDA_MIN=$(echo "${CUDA_VER:-12.6}" | cut -d. -f2)
  echo "[bootstrap] driver CUDA=${CUDA_VER:-unknown}"

  if [ "${CUDA_MAJ}" -ge 13 ]; then
    uv pip install --python /content/venv/bin/python \
      torch==2.11.0 torchaudio==2.11.0 torchvision==0.26.0 torchcodec==1.0.0 \
      qwen-asr==0.0.6 "pyannote.audio==4.2.0" python_speech_features==0.6 \
      scenedetect==0.6.2 opencv-python-headless jiwer soundfile pyyaml Pillow matplotlib \
      "numpy>=1.26.0,<2.4"
  else
    if [ "${CUDA_MAJ}" -eq 12 ] && [ "${CUDA_MIN}" -ge 8 ]; then
      TORCH_IDX="https://download.pytorch.org/whl/cu128"
    else
      TORCH_IDX="https://download.pytorch.org/whl/cu126"
    fi
    echo "[bootstrap] using PyTorch index ${TORCH_IDX}"
    uv pip install --python /content/venv/bin/python \
      --index-url "${TORCH_IDX}" \
      --extra-index-url "https://pypi.org/simple" \
      --index-strategy unsafe-best-match \
      torch==2.9.1 torchaudio==2.9.1 torchvision==0.24.1 torchcodec==0.9.1 \
      qwen-asr==0.0.6 "pyannote.audio==4.2.0" python_speech_features==0.6 \
      scenedetect==0.6.2 opencv-python-headless jiwer soundfile pyyaml Pillow matplotlib \
      "numpy>=1.26.0,<2.4"
  fi

  uv pip install --python /content/venv/bin/python --no-deps -e /content/voice_final
else
  uv pip install --python /content/venv/bin/python --no-deps -e /content/voice_final >/dev/null
fi

/content/venv/bin/python - <<'PY'
import torch, torchaudio, transformers, qwen_asr, pyannote.audio, voice_final
from voice_final.asd_lrasd import _ensure_lrasd_imports
_ensure_lrasd_imports()
assert torch.cuda.is_available(), "CUDA unavailable!"
print(
    f"ENV_VERIFIED torch={torch.__version__} cuda={torch.version.cuda} "
    f"gpu={torch.cuda.get_device_name(0)} transformers={transformers.__version__} "
    f"pyannote={pyannote.audio.__version__}"
)
PY
"""
    with tempfile.TemporaryDirectory(prefix="stage04-boot-") as tmpd:
        sh_local = Path(tmpd) / "bootstrap_vm.sh"
        sh_local.write_text(bootstrap_sh, encoding="utf-8")
        _upload_with_retries(cfg, sh_local, "/content/bootstrap_vm.sh", timeout=30.0)

    launch_code = """
import os, subprocess
from pathlib import Path

pid_file = Path("/content/.bootstrap.pid")
log_file = Path("/content/bootstrap.log")
rc_file = Path("/content/.bootstrap.rc")
rc_file.unlink(missing_ok=True)
log_file.unlink(missing_ok=True)

cmd = ["bash", "-lc", "bash /content/bootstrap_vm.sh; echo $? > /content/.bootstrap.rc"]
with log_file.open("wb") as log:
    proc = subprocess.Popen(
        cmd,
        cwd="/content",
        stdin=subprocess.DEVNULL,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
pid_file.write_text(str(proc.pid))
print("BOOT_LAUNCHED", proc.pid, flush=True)
"""
    out = _exec_snippet(cfg, launch_code, exec_timeout=20, proc_timeout=30.0)
    if "BOOT_LAUNCHED" not in out:
        raise SupervisorError(f"Failed launching detached bootstrap: {out}")

    probe_code = """
import json
from pathlib import Path
pid = Path("/content/.bootstrap.pid").read_text().strip() if Path("/content/.bootstrap.pid").is_file() else ""
alive = False
if pid:
    sp = Path("/proc", pid, "stat")
    if sp.is_file():
        alive = sp.read_text().rsplit(")", 1)[1].split()[0] != "Z"
rc = Path("/content/.bootstrap.rc").read_text().strip() if Path("/content/.bootstrap.rc").is_file() else None
lp = Path("/content/bootstrap.log")
tail = []
if lp.is_file():
    lines = lp.read_text(errors="replace").splitlines()
    tail = [ln for ln in lines if ln.strip()][-15:]
print("BOOT_PROBE", json.dumps({"alive": alive, "rc": rc, "tail": tail}), flush=True)
"""
    t0 = time.monotonic()
    last_tail_top = ""
    while time.monotonic() - t0 < 900.0:
        time.sleep(15.0)
        p_out = _exec_snippet(cfg, probe_code, exec_timeout=20, proc_timeout=30.0)
        payload = None
        for ln in p_out.splitlines():
            if ln.startswith("BOOT_PROBE "):
                payload = json.loads(ln[len("BOOT_PROBE "):])
        if not payload:
            continue
        tail = payload.get("tail") or []
        if tail and tail[-1] != last_tail_top:
            _log(f"[bootstrap] {tail[-1]}")
            last_tail_top = tail[-1]
        rc = payload.get("rc")
        if rc is not None:
            if str(rc).strip() == "0" and any("ENV_VERIFIED" in ln for ln in tail):
                verified_line = [ln for ln in tail if "ENV_VERIFIED" in ln][-1]
                _log(verified_line)
                return
            raise SupervisorError(f"bootstrap_vm.sh failed with rc={rc}:\n" + "\n".join(tail))
        if not payload.get("alive") and rc is None:
            raise SupervisorError("bootstrap process exited without rc:\n" + "\n".join(tail))
    raise SupervisorError("bootstrap_vm.sh timed out after 900s")


def launch_detached_extraction(cfg: SupervisorConfig, clips_to_run: list[str]) -> None:
    snippet = f"""
import os, subprocess
from pathlib import Path

root = Path({REMOTE_ROOT!r})
state = root / ".colab"
out = root / "outputs" / "stage04_cache"
state.mkdir(parents=True, exist_ok=True)
out.mkdir(parents=True, exist_ok=True)
pid_file = state / "extract.pid"

def is_alive(pid_str):
    if not pid_str:
        return False
    sp = Path("/proc", pid_str, "stat")
    if not sp.is_file():
        return False
    return sp.read_text().rsplit(")", 1)[1].split()[0] != "Z"

existing = pid_file.read_text().strip() if pid_file.is_file() else ""
if is_alive(existing):
    print("STAGE04_ALREADY_RUNNING", existing, flush=True)
else:
    log_path = out / "extract.log"
    cmd = [
        "{REMOTE_VENV}/bin/python",
        "-u",
        str(root / "scripts" / "extract_stage04_cache.py"),
        "--clips",
        *{clips_to_run!r},
        "--cache-dir",
        str(out),
        "--device",
        "cuda:0",
        "--delete-crops-after-clip",
    ]
    with log_path.open("ab") as log:
        proc = subprocess.Popen(
            cmd,
            cwd=str(root),
            env={{**os.environ, "MPLBACKEND": "Agg"}},
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    pid_file.write_text(str(proc.pid))
    print("STAGE04_LAUNCHED", proc.pid, flush=True)
""".strip() + "\n"

    out = _exec_snippet(cfg, snippet, exec_timeout=30, proc_timeout=45.0)
    for line in out.splitlines():
        if line.startswith(("STAGE04_LAUNCHED ", "STAGE04_ALREADY_RUNNING ")):
            _log(line.strip())
            return
    raise SupervisorError(f"Failed to launch detached extraction: {out}")


def probe_vm(cfg: SupervisorConfig, clips_requested: list[str]) -> dict[str, Any] | None:
    snippet = f"""
import json, subprocess
from pathlib import Path

root = Path({REMOTE_ROOT!r})
out = root / "outputs" / "stage04_cache"
state = root / ".colab"
pid_file = state / "extract.pid"
pid = pid_file.read_text().strip() if pid_file.is_file() else ""
alive = False
if pid:
    sp = Path("/proc", pid, "stat")
    if sp.is_file():
        alive = sp.read_text().rsplit(")", 1)[1].split()[0] != "Z"

def rj(p):
    if not p.is_file():
        return {{}}
    try:
        return json.loads(p.read_text())
    except Exception:
        return {{}}

done_clips = [cid for cid in {clips_requested!r} if (out / cid / "_DONE.json").is_file()]
gpu = subprocess.run(
    ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu", "--format=csv,noheader"],
    capture_output=True, text=True, check=False,
)
tail = []
lp = out / "extract.log"
if lp.is_file():
    with lp.open("rb") as f:
        f.seek(max(0, lp.stat().st_size - 8192))
        lines = f.read().decode(errors="replace").replace("\\r", "\\n").splitlines()
    tail = [ln for ln in lines if ln.strip()][-8:]

print("STAGE04_PROBE", json.dumps({{
    "pid": pid,
    "alive": alive,
    "status": rj(out / "job_status.json"),
    "progress": rj(out / "progress.json"),
    "done_clips": done_clips,
    "gpu": gpu.stdout.strip(),
    "tail": tail,
}}), flush=True)
""".strip() + "\n"
    try:
        res = _run_cmd(
            _colab_cmd(cfg, "exec", "-s", cfg.session, "--timeout", "25"),
            input_text=snippet,
            timeout=45,
        )
    except subprocess.TimeoutExpired:
        _log("Probe timed out after 45s.")
        return None
    if res.returncode != 0:
        err = (res.stderr or res.stdout).strip().splitlines()
        _log(f"Probe failed (rc={res.returncode}): {err[-1] if err else 'unknown'}")
        return None
    for line in res.stdout.splitlines():
        if line.startswith("STAGE04_PROBE "):
            try:
                return json.loads(line[len("STAGE04_PROBE "):])
            except json.JSONDecodeError:
                return None
    return None


def pull_completed_clips_from_vm(cfg: SupervisorConfig, clip_ids: list[str], *, force_meta: bool = False) -> list[str]:
    to_pull = [cid for cid in clip_ids if not is_clip_synced_locally(cfg.cache_dir, cid)]
    if not to_pull and not force_meta:
        return []
    cfg.cache_dir.mkdir(parents=True, exist_ok=True)
    rel_paths = [f"outputs/stage04_cache/{cid}" for cid in to_pull] + [
        "outputs/stage04_cache/extraction_summary.json",
        "outputs/stage04_cache/job_status.json",
        "outputs/stage04_cache/extract.log",
    ]
    remote_arc = "/content/.stage04_sync_pull.tar.gz"
    pack_code = f"""
import tarfile
from pathlib import Path
root = Path({REMOTE_ROOT!r})
arc = Path({remote_arc!r})
with tarfile.open(arc, "w:gz") as tf:
    for rel in {rel_paths!r}:
        p = root / rel
        if p.exists():
            tf.add(p, arcname=rel)
print("PACKED_OK", arc.stat().st_size, flush=True)
"""
    _exec_snippet(cfg, pack_code, exec_timeout=60, proc_timeout=90.0)

    with tempfile.TemporaryDirectory(prefix="stage04-pull-") as tmpd:
        local_arc = Path(tmpd) / "pull.tar.gz"
        dl_res = _run_cmd(
            _colab_cmd(cfg, "download", "-s", cfg.session, remote_arc, str(local_arc)),
            timeout=180,
        )
        if dl_res.returncode != 0 or not local_arc.is_file():
            _log(f"Warning: colab download failed: {(dl_res.stderr or dl_res.stdout).strip()}")
            return []
        with tarfile.open(local_arc, "r:gz") as tf:
            tf.extractall(PROJECT_ROOT)

    _exec_snippet(cfg, f"from pathlib import Path; Path({remote_arc!r}).unlink(missing_ok=True)", exec_timeout=15, proc_timeout=25.0)

    synced_now = []
    for cid in to_pull:
        if is_clip_synced_locally(cfg.cache_dir, cid):
            synced_now.append(cid)
            _log(f"[SYNC] Verified local cache for {cid} ({len(expected_clip_filenames(cid))} files).")
        else:
            _log(f"[SYNC] Warning: {cid} pulled but failed local completeness check.")
    return synced_now


def run_supervisor(cfg: SupervisorConfig) -> int:
    t_start = time.monotonic()
    cfg.cache_dir.mkdir(parents=True, exist_ok=True)
    start_bal = check_balance(cfg)

    rem = pending_clips(cfg)
    if not rem:
        _log("All requested clips already synced and verified locally!")
        return 0

    restarts = 0
    provision_session(cfg)
    sync_inputs_to_vm(cfg, rem)
    bootstrap_vm_env(cfg)
    launch_detached_extraction(cfg, rem)

    last_token_refresh = time.monotonic()
    prev_summary: tuple[Any, ...] | None = None
    stop_requested = False

    def _on_sig(signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        _log(f"Received signal {signum}; exiting supervisor.")
        stop_requested = True

    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGINT, _on_sig)
        signal.signal(signal.SIGTERM, _on_sig)

    while not stop_requested:
        time.sleep(cfg.poll_interval)
        if stop_requested:
            break

        now = time.monotonic()
        if now - last_token_refresh >= cfg.token_refresh_interval:
            _log("Proactively refreshing Colab proxy token...")
            try:
                sres = _run_cmd(_colab_cmd(cfg, "sessions"), timeout=30)
                if sres.returncode == 0:
                    last_token_refresh = now
            except subprocess.TimeoutExpired:
                pass

        probe = probe_vm(cfg, list(cfg.clips))
        if probe is not None:
            status = probe.get("status") or {}
            progress = probe.get("progress") or {}
            phase = status.get("phase", "unknown")
            alive = bool(probe.get("alive"))
            done_clips = list(probe.get("done_clips") or [])
            gpu = probe.get("gpu") or "n/a"

            cur_str = ""
            if progress:
                cur_str = f" cur={progress.get('clip_id')}:{progress.get('step')}({progress.get('idx')}/{progress.get('total')}:{progress.get('item')})"

            summary_key = (phase, alive, tuple(done_clips), cur_str)
            _log(f"phase={phase} alive={alive} done={len(done_clips)}/{len(cfg.clips)} gpu=[{gpu}]{cur_str}")
            if summary_key != prev_summary:
                for tline in probe.get("tail") or []:
                    print(f"  | {tline}", flush=True)
                prev_summary = summary_key

            if done_clips:
                pull_completed_clips_from_vm(cfg, done_clips)

            rem_now = pending_clips(cfg)
            if not rem_now and (phase == "complete" or not alive):
                pull_completed_clips_from_vm(cfg, [], force_meta=True)
                end_bal = check_balance(cfg)
                if not cfg.keep_session:
                    _exec_snippet(cfg, "from pathlib import Path; Path('/root/.cache/huggingface/token').unlink(missing_ok=True)", exec_timeout=15, proc_timeout=25.0)
                    stop_session(cfg)
                else:
                    _log(f"All {len(cfg.clips)} clips synced! Keeping session '{cfg.session}' alive per --keep-session.")
                status_doc = {
                    "session": cfg.session,
                    "gpu": cfg.gpu,
                    "clips_completed": list(cfg.clips),
                    "restarts": restarts,
                    "elapsed_s": round(time.monotonic() - t_start, 2),
                    "start_cu": start_bal,
                    "end_cu": end_bal,
                    "cu_used": round(start_bal - end_bal, 3) if (start_bal is not None and end_bal is not None) else None,
                    "kept_session_alive": cfg.keep_session,
                }
                (cfg.cache_dir / "supervisor_status.json").write_text(
                    json.dumps(status_doc, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                return 0

            if phase == "failed" or (not alive and phase != "complete"):
                pull_completed_clips_from_vm(cfg, done_clips, force_meta=True)
                _log(f"Worker failed or exited prematurely (phase={phase}, alive={alive}, err={status.get('error')}).")
                stop_session(cfg)
                return 2
            continue

        # Probe failed: inspect server sessions to check preemption
        _log("Probe failed; checking `colab sessions`...")
        try:
            sess_res = _run_cmd(_colab_cmd(cfg, "sessions"), timeout=30)
        except subprocess.TimeoutExpired:
            time.sleep(min(25.0, cfg.poll_interval))
            continue
        if sess_res.returncode != 0:
            if _is_auth_failure(f"{sess_res.stdout}\n{sess_res.stderr}"):
                raise FatalAuthError("Auth failed while checking sessions")
            time.sleep(min(25.0, cfg.poll_interval))
            continue

        last_token_refresh = time.monotonic()
        if _session_exists(cfg.session, sess_res.stdout):
            _log(f"Session '{cfg.session}' still live; continuing supervision.")
            time.sleep(min(25.0, cfg.poll_interval))
            continue

        rem = pending_clips(cfg)
        if not rem:
            _log("Session ended after all clips already synced locally!")
            return 0

        restarts += 1
        if restarts > cfg.max_restarts:
            _log(f"Exceeded max_restarts={cfg.max_restarts}; remaining clips: {rem}")
            return 3
        _log(f"Session '{cfg.session}' reclaimed by Colab! Restarting ({restarts}/{cfg.max_restarts}) for remaining: {rem}")
        provision_session(cfg)
        sync_inputs_to_vm(cfg, rem)
        bootstrap_vm_env(cfg)
        launch_detached_extraction(cfg, rem)
        last_token_refresh = time.monotonic()

    return 0


def parse_args(argv: list[str] | None = None) -> SupervisorConfig:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", default="stage04")
    parser.add_argument("--gpu", default="L4")
    parser.add_argument("--clips", nargs="+", default=DEFAULT_CLIPS, choices=sorted(CLIP_SPECS.keys()))
    parser.add_argument("--poll-interval", type=float, default=45.0)
    parser.add_argument("--max-restarts", type=int, default=6)
    parser.add_argument("--min-balance-ccu", type=float, default=50.0)
    parser.add_argument("--keep-session", action="store_true")
    parser.add_argument("--colab", default=shutil.which("colab") or str(Path.home() / ".local/bin/colab"))
    parser.add_argument("--cache-dir", type=Path, default=PROJECT_ROOT / "outputs/stage04_cache")
    args = parser.parse_args(argv)
    return SupervisorConfig(
        session=args.session,
        gpu=args.gpu.upper(),
        clips=tuple(args.clips),
        poll_interval=max(10.0, float(args.poll_interval)),
        max_restarts=max(0, int(args.max_restarts)),
        min_balance_ccu=float(args.min_balance_ccu),
        keep_session=bool(args.keep_session),
        colab_bin=args.colab,
        cache_dir=args.cache_dir.resolve(),
    )


def main(argv: list[str] | None = None) -> int:
    cfg = parse_args(argv)
    return run_supervisor(cfg)


if __name__ == "__main__":
    raise SystemExit(main())
