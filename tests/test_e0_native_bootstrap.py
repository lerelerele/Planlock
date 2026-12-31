"""Exercise Bash prechecks, fresh attempts and failure archives without a GPU or network."""
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import unittest


BASH = (shutil.which("bash") if os.name != "nt" else
        shutil.which("bash.exe", path=str(Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Git/bin")))
BOOT = Path(__file__).resolve().parents[1] / "scripts/e0_native_trace_bootstrap.sh"
DOCKERFILE = Path(__file__).resolve().parents[1] / "docker/e0-trace/Dockerfile"

HARNESS = r"""
set -eu
export HOME="$PWD/test home" WORK_ROOT="$PWD/work"
mkdir -p "$HOME" "$WORK_ROOT/torchtitan/.git" "$WORK_ROOT/.venv/bin"
export PLANLOCK_REPO="$PWD/repo" VENV="$WORK_ROOT/.venv" REFERENCE_REPO="$WORK_ROOT/torchtitan"
export CAPTURE="$PWD/commands.txt"
function nvidia-smi { for ((i=0;i<MOCK_GPUS;i++)); do echo "$i"; done; }
function git {
    case "$3" in
      rev-parse)
        if [[ "$2" == "$REFERENCE_REPO" && -n "${MOCK_REF_SHA:-}" ]]; then
          echo "$MOCK_REF_SHA"
        else
          echo '9a711521ac2973fe230a3f38efc6aedfc7d1f9c6'
        fi
        ;;
      status) return 0 ;;
      *) exit 85 ;;
    esac
}
function python3 { exit 86; }
write_python_stub() {
cat > "$1" <<'STUB'
#!/usr/bin/env bash
printf '%s\n' "$*" >> "$CAPTURE"
case "$1" in
  -m)
    if [[ "${2:-}" == pip && "${3:-}" == check ]]; then exit "${PIP_CHECK_STATUS:-0}"; fi
    exit "$INSTALL_STATUS" ;;
  -c)
    if [[ "$*" == *sys.version_info* ]]; then echo "${PYTHON_VERSION_OUT:-3.12.3}"; fi
    if [[ "$*" == *torch.__version__* && "$*" != *tokenizers* ]]; then echo "${TORCH_VERSION_OUT:-2.16.0+cu132}"; fi
    if [[ "$*" == *tokenizers.__version__* && "$*" == *assert* ]]; then exit "${TOKENIZERS_STATUS:-0}"; fi
    exit "${PYTHON_C_STATUS:-0}" ;;
  */scripts/e0_native_trace.py)
    printf 'test log' > "$TRACE_TARGET/log-node0.txt"
    exit "$LAUNCH_STATUS" ;;
  *) exit 87 ;;
esac
STUB
chmod +x "$1"
}
if [[ "${USE_PREBUILT:-0}" == 1 ]]; then
    export PLANLOCK_E0_IMAGE_ROOT="$PWD/image"
    mkdir -p "$PLANLOCK_E0_IMAGE_ROOT/.venv/bin" "$PLANLOCK_E0_IMAGE_ROOT/torchtitan/.git"
    unset VENV REFERENCE_REPO
    export REFERENCE_REPO="$PLANLOCK_E0_IMAGE_ROOT/torchtitan"
    write_python_stub "$PLANLOCK_E0_IMAGE_ROOT/.venv/bin/python"
    cat > "$PLANLOCK_E0_IMAGE_ROOT/prebuilt.env" <<EOF
TORCH_SPEC=${BAKED_TORCH_SPEC:-torch==2.16.0}
TORCH_INDEX_URL=${BAKED_TORCH_INDEX:-https://pypi.org/simple}
TORCH_VERSION=${BAKED_TORCH_VERSION:-2.16.0+cu132}
PYTHON_VERSION=${BAKED_PYTHON_VERSION:-3.12.3}
REFERENCE_SHA=${BAKED_REFERENCE_SHA:-9a711521ac2973fe230a3f38efc6aedfc7d1f9c6}
EOF
else
    write_python_stub "$VENV/bin/python"
fi
if [[ "$NEW_DIR" == 0 ]]; then
    export TRACE_DIR="$PWD/attempt" TRACE_TARGET="$PWD/attempt"
else
    export TRACE_TARGET="$WORK_ROOT"
fi
source ./boot.sh
"""


@unittest.skipUnless(BASH, "Bash required")
class Bootstrap(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name)
        (self.root / "boot.sh").write_bytes(BOOT.read_bytes().replace(b"\r\n", b"\n"))

    def invoke(self, **kw):
        env = os.environ.copy()
        for key in ("TRACE_DIR", "NODE_RANK", "NNODES", "NPROC_PER_NODE", "RUN_ID", "PREFLIGHT_ONLY",
                    "MASTER_ADDR", "MASTER_PORT", "TRACE_TIMEOUT", "BASH_ENV", "VENV", "REFERENCE_REPO",
                    "PLANLOCK_E0_IMAGE_ROOT", "PLANLOCK_E0_PREBUILT", "USE_PREBUILT", "TORCH_SPEC",
                    "TORCH_INDEX_URL", "MOCK_REF_SHA", "PIP_CHECK_STATUS", "TORCH_VERSION_OUT",
                    "PYTHON_VERSION_OUT", "TOKENIZERS_STATUS", "PYTHON_C_STATUS"):
            env.pop(key, None)
        env.update(PE="PE_moe", MOCK_GPUS="8", INSTALL_STATUS="0", LAUNCH_STATUS="0", NEW_DIR="0")
        env.update(kw)
        return subprocess.run([BASH, "--noprofile", "--norc", "-c", HARNESS], cwd=self.root, env=env,
                              capture_output=True, text=True, timeout=30)

    def test_bad_arguments_stop_before_installs(self):
        for changes in (dict(PE="bad"), dict(NNODES="2"), dict(MOCK_GPUS="7"), dict(NODE_RANK="1"),
                        dict(PE="PE_dense", NNODES="8"), dict(NPROC_PER_NODE="4")):
            with self.subTest(case=changes):
                self.assertNotEqual(self.invoke(**changes).returncode, 0)
                self.assertFalse((self.root / "commands.txt").exists())

    def test_prepare_only_and_protected_retry(self):
        proc = self.invoke(PREFLIGHT_ONLY="1")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        cmds = (self.root / "commands.txt").read_text()
        self.assertIn("--preflight-only", cmds)
        self.assertIn("--nproc-per-node 8", cmds)
        self.assertIn("pip check", cmds)
        self.assertIn("pip install", cmds)
        out = self.root / "attempt-node0.tar.gz"
        saved = out.read_bytes()
        self.assertNotEqual(self.invoke().returncode, 0)
        self.assertEqual(out.read_bytes(), saved)

    def test_failure_archive_and_status(self):
        proc = self.invoke(LAUNCH_STATUS="29")
        self.assertEqual(proc.returncode, 29, proc.stderr)
        with tarfile.open(self.root / "attempt-node0.tar.gz") as tar:
            self.assertEqual(tar.extractfile("attempt/log-node0.txt").read(), b"test log")
            self.assertIn(b"exit_code=29", tar.extractfile("attempt/bootstrap-status.txt").read())

    def test_installer_failure(self):
        proc = self.invoke(INSTALL_STATUS="17")
        self.assertEqual(proc.returncode, 17, proc.stderr)
        self.assertNotIn("e0_native_trace.py", (self.root / "commands.txt").read_text())
        self.assertTrue((self.root / "attempt-node0.tar.gz").is_file())

    def test_two_default_attempts(self):
        for _ in range(2):
            proc = self.invoke(NEW_DIR="1")
            self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(len(list((self.root / "test home").glob("*.tar.gz"))), 2)

    def test_prebuilt_environment_skips_installs(self):
        proc = self.invoke(USE_PREBUILT="1", PREFLIGHT_ONLY="1")
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        cmds = (self.root / "commands.txt").read_text()
        self.assertNotIn("pip install", cmds)
        self.assertIn("pip check", cmds)
        self.assertIn("--preflight-only", cmds)
        self.assertIn("e0_native_trace.py", cmds)
        self.assertIn(str(self.root / "image" / "torchtitan"), cmds)

    def test_prebuilt_mismatch_fails_closed(self):
        cases = (
            dict(TORCH_VERSION_OUT="2.14.1+cu132"),
            dict(MOCK_REF_SHA="aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"),
            dict(PIP_CHECK_STATUS="1"),
            dict(TORCH_SPEC="torch==2.15.0"),
            dict(BAKED_REFERENCE_SHA="bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"),
        )
        for changes in cases:
            with self.subTest(case=changes):
                capture = self.root / "commands.txt"
                if capture.exists():
                    capture.unlink()
                archive = self.root / "attempt-node0.tar.gz"
                if archive.exists():
                    archive.unlink()
                attempt = self.root / "attempt"
                if attempt.exists():
                    shutil.rmtree(attempt)
                proc = self.invoke(USE_PREBUILT="1", **changes)
                self.assertNotEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                cmds = capture.read_text() if capture.exists() else ""
                self.assertNotIn("pip install", cmds)
                self.assertNotIn("e0_native_trace.py", cmds)

    def test_missing_prebuilt_request_fails_closed(self):
        proc = self.invoke(PLANLOCK_E0_PREBUILT="1")
        self.assertNotEqual(proc.returncode, 0)
        self.assertFalse((self.root / "commands.txt").exists())

    def test_dockerfile_matches_bootstrap_pins(self):
        docker = DOCKERFILE.read_text(encoding="utf-8")
        boot = BOOT.read_text(encoding="utf-8")
        self.assertIn("FROM vastai/pytorch:cuda-13.2.1-auto", docker)
        self.assertIn("torch==2.16.0", docker)
        self.assertIn("https://pypi.org/simple", docker)
        self.assertIn("9a711521ac2973fe230a3f38efc6aedfc7d1f9c6", docker)
        self.assertIn("tokenizers>=0.15,<1", docker)
        self.assertNotIn("\nCOPY ", docker)
        self.assertNotIn("\nENTRYPOINT", docker)
        self.assertNotIn("\nCMD ", docker)
        self.assertIn("PLANLOCK_E0_IMAGE_ROOT", boot)
        self.assertIn("using_prebuilt", boot)
        self.assertIn("PREFLIGHT_ONLY", boot)
        self.assertIn("Planlock checkout is dirty", boot)
