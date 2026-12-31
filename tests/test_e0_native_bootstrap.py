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

HARNESS = r"""
set -eu
export HOME="$PWD/test home" WORK_ROOT="$PWD/work"
mkdir -p "$HOME" "$WORK_ROOT/torchtitan/.git" "$WORK_ROOT/.venv/bin"
export PLANLOCK_REPO="$PWD/repo" VENV="$WORK_ROOT/.venv" REFERENCE_REPO="$WORK_ROOT/torchtitan"
export CAPTURE="$PWD/commands.txt"
function nvidia-smi { for ((i=0;i<MOCK_GPUS;i++)); do echo "$i"; done; }
function git {
    case "$3" in
      rev-parse) echo '9a711521ac2973fe230a3f38efc6aedfc7d1f9c6' ;;
      status) return 0 ;;
      *) exit 85 ;;
    esac
}
function python3 { exit 86; }
cat > "$VENV/bin/python" <<'STUB'
#!/usr/bin/env bash
printf '%s\n' "$*" >> "$CAPTURE"
case "$1" in
  -m) exit "$INSTALL_STATUS" ;;
  -c) exit 0 ;;
  */scripts/e0_native_trace.py)
    printf 'test log' > "$TRACE_TARGET/log-node0.txt"
    exit "$LAUNCH_STATUS" ;;
  *) exit 87 ;;
esac
STUB
chmod +x "$VENV/bin/python"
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
                    "MASTER_ADDR", "MASTER_PORT", "TRACE_TIMEOUT", "BASH_ENV"):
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
