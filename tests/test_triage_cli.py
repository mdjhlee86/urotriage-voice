"""Keyless CLI tests — the judges' execution path must work with no
keys, no phone and no network, against the committed store file.
"""

import os
import subprocess
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLI = os.path.join(REPO_ROOT, "scripts", "triage_cli.py")


@pytest.fixture(scope="module")
def store_path(tmp_path_factory):
    from relate_seed import seed
    path = str(tmp_path_factory.mktemp("relate-cli") / "cli.rl")
    seed(path)
    return path


def run_cli(*args):
    return subprocess.run(
        [sys.executable, CLI, *args],
        cwd=REPO_ROOT, capture_output=True, text=True, timeout=120)


def test_cli_voiding_walk(store_path):
    res = run_cli("--symptoms", "nocturia,urgency", "--store", store_path)
    assert res.returncode == 0, res.stderr
    assert "voiding" in res.stdout
    assert "IPSS" in res.stdout
    assert "OABSS" in res.stdout
    assert "does not fire" in res.stdout


def test_cli_emergency_walk(store_path):
    res = run_cli("--symptoms", "flank_pain,fever", "--store", store_path)
    assert res.returncode == 0, res.stderr
    assert "EMERGENCY" in res.stdout
    assert "flank_fever" in res.stdout
    assert "call_911" in res.stdout
    assert "FIRES" in res.stdout


def test_cli_flank_alone_does_not_fire(store_path):
    res = run_cli("--symptoms", "flank_pain", "--store", store_path)
    assert res.returncode == 0, res.stderr
    assert "does not fire" in res.stdout
    assert "EMERGENCY" not in res.stdout
    assert "stone" in res.stdout


def test_cli_demo(store_path):
    res = run_cli("--demo", "--store", store_path)
    assert res.returncode == 0, res.stderr
    assert "demo-001" in res.stdout
    assert "demo-002" in res.stdout
    assert "demo-003" in res.stdout
    assert "flank_pain -> flank_fever -> call_911" in res.stdout


def test_cli_session(store_path):
    res = run_cli("--session", "demo-001", "--store", store_path)
    assert res.returncode == 0, res.stderr
    assert "voiding -> IPSS" in res.stdout


def test_cli_unknown_symptom(store_path):
    res = run_cli("--symptoms", "no_such_symptom", "--store", store_path)
    assert res.returncode != 0
    assert "unknown symptom" in res.stderr


def test_cli_missing_store():
    res = run_cli("--symptoms", "nocturia", "--store", "/tmp/no-such.rl")
    assert res.returncode != 0
    assert "store not found" in res.stderr
