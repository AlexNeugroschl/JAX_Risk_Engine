"""
The bounded suite runner (`benchmarks/test_suite.py`, I-27) on tiny synthetic suites in a temporary
directory, so each case takes seconds:

  * without the opt-in options it batches, launches and writes as it always has, plus each
    batch's evidence fields (CI's jobs and the cloud hardware runbook read its files);
  * each batch's row records its wall time and the peak memory of its processes;
  * `--isolate` runs every test function of a matching file in a batch of its own, all its
    parametrized cases in one process;
  * a batch inherits the environment: strict dtype promotion reaches it (CI's slow-strict-dtypes).
"""
import json
import sys
import textwrap
import time

import pytest

from benchmarks import test_suite

#: The files' fields before the per-batch evidence (2026-12-09); the evidence fields are added.
MANIFEST_KEYS = {"schema_version", "source_digest", "collected", "markers", "batch_size", "batches", "complete",
                 "nodes"}
SUITE_KEYS = MANIFEST_KEYS - {"nodes"}
ROW_KEYS = {"batch", "nodes", "exit_code", "passes", "counts"}
EVIDENCE_KEYS = {"wall_seconds", "peak_memory_bytes", "peak_memory_measure"}


def _suite(tmp_path, monkeypatch, files):
    """A suite of `files` ({name: source}) under `tmp_path/tests`, the runner's working directory."""
    (tmp_path / "tests").mkdir()
    for name, source in files.items():
        (tmp_path / "tests" / name).write_text(textwrap.dedent(source), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    return tmp_path / "out"


def _run(out, *args):
    code = test_suite.main(["--out", str(out), *args])
    read = lambda name: json.loads((out / name).read_text(encoding="utf-8"))  # noqa: E731
    return code, read("manifest.json"), read("suite.json")


def test_without_new_options_the_runner_batches_launches_and_writes_as_before(tmp_path, monkeypatch):
    out = _suite(tmp_path, monkeypatch, {"test_plain.py": "".join(f"def test_{i}():\n    pass\n" for i in range(10))})
    commands, launch = [], test_suite.launch_worker

    def spy(command, destination, timeout, **kwargs):
        commands.append(command)
        return launch(command, destination, timeout, **kwargs)

    monkeypatch.setattr(test_suite, "launch_worker", spy)
    code, manifest, suite = _run(out, "--batch-size", "4")
    nodes = [f"tests/test_plain.py::test_{i}" for i in range(10)]
    assert code == 0 and suite["complete"] is True
    assert set(manifest) == MANIFEST_KEYS and set(suite) == SUITE_KEYS
    assert manifest["nodes"] == nodes and manifest["batch_size"] == 4 and manifest["schema_version"] == 1
    assert [row["nodes"] for row in suite["batches"]] == [nodes[:4], nodes[4:8], nodes[8:]]
    for i, (row, command) in enumerate(zip(suite["batches"], commands)):
        assert ROW_KEYS <= set(row) and set(row) - ROW_KEYS <= EVIDENCE_KEYS
        junit = (out / f"batch-{i:04d}").resolve() / "junit.xml"
        assert command == [sys.executable, "-m", "pytest", "-q", *row["nodes"], f"--junitxml={junit}"]


def test_each_batch_records_its_wall_time_and_peak_memory(tmp_path, monkeypatch):
    out = _suite(tmp_path, monkeypatch, {"test_heavy.py": """
        import time
        def test_allocates_and_sleeps():
            block = bytearray(300 << 20)
            block[::4096] = b"x" * len(block[::4096])  # touch every page: resident, not just reserved
            time.sleep(1.0)
        """})
    code, _, suite = _run(out)
    row = suite["batches"][0]
    assert code == 0 and row["passes"]
    assert row["wall_seconds"] >= 1.0
    assert row["peak_memory_bytes"] >= 300 << 20
    assert row["peak_memory_measure"] in ("max_rss", "peak_working_set")


def test_isolate_runs_each_function_of_a_matching_file_in_a_batch_of_its_own(tmp_path, monkeypatch):
    out = _suite(tmp_path, monkeypatch, {
        "test_heavy.py": """
            import pytest
            @pytest.mark.parametrize("seed", range(5))
            def test_one(seed):
                pass
            @pytest.mark.parametrize("seed", range(3))
            def test_two(seed):
                pass
            """,
        "test_light.py": "def test_a():\n    pass\ndef test_b():\n    pass\ndef test_c():\n    pass\n"})
    code, manifest, suite = _run(out, "--batch-size", "2", "--isolate", "tests/test_heavy.py")
    light = [f"tests/test_light.py::test_{c}" for c in "abc"]
    assert code == 0 and suite["complete"] is True
    assert [row["nodes"] for row in suite["batches"]] == [
        light[:2], light[2:],
        [f"tests/test_heavy.py::test_one[{i}]" for i in range(5)],
        [f"tests/test_heavy.py::test_two[{i}]" for i in range(3)]]
    assert manifest["isolate"] == ["tests/test_heavy.py"] and len(manifest["nodes"]) == 11


def test_isolate_takes_globs_over_node_ids(tmp_path, monkeypatch):
    out = _suite(tmp_path, monkeypatch, {"test_x.py": """
        import pytest
        @pytest.mark.parametrize("n", range(3))
        def test_sweep(n):
            pass
        def test_other():
            pass
        """})
    _, _, suite = _run(out, "--isolate", "*::test_sweep*")
    assert [row["nodes"] for row in suite["batches"]] == [
        ["tests/test_x.py::test_other"], [f"tests/test_x.py::test_sweep[{i}]" for i in range(3)]]


def test_a_batch_inherits_strict_dtype_promotion(tmp_path, monkeypatch):
    seen = tmp_path / "promotion.txt"
    out = _suite(tmp_path, monkeypatch, {"test_probe.py": f"""
        import jax
        def test_reports_the_promotion_it_sees():
            open({str(seen)!r}, "w").write(jax.config.jax_numpy_dtype_promotion)
        """})
    monkeypatch.setenv("JAX_NUMPY_DTYPE_PROMOTION", "strict")
    code, _, suite = _run(out)
    assert code == 0 and suite["complete"] is True
    assert seen.read_text() == "strict"


def test_jobs_runs_batches_at_once_and_keeps_their_order(tmp_path, monkeypatch):
    out = _suite(tmp_path, monkeypatch, {"test_slow.py": "".join(
        f"def test_{i}():\n    __import__('time').sleep(2.0)\n" for i in range(4))})
    began = time.monotonic()
    code, manifest, suite = _run(out, "--batch-size", "1", "--jobs", "4")
    assert code == 0 and suite["complete"] is True
    assert [row["nodes"] for row in suite["batches"]] == [[n] for n in manifest["nodes"]]
    assert time.monotonic() - began < 4 * 2.0  # one at a time takes 8 s and more
    assert manifest["jobs"] == 4


def test_jobs_keeps_the_windows_commit_charge_cap(monkeypatch):
    from tests.support import process_memory
    monkeypatch.setattr(process_memory.sys, "platform", "win32")
    monkeypatch.setattr(process_memory, "free_commit_bytes", lambda: 9 << 30)
    assert process_memory.processes_the_commit_charge_holds(24) == 2
    monkeypatch.setattr(process_memory.sys, "platform", "linux")
    assert process_memory.processes_the_commit_charge_holds(24) == 24


@pytest.mark.parametrize("args", [["--isolate", ""], ["--batch-size", "0"], ["--jobs", "0"]])
def test_bad_options_fail_before_writing(tmp_path, monkeypatch, args):
    out = _suite(tmp_path, monkeypatch, {"test_plain.py": "def test_a():\n    pass\n"})
    out.mkdir()
    with pytest.raises(SystemExit) as exc:
        test_suite.main(["--out", str(out), *args])
    assert exc.value.code == 2 and not list(out.iterdir())
