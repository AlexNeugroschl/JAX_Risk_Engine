"""A failed ORE run releases the files its inputs gave ORE before their directory is removed, and
keeps its error (I-27): `engine.ore.inputs.run_app`."""
import gc
import weakref

import ORE
import pytest

from engine.ore import inputs as ore_inputs
from engine.ore.inputs import OreInputs, run_app
from tests.support import portfolio as shared


def test_a_failed_ore_run_releases_its_files_and_keeps_its_error(monkeypatch):
    directories, readers = [], []
    apply = OreInputs.apply

    def recorded(self, parameters, directory):
        directories.append(directory)
        apply(self, parameters, directory)

    class FailingApp:
        """ORE's app as a failing run leaves it: holding its scenario file open, then raising."""
        def __init__(self, *args):
            self.files = [open(path, encoding="utf-8") for path in sorted(directories[-1].iterdir())]
            readers.extend(weakref.ref(f) for f in self.files)

        def run(self, *args):
            app = self  # noqa: F841  (a traceback's frame holds the app, and through it the open file)
            raise RuntimeError("intentional ORE calibration failure")

    monkeypatch.setattr(OreInputs, "apply", recorded)
    monkeypatch.setattr(ORE, "OREApp", FailingApp)
    inputs = OreInputs(shared.ASOF)
    # ORE reads the file when given it: a valid one, so the failure is the run's.
    inputs.setScenarioReader(inputs.file("scenarios.csv", "Date,Scenario,Numeraire,DiscountCurve/USD/0\n"
                                                          "2026-07-29,1,1,0.99\n"))
    with pytest.raises(RuntimeError, match="intentional ORE calibration failure"):
        run_app(inputs, "var", ore_inputs.reports("var"))
    gc.collect()
    assert readers and all(reader() is None for reader in readers)
    assert directories and not directories[-1].exists()
