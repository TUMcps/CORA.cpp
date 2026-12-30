"""test_run_instance - the verify options of a VNN-COMP instance run (examples/vnncomp/run_instance.py)
"""

# Authors:       Claude Opus 5.5
# Written:       23-November-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import importlib.util
import json
import os
import tempfile
import unittest
from unittest import mock

import cora


# run_instance imports cora.nn.verify, which needs torch
try:
    import torch  # noqa: F401
except ImportError:
    torch = None

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load_script():
    # the script by its path: it is no package
    path = os.path.join(ROOT, "examples", "vnncomp", "run_instance.py")
    spec = importlib.util.spec_from_file_location("run_instance_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@unittest.skipUnless(torch is not None and cora.has_torch, "needs torch")
class RunInstanceOptions(unittest.TestCase):
    def setUp(self):
        # a fresh copy of the script per test
        self.script = load_script()

    def test_a_cuda_device_takes_lsncs_large_batch(self):
        with mock.patch.object(self.script, "batch_budget", return_value=1 << 30):
            options = self.script.options_for("lsnc_relu", "cuda")
        self.assertEqual(options.mini_batch_size, self.script.GPU_MINI_BATCH["lsnc_relu"])
        self.assertEqual(options.batch_memory_budget, 1 << 30)

    def test_the_cpu_and_other_categories_keep_the_preset(self):
        self.assertEqual(self.script.options_for("lsnc_relu", "cpu").mini_batch_size,
                         cora.nn.vnncomp_options("lsnc_relu").mini_batch_size)
        with mock.patch.object(self.script, "batch_budget", return_value=1 << 30):
            options = self.script.options_for("acasxu", "cuda")
        self.assertEqual(options.mini_batch_size, cora.nn.vnncomp_options("acasxu").mini_batch_size)

    def test_yolos_preset_reaches_yolo_2023_only(self):
        # the category name of the VNN-COMP run: crown-bab for yolo_2023, not for cctsdb_yolo
        yolo = self.script.options_for("yolo_2023", "cpu")
        self.assertEqual(yolo.refinement_method, "crown-bab")
        self.assertEqual(yolo.relu_bab_crown_iterations, 0)
        self.assertTrue(yolo.crown_bab_search and yolo.native_conv)
        other = self.script.options_for("cctsdb_yolo_2023", "cpu")
        self.assertEqual(other.refinement_method, "zonotack")
        self.assertFalse(other.native_conv)

    def test_an_override_wins(self):
        env = {"CORACPP_VNNCOMP_OPTIONS": '{"mini_batch_size": 7}'}
        with mock.patch.dict(os.environ, env), \
                mock.patch.object(self.script, "batch_budget", return_value=1 << 30):
            self.assertEqual(self.script.options_for("lsnc_relu", "cuda").mini_batch_size, 7)


@unittest.skipUnless(torch is not None and cora.has_torch, "needs torch")
class RunInstanceBackend(unittest.TestCase):
    def run_on(self, *arguments):
        """The scopes that load and verify ran in, load's backend and the one of the statistics."""
        script, scopes = load_script(), []
        instance = mock.Mock(backend="eigen")
        result = mock.Mock(status="unknown", stats={}, fallbacks=[])

        def seen(value):
            def call(*_arguments, **_options):
                scopes.append(cora.current_backend())
                return value
            return call

        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.object(cora.nn.verify, "load", side_effect=seen(instance)) as load, \
                mock.patch.object(cora.nn.verify, "verify", side_effect=seen(result)), \
                mock.patch.object(script, "write_result"):
            # the script on its command line, and what it wrote
            path = os.path.join(folder, "result")
            line = ["run_instance.py", *arguments, "acasxu", "n.onnx", "p.vnnlib", path, "10"]
            with mock.patch("sys.argv", line):
                script.main()
            with open(path + ".stats.json") as file:
                stats = json.load(file)
        return scopes, load.call_args.kwargs["backend"], stats["backend"]

    def test_lean_by_its_scope_on_every_device(self):
        for device in ("cpu", "cuda"):
            with self.subTest(device=device):
                scopes, name, stated = self.run_on("--backend", "lean", "--device", device)
                self.assertEqual(scopes, ["lean", "lean"])
                self.assertEqual((name, stated), ("eigen", "lean"))

    def test_the_others_by_their_name(self):
        scopes, name, stated = self.run_on("--backend", "eigen", "--device", "cpu")
        self.assertNotIn("lean", scopes)
        self.assertEqual((name, stated), ("eigen", "eigen"))


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
