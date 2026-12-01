"""test_benchmark_data - the ARCH-COMP AFF files of examples/benchmarks/data: format, consistency.
"""

# Authors:       Tobias Ladner, Claude Opus 5.5
# Written:       02-November-2026
# Last update:   09-November-2026
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import glob
import json
import os
import struct
import sys
import tempfile
import unittest

import numpy as np


ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")

sys.path.insert(0, os.path.join(ROOT, "examples", "python", "benchmarks"))

import benchmark_data  # noqa: E402
import heat3d_data  # noqa: E402


class Format(unittest.TestCase):
    def test_dense_and_coordinate_matrices_round_trip(self):
        # a dense, a sparse and an empty matrix survive the files
        rng = np.random.default_rng(0)
        sparse = np.zeros((6, 7))
        sparse[[0, 3, 5], [1, 6, 0]] = [0.1, -2.5, 1e-300]
        matrices = {"A": rng.standard_normal((3, 3)), "S": sparse, "E": np.zeros((4, 0))}
        with tempfile.TemporaryDirectory() as folder:
            write(folder, "t", matrices, [])
            loaded = benchmark_data.load_instance("t", folder)["matrices"]
        for key, M in matrices.items():
            np.testing.assert_array_equal(loaded[key], M)

    def test_unknown_format_is_rejected(self):
        # an instance whose format is not cora-benchmark-1
        with tempfile.TemporaryDirectory() as folder:
            write(folder, "t", {"A": np.eye(2)}, [])
            path = os.path.join(folder, "t.json")
            with open(path) as f:
                meta = json.load(f)
            meta["format"] = "other"
            with open(path, "w") as f:
                json.dump(meta, f)
            # a bad meta file is refused
            with self.assertRaises(ValueError):
                benchmark_data.load_instance("t", folder)

    def test_doubles_are_stored_exactly(self):
        # 0.1 keeps its last bit
        value = struct.unpack("<d", struct.pack("<Q", 0x3FB999999999999A))[0]
        with tempfile.TemporaryDirectory() as folder:
            write(folder, "t", {"A": np.array([[value]])}, [])
            loaded = benchmark_data.load_instance("t", folder)["matrices"]["A"]
        self.assertEqual(loaded[0, 0].hex(), value.hex())


class Instances(unittest.TestCase):
    def test_every_instance_is_there(self):
        found = sorted(os.path.basename(p)[:-5] for p in glob.glob(os.path.join(DATA, "*.json")))
        self.assertTrue(set(found) <= set(INSTANCES) | set(OTHER_FORMAT), found)
        if not found:
            self.skipTest("examples/benchmarks/data is empty: run exportBenchmarkData.m")

    def test_the_schema_and_the_dimensions_agree(self):
        for path in glob.glob(os.path.join(DATA, "*.json")):
            name = os.path.basename(path)[:-5]
            # REACH: its A is too large to load dense (Heat3dModel checks it)
            if name in REACH or name in OTHER_FORMAT:
                continue
            with self.subTest(name):
                inst = benchmark_data.load_instance(name)
                mat = inst["matrices"]
                # the matrices of an instance
                self.assertEqual(sorted(mat), sorted(NAMES))
                n = mat["A"].shape[0]
                self.assertEqual(mat["A"].shape, (n, n))
                self.assertEqual(mat["B"].shape[0], n)
                self.assertEqual(mat["C"].shape[1], n)
                self.assertEqual(mat["R0c"].shape, (n, 1))
                self.assertEqual(mat["R0G"].shape[0], n)
                self.assertEqual(mat["Uc"].shape, (mat["B"].shape[1], 1))
                self.assertEqual(mat["UG"].shape[0], mat["B"].shape[1])
                # the metadata of the instance
                self.assertGreater(inst["tFinal"], 0)
                self.assertIn(inst["verifyAlg"], ["reachavoid:supportFunc", "reachavoid:zonotope",
                                                   "reachavoid:krylovSuppFunc"])
                self.assertEqual(inst["instance"], name)
                self.assertTrue(inst["specs"])
                for spec in inst["specs"]:
                    self.assertIn(spec["type"], ["safeSet", "unsafeSet"])
                    self.assertEqual(np.array(spec["A"]).shape, (len(spec["b"]), mat["C"].shape[0]))
                if inst["expected"]:
                    self.assertIn(inst["expected"]["verified"], [0, 1])


class Heat3dModel(unittest.TestCase):
    def test_the_model_reproduces_the_exported_matrices(self):
        # heat5 and heat10, exported by MATLAB, from the finite differences of heat3d_data
        for instance, samples in (("HEAT01", 5), ("HEAT02", 10)):
            with self.subTest(instance):
                self.assertEqual(heat3d_data.heat_matrix(samples),
                                 heat3d_data.read_coo(DATA, instance, "A"))

    def test_heat03_is_what_the_script_writes(self):
        # the files are what heat3d_data writes now
        with tempfile.TemporaryDirectory() as folder:
            heat3d_data.write_heat03(folder)
            for suffix in (".json", ".bin"):
                with open(os.path.join(folder, "HEAT03" + suffix), "rb") as f:
                    written = f.read()
                with open(os.path.join(DATA, "HEAT03" + suffix), "rb") as f:
                    self.assertEqual(written, f.read(), suffix)
        with open(os.path.join(DATA, "HEAT03.json")) as f:
            meta = json.load(f)
        # 8000 states, the 135 generators of R0 and one output
        self.assertEqual(meta["matrices"]["A"]["shape"], [8000, 8000])
        self.assertEqual(meta["matrices"]["R0G"]["shape"], [8000, 135])
        self.assertEqual(meta["matrices"]["C"]["nnz"], 1)
        self.assertEqual(meta["linAlg"], "krylov")


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

DATA = os.path.join(ROOT, "examples", "benchmarks", "data")

INSTANCES = ["ISSC01_ISS02", "ISSC01_ISU02", "ISSF01_ISS01", "ISSF01_ISU01", "CBC01", "CBC02",
             "CBC03", "CBF01", "CBF02", "CBF03", "HEAT01", "HEAT02", "RAND01", "RAND02", "HEAT03",
             "RND01", "RND02", "RND03", "RND04", "RND05", "RND06"]

OTHER_FORMAT = ["TSPS25"]  # the differential-algebraic equations, read by the C++ benchmark

REACH = ["HEAT03", "RND05", "RND06"]  # reach (linAlg), not verify; and A too big to load dense here

NAMES = ["A", "B", "C", "R0c", "R0G", "Uc", "UG"]


def write(folder, name, matrices, specs):
    """Writes an instance the way exportBenchmarkData.m does: coordinates if sparse, else dense."""
    entries, blob = {}, b""
    for key, M in matrices.items():
        i, j = np.nonzero(M)
        entry = {"shape": list(M.shape), "offset": len(blob)}
        if len(i) * 16 < M.size * 8:
            entry.update(storage="coo", nnz=len(i))
            blob += i.astype("<i4").tobytes() + j.astype("<i4").tobytes() + M[i, j].astype("<f8").tobytes()
        else:
            entry.update(storage="dense", nnz=M.size)
            blob += M.astype("<f8").tobytes()
        entries[key] = entry
    meta = {"format": "cora-benchmark-1", "benchmark": "Test", "instance": name, "label": name,
            "verifyAlg": "reachavoid:supportFunc", "tFinal": 1.5, "data": name + ".bin",
            "matrices": entries, "specs": specs, "expected": None}
    with open(os.path.join(folder, name + ".bin"), "wb") as f:
        f.write(blob)
    with open(os.path.join(folder, name + ".json"), "w") as f:
        json.dump(meta, f)


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
