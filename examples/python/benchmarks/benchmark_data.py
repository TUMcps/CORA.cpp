"""benchmark_data - loads and runs an ARCH-COMP AFF instance from examples/data/benchmarks

The instance files (<instance>.json and <instance>.bin) are written by
benchmarks/matlab/exportBenchmarkData.m from the original CORA scripts; their format is described
in benchmarks/README.md. load_instance needs only numpy; run_instance verifies one instance with
cora and prints the line 'benchmark,instance,result,time' of the original scripts.

Syntax:
          from benchmark_data import run_instance; run_instance("ISSF01_ISS01")

See also: benchmarks/cpp/benchmark_data.h
"""

# Authors:       Claude Sonnet 5.5
# Written:       02-November-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import json
import os
import sys
import time

import numpy as np


def main(family):
    """The instances named on the command line, else all of the family."""
    for name in sys.argv[1:] or family:
        # an instance too big for the repository is generated on demand (export_benchmark_data.m)
        if not os.path.exists(os.path.join(DATA, name + ".json")):
            print(f"{name}: skipped: no data (too big for git: export_benchmark_data.m {name})",
                  file=sys.stderr)
            continue
        run_instance(name)


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

DATA = os.environ.get("CORACPP_BENCHMARK_DATA") or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "benchmarks")


# Loading -----------------------------------------------------------------------------------

def read_matrix(entry, binary):
    """The matrix of a "matrices" entry as a dense float64 array (rows, cols)."""
    rows, cols = entry["shape"]
    nnz, offset = entry["nnz"], entry["offset"]
    if entry["storage"] == "dense":
        values = np.frombuffer(binary, dtype="<f8", count=nnz, offset=offset)
        return values.reshape(rows, cols).copy()
    if entry["storage"] != "coo":
        raise ValueError(f"benchmark data: unknown storage {entry['storage']}")
    # coordinates: int32 rows, int32 columns, float64 values (0-based)
    i = np.frombuffer(binary, dtype="<i4", count=nnz, offset=offset)
    j = np.frombuffer(binary, dtype="<i4", count=nnz, offset=offset + 4 * nnz)
    v = np.frombuffer(binary, dtype="<f8", count=nnz, offset=offset + 8 * nnz)
    dense = np.zeros((rows, cols))
    dense[i, j] = v
    return dense


def load_instance(name, folder=DATA):
    """The instance as a dict: the json fields plus "matrices" (name -> array); specs stay lists."""
    with open(os.path.join(folder, name + ".json"), encoding="utf-8") as f:
        meta = json.load(f)
    if meta["format"] != "cora-benchmark-1":
        raise ValueError(f"benchmark data: unknown format {meta['format']}")
    with open(os.path.join(folder, meta["data"]), "rb") as f:
        binary = f.read()
    meta["matrices"] = {key: read_matrix(entry, binary) for key, entry in meta["matrices"].items()}
    return meta


# Running -----------------------------------------------------------------------------------

def zonotope(cora, c, G):
    """cora.sets.Zonotope from MATLAB's center (n, 1) and generator columns (n, m); none become one zero
    generator."""
    if G.shape[1] == 0:
        G = np.zeros((c.shape[0], 1))
    return cora.sets.Zonotope(c[:, 0], G.T)


def specifications(cora, inst):
    """The specifications as cora.specification.Specification: one per entry, over the polytope {A y <= b}."""
    specs = []
    for spec in inst["specs"]:
        P = cora.sets.Polytope(np.array(spec["A"], dtype=float), np.array(spec["b"], dtype=float))
        if spec["type"] == "safeSet":
            specs.append(cora.specification.Specification.safe_set(P))
        elif spec["type"] == "unsafeSet":
            specs.append(cora.specification.Specification.unsafe_set(P))
        else:
            raise ValueError(f"benchmark data: unknown specification type {spec['type']}")
    return specs


def run_instance(name):
    """Verifies the instance and prints 'benchmark,instance,result,time'; details go to stderr."""
    import cora

    inst = load_instance(name)
    mat = inst["matrices"]
    algs = {"reachavoid:supportFunc": "reach_avoid_support_function",
            "reachavoid:zonotope": "reach_avoid_zonotope",
            "reachavoid:krylovSuppFunc": "reach_avoid_krylov"}
    if inst["verifyAlg"] not in algs:
        raise ValueError(f"benchmark data: unknown verifyAlg {inst['verifyAlg']}")
    system = cora.dynamics.LinearSys(mat["A"], mat["B"], mat["C"])
    initial_set = zonotope(cora, mat["R0c"], mat["R0G"])
    input_set = zonotope(cora, mat["Uc"], mat["UG"])
    specs = specifications(cora, inst)
    # what will run, before it does
    print(f"{name}: {mat['A'].shape[0]} states, {len(specs)} specifications, "
          f"{inst['verifyAlg']}, t_final {inst['tFinal']}", file=sys.stderr)

    start = time.perf_counter()
    res = system.verify(initial_set, input_set=input_set, t_final=inst["tFinal"], specs=specs,
                        alg=algs[inst["verifyAlg"]])
    wall = time.perf_counter() - start

    print(f"{inst['benchmark']},{inst['label']},{int(res.verified)},"
          f"{res.computation_time if res.computation_time > 0 else wall:.6g}", flush=True)
    # the iterations, steps and step size next to those of MATLAB
    detail = f"  iterations {res.iterations}, num_steps {res.num_steps}, time_step {res.time_step:.6g}"
    expected = inst["expected"]
    if expected and "nrSteps" in expected:
        detail += (f"  (MATLAB: iterations {expected['iterations']}, "
                   f"num_steps {expected['nrSteps']}, time_step {expected['timeStep']:.6g})")
    print(detail, file=sys.stderr)

# ----------------------------------------  END OF CODE  ----------------------------------------- #
