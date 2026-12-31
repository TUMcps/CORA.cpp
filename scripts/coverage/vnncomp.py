"""vnncomp - which source lines the VNN-COMP instances execute, as benchmarks.py for ARCH

The coverage build of the Python package with torch (GCC --coverage, -O0) runs a fixed list of
instances through examples/vnncomp/run_instance.py, each on its own, and gcov says which library lines
(src/, include/) it executed: on the torch backend and the GPU, as in the competition, or with
--device cpu on Eigen. The rows and their status follow benchmarks.py: the `// CORA:` tags of the files,
the status of docs/coverage/status.json. The list holds up to four instances per benchmark, the first
row of its instances.csv first, then other networks and outcomes, each with the reason; --first
measures only the first of each. An instance runs for at most --timeout seconds; where that is less
than its own time limit and leaves it undecided, it runs again with its own: that run counts if it
executes other lines (--once: no second run).

Syntax:
          python scripts/coverage/vnncomp.py --sets DIR --build DIR [--device D] [--timeout S]
                                             [--first] [--once] [--only NAME] [--out FILE]
          python scripts/coverage/vnncomp.py --files

Reads:
          docs/coverage/vnncomp-instances.json (the list, and the command that makes the instances),
          DIR/<benchmark>/<version>/instances.csv and its files, the coverage build of the Python
          package (its module, and the repository's .venv), the tags of the sources

Writes:
          docs/coverage/vnncomp.json, or FILE (per instance, NAME, NAME/2, ...: its files, the device, the
          backend, the timeout, its verdict and, per file, the lines it executed)

Checks:
          --files: every measured file exists (pull request CI)

Exit code:
          0 if all holds (or the file is written), else 1 with what differs.
"""

# Authors:       Claude Opus 5.5
# Written:       27-November-2026
# Last update:   23-December-2026
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import argparse
import csv
import json
import os
import signal
import subprocess
import sys
import tempfile
from pathlib import Path


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

import benchmarks as bm  # noqa: E402


OUT = REPO / bm.cov.FOLDER / "vnncomp.json"
LIST = REPO / bm.cov.FOLDER / "vnncomp-instances.json"


def main():
    # the options: what to measure, how, and where to write it
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--sets", help="the benchmarks: DIR/<benchmark>/<version>/instances.csv")
    parser.add_argument("--build", help="the coverage build of the Python package")
    parser.add_argument("--device", default="cuda", help="cuda (torch) or cpu (Eigen); default: cuda")
    parser.add_argument("--timeout", type=float, default=60.0,
                        help="the most seconds of the first run of an instance")
    parser.add_argument("--first", action="store_true", help="only the first instance of each benchmark")
    parser.add_argument("--once", action="store_true",
                        help="no second run of an undecided instance with its own time limit")
    parser.add_argument("--out", type=Path, default=OUT, help="the file to write")
    parser.add_argument("--only", action="append", help="measure only these benchmarks (repeatable)")
    parser.add_argument("--files", action="store_true", help="check that every measured file exists")
    args = parser.parse_args()
    out = args.out.resolve()
    committed = json.loads(out.read_text(encoding="utf-8"))["instances"] if out.exists() else {}
    # --files: the check of pull requests, no build
    if args.files:
        gone = [f"  {name}: {f} no longer exists" for name, entry in committed.items()
                for f in bm.files_of(entry) if not (REPO / f).exists()]
        if gone:
            print("docs/coverage/vnncomp.json lists files that a change deleted or renamed; measure again:\n"
                  + "\n".join(gone))
        return 1 if gone else 0
    if not (args.sets and args.build):
        parser.error("--sets and --build are needed to measure")
    # each instance on its own; those of other benchmarks keep their committed measurement
    measured, count = dict(committed), {}
    for entry in json.loads(LIST.read_text(encoding="utf-8"))["instances"]:
        bench = entry["benchmark"]
        count[bench] = count.get(bench, 0) + 1
        if (args.only and bench not in args.only) or (args.first and count[bench] > 1):
            continue
        name = bench if count[bench] == 1 else f"{bench}/{count[bench]}"
        found = find_instance(Path(args.sets) / bench, entry["onnx"], entry["vnnlib"])
        if found is None:
            sys.exit(f"vnncomp: {name}: {entry['onnx']}, {entry['vnnlib']} is not in {args.sets}")
        got = measured[name] = longest(Path(args.build).resolve(), args.device, bench, found, args.timeout,
                                       args.once)
        print(f"{name}: {got.get('result', got.get('skipped'))} (expected {entry['expected']}), "
              f"{len(got.get('lines', {}))} files, limit {got['timeout']:g} s", flush=True)
        # after every instance: a run that is stopped keeps what it has
        out.write_text(bm.dump(dict(sorted(measured.items()))), encoding="utf-8")
    print(f"vnncomp: wrote {out}")
    return 0


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

def find_instance(bench, onnx, vnnlib):
    """`(version directory, onnx field, vnnlib, timeout)` of the instance of the list, or None."""
    for version in ("1.0", "2.0"):
        table = bench / version / "instances.csv"
        if table.exists():
            with table.open(newline="", encoding="utf-8") as f:
                for row in filter(None, csv.reader(f)):
                    # the onnx field may be VNN-LIB 2.0's list of networks, with commas: the timeout is last
                    if [field.strip().removeprefix("./") for field in row[:2]] == [onnx, vnnlib]:
                        return bench / version, row[0], row[1], float(row[-1])
    return None


def longest(build, device, name, found, cap, once):
    """The measurement with at most `cap` seconds; if that leaves the instance undecided and its own
    timeout is longer, the one with that (not with `once`), provided that it executes other lines."""
    *instance, timeout = found
    short = measure(build, device, name, *instance, min(timeout, cap))
    if once or timeout <= cap or short.get("result") in ("sat", "unsat"):
        return short
    full = measure(build, device, name, *instance, timeout)
    return full if "lines" in full and full["lines"] != short.get("lines") else short


def measure(build, device, name, base, onnx, vnnlib, limit):
    """`{"instance", "device", "backend", "timeout", "result", "lines"}`, or with `"skipped"` in place of
    the last two if it failed."""
    backend = "torch" if device.startswith("cuda") else "eigen"
    instance = {"instance": [onnx, vnnlib], "device": device, "backend": backend, "timeout": limit}
    # the paths of the instance relative to its version directory, as run_dev_set.py prefixes them
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as counters:
        # counters of its own, so that a run on another GPU may go on at the same time
        env = dict(os.environ, PYTHONPATH=str(build), CORACPP_NUM_THREADS="8", OMP_NUM_THREADS="8",
                   GCOV_PREFIX=counters)
        result = Path(tmp) / "result.txt"
        command = [str(REPO / ".venv" / "bin" / "python"), str(REPO / "examples/vnncomp/run_instance.py"),
                   name, network_field(base, onnx), str(base / vnnlib.removeprefix("./")), str(result),
                   str(limit), "--device", device, "--backend", backend]
        # its own process group, so that the time limit stops the whole run
        process = subprocess.Popen(command, env=env, start_new_session=True,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        try:
            _, err = process.communicate(timeout=limit + 120)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            return {**instance, "skipped": f"over {limit + 120:g} s"}
        if process.returncode != 0 or not result.exists():
            return {**instance, "skipped": (err.strip().splitlines() or ["failed"])[-1][:200]}
        verdict = result.read_text(encoding="utf-8").split("\n")[0].strip()
        return {**instance, "result": verdict, "lines": bm.gcov_lines(counters, REPO)}


def network_field(base, field):
    """The onnx field with the directory in front: a path, or each path of a list of networks."""
    from ast import literal_eval
    try:
        pairs = literal_eval(field.strip())
    except (SyntaxError, ValueError):
        pairs = None
    if not isinstance(pairs, list):
        return str(base / field.removeprefix("./"))
    return repr([(n, str(base / p.removeprefix("./"))) for n, p in pairs])


if __name__ == "__main__":
    sys.exit(main())

# ----------------------------------------  END OF CODE  ----------------------------------------- #
