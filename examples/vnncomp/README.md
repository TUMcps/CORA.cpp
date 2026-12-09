# VNN-COMP

The tool interface of CORA++ for VNN-COMP, and the harness that runs and scores our own development sets.
The results of VNN-COMP 2026 are in `results/` (`results/README.md`); the verifier is described in
`docs/nn_verification.md`.

| File | What it does |
|---|---|
| `install_tool.sh` | builds the Python package with torch, once per machine |
| `prepare_instance.sh` | checks that the network and the property of an instance load (not timed) |
| `run_instance.sh` | verifies one instance and writes the result file |
| `run_instance.py` | the Python side of the two scripts above |
| `make_dev_set.py`, `freeze_dev_sets.py` | generate and freeze a development set |
| `run_dev_set.py`, `score.py` | run a set through the interface, and score the run |

## Install

```
examples/vnncomp/install_tool.sh
```

It needs a C++ compiler, CMake, Ninja and Python 3.10 or newer with its development files (`Python.h`), and installs what is missing with apt (root
rights or a passwordless sudo). Then it creates the environment `.venv` with torch (the CUDA build if the
node has a GPU, else the CPU one) and the requirements of `scripts/requirements-vnncomp.txt`, and builds the
Python package into `build/python-torch`. Where the files go can be changed:

| Variable | Meaning |
|---|---|
| `CORACPP_VNNCOMP_VENV` | the environment to create (default: `.venv`) |
| `CORACPP_VNNCOMP_PYTHON` | an interpreter that has torch: no environment is created |
| `CORACPP_BUILD` | the build directory (default: `build/python-torch`) |
| `CORACPP_VENV_TORCH_INDEX` | where pip gets torch (default: the PyTorch CPU or CUDA index) |
| `CORACPP_JOBS` | the number of build jobs (default: the number of cores) |

The scripts below find the interpreter and the build through the file `<build>/vnncomp-python`, which the
installation writes. Set the same `CORACPP_BUILD` for them if you changed it.

## Run one instance

```
examples/vnncomp/prepare_instance.sh v1 <category> <network.onnx> <property.vnnlib>
examples/vnncomp/run_instance.sh     v1 <category> <network.onnx> <property.vnnlib> <result file> <timeout>
```

The category is the name of the benchmark (`acasxu_2023`, `sat_relu`, ...), which selects the options of the
verifier. The first line of the result file is `unsat` (the property holds), `sat` (it is violated; the
counterexample follows, in the format of the property's VNN-LIB version) or `unknown`. `<result file>.stats.json` has the time and the
memory of the run. The timeout counts from the start of `run_instance.sh`, in seconds.

## Run a development set and score it

The networks and properties of a development set stay outside the repository.

```
python3 examples/vnncomp/make_dev_set.py <benchmark> --seed 1001 --out DIR
python3 examples/vnncomp/run_dev_set.py DIR --out results.csv --jobs 3
python3 examples/vnncomp/score.py results.csv --expected DIR/expected.csv
```

`make_dev_set.py` draws the instances of a benchmark with our own seed, `run_dev_set.py` runs each of them
through `prepare_instance.sh` and `run_instance.sh` as the competition does, and `score.py` scores the CSV by
the rules of VNN-COMP 2026 (+10 for a correct result, -150 for an incorrect one). See "Instances" and
"Running" in `docs/nn_verification.md` for the details, including the environments the generators need.
