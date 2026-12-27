# Contributing

How CORA.cpp is written and tested. Most rules below are checked, and the check names the file, the line and
the repair; this guide says what they are for and what no check can see.

Read first: [Algorithms and certificates](#algorithms-and-certificates), [Design principles](#design-principles) and
[Before you push](#before-you-push).

## Algorithms and certificates

- **CORALean first.** Where CORALean has an algorithm, compute what its definition says, in the same order of
  operations. Never port a formula of CORA that CORALean refutes: take the repaired form, name it in
  `docs/cora-differences.md`, and make the counterexample a test.
- **One name, one algorithm, on every backend.** The backend changes the arithmetic only; no branch on the backend, the
  device or the dtype chooses an algorithm, and no option `automatic` hides one. Only the
  extra check that a certificate needs may run on `lean` alone (the exact check of `linprog`; optional elsewhere): it
  confirms the answer of the same steps.
- **No second version of the same algorithm.** The proven one replaces the other under the same name if it is as good.
  Different algorithms (`standard`, `wrapping_free`, `krylov`, ...) all stay, proven or not.
- **An unproven algorithm says so** (`ReachSet::proven`, the `proof` of a help page). It needs a clear advantage and no known
  counterexample.
- **A replacement is visible.** Where a method cannot take a problem and another one runs, the result or a warning names
  both and the reason. A gradient that would be wrong is an error.
- **Certified** means a soundness theorem in CORALean whose hypotheses the call meets, and a bit-exact test of the
  public call against the op of that theorem. A matching name is not enough: read both.
- **A limit says what a test covers.** A certified row whose test covers only some classes, arguments or cases of the
  public call gets an entry in `row_limits` of `docs/coverage/certificates-decisions.json`, which `help()` shows beside
  "proven". Where the covered part does not carry the claim at all, the row is not certified (`rows`).
- **No tolerance in a claim.** "Verified", "contained", "disjoint" and "empty" hold at tolerance 0 or with a stricter one.
  Linear programs go through `linprog`; rely on its checked `lower`, `upper`, `feasible` and `empty`, not on `x`.
- **A run reaches `t_final` exactly**; times are compared exactly.
- **Benchmark settings** may change where that helps: keep them simple (a rule computed at run time, no hand-made
  partition of the initial set) and show verdicts and times before and after. A lost verdict or a much slower run is a
  decision of the maintainers.

**Every ported function has both kinds of tests:**

1. without the oracle: values checked by hand, the edge cases (empty, a point, unbounded, one dimension), the errors, a
   batch, a gradient, and CORA's counterexample where CORA has a bug;
2. bit for bit against CORALean ([Oracle tests](#oracle-tests)). If CORALean has no op yet, the function lands with 1 and the op
   goes on the list in `docs/oracle-requests.md`.

## Design principles

Any system, any algorithm, any set representation, without changing the code around it.

- **`Tensor` operations and set classes**, not loops over `std::vector<double>`: batches, gradients and the GPU then need no
  code of their own. New tensors are made `like` an input. Layout is `(..., rows, cols)`.
- **Sets are composed from sets**, and each operation is written once.
- **As simple as possible:** reuse before you write, no option, class or layer without a second real use, dependencies one
  way (dynamics use sets, sets use `Tensor`), and delete what a change makes unnecessary.
- **One result and one problem type:** every `reach` returns `ReachSet<S>`, every `simulate` a `Trajectory`; `ReachProblem` and
  `SimulationProblem` serve every system. What is special to one is an extra field. Two plain results are a `std::pair`.
- **No silent conversion of a set:** a `PolyZonotope` stays one. A missing operation is an error that names it.
- **Dense output:** `simulate` returns every integration step; a `time_step` samples instead.
- **Python mirrors C++:** same names, arguments and results; only the conventions of the language differ.
- **No backward compatibility before the first release:** change the call sites, tests and docs; no aliases or shims.
- **AI-native output:** what is printed comes from a record or table with a JSON form (docs/architecture.md).

## Layout

`src/`, `tests/` and `examples/` mirror `include/cora/`; the folders give the namespaces and the Python modules.

| Folder | Namespace, module | Holds |
|---|---|---|
| `sets/<class>/` | `cora::sets` | the set classes; `sets/registry.cpp`: the binary operations |
| `dynamics/<class>/`, `algorithms/` | `cora::dynamics`, `cora::dynamics::alg` | systems and their algorithms |
| `nn/`, `nn/rl/` | `cora::nn`, `cora::nn::rl` | networks, training, reinforcement learning |
| `specification/` | `cora::specification` | specifications, STL |
| `global/plot/`, `global/expr/` | `cora::plotting`, `cora::tensor` | plots, expressions |
| `global/` | `cora` | tensor, backends, errors, settings, oracle client, `python/` (bindings and the package) |

Also: `scripts/ci/` (the checks), `scripts/coverage/`, `scripts/paper/`, `docs/coverage/` and `docs/paper/generated/`
(generated), `examples/vnncomp/` (the VNN-COMP tool).

- A name has one home; only `Tensor` is also in `cora::tensor`.
- A header writes the module of every foreign type (`sets::Zonotope`) and has no `using namespace`; a `.cpp` file lists the
  modules it uses below its includes.

## File layout

Every C++ and Python file has the same shape (`scripts/ci/layout.py`; model: `src/sets/zonotope/zonotope.cpp`):

1. **Docstring:** `<file> - <what it does>`, a description of at most 12 lines, then `Syntax`, `Inputs`, `Outputs`, `Guarantee`,
   `See also`, `References`.
   - One `name - text` entry per line; a tensor states its shape; a string lists its values; an optional argument
     its default. `Syntax` lists every overload.
   - `Guarantee: exact | outer | inner` is the relation to the true set in exact arithmetic; only where the code
     establishes it for every form of the file.
   - Written for a reader who has never seen CORA. Provenance stands in the tags, not in the text.
   - References are the original papers, never a thesis.
2. **Author block:** `Authors` names the models or persons that wrote the code, `Reviewed` the persons that reviewed it.
3. **CORA block:** `CORA: <path>.m`, or `CORA.cpp only: <reason>`; tests add `PROPERTY:` or `ORACLE:`.
4. **Code** between `BEGIN CODE` and `END OF CODE`. C++: `AUXILIARY` (the `aux_*` helpers), then `MAIN`. Python: the operation
   first, `AUXILIARY` below it, no `MAIN`.

Comments are one line each and say why, at least one per 20 lines of code; a `///` comment has at most 3 lines. Empty lines
separate the steps of a function. Classes are PascalCase, all else snake_case (docs/naming.md).

Examples import names from their module (`from cora.sets import Zonotope`); library, tests and scripts write `import cora`.

A waiver is `// NOLINT(rule): reason` in the file; there are no lists of exempt files, except the lists of files
not converted yet, which only shrink: convert a listed file when you touch it.

**Reviews:** `python scripts/review.py` picks a file, opens it and stamps `Reviewed`; `--status` prints the share.

## One purpose per file

- `<class>.cpp` holds the constructors, `basic.cpp` the accessors and other tiny functions, `operators.cpp` the operators (each
  forwards to its named function), `conversions.cpp` the conversions that only call the other class. Every other function has a
  file of its own, named after it. What several files share is `private/priv_<name>`.
- **A main function shows its algorithm:** the input check, then at most 10 statements, each a numbered step with a
  comment that gives the idea. A real sub-step is a named `aux_<what>`, never a few lines moved out to pass the count.
- The header of a set or dynamics class has fixed sections, `Operations` in the order of the file names
  (`scripts/ci/header_sections.py`); every declaration has a comment of its own.
- A binding file reads like the header it binds. Bindings hold no math.

The scripts in `scripts/ci/` that write a layout (`sort_header_sections.py`, `main_steps.py --fix`, `fix_authors.py`, ...) can be run
again after a rebase.

## Conventions

- **Input checks** stand in one helper at the top of every public operation:

  ```cpp
  // check inputs
  InputChecks checks;
  if (checks.on()) aux_check_inputs(*this, Z.dim(), method);
  ```

  Only the outermost call checks, everything at once. A message does not name its function; that is added.
- Every switch over an option handles all values and ends in `CORA_FAIL`; a test covers each value.
- Tests call an operation with an invalid input and once with the checks off (`ChecksScope off(false)`).
- **Tolerances:** `tol` is the last argument, unset by default, resolved with `resolve_tol` and compared with `within_tol`. No
  literal tolerance outside `tolerance.h`.
- **Output** goes through `cora/global/terminal.h` (records and tables), progress through `cora/global/progress.h`; colours are
  names of `cora_color`.

## Adding things

**An operation** (`Zonotope::volume`): declare it in the class header (for every set: in `cont_set.h` with a protected
`volume_impl`), write `src/sets/zonotope/volume.cpp`, bind it in `bind_<class>.cpp` with its `docs::` constant, and add
[both kinds of tests](#algorithms-and-certificates).

**A set class:** derive it from `ContSet` with a `ClassId`, write the `_impl` overrides, and add it to `convert.h`.

**A binary pair:** the function and one line in `aux_build()` of `src/sets/registry.cpp`, the lower class first.

**An algorithm:** a struct of its options in `include/cora/dynamics/<class>/algorithms/<name>.h` with `name`, `fields()` and
either `run(sys, problem)` or `start(sys, problem)` (step by step; the state lives in the `.cpp`), and its registration line in
`<class>_<operation>.cpp`. See [adding_an_algorithm.md](adding_an_algorithm.md).

**A backend:** [backend.md](backend.md). Only `global/backend/` and `global/tensor/` know which backend runs.

**A plot option:** the field in `PlotOptions` or `TikzOptions`, its use in the core (`plot.cpp`, `svg.cpp`, `tikz.cpp`), never in a wrapper,
then `bind_plot.cpp`. A new set is plotted once it has `project`, `interval` and `vertices`. After a wanted change of a
plot, run its test with `CORACPP_UPDATE_SNAPSHOTS=1` and read the diff.

## Coverage

`docs/coverage/` says per CORA function how far CORA.cpp is ([README](coverage/README.md)). It is computed from the tags
by `python scripts/coverage/coverage.py`, never edited.

- **Status:** `todo`, `untested`, `ported` (a C++ and a Python test), `property` (a property on random inputs), `oracle` (bit for
  bit), `out-of-scope` with a reason. A status only rises (`--accept-drop`, `--accept-debt` record an exception).
- **An executed file without a CORA function** names a row of `docs/coverage/coracpp-algorithms.json`.
- **Suggestions:** code whose every answer other code checks (the simplex, an attack) needs no proof. List it under
  `suggestions` there with the row that checks it, after reading every caller; it leaves the count and is property tested.
- **Certified lines** (`benchmarks.py`, `vnncomp.py`): the lines that the instances execute, ARCH-COMP on `eigen`, VNN-COMP on `torch` and a
  GPU with the instances of `vnncomp-instances.json`. A file counts if all its rows are `oracle`. After a change of a status
  run `benchmarks.py --render-only`.
- **Lines:** a pull request covers 90% of the executable lines it adds, or misses at most 3 (`lines.py changed`); the nightly holds
  the floors of the library and of each file.
- `scripts/paper/` writes the data of the paper's tables and figures; captions and text are the paper's own.

## Hover and help

Hovering a name, `help()` and `cora.help` show the comment above the declaration in the header. So every public
declaration, each overload too, has a `///` comment directly above it whose first sentence stands on its own.
`scripts/gen_docs.cpp` turns them into the constants `docs::<Class>_<name>` during the build; a binding takes its constant, never a
text of its own. Check: `python scripts/ci/hover_comments.py --build <dir>`.

## Python stubs

The build writes the stubs from the bindings (`scripts/stubs.py`): give every binding `py::arg` names and a docstring.

## Build and test

```bash
scripts/setup_local.sh                                       # once
scripts/with_env.sh scripts/build.sh                          # everything (or: a target, --debug, --eigen)
scripts/with_env.sh scripts/test.sh -j4                        # conventions, C++ tests, examples, Python
cmake --preset dev && cmake --build --preset dev --target <test>    # C++ alone: ccache, a shared library, a fast linker
```

The suites are ctest labels: `unit`, `oracle` (lean, bit for bit), `backend-eigen`, `backend-torch` (the same tests within
the tolerance), `gradcheck`, `python` (the bindings only), `example`, `benchmark` (nightly; locally `ctest -LE benchmark`) and `long`.

**The long tier:** further sizes and horizons of a slow test stand inside `if (test::long_tier()) { ... }` and run nightly
(`ctest -L long`). The main path of every operation stays in the short test.

## Code quality

```bash
scripts/with_env.sh python scripts/ci/check_quality.py format|lint|tidy [--fix]
```

Warnings are errors. A file includes the header of every name it uses and no other. A local must not hide a member or
another local (an error on MSVC), and MSVC also refuses implicit narrowing, such as a `std::vector<double>` from integers.

## Before you push

```bash
scripts/with_env.sh python scripts/check_local.py [--full] [--coverage] [--skip STEP]
```

It runs what CI would find: the checks (`scripts/ci/checks.txt`), the affected quick tests, tidy, the narrowing conversions and the
hidden names that Windows refuses and, on request, the coverage of the changed lines.

## CI

- **Every push:** the checks and clang-tidy, which `ci-gate` waits for. Beside them, as feedback, the affected tests on
  Linux, and MSVC reads the changed sources without building them (`feedback-windows`).
- **The merge queue:** every test on Linux and in Python, and the tests the change can affect on libtorch and Windows. A
  failure takes the pull request out of the queue. The test jobs link one library (`CORACPP_PREBUILT`), the
  one that the pull request built if the sources are the same.
- **Every night:** all tests on all platforms, libtorch included, the sanitizers, the line coverage, the instruction
  counts, the long tier, the whole tree. A failure opens an issue `nightly`.

`python3 scripts/ci/affected_tests.py origin/main HEAD` prints the tests a change affects.

## VS Code

`scripts/setup_local.sh` writes the settings (on Windows `scripts/setup_vscode.py`). `F5` runs the open example, `Ctrl+Shift+B` builds it;
for C++ breakpoints choose `C++: debug current example`.

## CORALean oracle

[CORALean](https://github.com/TUMcps/CORALean) serves its float definitions through a program, the `oracle`, one JSON line per
request; `cora::lean` and `cora.lean` are its client (`src/global/oracle/`). CORA.cpp runs `oracle-unsound`, which also has the dtype
`nearest` (round to nearest): the `lean` backend must match it bit for bit.

A bit-exact test shows that CORA.cpp computes CORALean's definition; with the theorem about that definition the algorithm
is sound and implemented as proven. A single run at `nearest` still does not enclose its own rounding errors.

`-DCORACPP_ORACLE=DOWNLOAD` fetches the version pinned in `scripts/coralean.cmake`; a path takes a local build
(`lake build oracle-unsound`). Without an oracle these tests skip, unless `CORACPP_REQUIRE_ORACLE=1`. A new pin is a commit of its own,
with the regenerated certificates (`scripts/coverage/certificates.py`).

### Oracle tests

```cpp
test::oracle::run("zonotope.supportFunc", [](test::oracle::Random &rnd) {
    const Zonotope Z = rnd.zonotope(5, 30);  const Tensor d = rnd.direction(5);
    test::oracle::check(Z.support_function(d), lean::Zonotope(Z).support_function(d));
});
```

- `run` draws seeded operands and repeats the body: on `lean` bit for bit, on `eigen` and `torch` within the tolerance.
- The test calls the public operation, carries `// ORACLE: <path>.m`, and stands in `tests/global/oracle/` or `test_lean*`.
- A comparison that is not bit-exact (`check_hull`, `check_inside`) counts as `property`; its file ends in `*_agreement`,
  `*_enclosure` or `*_bound`.
- An op without a client method is one line of `ask(op, operands)` in `src/global/oracle/`.
- A slow oracle may check a prefix of the horizon; the test says so.
