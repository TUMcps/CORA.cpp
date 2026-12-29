# Architecture

The design decisions of CORA.cpp: each paragraph below states one decision, how it is built,
and where it lives. CONTRIBUTING.md gives the recipes that follow from these decisions; naming.md
lists the names.

**Names.** Classes are PascalCase, and everything else is snake_case. Every name is the
snake_case form of CORA's name, apart from the few listed in naming.md. A reader of CORA finds
each operation under its CORA name, and C++ and Python readers see their own style. Each
operation file says which CORA file it implements (`// CORA: <path>.m`) or why CORA has none
(`// CORA.cpp only: ...`). `tests/global/test_coding_conventions.py` checks the style and the tag.

**Modules.** The library is split into the modules `sets`, `dynamics`, `nn` (with `nn::rl`), `tensor`,
`specification` and `plotting`, as C++ namespaces (`cora::sets`, ...) and as Python modules (`cora.sets`, ...),
so that both languages read alike. A folder of `include/cora/` and `src/` gives the namespace of its files:
a module folder gives the namespace, a class folder adds nothing (`LinearSys` is `cora::dynamics::LinearSys`),
and an `algorithms/` folder adds `alg`, whichever class folder holds it (`cora::dynamics::alg::Standard`,
`cora.dynamics.alg.Standard`). Every name has one home, and only `Tensor` is also in `cora::tensor`; the
settings, `Rng`, the errors and the backends stay in `cora`. Names that need libtorch (`cora.nn.Loss`, ...) exist only in a build with
libtorch; without it the Python module still imports, and reading such a name raises an error that says so.
README.md has the table, CONTRIBUTING.md the rules for headers and `using`
lines, and `scripts/ci/layout.py` checks them.

**Layers are one class per file.** The layers of a network live in `nn/layer/`, grouped as CORA's `nn/layers`
into `linear/`, `nonlinear/` and `other/`; the subfolders only group, so every layer stays `cora::nn::ReLU`
(`cora.nn.ReLU`). In a folder of several classes, a `.cpp` named as its class, lower-cased without underscores, with
the class declared in the header of the same stem (`relu.cpp` for `ReLU`, `max_pool2d.cpp` for `MaxPool2d`), is that
class's main file: it holds only the constructors and its Syntax block shows their forms, and the checks never read it
as a free function of that name (`cos`, `exp`, `sigmoid`). `scripts/ci/layout.py` (`constructor_class`) is the one
definition.

**A checked boundary around an unchecked core.** Every public operation is a non-virtual entry
point. It begins with `// check inputs`, `InputChecks checks;` and `if (checks.on()) aux_check_inputs(...);`, and
then calls the unchecked implementation. For a set operation that is the protected virtual
`<operation>_impl`, which corresponds to CORA's `supportFunc_` behind `supportFunc`.
- `InputChecks` counts the public entries active on the thread. Only the outermost one checks,
  so an operation that the library calls from inside another one never validates again (CORA's
  `and`/`and_` split): the outermost function checks everything it can up front. Only a
  function that passes its arguments on to the same operation of another class
  (`ContSet::contains` to `Zonotope::contains`, `detail::dispatch`), after checking what it owns,
  calls `checks.hand_over()`: from there on the called functions check their own inputs, as if the
  user had called them; with the checks off nothing checks, and the input is trusted.
- Every message names the user's call, `LinearSys.reach: ...`, the Python spelling in both
  languages; an error raised further inside adds that function as a hint,
  `Specification.project (in Polygon.project): ...`. The names come from `std::source_location`:
  `InputChecks` and `Validation` remember the active public functions of the thread (a pointer
  each), `CORA_FAIL` and `warn` where they stand, and the text is put together only when one is
  raised; a check (`validate_...`) inside the user's call is not named as a hint. A free
  function takes the class of its folder (`src/global/call_classes.def`); helpers (`aux_`,
  `priv_`, `detail`, `private/`) never appear. A worker thread does not see the names of its
  caller. Python bindings name their call with `detail::NamedCall`.
- The checks are a helper (`aux_check_inputs`, in the file's AUXILIARY section) that raises with
  `if (!(cond)) CORA_FAIL(Error::id, message);`; with the checks off the helper is not called.
- `CORA_FAIL(id, message)` raises a failure that is not an input error (an option switch with
  no branch left, an algorithm that cannot go on), whether the checks are on or off.
- The checks have three switches:
  - the CMake option `CORACPP_CHECKS=OFF` compiles them out with `if constexpr`, so the guard is
    then empty;
  - `set_checks_enabled(false)` or `CORACPP_CHECKS=0` in the environment sets the process
    default;
  - `ChecksScope off(false)` (Python: `with cora.checks(False):`) switches them off on one
    thread.
- An option struct (`alg::Standard`) and a problem have `validate()` methods guarded by
  `Validation`. These check whenever the checks are on, because only a checking entry
  calls them.
- The conventions test enforces the pattern:
  - the guard stands under `// check inputs` and is followed by the call of the check helper;
  - `checks.on()` appears only in guarded functions, never in an `_impl` or under `private/`;
  - there is no raw `throw` outside `global/error.cpp`;
  - every operation's tests include an invalid input and a call with the checks off.
- Files: `include/cora/global/settings.h`, `include/cora/global/error.h`, and
  `src/sets/cont_set/` (the `ContSet` entries).

**Errors with CORA's identifiers.**
- `cora::Error` (a `std::runtime_error`) carries one of CORA's identifiers (`Error::Id`) in
  CORA's order: `wrong_value` is `CORA:wrongValue`, `noops` is `CORA:noops`, and so on.
  `what()` is the block a terminal shows, without colour: `CORA error (wrongValue):` and the
  text under it (`╰ LinearSys.reach: unknown alg ...`), so that a program that prints what() of a
  `std::exception` shows where the error came from; `message()` is the text on one line and
  `identifier()` the identifier. A caller that tells errors apart uses `id()`, never the text. Two
  identifiers are CORA.cpp's own (`deadline`, `out_of_float_range`), which the verifier recognizes.
- Python gets one class per identifier in `cora.errors`. Each derives from `cora.CORAError` and
  from the matching builtin: `DimensionMismatch` is a `ValueError`, `RedundantNameValuePair` a
  `TypeError`. Existing `except ValueError` code keeps working. `str(e)` is the one line.
- Warnings have kinds (`Warning::Id`, the rows of `warnings.def`: `approximation`, `tolerance`,
  `unsound`, ...), never areas: `warn(Warning::approximation, "...")`, so that a typo does not
  compile. They go through one hook (`set_warning_handler`, which gets the record; by default the
  block `CORA warning (approximation):` on stderr), which Python sets to `warnings.warn` with the
  `cora.CORAWarning` subclass of the kind: `warnings.filterwarnings("ignore",
  category=cora.errors.ApproximationWarning)`, or on the names, `message="Zonotope.mink_diff"`.
- Files: `include/cora/global/error.h`, `errors.def`, `warnings.def`, `src/global/error.cpp`,
  `src/global/python/cora/errors.py`.

**One terminal style for everything CORA++ prints.** Errors, warnings, infos, tables and results
share one form: a header line `CORA <kind> (<id>):`, then the lines of the message, each after a
grey `│ `, the last after `╰ ` (`| ` and `` ` `` where the stream cannot encode them). Colour is
only on the header (error `#FF3300`, warning `#FFAE4C`, info and table `#4596FF`, results in the
plots' safe, unsafe and unknown colours; darker on a light terminal) and only where the stream is
a terminal, `NO_COLOR` is unset and `TERM` is not `dumb`, or `FORCE_COLOR` is set. The text itself
never holds colour.
- Verbose output (infos, tables, progress, results, the examples' banner) can be switched off per
  call (the `verbose` of its options), per function by its call name, per kind, globally, in a
  scope or with `CORA_VERBOSE`; the most specific setting wins. Python routes infos and results
  through the `logging` logger of the call, a child of `cora` named by it
  (`logging.getLogger("cora").getChild("LinearSys.reach")`).
- A long loop shows a progress line (`cora/global/progress.h`, `cora.progress` in Python): the header
  `CORA progress (<call>):` and one line per nested loop (a bar in the reach-set colour, the count,
  the time and an estimate), redrawn in place on a terminal after the first second, a plain line every
  10 s elsewhere, a record per level with `CORA_OUTPUT=json`; a message printed meanwhile clears the
  lines, prints and draws them again. A step costs one atomic increment; the clock is read only
  every few steps.
- `cora.help` uses the same looks on a terminal: names and calls in the blue of infos, the labels
  of sections and the names of arguments bold, the notes (optional, defaults) dimmed; plain in a pipe,
  with `NO_COLOR` and in a notebook. Which part is which comes from the marks that
  `scripts/gen_docs.cpp` writes from the layout of the docstrings, never from the rendered text;
  Python's pages write the calls of Syntax in Python (`src/global/help_style.cpp`).
- Files: `include/cora/global/terminal.h`, `verbose.h`, `message.h`, `src/global/terminal.cpp`,
  `src/global/verbose.cpp`, `src/global/python/cora/_terminal.py`.

**AI-native.** Everything CORA++ shows people is first data that a program, or an AI through the
MCP server, reads as easily as a person reads `cora.help`.
- A message is a record `{kind, id, call, inner_call, text, help}` (`cora::Message`;
  `e.record()` in C++, the attributes `e.id`, `e.call`, ... in Python, the same on a warning); a
  table gives its header and rows. The coloured block is one rendering; `set_output("json")` (or
  `CORA_OUTPUT=json`) prints one JSON object per line instead, without colour.
- Names are stable: one spelling of a function (`LinearSys.reach`), fixed ids of errors and
  warnings. Every id has its description in the meaning column of `errors.def` and
  `warnings.def`, from which the enums, the Python classes and the records are generated; a test
  refuses an id without one.
- Every fact has one source; whatever else shows it is generated from that source (the docstrings
  through `scripts/gen_docs.cpp`, the `.def` tables, the registries), never written twice.
- An error leads somewhere: it names the call and ends with its help call.
- Help is data: `help_json(name, argument, entry, language)` (Python `cora.help_json`) returns every
  page of `help` as JSON, from the same records (`scripts/gen_docs.cpp` writes the parts of each
  documentation block as JSON beside the text, so the binary carries them) and the registries. A
  page states the `guarantee` of a set operation, the `Guarantee: exact | outer | inner` line of its
  docstring (never `exact` for an enclosure, checked by `scripts/ci/docstring_rules.py`), and the
  gradient of a Tensor operation from `ops.def`.
- A guarantee is the docstring's claim, `proof` is what is proven. A function's page holds `proof`:
  `status` (`proven`, `conditional`, `unproven`, `none`), `reason`, `limits` (what a proven result
  is restricted to, from the `limits` of the decisions; "except for rounding errors" where the theorem
  is about exact arithmetic), the CORALean `theorems` and
  `coralean_commit`, per row of the coverage table (with its oracle operations) and per variant (an algorithm, a
  value of `method` or `type`).
  The status of the whole is the weakest, so that one proven variant does not make an operation
  proven. `cora.proofs(status, cls, guarantee)` (`cora::proofs`) and the MCP tool `search` with
  `proof` list operations by it. The source is `docs/coverage/certificates.json`: `coverage.py`
  writes it into `src/global/proof_table.def`, which the library compiles in (`--check` fails when
  the table is stale); what the statuses mean is stated in `help()`. A value of `method` or `type`
  is proven only as the default that the certificate tests run, by its own certified row, by an
  oracle operation named after it, or by the `variants` and `runs` of the decisions.
- The guide for AI assistants, `AGENTS.md`, is generated from `help_json` by
  `scripts/gen_agents_guide.py` and ships with the package and the installation;
  `tests/python/test_agents_guide.py` fails when it is stale.
- The MCP server (`include/cora/global/mcp.h`, `src/global/mcp/`) gives all of this to an AI
  assistant over the Model Context Protocol: JSON-RPC 2.0 on stdio, one message per line, built on
  `cora::Json`. One implementation, in C++, so that a C++-only installation has it; Python binds the
  same `cora::mcp::Server` (`cora.mcp`), so both languages serve the same tools, replies and texts
  (`tests/python/test_mcp.py` compares them). Its tools: `search` (the names of help with summary,
  guarantee, differentiability and proof), `help` (`help_json`), `guide` (`AGENTS.md` and the project
  docs, see below), `examples` (`examples/index.md`, generated from the first line of each example
  by `scripts/gen_examples_index.py`, `--check` in CI, and the sources), `source` (the code, see
  below) and `run` (a Python snippet
  in a subprocess with a time and a memory limit, the messages of `CORA_OUTPUT=json` as records; no
  C++ interpreter). The program `cora-mcp` (CMake: `<build>/bin`, `<prefix>/bin`, its data in
  `share/cora`) and the command `cora-mcp` of the wheel (its data in the package) run it; in a
  client's settings: `{"command": "cora-mcp"}`, or `{"command": "cora-mcp", "args": ["--python",
  "/path/to/python"]}` for the Python of `run`.
- The project docs reach an assistant in three levels, so that a doc of 1000 lines never floods its
  context. `docs/index.md`, generated by `scripts/gen_docs_index.py` (`--check` in CI), is the one
  list of the served docs: short name, file, audience (user or contributor) and the first sentence
  of the doc; the internal and generated ones (`docs/oracle-requests.md`, `docs/coverage/`,
  `docs/paper/`, `examples/vnncomp/`) stay out. `guide {}` gives `AGENTS.md` and then that list;
  `guide {"name": "contributing"}` a doc of at most 150 lines whole, a longer one as its table of
  contents (heading, level and lines of each section); `guide {"name": "contributing", "section":
  "build and"}` one section with its subsections (the heading matched case-insensitively, exact
  first, else a unique prefix); an unknown doc or section is an error of the tool that lists the
  choices. Each doc is also the resource `cora://docs/<name>`. CMake reads the list from the index
  and ships each doc at its path in the repository (`share/cora/docs/CONTRIBUTING.md`,
  `share/cora/README.md`; the same in the package), so the links between the docs still hold;
  `AGENTS.md` names the docs from the index.
- The tool `source` gives an assistant the code behind a name. `source {"name": "Zonotope.reduce"}`
  returns the declarations (the header below `include/`, the lines of the docstring and the
  declaration, an inline body included, and their text) and the whole source files that implement
  it (`src/sets/zonotope/reduce.cpp`); a class comes with the files of its constructors. The records
  of help are the one source of this mapping: `scripts/gen_docs.cpp` writes into each record its
  header, its lines and its files (the file of the member's name, else the files of its folder that
  define it at the start of a line). `source {"path": "src/..."}` or `{"path": "include/cora/..."}`
  returns a whole file; any other path, or one with `..`, is refused. CMake stages `src/` (its
  `.cpp`, `.h` and `.def`) into `<build>/share/cora/src` and installs it to `share/cora/src`, beside
  the installed headers; the package carries `src/` and `include/cora` in its folder. The server
  reads a file from the data folders, then the `include/` beside an installation's `share/`, then
  the repository the library was built from. Each file has a GitHub link at the version's ref: the
  tag `v<version>` of a release, else the commit that CMake recorded at configure time, else `main`
  (the reply's `ref` and `ref_kind`).
- Live objects: `cora::mcp::serve({{"Z", Z}, {"sys", sys}})` in a C++ program and
  `cora.mcp.serve()` in Python (the CORA objects among the caller's globals) serve the same tools
  plus `objects` (name, class, header) and `inspect` (the plain block and the JSON of one object),
  and block on stdio until the client closes stdin; the client starts the program or script
  (`{"command": "python", "args": ["script.py"]}`). `cora.mcp.serve(allow_eval=True)` adds `eval`,
  code run in that namespace, off unless asked for. While serving, what the library or Python
  prints goes to stderr, never into the protocol.

**One registry for the binary operations.** plus, intersect (CORA's `and`), unite (`or`),
convex_hull, cart_prod, contains and is_intersecting dispatch on the classes of both operands.
- The built-in pairs sit in a `constexpr` table indexed by `ClassId`. A call is one array lookup,
  with no strings and no `dynamic_cast`.
- CORA's precedence decides which operand implements a pair: the lower one comes first, and a
  `static_assert` keeps the table in that order. A commutative operation finds a pair stored the
  other way round.
- If no pair exists, `detail::dispatch` raises `Error::noops` and names both classes.
  `detail::dispatch` is also the single checked entry of these operations: the dimensions
  (except for cart_prod) and `tol`.
- Pairs registered at run time (from Python: `cora.sets.register_binary("plus", MySet, Zonotope, fn)`)
  live in a map behind a mutex. The map is consulted only after the table misses.
- `binary_pairs()` lists everything, and `cora::sets::Set` is the type-erased value these operations
  return.
- Files: `include/cora/sets/registry.h`, `include/cora/sets/set.h`,
  `src/sets/registry.cpp`.

**Scoped, thread-local settings.** The backend, the checks and the CORALean dtype each have a
process default and a per-thread scope:
- `BackendScope` (Python: `with cora.backend("torch"):`) with `set_default_backend` and
  `CORACPP_BACKEND`;
- `ChecksScope` with `set_checks_enabled`;
- `lean::DTypeScope` with `lean::set_default_dtype`.

A scope saves the previous value and restores it, so scopes nest and threads do not see each
other's. Reading a setting is one thread-local load plus, without a scope, an atomic load. No
lock is taken. Files: `include/cora/global/tensor/tensor.h` (backend),
`include/cora/global/settings.h`, `include/cora/global/oracle/oracle.h`.

**Threads.** `max_threads()` is the width of every pool (OpenMP, Eigen, libtorch): the first of
`set_num_threads(n)` (Python `cora.set_num_threads`), `CORACPP_NUM_THREADS`, `OMP_NUM_THREADS`, and
the least of the cgroup CPU quota, the affinity mask and the physical cores. ctest gives every test
one thread. Files: `include/cora/global/threads.h`, `src/global/threads.cpp`.

**The data decides the backend.** The scoped or default backend applies only where a tensor is
made from raw numbers: `Tensor({{1, 2}})`, `Tensor::from_data`, `generate_random`, and the gather
of an oracle result.
- Library code makes every other tensor `like` an input (`Tensor::like`, `zeros_like`,
  `eye_like`), so a computation stays on the backend and device of its data.
- The Tensor operation set and the backends are unchanged.
- A few calls make tensors from host numbers by design: the random sets, `Expr` constants
  without a context, and `lean::Tensor::gather`.

**One code path.** Every algorithm and operation exists once, written against `Tensor`.
- No code outside `src/global/backend/` and `src/global/tensor/` branches on the backend,
  device or dtype. There is no `#ifdef CORACPP_TORCH` in library code. The conventions test
  checks this and lists the exceptions: the bindings, and the umbrella header.
- The Python package and the MATLAB bridge convert arguments and compute nothing.
- A token clone detector in the conventions test fails on a repeated sequence of 100 tokens
  (literals abstracted). That is how the duplicated code was found and merged:
  - the seven binary entries;
  - the interval set difference of the two verify algorithms;
  - the distance blocks of the zonotope verifier;
  - `Tensor::cat_last`/`cat_rows`;
  - `Specification::check`.

**Algorithms are types.** Each algorithm is a struct of exactly its options, with CORA's
defaults, a `name` and a `validate()`:
- `alg::Standard`, `alg::WrappingFree`, `alg::ReachAvoidSupportFunction`,
  `alg::ReachAvoidZonotope`, `alg::ReachAvoidKrylov` (linear systems);
- `alg::Exact` (linear simulation);
- `alg::Linearization` and `alg::RungeKutta4` (nonlinear systems);
- `alg::LinParamStandard` (linear parametric systems) and `alg::HybridStandard` (hybrid automata).

The operations of a system take a `std::variant` of the structs it supports (`alg::LinearReach`,
...). The problem (`ReachProblem`, `SimulationProblem`) is a separate
struct, as CORA separates `params` from `options`.
- One `ReachProblem<S>` serves every system, and a system refuses the fields it does not use
  (`reject_unused`): `initial_set`, `input_set` and `t_final` everywhere; `disturbance_set`,
  `noise_set` for `LinearSys` and `LinearSysDT`; `input` (the nominal input) for `LinearSysDT` (also for the ARX models
  and `NonlinDASys`, `noise_set` also for `LinearARX`); `y0_guess` and `t_start` for `NonlinDASys`.
  `ReachProblem<PolyZonotope>` is the problem of a polynomial zonotope as the initial set
  (`NonlinearSys`, `NonlinearSysDT`, `LinearSysDT`, and `LinearSys` with "standard" and
  "wrapping_free"), and
  `ReachProblem<Set>` that of `simulate_random`, which draws from a set of any class; a
  `ReachProblem<>` converts to it, so one problem serves `reach` and `simulate_random`. The
  problems of `HybridAutomaton` and `NeurNetContrSys` stay their own (locations, a specification
  per window).
- A `LinearSys` has all terms of CORA's `linearSys`: x' = A x + B u + c + E w, y = C x + D u + k + F v.
  Its algorithms see x' = A x + B u only: `priv_canonical_problem` writes c and E w as inputs,
  `B' = [B E c]` with `U' = U x W x {1}`, before `reach`, `reach_backward`, `verify`, `simulate` and
  `simulate_random` start them. No number is rounded there, so a theorem about the run covers the
  system, and an offset is the center of an input, which costs no width. A term that is absent or zero
  leaves the problem as it is. The output terms D u + k + F v enter in `output_set(R, problem)`; for
  `verify` they move the halfspaces (`priv_output_specs`, rounded outward), a step no theorem covers,
  so such a verdict is not certified. The operations of one step (`one_step`, `init_reach`,
  `input_solution`, `affine_solution`) take c, but refuse E w, which has no argument there.
- A step propagates the set in the class it is given, never converting it: it is a template over
  the set class S, constrained to the operations it applies (`SetOperations<ops::HasLinearMap, ...>`
  in `set_operations.h`), and each class it runs for is a public overload. Where the class is
  known only at run time (Python), `dispatch_set` looks at it once at the entry and refuses any
  other class with `Error::not_supported`, naming the operation it lacks.
- One `ReachSet<S>` is every `reach`; one `Trajectory` is every `simulate` (see CONTRIBUTING.md).
- Each struct declares its fields once (`static constexpr auto fields()`). Python builds the
  problem and the algorithm from keyword arguments through these lists. An unknown keyword is
  refused with the closest name ("did you mean 't_final'?").
- The structs are passed by const reference and validated once per call, by the entry point.
- Files: `include/cora/dynamics/algorithms.h`, `include/cora/dynamics/dynamics/cont_dynamics.h`,
  `include/cora/global/options.h`, `src/global/python/convert.h`.
- Where (#556): an algorithm lives with the most specific class that all its users share, in its
  `algorithms/` folder: `Standard` in `dynamics/linear_sys/algorithms/`, `DiscreteLinearization` in
  `dynamics/nonlinear_sys_dt/algorithms/` (`NonlinearARX` uses `NonlinearSysDT`), `Dmd` in
  `dynamics/dynamics/algorithms/` (the abstract class `Dynamics`), which also holds the framework every
  algorithm shares (`algorithm.h`, `register_algorithm.h`, `steps.h`, `flow.h`, `name_of.h`,
  `common_options.h`). There is no top-level `dynamics/algorithms/`; the namespace stays
  `cora::dynamics::alg` (Modules above). The parts of a hybrid automaton (`location/`, `transition/`,
  `linear_reset/`, `nonlinear_reset/`, `region.h`, `input_bind.h`) stand in
  `dynamics/hybrid_automaton/`. The conventions test checks it. `ParallelHybridAutomaton`
  (`dynamics/parallel_hybrid_automaton/`) composes hybrid automata: its location products are
  `Location`s built when reach or simulate first reaches them, run by the queue of
  `HybridAutomaton::reach` and the runs of `HybridAutomaton::simulate` (`priv_reach_queue`,
  `priv_simulate_runs`), not a copy of them.

**SpaceEx models are read and written as systems.** `spaceex2cora` (`dynamics/spaceex/`) reads an
xml file and returns the finished system, where CORA writes a MATLAB file: a `LinearSys`, a
`NonlinearSys`, a `HybridAutomaton` or a `ParallelHybridAutomaton` (`parallel = false`: its product),
in a `SpaceExModel` with the names of the variables and, from a cfg file, the initial set, the
forbidden states as specifications of `reach`, and the time horizon. `cora2spaceex` writes such a
system.
- A file with an error raises `converterIssue` with the file and the line. A document type (entities),
  vector parameters, alternatives (`|`) and ranges in flows raise `notSupported`.
- The system is right by itself: a `LinearSys` holds its offset c and its affine outputs
  y = C x + D u + k. The forbidden states of a cfg file are sets of the states x, while `verify` reads
  a specification on y, so with them the system has no outputs. `SpaceExModel::output` has the
  outputs of a continuous system in every case.
- Without an invariant a run may stay in a location, as in SpaceEx. CORA makes its jumps happen as
  soon as their guards hold, which leaves out runs of the model: `urgent = true` does the same. A
  loop of jumps whose guards keep holding has no end without an invariant, and `reach` follows it.
- Components read each other's outputs: `Location::with_output` gives a location the outputs
  y = g(x, u) where `C x` of its linear system is not enough.
- `examples/cpp/example_spaceex_reach_01_bouncing_ball.cpp` loads a model and computes its reachable
  set, `examples/python/example_spaceex_reach_01_bouncing_ball.py` does the same in Python.

**Power grids are built as systems.** `load_power_system_case` (`dynamics/power_system/`) reads a
MATPOWER case file and `power_system2cora` returns the `NonlinDASys` of the grid in memory, where
CORA writes MATLAB files. PSS/E files and case files that change `mpc` by code are refused.

**Sampled systems are falsified by one method.** `falsify` of a `LinearSysDT`, `NonlinearSysDT` or
`NonlinearSys` linearizes along a run and solves one linear program per step
(`dynamics/dynamics/falsify`); it shares the confirmation of a violation and the refinement
of the grid with `falsify` of a `LinearSys`, its algorithms, and its safe sets, unsafe sets and
temporal-logic formulas.

**Mixed-integer programs** (`milinprog`, branch and bound on `linprog`) carry the formulas
(`Stl::robustness_encoding_milp`), the choice of locations of a hybrid automaton
(`HybridAutomaton::dynamics_encoding_milp`, `falsify` with `dynamics = "mix_int"`) and the
outliers of conformance (`"MILP"`). Their verdicts hold within tolerances and certify nothing:
a counterexample counts only once its simulation violates the specification.

**Sets are immutable values.**
- An operation returns a new set, and the members are private behind accessors (`center()`,
  `generators()`), so a set cannot be changed after its checks.
- Python sees properties (`Z.center`, `Z.generators`, `Z.dim`), the operators `+ @ * & | in -` and
  `__repr__`. In Python, `@` is the linear map on every set: `M @ S` maps the points x to M x and
  `S @ M` to x M, as NumPy's `@` on the rows of a batch. A 1-D array v is the row (1, n) from either
  side, so `v @ S` and `S @ v` are the one-dimensional set of v . x: NumPy's `v @ x` would give a
  scalar (element shape ()), but a set's elements are vectors (n) or matrices (r, c), never rank 0,
  so the result keeps one coordinate. This is a deliberate deviation from NumPy. `*` is the product
  with a number only; `*` with an array or a set raises a `TypeError` that names `@`. C++ has `*`
  and `matmul()`.
- Files: `include/cora/sets/`, `src/global/python/bindings.cpp`.

**Sets are stored batch first, as PyTorch.** (#163) A set is a tensor of points, with the batch
dimensions first:
- a vector zonotope has the center c (batch..., n) and the generators G (batch..., h, n), one
  generator per row; the same holds for `ConZonotope`, `PolyZonotope` (G, GI) and `Capsule`;
- an interval has the bounds (batch..., n), an interval matrix (`Interval::matrix`) the bounds
  (batch..., r, c); in a matrix operation an interval is the column (n, 1);
- an ellipsoid has the center q (batch..., n) and the shape matrix Q (batch..., n, n), the center
  first in `Ellipsoid(q, Q)`, and its `generators()` are rows, as a zonotope's;
- a polytope has the offsets b and be (batch..., m) and the vertices V (batch..., p, n), one
  vertex per row; every other constraint offset is a vector too (`ConZonotope::b()`, the d of
  `constraints_satisfied`, the phi and y of `intersect_strip`, the parts of
  `ConZonotope::approximate_bounds` and of `ConZonotope::Cut`);
- `contains` of points answers a mask of one flag per point, the shape (..., N) of the points without
  their last axis (0-d for one point), in every class: `S.contains(p).all()` asks for all points;
- every point argument and result of a set (`contains`, `plus`, `center()`, the direction of
  `support_function`, the points of `rand_point`, `corners`, ...) is a point (..., n) or a batch
  of points (..., N, n), one point per row; the center of an empty set is NaN (n);
- operations broadcast over the batch and the element dimensions as NumPy does, and the generator
  axis never broadcasts;
- the scalar results (volume, norms, `ball_radius`, distances, support values) have the batch
  shape (...);
- `simulate` (initial states and inputs as rows; the `Trajectory` of one run per start point, whose
  `points_at(k)` are the points (N, n) at time k; every integration step unless a `time_step`
  samples them), the constant
  input u of a reach step, the expansion points of `linearize` and the dynamics at points are in
  this layout, and so are the problem fields (`input`, `y0_guess`, `v_gen`), the constant c of a
  `LinParamSys`, a `LinearReset` and a `Location`, and `LinearReset::evaluate`; no public API takes
  columns (n, 1). A matrix argument (B, A, the matrix of a Kronecker product) is a matrix
  (rows, cols), and a vector is refused for it (`matrix_of` in Python);
- CORA's n x h columns appear only where data crosses to CORA: the private MATLAB-data loader and
  the oracle client. An algorithm that is written on CORA's columns (the linear programs of
  `ConZonotope`, the adaptive linear reach) transposes once, explicitly. There is no public
  conversion from CORA's columns.

**Matrix sets are sets of matrix-shaped points, as in CORALean.** CORALean has no
interval-matrix type: an interval matrix is `Interval (Mat n m)`, a set whose points are matrices,
and its exponential lives with the linear system (`LinearSys.MatExp`). CORA.cpp does the same
(#157): the element shape of a set says which space it lives in, (n) for vectors and (rows, cols)
for matrices. An interval matrix is `Interval::matrix(inf, sup)` of matrix bounds, and a matrix
zonotope is a `Zonotope` of matrix elements, `Zonotope::matrix(C, G)` with C (..., rows, cols) and
G (..., h, rows, cols). The vector sets have the plain constructors, the matrix sets the named
factories.
- `Interval::matrix` takes bounds (..., r, c). The methods where CORA's `intervalMatrix` and `interval`
  differ only in what they accept answer both: `contains` takes a matrix, `representsa` and
  `volume` take the entries stacked column by column, `display` shows CORA's intervalMatrix text.
  The matrix products are `Interval::matmul` (and `*`), `exact_square`, `infinity_norm` and
  `vertex_matrices`; `Interval::from_center_delta(C, D)` is CORA's `intervalMatrix(C, D)`.
- There is no `IntervalMatrix` alias: CORA's `intervalMatrix(C, D)` takes a center and a delta and
  `Interval(inf, sup)` takes bounds, so an alias would silently change what such code means.
- Where CORA's two classes disagree, a matrix keeps the intervalMatrix answer, which CORALean's
  `Interval (Mat n m)` shares: the 2-norm of a matrix is refused, `matrix_power` multiplies a
  1 x 1 matrix too (CORA's interval squares a scalar entrywise) and a base that is not square is a
  dimension mismatch. `abs` stays the interval of absolute values; `abs().sup()` is CORA's `abs`
  of an intervalMatrix. In Python, `**` stays the elementwise power of every `Interval`.
- A matrix zonotope has no class of its own (CORA's `matZonotope`): its interval enclosure, sum, reduction,
  containment, volume, norm and `representsa` are the zonotope's operations, which dispatch on
  the element rank. `matmul`, `transpose`, `stacked` (CORA's `matZonotope.zonotope`, the matrices
  stacked column by column), `vertex_matrices` and `from_interval_matrix` are `Zonotope` methods.
- A matrix polytope has none either: `Polytope::matrix` holds the vertex matrices stacked column by column, so
  every operation of a polytope acts on the stacked set; `linear_map`, `matmul`, `plus`, `compact("V")` and
  `interval_matrix` are the matrix operations (`linear_sys/mat_exp` for powers and the exponential).
- The exponential family (`expm`, `expm_independent`, `expm_mixed`, `dependent_terms`,
  `exponential_remainder`, `powers` and CORA's other algorithms) is free functions of
  `cora::dynamics::mat_exp` on an `Interval`. Their matrix-zonotope overloads (`expm_one_param`,
  `matrix_power` and the series) take a `Zonotope`.
- Files: `include/cora/sets/interval/interval.h`, `include/cora/sets/zonotope/zonotope.h`,
  `include/cora/dynamics/linear_sys/mat_exp/mat_exp.h`, `src/dynamics/linear_sys/mat_exp/`.

**One plot core, thin front ends.** `plot` decides everything about a picture once (projection,
vertices, CORA's colors, the union of overlapping sets, z-order) and puts it into the layers of a
`Figure`; a `FigureGrid` is several figures.
- The writers draw layers and decide nothing: SVG (C++, Jupyter) and pgfplots (`Figure::tikz`, one
  `\addplot` per layer, a `groupplot` for a grid) are in the core, and matplotlib draws the same
  layers from Python.
- Dimensions: one is a bar, two the polygon of the ordered outline that `vertices` gives
  (non-convex for a non-convex set), three the faces of the convex hull of `vertices`.
- The polygon algorithms that sets also use (`planar_hull`, `union_polygons`, `thin_polygon`) are
  host geometry in `include/cora/global/geometry.h` and `src/global/`, so that the sets do not depend
  on the plot module; `cora/global/plot/geometry.h` keeps what only the plot needs (`hull_faces`,
  the legend corner).
- TikZ colors are those of cora-macs by name (`CORAcolorReachSet`, ...) or explicit RGB; vertices
  within a tolerance of the line through their neighbors are dropped, and the coordinates can go
  to tables beside the file.
- Snapshot tests keep the layers and the TikZ text of four figures; the Python test compiles them
  when LaTeX is installed.
- Files: `include/cora/global/plot/`, `src/global/plot/`, `include/cora/global/geometry.h`,
  `src/global/polygon_union.cpp`, `src/global/thin_polygon.cpp`, `src/global/python/cora/plotting/plot.py`,
  `src/global/python/cora/plotting/figure.py`.

**Public headers and an installable package.**
- The public headers live in `include/cora/`. `cora/cora.h` includes all of them, and
  `cora/config.h` (written by CMake) records `CORACPP_CHECKS` and `CORACPP_SHARED`. Private headers
  stay in `src/`.
- `cmake --install build --prefix P` installs the headers, the static library and
  `CORAConfig.cmake`, so a project writes `find_package(CORA)` and links `CORA::cora`. The
  package carries the dependencies: Eigen (bundled if it was fetched), OpenMP and libtorch.
- The ctest `install/consumer` installs the build and compiles `tests/install/consumer` against
  the install tree.
- Files: `scripts/cmake/install.cmake`, `scripts/cmake/CORAConfig.cmake.in`.

**Empty sets carry a mask.** (#163) A set says which members of its batch are empty by a mask of
the batch shape (`ContSet::empty_mask()`, the class `EmptyMask`), never by its data: its shapes
keep n. `Interval::empty(n)` has bounds (n), `Ellipsoid::empty(n)` the center (n) and Q (n, n),
and `Polytope::empty(n)` the row 0 <= -1 and no vertices (0, n), every member flagged. The other classes adopt the
mask the same way; until they do, they encode the empty set in their data (zero columns, a
negative radius, an infeasible row). Files: `include/cora/sets/empty_mask.h`,
`src/sets/cont_set/empty_mask.cpp`.

**Tolerances.**
- One policy for the whole repository. A `tol` argument is `std::optional<double>` (Python
  `tol=None`), unset by default, and no function has a default number of its own. The entry point
  resolves it: the explicit `tol`, else the innermost `ToleranceScope` (Python `with
  cora.tolerance(1e-10):`) of the thread, else the process default (`set_default_tolerance`), else
  `default_tol(dtype)`.
- `default_tol(dtype)` is 100 machine epsilons of the dtype of the data: CORA's `contains` default,
  which absorbs the rounding between a set and its scaled copy. float32 gets 100 of its own
  epsilon, about 1.2e-5.
- Two kinds of comparison. **Numbers** (`isequal`, `representsa`, `compact`, symmetry, times, STL
  interval ends, rows of constraints, matrix entries) go through `cora::within_tol(a, b, tol)`,
  like CORA's `withinTol`: an absolute or a relative difference, equal infinities agree, opposite
  ones do not. **How far a point or a set may lie outside a set** (`contains` and `is_intersecting`
  of every set class, and `isconform` through them) is a distance: p is in S up to tol if a point
  of S is at most tol away, S1 in S2 if every point of S1 is. The max norm for sets given by
  coordinates or linear programs, the Euclidean distance for capsules and ellipsoids. The allowed
  distance comes from `outside_reach` (tolerance.h) alone, through `cora::within_distance`: tol, or
  the rounding `min(tol, 100 eps) * size`, so nothing set and tol 0 behave as before. The tests
  that already took a distance (`is_intersecting` of zonotopes, constrained zonotopes and level
  sets, `LevelSet::contains`) take tol itself.
- A distance is exact where that is cheap: a linear program per point of a polytope, zonotope or
  constrained zonotope (`min t` with `|p - q| <= t` over the points q of the set), and the corners
  of small sets as such points. It is sufficient only (never farther than tol) for an ellipsoid in
  an ellipsoid and for `"approx"` of a zonotope. The box of radius tol added to the generators is
  used only where no program reads them (the facet route): tiny generators spoil a program.
- **A distance that can be too large:** a set in a halfspace polytope without cheap corners (a
  halfspace polytope, ellipsoid, capsule, zonotope of more than 12 generators, constrained
  (polynomial) zonotope, bundle; and `exact:polytope` of a bundle) is tested against halfspaces
  moved out by `tol * |a|_1`, which near a sharp corner accepts more than tol. With nothing set and
  at tol 0 no halfspace moves beyond rounding.
- Where tol is no distance: rank and flatness tests (relative to the largest singular value in
  `Zonotope::is_full_dim`, `Ellipsoid::is_full_dim` and the vertex form of `Polytope::is_full_dim`);
  `intervalMatrix.contains` (`Interval::contains` of a matrix: also relative, as CORALean);
  `PolyZonotope::is_intersecting` (slack on a row) and `outer_approx` (relative threshold);
  `is_intersecting` of two ellipsoids and `Ellipsoid::distance` (the ellipsoid measure); the entries
  of an ellipsoid's shape matrix Q, compared in squared units.
- Fixed numbers of an algorithm (pivot sizes, rounding slack, picture resolution) are not
  tolerances of the user: they are `numerics::k...` with a doc line. No other file has a literal
  like `1e-8` or `epsilon()`; `tests/global/test_coding_conventions.py` checks it.
- Files: `include/cora/global/tensor/tolerance.h`, `include/cora/global/within_tol.h`.

**Extension from Python.**
- A Python subclass of `cora.sets.ContSet` (through a pybind11 trampoline) implements `_dim`,
  `_center`, `_support_function`, `_interval`, `_rand_point`, `_project`, `_vertices` (an array
  (p, n)) and `_display` (the summary in its header). It then passes through the same checked
  entries, the registry (`ClassId::custom`, its pairs registered with
  `cora.sets.register_binary`), plotting and specifications.
- `@cora.dynamics.register_algorithm(LinearSys.reach, "my_alg")` adds an algorithm to
  the registry of the library (see Registries below).
  `sys.reach(problem, my_alg(time_step=...))` (or by name) then validates the problem as for a
  built-in algorithm, checks the options against the function's annotations and `Option` limits,
  and calls it. The result is a `ReachSet`, so plotting and specifications work on it
  ([Adding an algorithm](adding_an_algorithm.md)).
- The building blocks of the reach algorithms are public and checked entries. Inside an
  algorithm they run unchecked, as nested entries:
  - `correction_matrix_state`;
  - `correction_matrix_input`;
  - `expm_remainder`;
  - `input_solution` (C++).
- Files: `src/global/python/bindings.cpp` (`PyContSet`, `run_with_kwargs`),
  `src/global/python/cora/dynamics/extend.py`.

**Registries.** Every argument that is chosen by name has a registry
(`include/cora/global/registry.h`): the algorithms of the operations that take `alg`
(`register_algorithm.h`) and the backends (`backend_registry.h`). Each registry follows the same rules:
- A name is letters, digits, `_`, `-` and `.`, not starting with a digit.
- A built-in name is the default (the first of its function) and is never replaced; a taken name
  is replaced only with `replace`.
- An unknown name raises `Error::wrong_value` with the closest name and the names there are.
- A subclass finds the methods of its bases.
- The lock is held only to read or change the table, never while a method runs; the registries
  are never destroyed.

Registering is only for names: an own algorithm passed as it is runs without it.
- C++: `cora::dynamics::register_algorithm<MyEuler>(&LinearSys::reach, "my_euler")`, one line per
  built-in algorithm in `src/dynamics/<class>/algorithms/<class>_<operation>.cpp`; the CI checks
  that every algorithm struct has its line.
- Python: `@cora.dynamics.register_algorithm(LinearSys.reach, "my_euler")`.
- Calling by name: every operation that takes an algorithm has the overload
  `(..., std::string_view name, const Options &options = {})`, which makes the algorithm through
  the registry (`call_by_name`); the CI checks that every such operation has it. Python's
  `run_with_kwargs` takes a name, an object of `cora.dynamics.alg` (the built-in structs, bound
  generically from their `fields()`) or one's own algorithm with its options.
- Listing: `cora.choices(LinearSys.reach, "alg")`, `cora::choices("LinearSys.reach", "alg")`, and
  `cora.help("LinearSys.reach", "alg")` / `cora::help(...)` print the same table.
- Files: `include/cora/global/registry.h`, `include/cora/global/help.h`,
  `include/cora/dynamics/dynamics/algorithms/register_algorithm.h`, `src/dynamics/<class>/algorithms/`.

**The documentation is generated in the build.**
- The texts of `help` and the docstrings of the Python bindings are the comments above the declarations in
  `include/`, never a second text. `scripts/gen_docs.cpp`, a small program of the standard library
  that reads the comment format the conventions enforce (no libclang, no Python), is built first and
  writes the records of `help` and the docstring constants into `<build>/generated/`; the library and the
  module compile them. Nothing generated for the C++ build is committed, so it cannot go stale, conflict
  between branches, or differ between a build with and one without torch.
- Files only the Python package needs (the `.pyi` stubs) are written by Python during the Python build.
- What stays committed is documentation meant to be read on GitHub: `docs/coverage/` and
  `docs/paper/generated/`, each with a `--check` in CI.
- Files: `scripts/gen_docs.cpp`, `scripts/cmake/docs.cmake`, `src/global/doc_index.h`,
  `src/global/help_text.cpp`; the reading of it is in CONTRIBUTING.md ("Hover and help").

**No measurable overhead.**
- The guard is one thread-local increment and decrement, and nothing with `CORACPP_CHECKS=OFF`.
  Its record is defined once, in `src/global/settings.cpp`: a second one in the Python module, whose
  symbols are hidden, would make the library check again and lose the name of the user's call. With
  a shared library (`CORACPP_SHARED`) the header therefore asks the library for it.
- A setting is a thread-local load.
- The registry is an array lookup.
- The algorithm structs are passed by reference.
- No allocation or virtual call was added inside the step loops.
- The ARCH benchmarks and the 5-dimensional example are timed before and after each framework
  change. The bound is 3%.

**The oracle client.** `lean::ask(op, operands)` (`oracle/request.h`) is the one place that writes
an oracle request and reads its response.
- `Wire` encodes every operand type (scalar, indices, `Tensor`, `Interval`, `Zonotope`, lists) and
  takes the request's dtype from the lean operands.
- `Reply::get<T>(key)` decodes a result; a certified answer is `Certified{value, proved}`.
- A method of `lean::Interval` or `lean::Zonotope` is one line of `ask`, so all ops share the
  encoders, and Python binds them with no logic of its own.
- The tests share one helper (`tests/global/oracle/oracle_testing.h`): seeded operands, the lean
  backend bit for bit against the oracle at `nearest`, and the same body on every other backend
  within the repository tolerance. CORA.cpp certifies no floating-point enclosures; CORALean does.
- What this backs: the lean backend is bit-exact against CORALean's `nearest` oracle (deliberately
  unsound rounding) on the tests' inputs. That pins the algorithm to CORALean's float definition; it
  does not make a result sound. Eigen and torch agree with lean within `tol`. A test skips when no
  oracle is configured, unless `CORACPP_REQUIRE_ORACLE` is set (CI), when it fails.
- Files: `include/cora/global/oracle/`, `src/global/oracle/`.

**Test suites.** Every ctest test has one label of its kind, from its folder or name (`CMakeLists.txt`,
`cora_test_label`; the ARCH-COMP instances in scripts/cmake/benchmarks.cmake): `unit`, `oracle`, `backend-eigen` and `backend-torch` (an oracle test's body on that
backend), `gradcheck` (`*_torch`), `python`, `example`, `benchmark` (nightly). CI runs each label as a step of its own.

**Pull requests.** CI has three tiers (`.github/workflows/`, CONTRIBUTING.md, "CI"): the affected tests on every push to a pull request, every test before a merge, the full matrix nightly.
Work happens on a branch, which reaches `main` through a reviewed pull request.
