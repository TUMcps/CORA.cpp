# Oracle requests

Operations that CORA.cpp has ported and CORALean has float definitions of, but that the oracle
(`oracle-unsound`, `ping`) does not serve yet. Each entry names the Lean definition, the request it
would take and the reply it would give, in the oracle's JSON style (experiments/oracle/README.md in
CORALean: matrices `{"rows","cols","data"}`, zonotopes `{"c","G","E"}`, polytopes `{"A","b","Ae","be"}`).
Once an op is served, its CORA.cpp test moves to `tests/global/oracle/` with `// ORACLE:` and the
entry is removed. The coverage rows of these operations are oracle debt until then (`coverage.py`).

CORALean's hybrid definitions are its own sound float algorithms (for example the cut of
`guardIntersectZonoGirardFloat` is a dual bound, not Girard's dichotomic search), so a bit-exact
test needs the op to follow CORA's steps, or a CORA.cpp test that compares by containment.

## Hybrid automata (PR "hybrid automata")

| op (proposed) | CORALean definition (file under `src/CORALean/HybridDynamics/Operations/`) | request fields | reply |
|---|---|---|---|
| `location.potInt` | `Location.potInt` (`LocationPotInt.lean`) | `guards` (polytopes), `targets`, `finalLoc`, `R` (zonotopes) | `hits`: `[[transition, set], ...]` (0-based) |
| `location.guardGroups` | `Location.guardGroups` (`GuardGroups.lean`: CORA's `aux_groupSets` and `aux_removeGaps`) | `hits`: `[[transition, set], ...]` | `groups`: per crossing `transition`, `sets`, `minInd`, `maxInd`, in CORA's order |
| `location.calcBasis` | `Location.calcBasisBox` (`CalcBasisBox.lean`), `Location.calcBasisPcaFloat` (`CalcBasisPcaFloat.lean`; `flow` has no float definition yet) | `n`, `enclose` (`"box"`, `"pca"`), for `pca` the sets `R` and the hyperplane `normal` of the guard | `B` (matrix per entry) |
| `location.checkFlow` | `Location.checkFlowFloat` (`CheckFlowFloat.lean`) | the location's `A`, `B`, `c`, `U`, the hyperplane `c`, `d`, `R` (zonotopes) | `keep`: indices of `R` |
| `location.guardIntersect_zonoGirard` | `Location.guardIntersectZonoGirardFloat` (`GuardIntersectZonoGirardFloat.lean`), its bound `Location.zonoGirardUpperFloat` (`ZonoGirardUpperFloat.lean`), the member with the defect interval of a non-orthogonal basis `Location.zonoGirardMemberFloat` (`ZonoGirardMemberFloat.lean`) | `Bs` (matrices), `R0`, `R` (zonotopes), `n` (normal), `gamma` | `zB` (zonotope bundle) |
| `location.guardIntersect` | `Location.guardIntersectFloat` (`GuardIntersectFloat.lean`, the `box` method) | the location's invariant, `guard` (polytopes), `R` | `I` (interval) or `null` |
| `transition.evaluate` | `Transition.jumpFloat` (`JumpFloat.lean`) | `W` (matrix), `w` (vector), `Rg` (zonotope) | `Z`; CORA.cpp tests it now through `zonotope.mtimes` and `zonotope.plus` (`test_lean_linear_reset_evaluate`) |
| `location.reach` | `Location.reachFloat` (`LocationReachFloat.lean`) | the location's `A`, `B`, `c`, `U`, `X0`, `tFinal`, `timeStep`, `taylorTerms`, `zonotopeOrder` | `timeInterval`: array of zonotopes, or `null` |
| `hybridAutomaton.reach` | `HybridAutomaton.reachFloat` (`ReachFloat.lean`) | the locations (as above, with `inv` and `trans`: `guard`, `W`, `w`, `target`), `startLoc`, `X0`, `K` (jumps), `tFinal`, the reach options | `sets`: `[[location, zonotope], ...]` or `null` |

`hybridAutomaton.reach` and `location.reach` of CORALean bound every stay by `tFinal` and the number
of jumps by `K`, where CORA stops a stay when the sets leave the invariant; the bit-exact test would
compare the time-interval sets of one stay.

## Resets, transitions and parallel hybrid automata (#622)

The oracle serves the reset algebra, the transitions and the merges of a parallel automaton in
CORA.cpp's order (`linearReset.*`, `nonlinearReset.*`, `parallelHybridAutomaton.*`;
`test_lean_parallel_hybrid_automaton`). Still open: the nonlinear reset of a set. CORA.cpp
evaluates it by the output set of a discrete-time system (`NonlinearSysDT::output_set`), which
CORALean's `NonlinearReset.evaluateFloat` would have to follow for a bit-exact comparison; the
test compares its values at points only (`global.expr`).

| op (proposed) | CORALean definition | request fields | reply |
|---|---|---|---|
| `nonlinearReset.evaluate` | `NonlinearResetEvaluateFloat.lean` | `f`, `n`, `m`, `X`, `U` (zonotopes) | `Z` (zonotope) |

## The terms c, D, k, E and F of a linear system

The canonical form and the output set with every term are bit for bit CORALean's (`linearSys.canonicalForm`,
`linearSys.isCanonicalForm`, `linearSys.outputSet`). Two steps have no counterpart yet, so the first
rests on an argument by hand and a verdict with the second is not certified:

| op (proposed) | what it is | request fields | reply |
|---|---|---|---|
| none, a theorem | a trajectory of x' = A x + B u + c + E w is one of x' = A x + [B E c] u' with u' in U x W x {1} (`priv_canonical_problem.cpp`; no number is rounded), as `IsTrajectory.canonical` is for B = I | | |
| `linearSys.outputSpecs` | the halfspaces of y = C x + D u + k + F v as those of C x, rounded outward for "verified" and inward for a counterexample (`priv_output_specs.cpp`) | the system, `U`, `V`, `P` (a polytope), `safe`, `outer` | `P` |

## Linear parametric systems (PR "platoon")

CORALean's float definitions of `LinParamSys` (`src/CORALean/ContDynamics/LinParamSys/Operations/`
and `Definitions/`) are its own sound algorithms, not CORA's steps: they enclose `e^{[A]t}` over
the interval matrix of the set with a Taylor order searched until it is admissible, by scaling
and squaring, and map window `k` from the first one (`[e^{[A] t_k}] H^R(τ_0)`) where CORA's `post`
maps the previous set by `eZ + eI`; their coefficients `r^i/i!` are bracketed (`taylorCoeffBounds`)
where CORA rounds to nearest. None is bit-exact with CORA once served; the two closest are marked.
A bit-exact test needs ops that follow `initReach`/`post` of CORA (the request in the last row).

| CORALean definition (file) | what it is | follows CORA? |
|---|---|---|
| `LinParamSys.reachFloat` (`ReachFloat.lean`), `reachFloatChecked` (`ReachFloatChecked.lean`) | the homogeneous windows over the horizon, `U = {0}` | own: windows from the first by `reachStepkFloat`, order by `reachOrderFloat` |
| `LinParamSys.reachFloatInput` (`ReachFloatInput.lean`) | the windows with `V = B U ⊕ c`, split at its center | own: `constPropagateFloat` and `particularSolutionFloat` instead of `Rinput` per step |
| `LinParamSys.timeIntervalFloat` (`TimeIntervalFloat.lean`) | `linComb(R, [e^{AΔt}] R) ⊕ [F] R` over the interval matrix | own (CORA: `enclose(R, M1 R + M2 R + Rtrans) + F R`, with a matrix zonotope) |
| `LinParamSys.timeIntervalZonoFloat` (`TimeIntervalZonoFloat.lean`) | the same with the exponential as a matrix zonotope (`expMatZonoEnclosure`, `matZonoCorrectionMatrix`) | closest to `initReach`: same structure, but `linComb` and its own `F` and series split |
| `LinParamSys.inputSolutionZonoFloat` (`InputSolutionZonoFloat.lean`), `inputTermZonoFloat` (`InputTermZonoFloat.lean`) | the input solution: orders 0 and 1 as matrix zonotopes, 2..η and `E r` over the interval matrix, "the four pieces stay four products, as in CORA's `priv_inputSolution`" | closest to `priv_inputSolution`: CORA keeps orders 1..intermediateTerms (all η for one generator) as matrix zonotopes and rounds the coefficients to nearest |
| `LinParamSys.inputSolutionFloat` (`InputSolutionFloat.lean`), `inputTaylorSumFloat`, `inputTaylorSumTailFloat` | the input solution over the interval matrix | own |
| `LinParamSys.constInputSolutionFloat`, `constPropagateFloat`, `particularSolutionFloat` | the constant and time-varying input across windows | own (CORA: `Rtrans`, `inputCorr` of `priv_inputTie`) |
| `LinParamSys.expIntervalFloat`, `expSquaringFloat`, `squaringsFloat`, `reachOrderFloat`, `IsOrderAdmissibleFloat` | `[e^{At}]` over a time range, its squarings and the admissible order | own (CORA: `expmOneParam`, `expmMixed`, `expmIndMixed` at a fixed order) |
| `LinParamSys.reachStepkFloat` (`ReachStepkFloat.lean`) | window `k`: `[e^{[A] t_k}]` times the first window | own (CORA's `post` maps the previous set) |
| `LinParamSys.discretizeEnclosureFloat` (`DiscretizeEnclosureFloat.lean`) | the sampled `LinParamSysDT` | no CORA counterpart in reach |

| op (proposed) | request fields | reply |
|---|---|---|
| `linParamSys.initReach` (CORA's steps, as CORA.cpp's `init_reach`) | `A` (matrix zonotope `{"C","G"}`), `B`, `c`, `type` (`"constParam"`/`"varParam"`), `R0`, `U` (zonotopes), `uTrans`, `timeStep`, `taylorTerms`, `intermediateTerms`, `zonotopeOrder`, `compTimePoint` | `ti`, `tp` (zonotopes) and the mappings `M1` (matrix zonotope), `M2`, `F` (interval matrices), `Rinput`, `Rtrans`, `inputCorr` |
| `linParamSys.post` | the mappings of `initReach`, `ti`, `tp`, `zonotopeOrder` | `ti`, `tp` |

The coverage rows `linParamSys`, `initReach` and `post` are oracle debt until then.

## Krylov subspaces (PR "port/krylov-sound")

CORALean's `Krylov` float definitions (MR !914) are served as `krylov.arnoldi`, `krylov.errorBound`,
`krylov.subspace` and `krylov.windows`, and the sound Krylov of CORA.cpp (`priv_krylov_float.cpp`,
`priv_krylov_subspace.cpp`) is tested against them, `test_lean_krylov`, on the pinned oracle
(`oracle-20261112-e3fba3c5b`, CORALean `main` with !914).

| op | tested | against |
|---|---|---|
| `krylov.arnoldi` | bit for bit | `arnoldiFloat`: `nu`, `V`, `H` (random, non-normal with entries 30 above the diagonal, a breakdown, a chain of 30 states, 180 passes on 6 states) |
| `krylov.errorBound` | bit for bit | `errorBoundFloat`, `orderOkFloat`: the residuals, `muA`, `muT`, `bound`, `ok` (the decay product at order 180, where CORA's `k!` is `Inf`) |
| `krylov.subspace` | bit for bit | `subspaceFloat`: order, `ok`, `bound`, `nu`, `V`, `H` |
| `krylov.windows` | time points to 1e-7, time intervals inside | `windowsFloat` is `reachFloat` of `y' = T y`: CORALean's `expm` is an interval series and its curvature bounds the Taylor remainder by a norm, so CORA.cpp's standard reach of `T` is not bit for bit |
| `krylov.lyapunovCertificate` | bit for bit | `lyapunovCertificateFloat` (MR !916): `ok`, `lower`, `upper`, `rate` of the weight `P` that CORA.cpp solves (`priv_lyapunov_solve`, Bartels-Stewart on the real Schur form, Cholesky factor of `P - aI`) on a random, a non-normal and a complex-eigenvalue matrix; also a weight that is not symmetric and one the equation fails for |
| `krylov.restartedBound` | bit for bit | `restartedErrorBoundFloat`, `restartedErrorOkFloat`: the bound of five windows of different lengths and local errors in the weight (`RestartedBound`, `priv_krylov_lyapunov.cpp`) |
| `krylov.windowBound` | bit for bit | `windowErrorBoundFloat`, `windowErrorOkFloat`, `carryMinFloat` (MR !921): `windowsOk`, `bound` and `carry` of the next window after the finished ones, from the stable fixtures (every `N` up to five finished windows; the Gershgorin carry below, between and above the bound, and `0`; a NaN is no lean value, so the one case where `carry_min` differs from CORA.cpp's old choice is untested) and from the windows `KrylovWindows` forms on RND02 (all 85) and RND04 (three of 111, in the weight of a fixture: its n = 1000 takes the oracle minutes per request; an overflown carry is passed as the largest float) (`RestartedBound::window_bound`, `carry_min`, `windows_ok`; the oracle takes the Gershgorin carry as given). Needs an oracle tag that includes !921 |

The sums run from the last term and no product is fused (`-ffp-contract=off`, the whole library), as
`sumUp` and `dotUp` do; `p` and `q` are ignored at `nearest`, where `sqrtUp` and `expUp` are the
machine's. `krylov.errorBound` and `krylov.subspace` reply `"ok"`, the order test, which is also the
protocol's success flag: a reply with `"ok": false` and no `"error"` is a result, and the client reads it
so. A request that renames the field (`accepted`) would be cleaner.

What is not formalized, and so oracle debt (the coverage rows stay below `oracle`):

| op (proposed) | CORA.cpp step | what it needs |
|---|---|---|
| `krylov.restart` | the window length of `KrylovWindows` (`priv_krylov_windows.cpp`): the longest window whose bound at its end meets `tol` | tuning, not checked: each window it plans is `step_verifyKrylovWindowFloat` (`linearSys.verifyKrylovPass` below) |

### The steps of `alg::Krylov` (CORA.cpp#641)

`linearSys.reachKrylovSound` serves `LinearSys.reachKrylovSoundFloat`, proven an enclosure at every
sound dtype (`reachKrylovSoundFloat_outer`), and `alg::Krylov` (`krylov.cpp`, `priv_krylov_track.cpp`,
`priv_krylov_sets.cpp`) runs every step of it at nearest. The request carries `A`, `B`, `C`, the
initial set and the input set, CORA.cpp's tuning (the plan `[[order, steps], ...]` of every vector's
windows: the center, the generators, the columns of `B`) and the Lyapunov weight `P`, `L`, `a` that
`KrylovWindows` tried, recorded by `priv_trace_krylov`; the oracle forms the windows, the brackets of
`nu C V`, the iterates of the ball of `e^{H dt}` with their carried error, the curvature, the input
boxes and the reduced sets. `test_lean_linear_sys_krylov_steps` compares every set at the end of a
step and over it, bit for bit: the shapes of the fixtures 12409-12412, a non-normal block whose
weight is in use, a zero generator and random systems with inputs and outputs. `C R0`, the set before
the first step, is not a step of the proven algorithm. Where CORA.cpp runs in the states `S^-1 x`
(`priv_krylov_scale`), the test sends the scaled system `S^-1 A S`, `S^-1 B`, `C S`, `S^-1 R0`, formed
from the exponents in the trace: no op changes, and that its outputs are those of the original is
`LinearSys.IsTrajectory.diagScaling`. The choice of `S` is tuning.

### The adaptive steps of `alg::ReachAvoidZonotope` (CORA.cpp#641)

`linearSys.reachAdaptiveSound` serves `LinearSys.reachAdaptiveSoundFloat`, proven an enclosure at
every sound dtype (`reachAdaptiveSoundFloat_outer`), and `verify` with `alg::ReachAvoidZonotope`
(`priv_reach_adaptive_sound.cpp`) runs it at nearest. `test_lean_linear_sys_reach_adaptive_sound`
compares every step, bit for bit: its cells, step size, budget, errors and both sets, on the fixtures
12700 to 12707, random systems and degenerate ones. The Lyapunov weight that is tried is CORA.cpp's
tuning. The search between the runs is CORALean's too, bit for bit
(`test_lean_linear_sys_verify_zonotope_search`): `linearSys.verifyZonotopeInitError` is the first
error bound, `verifyZonotopeRefine` the distances of a run's sets and the next bound,
`verifyZonotopeWitnesses` the candidates of a violation. `verifyZonotopeDistance` has the distances
one by one, with checked bounds of their linear programs. The verdict is sound for any choice.

### The sound steps of `alg::Standard` (CORA.cpp#641)

`linearSys.reachStandardSound` serves `LinearSys.reachStandardSoundFloat`, proven an enclosure at
every sound dtype. `alg::Standard` runs it at nearest (`priv_reach_standard_sound.cpp`, the row
`coracpp/linearSys/reach_standard_sound`) on every backend for one system and one zonotope in
float64 on the CPU without a gradient; elsewhere the repaired recurrence of CORA runs (the row
`priv_reach_standard`), which is not proven.
`test_lean_linear_sys_reach_standard_sound` compares the output sets over every step and at its end,
bit for bit, on random systems of orders 0 to 50 and degenerate ones. The sets of `reach` are those of
the state space before the output map, with the box as generators. The Lyapunov weight that is tried
is CORA.cpp's tuning. The member `curvature` is `"speed"` where the curvature of a step is bounded
from the derivative `A x + u` instead of `x` (`alg::Standard::curvature`, also of
`reachAdaptiveSound` and `verifyZonotopePass`); the tests run both.

### The proven hybrid reach (CORA.cpp#641)

`hybridAutomaton.reachSound` serves `HybridAutomaton.reachSoundFloat` (linear flows) and
`hybridAutomaton.reachSoundNonlinear` serves `ExprAutomaton.reachSoundFloat` (nonlinear flows), both
proven to hold every run up to `tFinal`. `HybridAutomaton::reach` runs them at nearest on every backend wherever the theorems cover the
problem (`priv_sound_reach.cpp`, the row `coracpp/hybridAutomaton/reach_sound`), and says so in
`HybridReachSet::proven`.
`test_lean_hybrid_automaton_reach_sound` compares every branch, its parent, the members of its sets
and both ends of its times, bit for bit.

- Who computes what: the theorem holds for any Lyapunov weight and any multipliers of the box
  `cert`. The weights of CORA.cpp are sent along. The oracle finds its own multipliers with rational
  arithmetic, so the end-to-end test boxes the cuts with `fm`; the bound of given multipliers is
  compared in `test_lean_con_zonotope_interval_cert`.
- Not covered, so other steps and other rows: linear flows with level sets or polynomial zonotopes,
  `LinParamSys`, instant transitions, resets with inputs, parallel automata, `time_point_swap` off. With `check_flow` the theorem covers the runs that stay for a positive
  time before each jump.
- NaN and infinity: a set with such an entry is `reach_set_explosion`, where the oracle returns it.

## Krylov support function verify (PR "verify/krylov-port", part of #45)

`alg::ReachAvoidKrylov` (the verify of the random benchmarks RND02, RND04-06) follows no CORA file of
v2026.1.0: the competition's copy of CORA has `reachSuppFuncsKrylov`, which is not in the release. Its
decision is CORALean's `LinearSys.verifyKrylovPassFloat`, served as `linearSys.verifyKrylovPass`; the
plan of each direction's windows (order, steps), the halving of the step and the stop when no finer
step can help or a pass would take too many steps are CORA.cpp's tuning and are not checked.

| op | test | compared |
|---|---|---|
| `linearSys.verifyKrylovPass` (`verifyKrylovWindowsFloat`, `verifyKrylovBoundsFloat`, `verifyKrylovPassFloat`) | `test_lean_linear_sys_verify_krylov` | bit for bit: the verdict of the last pass, every direction's windows (`order`, `nu`, `err`: the next start from the ball of `e^{H L}` with its error, the Gershgorin carry and the smaller weighted one) and its bounds on every step (the iterates of the ball of `e^{H dt}` with their carried error), on systems of two to twenty states: a safe set that holds and one that does not, an unsafe set, inputs, an output matrix, a non-normal matrix, restart windows, halved steps; the Lyapunov weight of `A'` is the one CORA.cpp tried |

The algorithm is tested by properties (`test_linear_sys_verify_krylov`: the verdicts of a system whose
support function is known in closed form, agreement with `alg::ReachAvoidSupportFunction`, sparse
against dense `A`). In the states `S^-1 x` (as in `alg::Krylov` above) the oracle gets the scaled
system and directions; there `LinearSys.inputReach_diagScaling` covers the input.

## Nonlinear systems, alg "lin" (PR "port/nln-lin")

CORALean's float definitions of `NonlinearSys` (`src/CORALean/ContDynamics/NonlinearSys/Operations/`)
take the dynamics as a float model (`FloatModel`, `FloatHessModel`: enclosures of `f`, its Jacobian
and its Hessian over intervals), which a JSON request cannot carry as an expression yet. Of the
steps CORA.cpp ports, only `linPointFloat` follows CORA step for step; the others are CORALean's own
sound variants. A bit-exact test needs a request format for the dynamics (an expression tree, as
CORA.cpp's `Expr`) and ops that follow `linReach`.

| CORALean definition (file) | what it is | follows CORA? |
|---|---|---|
| `NonlinearSys.FloatModel.linPointFloat` (`LinPointFloat.lean`) | the expansion point `c + f(c, u*) dt/2`, `u*` the center of `U` | yes, CORA's `linearize` (the flow at `c` is the midpoint of the model's enclosure there) |
| `NonlinearSys.FloatModel.linearizeFloat` (`LinearizeFloat.lean`) | `A`, `B` at the expansion point: the centers of the model's Jacobian enclosures | own (CORA: the symbolic Jacobian at the point) |
| `NonlinearSys.FloatHessModel.hessRemainder` (`HessRemainder.lean`) | `l_i = 1/2 dz' max\|H_i\| dz`, plus the first-order slack of the rounded `A`, `B` | close to `priv_abstrerr_lin` at tensorOrder 2; the slack term and the outward rounding are its own |
| `lagrangeRemainderFloat` (`LagrangeRemainderFloat.lean`) | `1/6 sum_j g_j (g' E_ij g)` with `g` the interval radius, the sixth as 11/64 | own (CORA, tensorOrder 3: the interval product `(dz' T_ij dz) dz_j` with `dz` the interval, not its radius, and a quadratic set `1/2 quadMap(Z, H)`) |
| `NonlinearSys.oneStepFloat` (`OneStepFloat.lean`) | one affine step with the input `V = f(z*) + B (U - u*) + L`: `LinearSys.reachFloatInput` for one step | own (CORA: `oneStep` of the linear system, then the error solution by `particularSolution_timeVarying`); CORA.cpp follows CORALean bit for bit with `linear_step = LinearStep::coralean` (`priv_float_step.cpp`, `alg::Linearization` and `alg::LinearizationAdaptive`); `linear_step = LinearStep::closed_form`, the default, takes CORALean's `oneStepClosedFormFloat` (`priv_closed_form_step.cpp`), bit for bit against `linearSys.oneStepClosedForm` as a linear step and, inside the nonlinear ops (`nonlinearSys.linReach`, `linReachAdaptivePass`, `reachAdaptive`) with `linearStep: "closedForm"`, by `test_lean_nonlinear_sys_lin_reach`, `test_lean_nonlinear_sys_adaptive_pass` and `test_lean_nonlinear_sys_reach_adaptive` |
| `NonlinearSys.FloatHessModel.linReachFloat` (`LinReachFloat.lean`) | one step: the region checked first, a single pass | own (CORA's `while perfIndCurr > 1` loop is `linReachLoopFloat`, `LinReachLoopFloat.lean`, `ErrorBound::loop`) |
| `NonlinearSys.FloatModel.reachFloat` (`ReachFloat.lean`) | the steps over the horizon | own, by the steps above |

| op (proposed) | request fields | reply |
|---|---|---|
| `nonlinearSys.linearize` | `f` (expression trees of `x`, `u`), `R`, `U` (zonotopes), `timeStep` | `x_star`, `u_star`, `f0`, `A`, `U` (zonotope), `u_const` |
| `nonlinearSys.abstrerr_lin` | `f`, `R` (zonotope, relative to `x_star`), `x_star`, `u_star`, `U`, `tensorOrder`, `errorOrder`, `intermediateOrder` | `trueError` (vector), `VerrorDyn` (zonotope) |
| `nonlinearSys.linReach` (CORA's steps, as CORA.cpp's `priv_lin_reach`) | `f`, `R`, `error`, `U`, `timeStep`, `taylorTerms`, the orders | `ti`, `tp` (zonotopes), `error` |
| `nonlinearSys.linReach`, `nonlinearSys.reach` as CORALean's `linReachFloat` (the region step, `ErrorBound::region`) and `linReachLoopFloat` (CORA's loop, `errorBound: "loop"`, with `abstrerr`) | `f`, `R`, `U`, `timeStep`, `taylorTerms`, `zonotopeOrder`, `linearStep`, `errorBound`, `abstrerr` | `timeInterval`, `timePoint` (and `abstrerr` of the loop): bit for bit by `test_lean_nonlinear_sys_lin_reach` (van der Pol, Robertson, `x' = x^2` where the region check fails and the loop succeeds, recorded steps of TORA, ACC, the TRAF22 car; the loop's error carried by `post` and by `reach`); the closed loop of TRAF22 at ten states has no test (the oracle's trees take an hour) |
| `nonlinearSys.linReachPoly` (CORALean's `linReachPolyLoopFloat`, `linReachPolyFloat`) | `f`, `R` (a polynomial zonotope with `id`), `U`, `timeStep`, `taylorTerms`, `zonotopeOrder`, `abstrerr`, `reduce`, `columnOrder: "first"` | `timeInterval`, `timePoint` (polynomial zonotopes with `id`), `abstrerr`: the step of a polynomial zonotope at `alg = lin` (the AINNCS plants, `priv_lin_reach_poly`), bit for bit by `test_lean_nonlinear_sys_lin_reach_poly` at the closed-form linear step, at tensor order 2 and 3 (`tensorOrder`, `errorOrder`, `intermediateOrder`); `post` reduces as `reduceCora` (`priv_poly_reduce_cora`); the merged columns in the order of their first occurrences (CORA's hash order is not reproduced) |
| `nonlinearSys.reach` | `f`, `R0`, `U`, `tFinal`, the options of `alg::Linearization` | `timeInterval`, `timePoint`: arrays of zonotopes |

## Nonlinear systems, alg "lin-adaptive" (PR "port/nln-adaptive")

CORA.cpp's `alg::LinearizationAdaptive` is CORA's lin-adaptive as CORALean repairs it
(`reachAdaptiveFloat`, CORALean !906). The oracle serves its ops from the pinned tag
`oracle-20261112-e3fba3c5b` on (`lean::NonlinearSys`, `include/cora/global/oracle/nonlinear_sys.h`);
an older oracle makes the tests skip them.

| op | test | agreement |
|---|---|---|
| `nonlinearSys.varphiTotalAdaptive`, `varphiEstAdaptive`, `optimalDeltatAdaptive` | `test_lean_nonlinear_sys_adaptive_tuning` | bit for bit |
| `zonotope.reduce` with method `adaptive` | `test_lean_nonlinear_sys_adaptive_tuning` | bit for bit |
| `nonlinearSys.abstrErrAdaptive` | `test_lean_nonlinear_sys_adaptive_pass` | bit for bit at the tensor orders 2 and 3 (order 3: CORA's quadMap of a zonotope, CORALean's `quadMapTriFiltered`, MR oracle/bitexact-4) |
| `nonlinearSys.ordersAdaptive` | `test_lean_nonlinear_sys_adaptive_pass` | exact |
| `nonlinearSys.linReachAdaptivePass` | `test_lean_nonlinear_sys_adaptive_pass` | bit for bit with `linear_step = coralean` and `closed_form`, at the tensor orders 2 and 3: `xs`, `A`, the sets (`Rmax`, the window, the end set), the true error, the error radius (`errorSolutionAdaptiveFloat`) and the zero generators; the closed form on van der Pol only (the oracle's takes 25 minutes on Robertson) |
| `linearSys.reach` with an input set (the linear step of `lin` and `lin-adaptive`) | `test_lean_linear_sys_float_step` | bit for bit: the window and the end set of one step, for random systems, orders 4 and 6, reductions to 1 and 10 generators per dimension, a Robertson-like and a van der Pol-like linearization |
| `zonotope.mtimesInterval` | `test_lean_linear_sys_float_step` | bit for bit |
| `linearSys.oneStepClosedForm` (CORA's `oneStep` in closed form, `LinearSys.oneStepClosedFormFloat`, CORALean !911, tight `[e^{A dt}]` !913, entrywise `W` at the order `eta_e + 8` !917) | `test_lean_linear_sys_closed_form_step` | bit for bit: the end set and the window of one step, for random systems of 3 states at the orders 2, 4, 10 and of 5 at order 4, the oracle's self-test system with and without input generators, a stiff system whose order is raised, one for which the oracle answers `null` (no order below `eta + 4096`), Jacobians of the Robertson reaction (stiff, with zeros) at four step sizes, a stiff two-state system that conserves x + y (fixtures 3090 to 3093), sparse generators, and matrices of norms from 0.01 to 40 (the halvings `s` of `[e^{A dt}]`); `halvingsFloat` is `none` only where the order search has already failed, so that case is not separate. Beyond a scale of about 100 the powers of `|A| dt` overflow and the oracle prints a number out of range, which the client refuses (oracle debt: print the infinity) |
| `nonlinearSys.reachAdaptive` | `test_lean_nonlinear_sys_reach_adaptive` | bit for bit with the default `closed_form`: the first two steps of van der Pol (times, tensor orders, the sets over them and at the end; the time exact, `ExactTime`); `linear_step = cora` (eigen) the steps to 1e-6 and the sets inside the oracle's |
| `nonlinearSys.linReachAdaptive` | `test_lean_nonlinear_sys_reach_adaptive` | bit for bit: the last step of the van der Pol run (`ratUp` of the exact time left) from CORA.cpp's state before it, the time sent exactly as `m*2^-1074` |

## Nonlinear systems, alg "poly-adaptive"

CORA.cpp's `alg::PolynomializationAdaptive` is CORA's poly-adaptive as CORALean repairs it
(`reachPolyAdaptiveFloat`, proven sound: `dynModelFloat_reachPolyAdaptiveFloat_outer`). The static
error holds the start point alone and the input's products are part of the dynamic error, as in
CORALean. `test_lean_nonlinear_sys_poly_adaptive` compares one pass, one step and whole runs
(`nonlinearSys.linReachPolyAdaptivePass`, `reachPolyAdaptive`) on systems with and without inputs:
the sets themselves bit for bit, up to the factors and zero independent generators that CORA.cpp
drops. `linReachPolyAdaptive` (one step with its tuning) has no client of its own; the runs cover
it.

The linear step on its own is `oracle` (CORA.cpp#602, `initReach_adaptive`):
`nonlinearSys.polyWindow` serves `polyWindowFloat` and `polyPointFloat` for given `A`, `V`, `X0`
and `Vs`. `test_lean_nonlinear_sys_poly_window` compares `priv_poly_window` and `priv_poly_point`
with it bit for bit (window, differences, end set) on stable, oscillating and three-state systems.
The oracle drops the factors that no generator reads, as CORA.cpp's reduction does.

### Done in CORALean !926: no box cap on the varying input

`polyWindowFloat` and `polyPointFloat` run `inputSolutionFloat` on `Ũ` itself, not on `Reduce Ũ 1` (the
cap of !918, which widened LALO20 W01's x4 by 2.5 % at t = 3 against CORA). CORA.cpp follows (`aux_cap`
is gone); the oracle tests of the poly-adaptive window and pass run against the oracle of !926 until the
pin is bumped to a tag that has it. Not taken in !926: the constant-offset split (summed series plus
`[G] ũ` as in `oneStepClosedFormFloat`), which matches CORA's step-1 time step exactly but moves W01's
final width only from 0.0582 to 0.0581. CORA's `Zdelta` of the second run of a step is the one of the first
run (the linearization point of the other step size; conservative in the step observed, not shown
unsound); CORALean recomputes it per pass.

## Zonotope order reductions (PR "zonotope/reduce-methods", #612)

`reduce_combastel` is certified once the oracle tag of the CORALean MR that adds `method:
"combastelCora"` to `zonotope.reduce` (`Zonotope.reduceCombastelCora`, `ReduceCombastelCora.lean`,
`nearest` only, with `p` the precision of the square root) is pinned: bit for bit by
`test_lean_zonotope_reduce_combastel` (the zero generators dropped, the shortest by the 2-norm boxed,
a tie to the first, the others in their order, the box summed from the last term). The sound
`method: "combastel"` (`Zonotope.reduceCombastel`) ranks by the squared length, keeps the zero
generators and the kept ones in sorted order, so it is not CORA.cpp's.

| op | Lean definition | request | reply |
|---|---|---|---|
| `zonotope.reduceMethC` | `Zonotope.reduceMethC` (`ReduceMethC.lean`: `step_methCResidual`, `step_methCReach`, `step_methCQ`) | `Z`, `order` | `Z`; not served, and CORALean's form (one `P` and a bound on the residual) is not CORA's steps: CORA.cpp normalizes by `W.pinv()`, filters the subsets by determinants and boxes in `P.pinv()`, so a float form in its order would take the pseudo-inverses and the chosen subset as inputs |
| `zonotope.volumeRatio` | `Zonotope.volumeRatio` (`Real/Operations/VolumeRatio.lean`, with `VolumeRatioGeOne`) | `Z`, `P`, `dims` | the ratio; CORALean has only the real definition (no float form), and CORA.cpp's ratio needs the volume of each projected polytope (vertex enumeration), which no float definition computes |

`reduce_idx`, `reduce_meth_a`, `reduce_meth_b`, `reduce_meth_e`, `reduce_meth_f`, `reduce_redistribute`,
`reduce_cluster`, `reduce_scott`, `reduce_valero`, `reduce_scale`, `reduce_scale_hausdorff`,
`reduce_min_sub`, `norm_maximizer` (the exact norm), `orth_vectors` and `volume_ratio` have no CORALean
definition; their tests are `property` (enclosure of sampled points, support functions, the bound on the
generators).

## Zonotope quadMap and the facets of vertex polytopes (PR "oracle/group-b-1")

`zonotope.quadMap` is served (`Zonotope.quadMap`), but it is not CORA's map: CORALean applies
`PolyZonotope.quadMap` to the zonotope seen as a polynomial zonotope, which returns `(n + m + 1)^2`
generators and the center as a generator (an enclosure, looser than CORA's `1 + m + m(m + 1)/2`
generators with the center kept). CORALean has CORA's structure only over the reals
(`Zonotope.quadMapTri`, `QuadMapTriOuter`); a float `quadMapTri` with its enclosure theorem is the
open work (more than a day), after which CORA.cpp's `quad_map` is tested bit for bit and the 13
instances that use it (`docs/coverage/benchmarks.md`) move to `oracle`. Until then `contSet/zonotope/quadMap`
stays `property`.

`polytope.constraints` of a vertex polytope (CORALean's `VPolytope.hPolytope`, qhull in CORA) has no
op; `test_lean_polytope_constraints` compares the halfspace form only, which is what the benchmarks
build.

## The rows of a factor polytope (PR "sets/conzono-on-polytope")

CORA.cpp's `ConZonotope` holds its constraints as a `Polytope` of the factors and builds it with
CORALean's `HPolytope` operations (`src/CORALean/ContSet/HPolytope/Float/Operations/`): `padLeft` and
`padRight` (CORA.cpp calls `lift` for both), `stackRows`, `selectCols`, `restrict` (`select_rows`), `rescaleCols` (with its scaling
step `scale_cols`), `halfScaledLeft` and `halfScaledRight`. The oracle serves none of them alone.
All but `rescaleCols` move or copy entries (zeros, halves of offsets), so a property test says as
much as a bit-exact one; the bits of `rescaleCols` are those of `conZonotope.rescale`, which
`test_lean_con_zonotope_rescale_split` compares. These are no CORA methods and have no coverage
rows; a `polytope.rescaleCols` op (`P`, `mid`, `rad` -> `P`) would make the last one direct.

## Polynomial zonotopes and alg "poly" (PR "nln-poly")

The pinned oracle (`oracle-20261112-e3fba3c5b`) serves no polynomial zonotope operation and no
`nonlinearSys.reach` with a polynomial zonotope. CORALean has float definitions of the operations
below (`src/CORALean/ContSet/PolyZonotope/Float/Operations/`). Their request is `{"op": ..., "S"
or "pZ": {"c", "G", "GI", "E", "id"}, ...}` with `E` the p x h exponent matrix and `id` the
identifiers, the reply a polynomial zonotope in the same style; a bit-exact test needs the order
of the generators to be CORA's or CORALean's, which CORA.cpp's constructor does not reproduce
(CORA merges equal exponents in the order of a hash, CORA.cpp in the order of first occurrence).
All rows are oracle debt until served; none is known to follow CORA step for step (read as far as
the headers: `reduce` compacts first, so the order bound counts distinct monomials, CORA's
counts columns; `zonotope` and `interval` of CORALean are not CORA's halving of the even
generators).

| op (proposed) | CORALean definition (file) | request fields | reply |
|---|---|---|---|
| `polyZonotope.plus` | `PolyZonotope.plus` (`Plus.lean`) | `pZ`, `S` (a polynomial zonotope) | `pZ` |
| `polyZonotope.exactPlus` | `PolyZonotope.exactPlus` (`ExactPlus.lean`, same identifiers) | `pZ`, `S` | `pZ` |
| `polyZonotope.mtimes` | `PolyZonotope.mtimes` (`Mtimes.lean`) | `M` (matrix), `pZ` | `pZ` |
| `polyZonotope.quadMap` | served: `PolyZonotope.quadMapCora` (`QuadMapCora.lean`, CORA.cpp's order; `test_lean_poly_zonotope` bit for bit) | `P`, `Q` (matrices) | `P` |
| `polyZonotope.enclose` | `PolyZonotope.convHull` (`ConvHull.lean`) | `pZ`, `S` | `pZ` |
| `polyZonotope.cartProd` | `PolyZonotope.cartProd` (`CartProd.lean`) | `pZ`, `S` | `pZ` |
| `polyZonotope.reduce` | `PolyZonotope.reduce` (`Reduce.lean`) | `pZ`, `order` | `pZ` |
| `polyZonotope.project` | `PolyZonotope.project` (`Project.lean`) | `pZ`, `dims` | `pZ` |
| `polyZonotope.zonotope`, `polyZonotope.interval` | `Conversion/Float/Operations` | `pZ` | zonotope, interval |
| `nonlinearSys.reachPoly` | `NonlinearSys.FloatHessModel.linReachFloat` at `poly` (`LinReachFloat.lean`), `abstrErrPolyFloat` | the system (`f`, `n`, `m`), `X0` (a polynomial zonotope), `U`, `tFinal`, `timeStep`, `taylorTerms`, the orders | `timeInterval`, `timePoint` (polynomial zonotopes); CORALean's `poly` is its own variant (second-order Lagrange form), so a bit-exact test would need an op that follows `priv_poly_reach` |

### Served in CORALean !936: the operations of CORA's polyZonotope

The ops `polyZonotope.constructor`, `plus` (`Q`, `Z`, `I` or `v`), `mtimes`, `zonotope`, `interval`,
`reduce` (`girard`), `enclose`, `dim`, and `zonotope.polyZonotope`, `interval.polyZonotope` follow CORA's
algorithm, and so do `center`, `cartProd` (a zonotope `Z`), `exactPlus` (the sorted union of the
identifiers, then the constructor) and `isIntersecting` (a polytope `S` and `tol`, CORA's `'approx'`
interval test; batch "polyTaylm"), `splitDepFactor` (`factor`, an identifier) and `splitLongestGen`
(CORA.cpp's columns of `getSubset`, the constant ones into the center, then the constructor; replies
`P1`, `P2`). `quadMap` is not served: CORALean's float `quadMap` (all `(h + 1)^2` products, the
independent part absorbed) is not CORA's steps, so it stays debt. Their request is `{"c", "G", "GI",
"Exp", "E", "id"}` (`Exp` the p x h exponent matrix). They are tested bit for bit by
`test_lean_poly_zonotope` (random sets with repeated and zero columns, and the sets of the ACC
network). Equal exponent columns are ordered as CORA's `removeRedundantExponents` does (the hash of
`RandStream('mt19937ar', 'Seed', 0)`, which `std::mt19937` reproduces), a sum of three or more equal
columns is added from the last column to the first, as CORALean's `compactGens`. Open:

| op | what stays oracle debt |
|---|---|
| `polyZonotope.enclose` | unequal numbers of independent generators (CORA's `Gadd` is not halved, CORALean's layout is `Zonotope.linComb`'s); other identifiers with a constant dependent generator (the oracle refuses) |
| `polyZonotope.zonotope`, `interval`, `reduce` | a constant (all-zero exponent) column: CORA halves it, CORALean and CORA.cpp move it whole into the center |

## Level sets and Taylor models (PR "nln-levelset-a")

**Taylor models, served (bit-exactness batches "polyTaylm" and "taylm-elementary"):** the ops
`taylm.plus`, `minus` (a model `Q` or a number `s`), `uminus`, `uplus`, `times` (a model `Q` at the
order `maxOrder` of the request, or a number `s`), `power` (`k`) and `interval` follow CORA.cpp's
`Taylm` (`Taylm.plusMerged`, `timesMerged`, `scale`, `powBinary`, `boundsMono` in
`Taylm/Float/Operations/`): the terms sorted by their exponents with equal monomials merged, as its
map keeps them; the cross terms, then the term pairs; CORA's monomial ranges. A model is `{"vars",
"maxOrder", "terms": [{"c", "e"}], "rem"}`, the reply adds the error interval `Ierr` (zero at
nearest). `test_lean_taylm` compares every term and the remainder bit for bit. CORA.cpp truncates a
product at the first model's order and CORA at the larger one; the op takes the order, so it serves
both. The wire form has no -0, so the test's cases have none.

Since `oracle-20261215-1d7e33029` (CORALean !994) the oracle also serves `taylm.sin`, `cos`, `tan`, `exp`, `log`,
`asin`, `acos`, `atan`, `sinh`, `cosh`, `tanh`, `rdivide`, `mrdivide` (`T / Q`, `T / s`, `s / Q`)
and `affine` at `nearest` only, and `sum`, `prod`, `trace` and `det` at all dtypes, each in CORA.cpp's
order (`Taylm.elemLagrange`, `rdivideLagrange`, `sumMerged`, `prodMerged`, `traceMerged`,
`detMerged`, `affine`); a model outside a function's domain is refused as CORA.cpp refuses it.
`test_lean_taylm_functions` compares every term and the remainder bit for bit, the refused cases
included; the property tests of the enclosure stay.

Since `oracle-20261215-d56273a2a` (CORALean !995) it also serves `taylm.sqrt` at `nearest` only (`Taylm.step_sqrtCoef`,
CORA.cpp's `aux_sqrt`: `C(1/2, k) sqrt(x) / x^k` with `x^k` a running product; the domain check is
`h0 > 0`); `test_lean_taylm_functions` compares it with the other functions, the refused model included.

**Taylor models, oracle debt (#46):** these rows stay `property` (sampled enclosure), and what
CORALean needs for each is:

| op (proposed) | CORALean definition | request fields | reply | why not served |
|---|---|---|---|---|
| `taylm.reexpand` | served by oracle batch 15, not used by a test | | | not bit for bit: CORA.cpp forms `((c C(e,j)) m^(e-j)) r^j` with `std::pow`, `Taylm.binomCoef` forms `c ((C m^(e-j)) r^j)` with its own powers (the last bit of a coefficient) |
| `taylm.interval` with `method` | served by oracle batch 15 | | | `int` bit for bit. `bernstein` (30 of 60 random models bit for bit, else up to 4e-15: binomial ratios per coefficient against one linear map per variable), `bnb` (28 of 60, up to 7e-15: another stopping width and order of the boxes), `bnbAdv` (11 of 60, up to 1.1: CORALean's `eps` is relative and its lower bound looser; both held every sampled value). `linQuad` has no definition in the oracle |

CORALean has float definitions of the level-set queries; the oracle serves none of them, so the
coverage rows of `contSet/levelSet` are oracle debt. CORALean has no float `tightenDomain` (only the
`linear` contractor, real layer), and none of its level-set definitions evaluates an `Expr`: the
request carries the constraint as the oracle's expression tree (`{"op":..,"args":..}`, `{"x":i}`,
`{"const":text}`).

| op (proposed) | CORALean definition | request fields | reply |
|---|---|---|---|
| `levelSet.contains` | `LevelSet.containsPoint` (`LevelSet/Float/Operations/ContainsPoint.lean`) | `f` (expression trees), `ops`, `points`, `tol` | `res` |
| `levelSet.isIntersecting` | `LevelSet.isIntersecting_uniform`, `_cell` (`LevelSet/Float/Operations/IsIntersecting*.lean`) | `f`, `ops`, `I` (interval), `tol` | `res` |
| `levelSet.complement` | `LevelSet.not` (`LevelSet/Real/Operations/Not.lean`, no float layer) | `f`, `op` | `f` (the negated tree), `op` |
| `levelSet.splitEquality`, `levelSet.lift` | `LevelSet.splitEquality`, `LevelSet.lift_` (real layer, route b) | `f`, `ops`, `N`, `dims` | the two level sets, or the lifted one |

## Differential-algebraic systems (PR "port/nln-dae")

The pinned oracle (`oracle-20261112-e3fba3c5b`) serves no `nonlinDASys` op. CORALean's float
definitions (`src/CORALean/ContDynamics/NonlinDASys/Operations/`) take the equations as a
`FloatModel` (interval extensions of `f`, `g` and slope enclosures of the Jacobian blocks), which a
request carries as expression trees of `x`, `y` and `u` (CORA.cpp's `Expr::to_json` with a third
tag `{"y":k}`). Two of them are CORA's loops step for step; `reach` has no float definition that
follows CORA's `initReach`.

| CORALean definition (file) | what it is | follows CORA? |
|---|---|---|
| `NonlinDASys.FloatModel.consistentInitialStateFloat` (`ConsistentInitialStateFloat.lean`), `newtonTestFloat` | Newton's loop on `g` in `y`: `l` and `F` the centers of the model's enclosures, `delta_y` from an approximate inverse, the test `\|delta_y\|_2 < tol`; the end point is certified by Krawczyk's test and `none` otherwise | yes, `consistentInitialState.m`, plus a certificate (CORA returns the point unchecked); `F \ (-l)` is an approximate inverse product |
| `NonlinDASys.FloatModel.steadyStateFloat` (`SteadyStateFloat.lean`) | the same loop on the stacked state `(x, y)` with `M = [A C; D F]` | yes, `steadyState.m`, with the same certificate |
| `NonlinDASys.OutputFloatModel.outputSetLinearFloat` (`OutputSetLinearFloat.lean`) | the output set for a linear output | CORA.cpp ports no `outputSet` (the default output is the state) |
| `NonlinDASys.reachFloat` (`ReachFloat.lean`) | the reduced ordinary system `x' = f(x, h(x, u), u)` run as `NonlinearSys.reachFloat`, `y` eliminated by a supplied `ReducedModel` | own: no `initReach`, no linearization of `g` |
| `NonlinDASys.linReach`, `linError`, `initReach` (real layer, `Operations/`) | CORA's step with the sign and the coupling of the error corrected; the split decision an argument | CORA.cpp's steps of `reach` are `NonlinDASys.reachLoopFloat` (below) |

| op (proposed) | request fields | reply |
|---|---|---|
| `nonlinDASys.consistentInitialState` | `f`, `g` (expression trees of `x`, `y`, `u`), `x0`, `y0`, `u0` (vectors), `tol` | `y` (vector) or `null` |
| `nonlinDASys.steadyState` | `f`, `g`, `x0`, `y0`, `u0`, `tol` | `x`, `y` (vectors) or `null` |

The coverage rows `consistentInitialState` and `steadyState` are oracle debt until then; `initReach`,
`linReach` and `post` are the steps of `reach` (below).

### The steps of a differential-algebraic system

`nonlinDASys.reach` serves `NonlinDASys.reachLoopFloat`, the steps of `priv_dae_step` at nearest:
`x' = f - M g` with `y` about its linearization, bounded by Krawczyk's operator, as an input of the
step of the ordinary system. The request carries the trees of `f` and `g` over `(x, y)` and `u`, the
start set and relation, the input set, and the points and matrices of every step (plain doubles
that CORA.cpp proposes). `test_lean_nonlin_das_sys_reach` agrees bit for bit on the lean backend:
the sets over and at the end of every step, the algebraic variables, their boxes and both bounds.

## Level set guards (PR "nln-levelset-c")

CORALean states the unsolvable-case enclosure of a level set and a polynomial zonotope as a real
definition with its subset theorem (`LevelSet/Real/Operations/GuardIntersectUnsolvable.lean`,
`Theorems/GuardIntersectUnsolvableSubset.lean`; the counterexample file shows that the printed sign of
`v(x)` in eq. (11) is wrong and CORA's `-` is right); there is no float layer and no PCA reduction on the float layer
(`ReducePCA*` is a cost model on the real layer). CORA.cpp follows CORA's arithmetic (doubles,
nearest), so these ops are oracle debt; the requests that would close it:

| op (proposed) | CORALean definition | request fields | reply |
|---|---|---|---|
| `levelSet.intersectPolyZonotope` | `LevelSet.guardIntersectUnsolvable` (real) needs a float layer | `f` (expression tree), `pZ` (interval as a polynomial zonotope) | `pZ` |
| `zonotope.reducePCA` | `Zonotope.pcaBasis` (`PCABasis.lean`, real) | `Z` | `Z` |

`LevelSet::intersect` and `LevelSet::tighten_domain` are `oracle` (CORA.cpp#641): they are
`levelSet.intersectSound` (`LevelSet.intersectSoundFloat`) and `levelSet.tightenDomain`
(`LevelSet.tightenDomainFloat`), compared bit for bit on trees of `+ - * /`, negation, integer
powers, `sqrt`, `exp`, `log`, `sin`, `cos`, `tan` and `atan`. Other functions have no tree in
CORALean and no certificate. `conZonotope.rescaleIter`, `zonotope.containsWitness` and
`polytope.isIntersecting` with a bundle (the guard test of a location) are compared too.
`Expr::enclose` is bit for bit the interval extension of these trees (`DynExpr.encloseFloat`) on
all their operations (`test_expr_range_property`, `test_lean_expr_elementary`).

## Neural networks and neural network controlled systems (PR "port/ainncs-a")

The pinned oracle (`oracle-20261112-e3fba3c5b`) serves no `neuralNetwork` or `neurNetContrSys` op.
CORALean's definitions are generic over the set representation (`NeuralNetwork.enclose`, no scalar
named; the float layers instantiate it in `Examples/RunnableFloat.lean`) or over the plant
(`NeurNetContrSys.reachWith`, the plant's reach an argument); only the linear plant has a float
definition (`augmentFloat`, `reachFloat`). CORA.cpp's network enclosure is CORA's "singh" order 1
(`NeuralNetwork::evaluate`, `evaluate_with_input`), whose per-layer enclosure is the interval
rule of CORALean's float layers; the nonlinear plants of the AINNCS instances have no CORALean
reach beyond the hypothesis of `reachWith`.

| CORALean definition (file) | what it is | follows CORA? |
|---|---|---|
| `NeuralNetwork.enclose` (`NN/Operations/Enclose.lean`), float layers (`Examples/RunnableFloat.lean`) | the image of a set through the layers, each activation by its interval rule | CORA's `evaluate_` with `poly_method` "singh"; the zonotope layer rule is CORA's line and radius, the rounding is directed |
| `NeurNetContrSys.augmentFloat` (`NeurNetContrSys/Operations/AugmentFloat.lean`) | the augmented matrices `[A B_nn; 0 0]`, `[B_ext; 0]`, `[c; 0]` of a linear plant | yes, `aux_augmentLinear` |
| `NeurNetContrSys.reachFloat` (`Operations/ReachFloat.lean`) | CORA's loop at a linear plant: per period the network enclosure, the augmented system reached from `X x U` | CORA's loop; `reachFloat_outer` states the enclosure |

| op (proposed) | request fields | reply |
|---|---|---|
| `neuralNetwork.enclose` | `layers` (`W`, `b`, `activation` per layer), `Z` (a zonotope) | `Z` (the enclosure of the outputs) |
| `neuralNetwork.encloseWithInput` | `layers`, `Z` | `Z` of dimension in + out (the pairs) |
| `neurNetContrSys.augment` | `A`, `B`, `c`, `m` (outputs of the network) | `A_aug`, `B_aug`, `c_aug` |
| `neurNetContrSys.reach` | `A`, `B`, `c`, `layers`, `dt`, `Z0`, `U`, `tFinal`, reach options | `timeInterval`, `timePoint` (zonotopes) |

`NeuralNetwork::evaluate`, `evaluate_with_input`, `NeurNetContrSys::reach` and `simulate` are
oracle debt until then; their tests are `property` (the sets hold every simulated run).

### Piece B (PR "port/ainncs-b")

| CORALean definition (file under `src/CORALean/NN/Layers/`) | what CORA.cpp ports | request (proposed op `neuralNetwork.polyRelaxation`) |
|---|---|---|
| `sigmoidPolyRelaxation`, `tanhPolyRelaxation` (`Operations/SigmoidPolyRelaxation.lean`, `Operations/TanhPolyRelaxation.lean`; `Theorems/*PolyRelaxationEncloses.lean`), `leakyReluRelaxation` (ReLU) | `poly_method` "regression" of order 1 in `NeuralNetwork::evaluate`: the line `m x + t` of the 20-point least squares (CORA's `leastSquarePolyFunc`) and its exact error radius; CORALean takes the fit as data and certifies the error | `activation`, `l`, `u`, `coeffs` (`[m, t]`, the fit as CORA.cpp computes it); reply `error`, a certified bound: the test is containment (CORA.cpp's exact radius at most the oracle's), as the fit is not CORALean's |

`NeuralNetwork::sensitivity` (CORA's `calcSensitivity`) is served since oracle-20261124-0322eafde
(`neuralNetwork.sensitivity`, `IntervalChain.sensitivity`; `test_lean_nn_forms`).
`NeurNetContrSys::verify` is `oracle` (CORA.cpp#602): `neurNetContrSys.verify`
(`NeurNetContrSys.verifyFloat`, nearest only) decides as verify.cpp does on one thread (the first
violating run, its confirmation, the whole set, the split tree depth first with CORA's `splitR0`
cut by sensitivity or by the widest dimension). Its inputs are the verdicts of the parts that
other rows certify: each reach's verdict (`priv_trace_verify` records them), each simulated
point's check and the network's sensitivity per box. `test_lean_nncs_verify` compares the verdict,
the counts and every piece's box bit for bit. The VCAS loop of the benchmark program (the discrete
plant step, the advisory and the acceleration rule, composed of `NeuralNetwork::evaluate` and
`PolyZonotope` affine maps) is CORALean's `SwitchedNetLoop.reachPolyFloat`, bit for bit
(`neurNetContrSys.reachSwitched`, `test_lean_nncs_vcas`). The closed loop on polynomial
zonotopes is `neurNetContrSys.reachPoly` (`test_lean_nncs_reach_poly`,
`test_lean_nncs_reach_poly_airplane`).

### AINNCS hard instances (PR "ainncs/hard")

The splitting rule `VerifySplit::Rule::widest` of `NeurNetContrSys::verify` (cut the dimension of the
largest radius relative to the initial set's; CORA.cpp only, CORA's `splitR0` cuts by radius times
sensitivity) and the Docking constraint from inside by a polytope (`|s| >= (sx + sy) / sqrt 2`, the
disk by an inscribed regular polygon) have no CORALean counterpart: they are oracle debt with the
splitting of `verify` above. CORALean needs `NeurNetContrSys.verify` with a split rule, and an
`IsInside` lemma for the inscribed polygon and the Cauchy-Schwarz bound of `|s|`.

## Rows the oracle serves that stay `property` or `untested` (Group A, batch 1)

`zonotope.project`, the generic `interval` and `isIntersecting` entries are now `oracle`
(`test_lean_zonotope_project`, `test_lean_cont_set`), and `zonotope/quadMap` is `oracle` against
`zonotope.quadMapTri` (MR !921; `test_lean_zonotope_quad_map`: random zonotopes and the recorded calls of
TRAF22 and ROBE25_1; the lean backend's matmul and sums already follow its evaluation order, the
`nonzeroFilter` and the interval enclosure of a single nonzero output are CORA.cpp's own). It needs
an oracle tag that includes !921. `zonotope/isIntersecting_` is `oracle` in its `'approx'` mode
against `zonotope.isIntersectingApprox` (the intervals, the one of `S` widened by `tol`;
`test_lean_zonotope_measures`); the `'exact'` mode is a linear program and stays untested against
the oracle. The other float rows the benchmarks run were read against the pinned oracle's op and
kept out of `oracle`; each stays until the named change.

| row | op | why it is not bit-exact | what would close it |
|---|---|---|---|
| `zonotope/polytope` | `zonotope.polytope` (`Zonotope.hPolytopeFacets`) | the same facets, in the reverse order of `nchoosek`; sorted, the rows still differ in the last bits on random zonotopes (tested for 2 to 4 dimensions): CORA.cpp projects each cross product onto the orthogonal complement of its generators (`priv_zonotope_facet_normals`, kept for the gradient), CORALean normalizes the cross product itself | an oracle variant, or CORA.cpp dropping the projection (it costs the torch gradient) |
| `zonotope/vertices_` | `zonotope.vertices` | CORA's `aux_vertices2Dfast` walks `V(:,i+1) = V(:,i) + 2 g_i` and shifts by the box, CORALean's `Zonotope.polygon` evaluates each corner as `c - sum g + 2 sum_{j<k} g`: another evaluation order, and for more than two dimensions `2^h` corners instead of the hull | `Zonotope.polygon` as a cumulative walk |
| `conZonotope/supportFunc_`, `zonoBundle/supportFunc_` | `conZonotope.supportFunc`, `zonoBundle.supportFunc` | an upper bound from a checked dual certificate, CORA's value is the optimum of the linear program | none |
| `conZonotope/isFullDim`, `conZonotope/rescale` | `conZonotope.isFullDim` | certified one way; `ConZonotope.rescale` takes the ranges of the factors as arguments, CORA finds them by linear programs or Gauss-Jordan | an op `conZonotope.rescale` with the ranges, to test the scaling alone |
| `polytope/constraints`, `polytope/polytope` | none | `VPolytope.hPolytope` encloses the vertices along given directions `Aq`; CORA computes the facets of the hull | a facet enumeration in CORALean |
| `linearSys/reach` | `linearSys.reach` | CORALean's step is the interval-matrix one (`reachFloat`), tested by tolerance in `test_lean_linear_sys_steps_agreement` | the closed-form step |
| `contSet/interval/polyZonotope`, `contSet/zonotope/polyZonotope`, `polyZonotope/*` | none | the oracle has no polynomial zonotope codec until the poly-adaptive branch merges; then the generator order of the constructor (see above) decides | the ops of the section above |

## Support-function verify (PRs "oracle/verify-1" to "oracle/verify-4", CORALean MRs !948 to !950 and "oracle/verify-4")

`linearSys/verify` is `oracle`: every instance of the support-function algorithm (CBC, CBF, HEAT01/02,
ISS) runs CORALean's sound `LinearSys.verifySupportFuncFloat`, bit-exact on the lean backend at
`nearest` (`test_lean_linear_sys_verify_support`). The oracle serves its parts and the whole run:
`linearSys.verifyCorrection` (F and G, `test_lean_linear_sys_verify_correction`), `linearSys.expBall`
(`e^{AΔt}` and its balanced radius), `linearSys.energyGrowth` (the energy weight of a second-order
system and its growth factor) and `linearSys.verifySupportFunc` (the verdict, the passes, the last
step and the falsifying time; with an input `B`, `uc`, `GU`: the constant input's solution, the outer
support of the varying input and its inner support for falsification). Since
`oracle-20261223-b2e241b6b` that op runs `LinearSys.verifySupportReducedFloat`: the same on the states
that the halfspaces see (`LinearSys.outputStates`). Departures from CORA, for
soundness: the step's horizon also shrinks with an input set, and no unverified time is dropped.
Every system runs it first. Off the lean backend, and only beyond `mu tFinal = 1`, the step size is
moved by a rounding error so that a step ends at the horizon: CORALean's pass is proven for any step
size (`verifySupportPassFloat_sound`), its run has no such choice.

CORA.cpp departs from that algorithm in answering "not verified" where an overflow or the step size ends
the run (`docs/cora-differences.md`). At `nearest` the oracle takes a partial sum that is `-Inf` for
verified and one that is `Inf` for falsified: with `A = 0`, `C = [1 1 1 1]` and `y <= 0` it verifies
`x0 = [1.6e308; 1.7e308; -1.5e308; -1.5e308]`, whose output is `3e307`. The outward rounding of
`binary64` gives the right verdict. The test expects this difference (`aux_overflow`).

## Taylor matrices (PR "oracle/taylor-matrices", CORALean MR !938; PR "oracle/bitexact-3", CORALean MR !944)

`linearSys/taylorMatrices` is `oracle`. The default path, which the benchmarks run, is bit-exact:
`LinearSys::correction_matrix_state`, `correction_matrix_input` and `expm_remainder` are CORALean's
`LinearSys.taylorMatricesFloat` (the oracle's `WCora`, `FCora`, `GCora`). That is CORA's algorithm at
`taylorTerms`, with `e^{|A| dt}` of the remainder enclosed by scaling and squaring where CORA uses
`expm`, and CORA's correction coefficient bounded from below (`corrCoeffLowTight`, CORALean MR for
`oracle/bitexact-3b`), so `F` and `G` agree with MATLAB CORA to 1e-13. Not bit-exact, and CORA's `expm` path instead: a batch, a gradient, no halving count below 128,
and matrices that overflow (each commented in `priv_taylor_corrections`). `CORACPP_TAYLOR=entrywise`
takes the entrywise matrices at the admissible order `eta_e` (`order`, `W`, `FEntrywise`,
`GEntrywise`), also bit-exact, but not the default: TSPS25 aborts with it, and DTN01 to DTN03 and
CVDP23 take 1.3x as long.

## Float rows batch (PR "oracle/float-rows")

Moved to `oracle` against the pinned oracle: `zonotope/zonoBundle`, `interval/zonoBundle`,
`zonotope/matZonotope` (`test_lean_conversions`: the conversion of the oracle from the same operand,
centre, generators and bounds equal bit for bit), `linearSys/outputSet` (`C R`, the oracle's with no
input), and, by the runs that already compare bit for bit, `location/reach`, `contDynamics/reach`
(the windows of `NonlinearSys::reach`) and `nonlinearSys/linearize`.
CORALean has no wire format for a constructor (`experiments/oracle/README.md`, "Float rows not
served"). A constructor row is `oracle` only if a run hands the oracle every field the constructor
stores: `specification` (type and set, `test_lean_specification_check`) and `nonlinearSys` (n, m, f,
`test_lean_nonlinear_sys_lin_reach`). The rows `linearSys` (c, D, k, E, F are never read),
`hybridAutomaton` and `location` (the names are never read), `transition` and `linearReset` (the
input matrix of the reset is never read) stay `ported`.

The oracle serves these, but CORA.cpp computes another set from the same operand, so the rows stay
`ported` or `property`:

| row | op | difference |
|---|---|---|
| `zonotope/and_` | `zonotope.and` | CORA.cpp's `intersect(Z2, "averaging")` (CORA's `priv_andAveraging`) differs from the oracle's on random zonotopes in the centre and the generators; an op that follows `priv_andAveraging` would close it |
| `polytope/conZonotope`, `polytope/zonoBundle` | `polytope.conZonotope`, `polytope.zonoBundle` | the oracle's conversions of a vertex polytope give a bundle of one member and a constrained zonotope with one constraint row (5 vertices: G 2x5, A 1x5); CORA.cpp's give one zonotope per facet row (5 members) and Scott et al.'s construction (G 2x7, A 5x7) |

`emptySet/polytope`, `fullspace/polytope`, `interval/project` and `interval/vertices_` have bit-exact
oracle tests (`test_lean_conversions`, `test_lean_interval_project_vertices`), but are `untested` rows
(no Python test), and the coverage checker raises a row to `oracle` only from `ported`.

## Neural networks, polynomials of order k (PR "nn/order-k", CORA.cpp#112)

The powers of a neuron and the layer of order k are served (`polyZonotope.evalPowers`, the layer
`poly` of `nnLayer.evaluatePolyZonotope`, PR "oracle/order-k") and tested bit for bit by
`test_lean_nn_order_k`, so `evaluatePolyZonotopeNeuron` is `oracle`. The errors of the fits of relu,
sigmoid and tanh are served too (`nnLayer.polyError`, `polyErrorFit`, sound for any fit in outward arithmetic; CORA.cpp evaluates it at
nearest). Still not
formalized, so still oracle debt: the errors of the other activations' fits (`minMaxDiffOrder`), which
the oracle takes as data from CORA.cpp (row `nnActivationLayer`, `property`); `reducePolyZono` (the reduction at `num_generators`, with the
shift `g / 2` of an all-even generator); CORA's `refine` (CORALean has `Schedule.refineLayer`) and
`getRefinableLayers`.

## Activation layers at order 1 (PR "oracle/bitexact-1")

`nnLeakyReLULayer`, `nnSShapeLayer`, `nnSigmoidLayer`, `nnTanhLayer` and `computeApproxPoly` are
`oracle` by `test_lean_nn_evaluate`, which runs the order-1 lines of `evaluate.cpp`, the path of every
AINNCS instance (`docs/coverage/benchmarks.json`: none executes `priv_activation_poly.cpp`). CORA's ReLU is
`nnLeakyReLULayer` at alpha 0, whose `computeApproxPoly` is the ReLU's line (also checked against the
oracle's `leakyRelu` at alpha 0); sigmoid and tanh are `nnSShapeLayer`'s (`getDerBounds` is the
bracket's derivative bracket, `computeApproxPolyCustom` Singh's line); `computeApproxPoly` at order 1
is the regression line through 20 points. The output rows of `evaluate_with_input` (the closed loop's
call) are checked against the oracle's set too. The order-k path stays as above.

## Matrix sets (PR "oracle/matrixsets", CORALean branch "oracle/matrixsets")

| row | op | status |
|---|---|---|
| `matZonotope/reduce` | `matZonotope.reduce` (`Zonotope.reduceMat`) | `oracle`: CORA's `reduce(matZ,'girard',order)` as it is meant to run (CORA's code crashes, see CORALean's ledger), the stacked set reduced and unstacked |
| `matZonotope/contains` | `matZonotope.contains` (`Zonotope.containsMat`) | `property`: a certificate (`true` a proof, `false` refutes nothing) where CORA.cpp solves a linear program, different algorithms; `test_lean_mat_zonotope_contains_agreement` compares the decisions on members near the center and on matrices outside the interval | none: a one-sided certificate stays `property` |
| `intervalMatrix/exponentialRemainder` | `intervalMatrix.exponentialRemainder` (`MatExp.exponentialRemainder`) | `oracle`: CORA.cpp now takes `e^|A|` by CORALean's scaling and squaring instead of `expm` (a batch or a gradient keeps `expm`) |
| `linearSys/errorSolution_adaptive` | `linearSys.errorSolution_adaptive` | `oracle`: the radius lin-adaptive tunes by (`priv_error_radius_float`) is the oracle's bit for bit; the public `LinearSys::error_solution_adaptive` still cuts by the gain with `expm` and agrees by tolerance |
| `matZonotope/expmOneParam` | none | debt: CORA.cpp's `K(r)` uses `pow(r, k) / k!` and point products; a float `MatExp.expmOneParam` whose rounding CORA.cpp follows (coefficient brackets, products into the error interval) is the missing piece |

## Latent-space verify (PR "nn/verify-cpp", CORA.cpp#213)

`NeuralNetwork::verify` (CORA's `neuralNetwork/verify`, ICLR 2026) is bit-exact on lean where the
oracle serves the op: the batched zonotope with a slot per error at a point center
(`neuralNetwork.evaluate`, `singh`) and Fourier-Motzkin in CORALean's order
(`conZonotope.fourierMotzkinBounds`). Requested:

| op (proposed) | CORALean definition | request fields | reply |
|---|---|---|---|
| `zonotope.zonotackFactors` | `Zonotope.zonotackFactors` (`ContSet/Zonotope/Real/Operations/ZonotackFactors.lean`; no float definition yet) | `Z`, `a` (row) | `beta` (vector) |
| `neuralNetwork.encloseUnsafeInputs` | `SetBasedNet.encloseUnsafeInputs` (`NN/Operations/EncloseUnsafeInputs.lean`; no float definition yet) | `layers`, `Z` (input), `A`, `b` | `C`, `d` (the rows on the input's factors) |
| `neuralNetwork.evaluateZonotopeBatch` | none: CORA's slots (`num_init_gens`, `num_approx_err`), the interval center and the clamps of split neurons | `layers`, `Z`, `dr`, `slots`, `order`, `splits` | `Z`, `dr` |
| `nnLayer.evaluateZonotope` at `poly_method` `"bounds"` | served: `sigmoidSecantRelaxation`, `tanhSecantRelaxation` (`nnLayer.relaxation` kinds `sigmoid` and `tanh` with `method` `bounds`; `test_lean_nn_zono_lines` bit for bit) | `layer`, `Z` | `Z` |
| `neuralNetwork.verify` | `SetBasedNet.verify` (`NN/Operations/Verify.lean`) with a logged split sequence | `layers`, `X`, `A`, `b`, `splits` | the verdict and the queued sets |
| `conZonotope.dualBound` | none: weak duality at given multipliers (the study's `dualCertificate`) | `C`, `d`, `G`, `lambda` | `h` |
| `neuralNetwork.fradGradient` | none: the gradient of the output's F-radius in each generator's value through the lines' slopes, offsets and errors (CORA's `backpropZonotopeBatch` with `exact_backprop`); CORA.cpp checks it against the central difference | `layers`, `Z`, `dr`, `slots`, `splits` | the gradients |

Phase 2 (CORA.cpp#227, #228) adds steps no CORALean op covers yet:

| op (proposed) | CORALean definition | request fields | reply |
|---|---|---|---|
| `nnLayer.evaluateZonotope` with ReLU slopes | none: the ReLU line `a x + h / 2 +- h / 2`, `h = max(-a l, (1 - a) u)`, `a` in [0, 1] (`zonotope-alpha`); soundness: `relu(x) - a x` in `[0, h]` on `[l, u]` | `layer`, `Z`, `alpha` | `Z` |
| `neuralNetwork.backwardBound` | none: CROWN's backward linear bound of rows of the output over an interval, at given pre-activation bounds (chord above, slope below; the zonotope line's parallels for sigmoid/tanh) | `layers`, `x`, `r`, `l`, `u`, `rows`, `alpha` | the lower bounds |

The dual certificate (`dual_certificate`) is the `conZonotope.dualBound` row above, applied to the
specification rows: its request fields are the rows `C`, `d` of the factors (the splits and the
three ReLU faces), `w = G a` and `lambda`.

The slopes' gradient is checked against the central difference, and the witness test runs all of
Phase 2 (0 wrong of 60). Three theorems would close the soundness rows of docs/nn_verification.md:

- `dual_bound_sound` (weak duality): for `C : Matrix p q`, `d : Vec p`, `w : Vec q`, `lambda >= 0`
  and every `beta` in `[-1, 1]^q` with `C beta <= d`: `w . beta >= -sum_j |w_j + (C^T lambda)_j| -
  lambda . d`; and its float form at `nearest` with the rounding bound of the sum.
- `alpha_line_sound`: for `l < 0 < u`, `a` in `[0, 1]` and `x` in `[l, u]`: `relu x - a x` lies in
  `[0, max (-a l) ((1 - a) u)]`, so `a x + h / 2 +- h / 2` is an `IsRelaxationOf` of the ReLU.
- `backward_bound_sound`: for a network of affine layers and activations with pre-activation
  bounds `[l_k, u_k]` that hold on the interval, linear bounds `s_l x + b_l <= f(x) <= s_u x + b_u`
  on each `[l_k, u_k]` and a row `a`: CROWN's backward value (`Lambda` through `W_k^T` and the
  positive and negative parts of the slopes, the constant, then `Lambda x - |Lambda| r`) is at most
  `a . N(x')` for every `x'` in the interval `(x, r)`. Served: `Float.CrownNet.backwardBound`
  (`neuralNetwork.backwardBound`; `test_lean_nn_relaxation` bit for bit).

Phase 3 (convolutional networks) adds layers no CORALean op serves on a zonotope:

| op (proposed) | CORALean definition | request fields | reply |
|---|---|---|---|
| `nnLayer.evaluateZonotope` of a `MaxPoolLayer` | served: `Real.GraphNet.maxPool` (`neuralNetwork.evaluateGraph`, `Float.GraphNet.maxPool_encloses`; `test_lean_nn_graph` bit for bit). Before, none on a zonotope (CORALean's `MaxPoolLayer` enclosure is of intervals). CORA.cpp's front end lowers a max pool to `max(a, b) = b + relu(a - b)`, pairwise over the window, round by round: a grouped convolution of the differences, its ReLU (the existing line and error), then a gather of the ReLUs plus the second item of each pair as a residual. Request: the same composition at `nearest`, and `maxPool_encloses` (the composition of exact affine maps and the ReLU enclosure contains every `maxpool(x)`, `x` in `Z`) | `kernel`, `stride`, `dilation`, `Z` | `Z` |
| a MatMul of two values (cGAN's self-attention, vit_2023) | served: `Real.GraphNet.productSum` (`neuralNetwork.evaluateGraph`, `Float.GraphNet.productSum_encloses`; `test_lean_nn_graph` bit for bit on dot products). CORA.cpp lowers `sum_t a_t b_t` to two gathers into one product layer and a 1 x 1 convolution of ones over its first half. Request: `matmul_encloses` for that composition (as `mul_encloses`) | the two branches' `Z` | `Z` |
| `nnLayer.evaluateZonotope` of a floor layer (no CORA layer; ml4acopf's `linear-residual` networks count the turns of an angle, `x - 2 pi floor(x / (2 pi))`) | served: `floorRelaxation` (`nnLayer.relaxation` kind `floor`; `test_lean_nn_zono_lines` bit for bit). CORA.cpp's line: slope 0, offset `(floor l + floor u) / 2`, radius `(floor u - floor l) / 2` (exact in floats: integers and their halves); no polynomial (a step at every integer). Request: `floorRelaxation` with `encloses` | `l`, `u` | `slope`, `offset`, `radius` |
| `nnLayer.evaluateZonotope` of a cube layer (no CORA layer; nn4sys' pensieve_parallel, `Pow(x, 3)`) | served: `cubeRelaxation` (`nnLayer.relaxation` kind `cube`; `test_lean_nn_relaxation` bit for bit). CORA.cpp's `priv_cube_line`: slope `m = l^2 + l u + u^2` (the chord's), offset and radius the middle and half of the range of `x^3 - m x` over `{l, u, clamp(+-sqrt(m / 3), l, u)}`, the radius widened by `64 eps max(|l|, |u|)^3`; `max(|l|, |u|)^3` beyond the float range fails as out of range. Request: `cubeRelaxation` with `encloses` (for every `x` in `[l, u]`, `x^3` lies in `m x + offset +- radius`) at every `FloatOps` | `l`, `u` | `slope`, `offset`, `radius` |
| `nnLayer.evaluateZonotope` of an inverse layer (`1 / x` for `x > 0`; pensieve's `x^3 / sum x^3` as a product with it) | served: `inverseRelaxation` (`nnLayer.relaxation` kind `inverse`; `test_lean_nn_relaxation` bit for bit). CORA.cpp's `priv_inverse_line`: fails as out of range unless `l > 0`; slope `m = -(1 / l)(1 / u)`, offset and radius the middle and half of `[2 sqrt(-m), max(g(l), g(u))]` (the closed-form minimum) with `g(x) = 1 / x - m x` (convex), the radius widened by `32 eps / l`. An inverse layer that reads a cube, exp or ReLU layer alone also bounds its input by the image of that layer's interval (`[l^3, u^3]`, `[e^l, e^u]`, `[max(l, 0), max(u, 0)]`; `aux_box_image`). Request: `inverseRelaxation` with `encloses` for `0 < l <= u`, and `quotient_encloses` for the composition `x^3 / sum x^3` (the product line of `[x^3; 1 / s]`) | `l`, `u` | `slope`, `offset`, `radius` |
| `nnLayer.evaluateZonotope` of a sin or cos layer (no CORA layer; ml4acopf's power flows `cos(t_i - t_j)`, `sin(t_i - t_j)`) | served: `trigRelaxation` (`nnLayer.relaxation` kinds `sin` and `cos`; `test_lean_nn_relaxation` bit for bit). CORA.cpp's `priv_trig_line`: the tangent at the middle `c` (slope `f'(c)`, offset `f(c) - f'(c) c`, radius `d^2 / 2` with `d` the larger half width times `1 + 4 eps`, widened by `16 eps (1 + |m| max(|l|, |u|) + d)`), or slope 0 over `priv_trig_box` where narrower: the ends' values `+-16 eps`, 1 (-1) where a maximum (minimum) `a + 2 pi k` may lie in `[l, u]` (`ceil` and `floor` of the widened quotients `(l - a) / 2 pi`, `(u - a) / 2 pi`), clamped to `[-1, 1]`. Request: `sinRelaxation`, `cosRelaxation` with `encloses` at every `FloatOps` | `l`, `u` | `slope`, `offset`, `radius` |
| `nnLayer.evaluateZonotope` of an `AddLayer` (a residual) | served: `Float.GraphNet.evaluateGraph` (`neuralNetwork.evaluateGraph`, `GraphNet.evaluateGraph_encloses`; `test_lean_nn_graph` bit for bit against `ZonoNet::forward`). CORA.cpp adds the generator rows of an earlier output to the first rows of the later set (the same factors) and the interval-center radii | the two branches' `Z` with their factor counts | `Z` |

The sign line and the square's chord-tangent band are served since oracle-20261123-9e02265cc
(`nnLayer.relaxation` kinds `sign` and `square`, `signRelaxation`, `squareChordTangentRelaxation`,
and the layer kinds `sign` and `square`): `test_lean_nn_relaxation` and `test_lean_nn_evaluate`
compare them bit for bit. Since oracle-20261123-662d313b3 (CORALean !970) the oracle also serves the exp and
reciprocal lines (`expChordRelaxation`, `reciprocalRelaxation`, the closed-form minimum CORA.cpp
follows), the product line (`nnLayer.productLine`, `productLine_encloses`), the interval enclosure
of a softmax's sums (`nnLayer.softmaxSumBounds`, `softmaxSumBounds_encloses`), the layer `conv`
(ONNX's Conv at its stencil matrix) and the dual certificate (`conZonotope.dualBound`):
`test_lean_nn_relaxation`. A residual Add is `zonotope.exactPlus` at the earlier branch's
generators. `softmax_order` is `softmax_le_iff`; the MaxPool and MatMul identities are
`max_eq_add_relu_sub` and `dot_eq_sum_sq_sub_sq`.

The convolution is checked against its definition and its matrix (`test_neural_network_conv`); a
gather (a permutation, a pad, a nearest upsample) is exact.

The ReLU rows and the iterated refinement are not formalized. The coverage row `verify` is oracle
debt until then; `computeFGSMAttack` is served since oracle-20261124-80eebf13a (batch 9).
`computePGDAttack` is `oracle` (CORA.cpp#602): `neuralNetwork.verifyPgd` (`SetBasedNet.verifyPgd`,
`NN/Operations/VerifyPgdFloat.lean`, `nearest` only) runs the attacks `pgd`, `fgsm` and `center` of
`priv_verify_attacks.cpp` in their order in the deterministic mode (fixed rounds, infinite deadline,
the uniform draws taken from the test through `priv_trace_pgd`); `test_lean_nn_verify_pgd` compares
the result, the counts and every descent's iterate and best points bit for bit.

Both rows are `property` (PR "cov/nn-verify-oracle", CORA.cpp#213): `test_neural_network_verify_property`
checks the verdicts of every strategy on random instances against a ground truth of its own
(dense samples prove `sat`, interval bounds on a grid of cells prove `unsat`; the witnesses
replayed in float64), and `test_neural_network_pgd_attack` the attacks' candidates and
counterexamples (in the interval, replayed, none where the cells exclude the unsafe set, repeated
under the seed). What `oracle` needs:

| row | op (proposed) | CORALean definition | request fields | reply |
|---|---|---|---|---|
| `computePGDAttack` | `neuralNetwork.computePGDAttack` | `IntervalChain.pgdAttack` (`NN/Operations/PgdAttackFloat.lean`; not served, the oracle has `computeFGSMAttack` only) | `layers`, `x` (rows: the starts), `lo`, `hi`, `alpha` (per row), `steps`, `decayAt`, `decay`, `loss` with `t` or `A`, `b`, `cases` | `z` after each step |
| `verify` | `neuralNetwork.verify` (above) | `SetBasedNet.verify`, `NeuralNetwork.verifySplit` (real and noncomputable; `Zonotope.zonotackFactors` and `SetBasedNet.encloseUnsafeInputs` have no float definition) | as above | as above |

`computePGDAttack`: CORA.cpp's attack is not CORA's `computePGDAttack`, the one CORALean has. That
one steps `z = min(u, max(l, z + stepsize sign(grad)))` on the loss `softmax(y) - t` of a target,
from `x`, with `stepsize = epsilon / Q`; CORA's `verify` does not call it. CORA.cpp's `pgd` steps on
the property's objective (`NnProblem::objective_gradient`: per polytope the violated rows' excess
plus a tenth of the worst row, the least over the polytopes of the case) by `alpha =
pgd_step_size` times the interval radius, from the center and uniform restarts, in the search dtype
(float32), with the optional momentum, hops and Adam polish. `lossDerF` of `IntervalChain.pgdAttack`
is a parameter, so the request is the op with `loss` either CORA's `softmax` (`t`) or the
property's objective (`A`, `b`, `cases`), at float32 and float64, the starts given (no random draw
inside the compared part). With it, the descent of `PgdAttack` at CORA's settings (no momentum,
hops or polish) is compared bit for bit, the starts taken from its own generator.

`verify`: the run is not served; its parts are (above: the batched zonotope at a point center,
Fourier-Motzkin in CORALean's order). The latent-space bounding has steps no CORALean definition has
(an interval center, the clamps, the zonotack candidates), and VNN-COMP's preset
adds Phase 2: the slopes, CROWN's backward bound, the dual certificate, crown-bab and relu-bab are
not CORA's algorithm. CORALean has some of their bounds (`neuralNetwork.backwardBound`,
`conZonotope.dualBound`, bit for bit in `test_lean_nn_relaxation`) but no branch and bound over
them, so those paths stay `property` even once `neuralNetwork.verify` is served.

## NN linear layers (PR "nn/port-rest", batch 1)

The oracle (`oracle-20261123-722cbe1e7`) serves the layer kinds `linear`, `relu`, `leakyRelu`, `sigmoid`,
`tanh` and `poly`, and no other linear layer. CORALean has float definitions of the layers below
(`NN/Layers/Definitions/`: `BatchNormLayer`, `AvgPoolLayer`, `WeightLayerFloat`); CORA.cpp's
`NeuralNetwork::Layer::identity`, `elementwise_affine`, `batch_norm` (inference, folded into one map),
`avg_pool2d` and `lip_constr_linear` were tested by hand-computed cases only. **Served** since
oracle-20261124-3013bdbc0 (the layer kinds `elementwiseAffine`, `batchNorm`, `avgPool` and `lipLinear` of
`nnLayer.evaluateZonotope` / `neuralNetwork.evaluate`): `test_lean_nn_layers` compares each, `linear` and the
identity (the unit matrix) bit for bit through `evaluate_zonotope_batch`, each followed by a ReLU. The rows below
keep the original proposals.

| op (proposed) | request fields | reply |
|---|---|---|
| `nnLayer.evaluateZonotope`, layer kind `elementwiseAffine` | `scale`, `offset`, `Z` | `Z` |
| layer kind `batchNorm` (inference) | `scale`, `offset`, `mean`, `var`, `epsilon`, `shape` (C, H, W), `Z` | `Z`; CORALean's order of the three steps decides whether CORA.cpp's folded map is bit-exact |
| layer kind `avgPool` | `pool`, `stride`, `pads`, `shape`, `Z` | `Z` |
| layer kind `lipLinear` | `W`, `b`, `lambda`, `Z` | `Z` |

### Identifier and structure helpers of the polynomial zonotope (port batch pzrest-1)

CORALean has float definitions of these CORA methods (`src/CORALean/ContSet/PolyZonotope/Float/Operations/`).
**Served** (oracle-debt batch 4, `PolyZonotopeOps2.lean`; bit for bit by `test_lean_poly_zonotope_ids` and
`test_lean_poly_zonotope_maps`): `getSubset` and `resolve` (numbers), `replaceId`, `restoreId`, `rmId`,
`onlyId`, `noIndep`, `lift`, `isBounded`, `isFullDim`, `isequal`, `representsa` (point), `sum`, `restructure`,
`jacobian`, `linComb`, `convHull`, `matMap`, `cubMap`, `partZonotope` and `outerApprox`. The sets are `P`, `Q`
(as `polyZonotope.plus`), the identifier argument is `ids` (a request's `id` is the request id), `jacobian`
takes `factor`, the predicates take no tolerance (`tol` is 0). `isequal` is structural and in order (a `true`
is a proof), CORA.cpp's compares up to order: the test restricts to the sets where the two agree. Still oracle
debt: `getSubset` with an interval, `subs`, `stack` (and `polyMap`, which has no float definition).
The rows below keep the original proposals; read `id` as `ids` and `pZ` as `P`.

| op (proposed) | CORALean definition | request fields | reply and order |
|---|---|---|---|
| `polyZonotope.getSubset` | `PolyZonotope.getSubset`, `getSubsetCoef` (`GetSubset.lean`) | `pZ`, `id`, `val` (numbers) or `I` (an interval) | the columns as CORA.cpp: the original columns, then the appended terms of each expanded generator; the coefficients of `(c + r a)^e` by CORA's `conv` |
| `polyZonotope.replaceId`, `restoreId`, `rmId`, `noIndep` | `ReplaceId.lean`, `PadBack.lean`, `RmId.lean`, `NoIndep.lean` | `pZ`, `id` / `idOld`, `idNew` | exact: nothing rounds; `rmId` adds the columns of equal exponents in order |
| `polyZonotope.onlyId` | `PolyZonotope.onlyId` | `pZ`, `id` | the two parts (`pZId`, `pZr`) |
| `polyZonotope.isequal`, `isFullDim`, `isBounded`, `representsa` | `Isequal.lean` (structural, tolerance 0), `IsFullDim.lean` (certified true only), `Basic.lean` | `pZ`, `S`, `tol` | a Boolean; CORA.cpp's `isequal` compares up to order after `compact`, CORALean's in order, so the two agree on `true` only |
| `polyZonotope.sum` | `PolyZonotope.sum` (`Float/Operations/Sum.lean`) | `pZ`, `L` (a list of sets over `pZ`'s factors) | the columns of `pZ`, then those of each list entry in order, the center `c + (L0.c + (L1.c + ...))` rounded to nearest; no merging |
| `polyZonotope.resolve` | `PolyZonotope.resolve` (`Float/Operations/Basic.lean`, `getSubset` at `[x, x]`) | `pZ`, `id`, `x` | the factors in ascending identifier order, one `getSubset` each with the generator scaled in turn; CORA.cpp's order after that (equal exponents merged, constants in the center) |
| `polyZonotope.restructure` | `PolyZonotope.restructure` (`Float/Operations/Restructure.lean`, `reduceBy` then `absorbRounding`) | `pZ` | `G` then the diagonal of the row sums of `|GI|` (last to first) then `n` zero columns, each on a fresh factor |
| `polyZonotope.subs` | `PolyZonotope.subs`, `subsTerms`, `subsXprod`, `subsPow`, `subsMul` (`Subs*.lean`) | `pZ`, `pZin`, `id` | the terms of each generator in `subsXprod`'s order, the coefficient times the generator once per term; equal exponents merged afterwards (CORA.cpp's order) |
| `polyZonotope.representsa` (`point`) | `PolyZonotope.representsa_point` | `pZ`, `tol = 0` | a Boolean (sufficient only) |
| `polyZonotope.linComb` | `PolyZonotope.linComb` (`Float/Operations/LinComb.lean`, `LinCombGI.lean`) | `pZ1`, `pZ2` | the dependent generators `[G1/2, G2/2, G1/2, -G2/2, (c1 - c2)/2]` and the independent `pairSum` then `pairDiff` columns, the center `(c1 + c2)/2`, factors side by side and `t` last; nothing merged |
| `polyZonotope.lift` | `PolyZonotope.reindex` | `pZ`, `N`, `dims` | exact: the coordinates permuted |
| `polyZonotope.matMap` | `PolyZonotope.matMap` (`Float/Operations/MatMap.lean`) | `pZ1`, `pZ2`, `n`, `k`, `m` | the `(h1 + 1)(h2 + 1)` pair products `matMulDown` (the dot over `k` nested to the right) in `finProdFinEquiv` order, center 0, the three independent blocks `GI1 ext2`, `GI1 GI2`, `ext1 GI2`; factors over the union of the identifiers |
| `polyZonotope.cubMap` | `PolyZonotope.cubMap`, `cubMapDep`, `cubMapGDown`, `Zonotope.cubContractDown` (`Float/Operations/CubMap*.lean`) | `pZ`, `T` | after `absorbRounding`, the generator of the triple `(a, b, c)` is `sum_k a_k (b' T[i][k] c)` with the sums nested to the right; center 0 |
| `polyZonotope.partZonotope` | `PolyZonotope.partZonotope`, `partPatterns` (`Float/Operations/PartZonotope.lean`) | `pZ`, `id` | the groups in the order of `List.dedup` (the last occurrence of each pattern, not the first as the docstring says); the halved block, then its copy |
| `polyZonotope.polyMap` | `PolyZonotope.evalPoly` models the univariate case only | `pZ`, `coeff`, `E` | the general polynomial map has no float definition; the request is for the multivariate term product with `mul` after `absorbRounding` |
| `polyZonotope.convHull` | `PolyZonotope.convHull` (`Float/Operations/ConvHull.lean`) | `pZ1`, `pZ2` | the hull of the combinations of each set: `linComb` of the set without independent generators with itself `ceil(log2 points)` times, `points = max(n, 2)` (`n + 1` for one set), the independent block `pairSum` then `pairDiff` then one zero column (`PolyZonotope.convHull_outer`) |
| `polyZonotope.jacobian` | `PolyZonotope.jacobian` (`Float/Operations/Jacobian.lean`) | `pZ`, `k` | every column kept, `E k i` copies added from the right, the exponent of `k` lowered (not below 0), center 0 |
| `polyZonotope.outerApprox` | `PolyZonotope.outerApprox`, `boxOut` (`Float/Operations/OuterApprox.lean`, `BoxOut.lean`) | `pZ`, `tol`, `id` | the dependent generators left, then the independent ones with the diagonal of the box appended; the box radius the removed magnitudes plus the taken ones, each sum added up |



## NN nonlinear layers, gradients and forms (PR "nn/port-rest-2", batch 2)

`NeuralNetwork::exp_layer`, `softmax_layer` (1 / sum_j exp(x_j - x_i), two layers; CORA's exp(x - max)
/ sum is the same function but not the same floating-point steps), `max_pool2d_layer` (b + relu(a - b)
over the window's pairs), `evaluate_zonotope_batch`, `backprop`, `backprop_interval_batch`,
`propagate_bounds`, `input_neuron_order` and `normal_form` are tested by hand-computed cases, samples
and the Jacobian of `sensitivity`. `evaluate_zonotope_batch` of dense, conv, relu, sign and square layers
is bit-identical to the oracle's `neuralNetwork.evaluate` (`test_lean_nn_batch`, pin f5ff0c401); max
pool has no layer kind there. `NeuralNetwork::evaluate` of exp and softmax layers is bit-identical to it
since oracle-20261124-406069a06 (`test_lean_nn_evaluate`). The gradient passes and the forms are served
since oracle-20261124-0322eafde (CORALean !978, `test_lean_nn_forms` bit for bit) on chains of dense ReLU
and identity layers: `neuralNetwork.propagateBounds` (`IntervalChain.fwd` from layer i's ReLU to the next
one, met with its stored bounds), `neuralNetwork.backpropIntervalBatch` and `neuralNetwork.backprop`
(`IntervalChain.backprop`, over an interval and at a point), `neuralNetwork.sensitivity`
(`IntervalChain.sensitivity`: `NeuralNetwork::sensitivity` now runs in reverse, J = I then J diag(a_k'(z_k))
W_k from the output back, as CORA's `calcSensitivity`) and `neuralNetwork.normalForm`
(`WeightNetwork.normalForm`, W_k W and W_k b + b_k). A zero of a sum of zero products may differ in its
sign; the test compares x + 0. Not served: sigmoid and tanh in the passes (the enclosure's two ends are
two formulas). `computeFGSMAttack` (the softmax loss derivative in CORA.cpp's order) is served since
oracle-20261124-80eebf13a (batch 9).

| op | request fields | reply |
|---|---|---|
| `neuralNetwork.backprop` | `layers` ({W, b, activation}), `x`, `g` | `g`, an interval |
| `neuralNetwork.backpropIntervalBatch` | `layers`, `l`, `u`, `gl`, `gu` | `gl`, `gu`, intervals (Gowal et al. 2019) |
| `neuralNetwork.propagateBounds` | `layers`, `bounds` ({l, u} or null per layer), `i` | `bounds` |
| `neuralNetwork.sensitivity` | `layers`, `x` | `J`, an interval |
| `neuralNetwork.normalForm` | `layers` ({kind: linear, W, b} or an activation's name), `n` | the fused `layers` |

## NN softplus, root, inverse square root, group sort and the reduction (PR "nn/port-rest-3", batch 3)

The lines of `Activation::softplus`, `root` and `inv_sqrt_root` (`activation_lines.cpp`) are served since
oracle-20261124-406069a06 (CORALean !975: `nnLayer.relaxation` kinds `softplus`, `root`, `invSqrt` with
`method`, `softplusLineRelaxation`, `rootLineRelaxation`, `invSqrtRootLineRelaxation`), and so are the layer
kinds `exp`, `reciprocal`, `cube`, `inverse`, `softplus`, `root` and `invSqrt` of `nnLayer.evaluateZonotope`
and `neuralNetwork.evaluate` (a softmax as `evaluate` lowers it: linear, exp, linear, reciprocal):
`test_lean_nn_relaxation` and `test_lean_nn_evaluate` compare them bit for bit. The lines read: Singh's slope
f'(l) (softplus) or f'(u) (root, inv_sqrt_root), or the 20-point regression slope m; then the band of
f(x) - m x over the ends and its closed-form inner extremum at f'(x) = m (softplus: -(m log m) - t log t,
t = 1 - m; root: 1 / (4 m); inv_sqrt_root: (3/2) c, c = (-2 m)^(1/3)), not f at a rounded stationary point.

`group_sort` (points and backprop only, as CORA), `reduce_generators` and `merge_buckets` are served since
oracle-20261124-0322eafde (`nnLayer.groupSort`, `groupSortFloat`; `nnLayer.generatorReduction`,
`Zonotope.reduceShortest`: the max_gens - n shortest generators by |g|_1 in CORA.cpp's order, ties by index,
the rest a box; `nnLayer.mergeBuckets`, `ActivationKind.mergeValues`; `test_lean_nn_forms` bit
for bit). `composite_layer` and the port's `max_pool2d_layer` run through
`neuralNetwork.evaluateGraph` (`test_lean_nn_graph` bit for bit). `compute_reduced_network` is
served since batch 10 (below), with static buckets; `find_region_polys` has no op in the oracle, so
it is tested by properties, as the reduced network with dynamic buckets is: its output set contains
the original outputs.

| op (proposed) | request fields | reply |
|---|---|---|
| `neuralNetwork.computeReducedNetwork` | `layers`, `Z`, `bucketType`, `bucketTol`, `reductionRate` | reduced layers, error intervals, output set |

## NN on Taylor models and constrained zonotopes (PR "nn/port-rest-4", batch 4)

`NeuralNetwork::evaluate_taylm` is served since oracle-20261124-3013bdbc0 (CORALean !976:
`neuralNetwork.evaluateTaylm`, `taylm.constant`, `taylm.fromRange`; `Layer.affineTaylm`,
`Layer.activationTaylmFit`, `reluSinghQuadRelaxation`): `test_lean_nn_evaluate_taylm` compares ReLU
networks at orders 1 and 2 (singh) and per neuron, and sigmoid and tanh at order 1 (singh, regression)
bit for bit. At order 1 a neuron takes the line of `evaluate` (`priv_line`) as it is; the ReLU's parabola
of order 2 has the error of the closed-form ranges of p and p - x on the two pieces (the vertex value c -
b^2 / (4 a), not p at a rounded root) and the radius `max(hi - mid, mid - lo)`. Not served: sigmoid, tanh
and the others at orders 2 and more (the least-squares fit and the sampled error have no CORALean
definition), ReLU at 3 and more (the extrema of a cubic are not closed form), and the poly methods other
than singh and regression.
`evaluate(ConZonotope)` has no op in the oracle, so it is tested by properties: the sampled outputs lie in
the result, exact cases by hand.

| op (proposed) | request fields | reply |
|---|---|---|
| `neuralNetwork.evaluateTaylm` at order >= 2 of sigmoid, tanh, ..., ReLU at order >= 3, the other poly methods | as served, `order`, `poly_method` | one model per output |
| `neuralNetwork.evaluateConZonotope` | `layers` (identity, ReLU), `c`, `G`, `A`, `b`, `boundApprox` | `c`, `G`, `A`, `b` of the output set |

## Explanation of a classification (PR "nn/port-explain", batch 5)

`NeuralNetwork::explain` has no op in the oracle (newest tag oracle-20261123-feef03ae2);
`compute_fgsm_attack` is served since oracle-20261124-80eebf13a (batch 9, `test_lean_nn_fgsm`). `explain` is a loop over `neuralNetwork.evaluate` on zonotopes (served) and
`computeReducedNetwork` (requested above), so it is tested by properties: a hand-computed linear case,
the standard method equal to the abstract one at the rate 1, and sampled soundness of the freed set.

| op (proposed) | request fields | reply |
|---|---|---|
| `neuralNetwork.explain` | `layers`, `x`, `label`, `epsilon`, `method`, `featOrder`, `refineSteps`, `outputThreshold` | the freed features, the order tried |
| `neuralNetwork.fgsmAttack` (served as `neuralNetwork.computeFGSMAttack` without `mask`, batch 9) | `layers`, `x`, `t`, `epsilon`, `mask` | the moved points `x - alpha sign(grad)` |

## Zonotope batch gradients (PR "nn/port-rest-6", batch 6)

`NeuralNetwork::backprop_zonotope_batch` has no op in the oracle (newest tag oracle-20261123-26a33fe5b):
`neuralNetwork.backwardBound` is CROWN's bound, not a gradient of the output set, so it is tested by
properties (the chain rule where all neurons are stable, central differences of the exact gradients, the
held slopes by hand). The ConvTranspose layer is tested against the oracle's `conv` kind at stride 1
(a convolution with the flipped kernel and the pads `k - 1 - p`).

Served since oracle-20261124-80eebf13a (batch 9 below) with the lines held (`exact` false).

| op (served, batch 9) | request fields | reply |
|---|---|---|
| `neuralNetwork.backpropZonotopeBatch` | `layers`, `Z` ({c, G}), `gc`, `gG`, `exact` (false) | `gc`, `gG` intervals, `slopes` per layer |

## NN zonotope batch gradients, FGSM, input order and structure (PR "oracle/nn-batch9", batch 9)

Served since oracle-20261124-80eebf13a (CORALean `NnZonoBackpropOps`, `NnBoundsOps`, `NnInfoOps`) on
chains of dense ReLU and identity layers, bit for bit at nearest: `neuralNetwork.backpropZonotopeBatch`
and `nnLayer.backpropZonotopeBatch` (`HeldChain.backprop` of the slopes of `evaluateGraph`'s forward pass,
every error a generator; `test_lean_nn_backprop_zonotope`: the input's center and generator gradients
and every ReLU layer's slopes), `neuralNetwork.computeFGSMAttack` (`IntervalChain.fgsmAttack` with
`softmax(y) - t`; `test_lean_nn_fgsm`), `neuralNetwork.getInputNeuronOrder` (in-order, the snake of
`[C, H, W]`, and the sensitivity: CORA and CORA.cpp rank by the mean of |J|, the oracle by its sum, the
same order without near-ties), `getNumNeurons`, `getNumParams`, `getRefinableLayers`, `getOrderPattern`
and `prepareForZonoBatchEval` (`test_lean_nn_info`). Not served: `exact_backprop`, the interval center
(`grad_dr`), sigmoid and tanh in these ops, the FGSM `mask` and custom loss derivatives, and generator
reduction layers in `prepareForZonoBatchEval`.

| op | request fields | reply |
|---|---|---|
| `nnLayer.backpropZonotopeBatch` | `layer` (linear {W, b} or relu), `Z` (relu), `gc`, `gG` | `gc`, `gG`, `slopes` (relu) |
| `neuralNetwork.computeFGSMAttack` | `layers`, `x`, `t`, `epsilon` | `z`, an interval |
| `neuralNetwork.getInputNeuronOrder` | `layers`, `method`, `x`, `inputSize` | `order` (0-based) |
| `neuralNetwork.getNumNeurons`, `getNumParams`, `getRefinableLayers` | `layers` | the counts, the layers |
| `neuralNetwork.getOrderPattern` | `layers`, `orders` | `pattern` |
| `neuralNetwork.prepareForZonoBatchEval` | `layers`, `numInitGens`, `numApproxErr` | `numGen`, `approxErrGens` |

## NN weights, orders, system, explanation and reduction (PR "oracle/nn-batch10", batch 10)

Served since oracle-20261124-a121ddabc (CORALean `NnWeightOps`, `NnSystemOps`, `NnReduceOps`,
`NnConZonoOps`) on dense ReLU and identity chains, bit for bit at nearest:
`neuralNetwork.castWeights` (`to(float32)` against the rounding to nearest in `ieee:binary32`),
`generateRandom` and `initWeights` (glorot; the test draws CORA.cpp's `Rng` units again from the
seed and sends them; shi since batch 11 below), `resetApproxOrder` and `refine` (`test_lean_nn_weights`);
`explain` (method standard on the order given; `test_lean_nn_explain`); `computeReducedNetwork` (static buckets) and
`evaluateConZonotope` (a zonotope without constraints at the interval bounds;
`test_lean_nn_reduce`). Zeros are compared as x + 0 where an identity map or a sum of zero products
may flip their sign. Not served: explain's `abstract+refine` (the FGSM `mask`, the random rates) and
its timeout, dynamic buckets and input compression, constraints and linear-program bounds of
`evaluateConZonotope`. `find_region_polys` lowers the order down to a constant, as CORA (served in
batch 11 below).

| op | request fields | reply |
|---|---|---|
| `neuralNetwork.castWeights` | `layers` (dtype of the cast) | `layers` |
| `neuralNetwork.resetApproxOrder`, `refine` | `layers`; `orders`, `heuristic`, `type`, `heuristicKind`, `maxOrder`, `gamma` | `pattern`; `orders` |
| `neuralNetwork.generateRandom` | `inputs`, `outputs`, `layers`, `hidden`, `sizeDraws`, `draws` | the sizes, `network` |
| `neuralNetwork.initWeights` | `layers`, `method`, `which`, `draws` | `layers` |
| `neuralNetwork.explain` | `layers` (kinds), `x`, `label`, `epsilon`, `featOrder`, `inputSize`, `outputThreshold` | `freed` |
| `neuralNetwork.computeReducedNetwork` | `layers`, `Z`, `bucketTol`, `reductionRate`, `minSearches` | `layers`, `d`, `merged`, `reductionRate`, `Z` |
| `neuralNetwork.evaluateConZonotope` | `layers`, `c`, `G` | `empty`, or `c`, `G`, `A`, `b` |

## NN shi weights and region polynomials (PR "oracle/nn-batch11", batch 11)

Served since oracle-20261125-c8e492f21 (CORALean `NnWeightOps`, `NnRegionOps`), bit for bit at
nearest. `initWeights` shi: CORA.cpp now draws standard normals and multiplies them by
`sqrt(2 pi) / n` afterwards, CORA's `normrnd` order (`randn .* sigma`); the test draws the normals
again from the seed and sends them as `normals`, so the oracle only scales them and Box-Muller's
log, cos and sin stay on one platform (`test_lean_nn_weights`). `findRegionPolys` of a ReLU: every
region between the outer two, its ends, regression polynomial and radius, on random tolerances,
orders and domains, and CORA's notConverged on both sides (`test_lean_nn_regions`). The regression
fit's Vandermonde matrix takes repeated products instead of `std::pow` (libm's pow is not correctly
rounded: about 0.09% of squares and a quarter of cubes differ from the products), so its order 0
and 1 rows are unchanged. Not served: sigmoid and tanh in `findRegionPolys` (their error samples
`exp` and `tanh` at up to 2e7 points).

| op | request fields | reply |
|---|---|---|
| `neuralNetwork.initWeights` | `layers`, `method` `shi`, `which`, `normals` (per layer the `m n` standard normals) | `layers` |
| `nnLayer.findRegionPolys` | `activation` (`relu`), `tol`, `order`, `lMax`, `uMax` | `regions` (`l`, `u`, `p`, `d`) |

### The slope steps with fewer slots than neurons (nn/case-tests)

`neuralNetwork.verifyZonotack` refuses the `alpha_method` `zonotope` unless every neuron has a slot
("needs every generator, its gradient reads them"). relu-bab's root has a slot per crossing neuron,
so its slope steps (`relu_bab_alpha_iterations` above 0, which no preset sets) are compared only where
every neuron crosses. Without steps the root is compared with the check at the same number of slots
(`test_lean_nn_verify_settings`).

| op | request fields | reply |
|---|---|---|
| `neuralNetwork.verifyZonotack` with `alpha_method` `zonotope` | `num_approx_err` below the number of neurons, best one number per layer, `approx_error_order` `length` | as now, the gradient's terms of the errors without a slot from the interval center |

### The dual certificate in verify's check (nn/case-tests)

The bound itself is served (`conZonotope.dualBound`), the check that uses it is not: with
`dual_certificate`, the check of `verify` takes for each row the dual bound under the split rows and
the ReLU faces' rows. A run is compared only where that bound is the zonotope's, without a row or
with multipliers at 0 (`test_lean_nn_verify_checks`).

| op | request fields | reply |
|---|---|---|
| `neuralNetwork.verifyZonotack` with `dual_certificate` | `dual_relu_rows`, and per batch, set and row the multipliers `lambda` at which the steps ended | as now, `lower` the bound at `lambda` |

### An option of verify's refinement (nn/case-tests)

`neuralNetwork.verifyZonotack` does not serve this option, so no certificate test runs its line
(loop-1809 in `docs/coverage/mutations/nn.jsonl`). It only chooses the pieces; a set is verified by
its own bound.

- `neuron_split_position` "middle": the cuts of a neuron split at `-1 + 2 i / num_splits`
  (`0 < i < num_splits`) of the half width around the middle of `[l, u]`, instead of the pieces of
  `[l, 0]` and `[0, u]`. Request: the field `neuron_split_position` ("zero", "middle").

### Discrete-time nonlinear systems (port batch nlsdt)

CORALean has `NonlinearSysDT.reach`, `simulate` and `linearize` (generic over the scalar and the set
representation, with a `LinStep` certificate whose constant interval encloses `f(x*, u*) - A x*`),
but the pinned oracle serves no `nonlinearSysDT` operation, so CORA.cpp tests `reach`, `post`,
`outputSet` and `simulate` as properties (sampled trajectories lie in the sets) and by hand cases.
`f` and the output equation are symbolic expressions; the oracle needs the same expression language
as `nonlinearSys` (`docs/oracle-requests.md`, nonlinear section). CORA.cpp's recipe for one step of
`nonlinearSysDT.reach`, which a CORALean batch can instantiate its `LinStep` with:

| op (proposed) | request fields | reply and order |
|---|---|---|
| `nonlinearSysDT.simulate` | `f`, `x0`, `u` (a constant or one per step), `steps` | the states `f(x, u)` applied `steps` times, each by nearest evaluation of the expression tree in its written order |
| `nonlinearSysDT.post` | `f`, `dt`, `R` (c, G), `U` (c, G), `zonotopeOrder`, `tensorOrder` (2 or 3), `errorOrder` | the zonotope after one step and the added error, as the recipe below |

Recipe of `post` (CORA's `linReach`, `priv_linearize`, `priv_linError_mixed_noInt`, `priv_linError_thirdOrder`):

1. Linearization point: `p_x` the center of `R`, `p_u` the center of `U` (the input 0 without a set). No half step of the flow
   (unlike `nonlinearSys`): `f0 = f(p_x, p_u)`, `A`, `B` the Jacobians there.
2. Affine part: `Rdelta = R - p_x`; `Udelta = B (U - p_u)`; `Rtp = A Rdelta + (Udelta + f0)`, generators in the order
   `[A G_R, B G_U]`, center `f0`.
3. Error set, from the intervals `IHx = interval(Rdelta)`, `IHu = interval(U - p_u)` and `Z =
   cartProd(reduce(Rdelta, errorOrder), U - p_u)`:
   - Tensor order 2: the Hessian of each component as an interval matrix over `IHx + p_x` and `IHu + p_u` (a second derivative that
     vanishes identically is the exact 0). `H_mid` the `0.5 (inf + sup)`, `H_rad` the `0.5 (sup - inf)` of each entry;
     `error = 0.5 quadMap(Z, H_mid) + zonotope([-e, e])` with `e_i = 0.5 (dz' H_rad_i) dz`, `dz = max(|inf|, |sup|)` of `[IHx; IHu]`
     (the row `dz' H_rad` first, then times `dz`).
   - Tensor order 3: `error = 0.5 quadMap(Z, H(p_x, p_u))` plus the interval `1/6 sum_j dz_j (dz'
     T_ij dz)` over the `j` with a nonzero third derivative `T_ij` evaluated over the intervals (the
     quadratic form `(dz' T_ij) dz` first, times `dz_j`), `dz = [IHx; IHu]` (not absolute values).
   - Both: reduced to `zonotopeOrder` n generators (Girard).
4. Result: `reduce(Rtp + error, zonotopeOrder)`; the first set of `reach` (the initial set) is not reduced.

The output set follows `outputSet.m` the same way: `y0 = g(p_x, p_u)`, `J (R - p_x) + D (U - p_u) + y0`, plus the error of the
tensor order of the output equation (order 2: the interval `0.5 dz' max|H_i| dz` over `R` and `U`
themselves; order 3: the Hessian at the point maps `Z - p` and the third derivatives over the
intervals give the interval).


## STL formulas, STL intervals and specifications (PR "oracle/spec-1")

Served since oracle-20261125-3b7a35c83 (CORALean `StlOps`, `StlIntervalOps`, `StlCodec`), bit for
bit at nearest. A formula, an expression and an interval travel in CORALean's STL format
(`lean/stl.h`: the members in alphabetical order, a variable as its 0-based index), and a test
compares the dumps of the two structures. The STL builders, comparisons, expression arithmetic,
rewritings, normal forms, parts, times and isequal run on random formulas over two variables
(`test_lean_spec_stl`). `modelCheckTrace` runs on random formulas over traces sampled every 1/8
(`test_lean_spec_stl_trace`). It evaluates an integer power as the repeated product, as CORA.cpp now
does instead of `std::pow`. Every StlInterval operation runs on random intervals at tolerance 0
(`test_lean_spec_stl_interval`). The interval of an unbounded STL interval is not compared:
CORALean's upper bound is 0 there, CORA.cpp's inf. `project` and `isequal` of a specification are
those of its set (`interval.project`, `zonotope.project`, `interval.isequal`) or of its formula
(`stl.isequal`, `test_lean_spec_specification`).

## Specifications (PR "port/spec")

CORALean has `Specification` and `Specification.check` only (route b, no scalar of its own); the
operations below have no Lean definition yet, so their CORA.cpp tests are property tests. A request
would need the definition first; the oracle then serves them over a polytope `{"A","b"}`.

| op (proposed) | CORALean definition | request fields | reply |
|---|---|---|---|
| `specification.robustness` | none (`Specification.distancePolyPointCora` models `aux_distancePolyPoint` only) | `kind`, `A`, `b`, `Ae`, `be`, `p` | the signed distance; outside the set the Euclidean distance to it (CORA's three branches are no metric), the equalities as two rows each |
| `specification.inverse` | none | `kind`, the polytopes | the unsafe polytopes covering the complement of the intersection, in CORA's order (`safeSet2unsafeSet`) |

## STL on traces (PR "port/spec4")

CORALean has no definition of the trace `robustness` of `stl` (`STL.Tree.Satisfies` is the semantics over real traces, `STL.robustnessReachSetGloballyCora` one reach-set path); the oracle does not serve it. CORA.cpp follows CORA's code; the tests are values run in MATLAB's CORA and, for the nearest-point program, a reference by enumeration (quadprog is exact to 1e-8 only). The formula travels in the oracle's STL format (`lean/stl.h`).

| op (proposed) | CORALean definition | request fields | reply |
|---|---|---|---|
| `stl.robustness` | none | `phi`, `x`, `t` | the value of Definition 2.3 of Sankaranarayanan et al. on the trace, predicates by the signed distance to the unsafe sets |

## Syntax tree backward steps and logic specifications (PR "port/spec4b")

CORALean has float definitions of the backward steps of CORA's `syntaxTree`
(`SyntaxTree.funHanSinFloat`, `funHanCosFloat`, `funHanTanFloat` with `periodicFloat`,
`SyntaxTree.backpropagationFloat`), generic over the scalar with outward rounding; the oracle serves
none. CORA.cpp's contractor (`LevelSet::tighten_domain`) follows their structure with one ulp of
widening instead of directed rounding, so it is checked by the stated property (every solution in
the interval stays) and by hand cases, not bit for bit. `splitLogic` has no CORALean counterpart.

| op (proposed) | CORALean definition | request fields | reply |
|---|---|---|---|
| `levelSet.tightenDomain` (sin, cos, tan) | `SyntaxTree.backpropagationFloat`, `funHanSinFloat`, `funHanCosFloat`, `funHanTanFloat` | `eq` (expression tree), `I` (interval) | the contracted interval, or none |
| `specification.splitLogic` | none | the list of specifications | the two lists |

## Ellipsoids and constrained zonotopes (PR "oracle/sets-ellipsoid-conzono", part of #213)

Served in CORALean (tag `oracle-20261125-3b7a35c83`) and now `oracle`, bit for bit on the lean backend
(`test_lean_ellipsoid_support`, `test_lean_con_zonotope_rescale_split`):

| row | op | CORA.cpp's side |
|---|---|---|
| `ellipsoid/supportFunc_` | `ellipsoid.supportFunc` (`Ellipsoid.supportFuncUp`) | `d'(Q d)` in that order, then `d'q + sqrt(.)` |
| `ellipsoid/minkDiff` | `ellipsoid.minkDiff` with a point (`Ellipsoid.minkDiffPoint`) | `q - p`; the difference of two ellipsoids has no op |
| `ellipsoid/enclosePoints` | `ellipsoid.enclosePoints` (`Ellipsoid.enclosePointsCov` at CORA.cpp's rotations `T`, `U`) | a cloud that spans the space: `G = T U diag(nt sqrt(maxDist))`, `Q = G G'` |
| `ellipsoid/dim`, `ellipsoid/isnan`, `conZonotope/dim` | `ellipsoid.dim`, `ellipsoid.isnan`, `conZonotope.dim` | unchanged |
| `conZonotope/rescale` | `conZonotope.rescale` at the factor ranges of the linear programs | the radius `max(hi - m, m - lo)` |
| `conZonotope/split` | `conZonotope.split` with the interval `I` (`ConZonotope.splitWith`) | CORA.cpp's interval cut by `Interval::split` |
| `conZonotope/intersectStrip` | `conZonotope.intersectStrip` at a given gain | `G - L (C G)` for a given gain; the gains of the methods have no op |
| `conZonotope/reduce` | `conZonotope.reduce` | unchanged (already in CORALean's layout) |

Negated zero entries of the agreement and strip rows are built as `+0` (`0 - G`, `diag(-phi)`), as the
oracle reads them. The other rows of both classes stay `property` or `ported`: an LP, SDP or Eigen
factorization (contains, ellipsoidNorm, norm, radius, volume, generators, zonotope, interval, center,
isFullDim, supportFunc_ of a constrained zonotope), a certificate that is sufficient only, another set
in CORALean (vertices, zonoBundle, plus of ellipsoids), or a layout whose CORA-order float definition
CORALean lacks (convHull, enclose, quadMap, cubMap of constrained zonotopes).
## Polygons (PR "port/polygon")

CORALean's `Polygon` is a list of convex vertex pieces (`SetUnion (VPolytope (Vec 𝕋 2))`). The maps,
sums, hull, interval, support bound and predicates are served (`polygon.*`) and tested bit for bit.
The rows below have CORALean float definitions that are outer sets, not CORA's polyshape results, so
CORA.cpp computes them by exact clipping of the convex pieces and checks the defining properties.
They are listed under "Not comparable with CORALean" in docs/coverage/out-of-scope.md. A bit-exact
test needs a CORALean float definition of convex clipping (Sutherland-Hodgman with its crossing
points).

| op (proposed) | CORALean definition today | request fields | reply |
|---|---|---|---|
| `polygon.and` | `Polygon.and`: the box of each pair of pieces' boxes | `pgon`, `pgon2` | `pgon`: every pair of pieces clipped |
| `polygon.subtract`, `mldivide` | `Polygon.subtract`: pieces cut to boxes | `pgon`, `pgon2` | `pgon`: one part per edge of each subtracted piece |
| `polygon.volume` | `Polygon.volume`: the area of the box | `pgon` | `value`: the area of the pieces made disjoint |
| `polygon.triangulation` | `Polygon.triangulation`: every vertex triple of every piece | `pgon` | `pieces`: the fans of the disjoint parts |
| `polygon.center` | none (`Polygon.regionCenter` is real and noncomputable) | `pgon` | `c`: the centroid |

Not supported yet: holes. CORA reads a region inside another as a hole, while `Polygon(V)` refuses a
nested region (`Error::not_supported`). CORALean has no boundary form of a polygon either, so a hole
would be a set of pieces that cover the ring.

## Constrained polynomial zonotopes (PR "port/con-poly-zono", part of #213)

`ConPolyZono` composes a `PolyZonotope` (c, G, E, GI, id) and a `PolyLevelSet` (CORALean's
constraint object: the rows `A mu_EC(a) = b` on the unit box), as CORALean's `ConPolyZono`. Served
in CORALean (tag `oracle-20261125-04158bd38`, `conPolyZono.*`) and `oracle`, bit for bit on the lean
backend (`test_lean_con_poly_zono`, `test_lean_con_poly_zono_split`):

| row | op | CORA.cpp's side |
|---|---|---|
| `conPolyZono` (Z, pZ, cZ), `origin`, `empty`, `dim`, `center` | `ofZonotope`, `ofPolyZonotope`, `ofConZonotope`, `origin`, `empty`, `dim`, `center` | stored as given; a zonotope's generators dependent; a constrained zonotope's rows on the identity monomials, `b + 0` |
| `mtimes`, `plus`, `exactPlus`, `cartProd_` | `mtimes`, `plus`, `exactPlus`, `cartProd` | `PolyZonotope::linear_map`; the blocks of CORALean's `plusE` and `genBlockDiag` |
| `and_` | `and` (`ConPolyZono.intersection`) | both made dependent; the agreement rows `[G1', 0 - G2']`, `(c2 - c1) + 0` |
| `linComb`, `convHull_` | `linComb`, `convHull` | `PolyZonotope::linear_combination`; the hull's `n + 1` copies and weight row (`convHullSingle`), the sets made dependent first |
| `project`, `lift_` | `project`, `lift` | the coordinates taken |
| `compact_`, `reduce` | `compact`, `reduce` (girard) | `PolyZonotope::compact_gens` and `PolyLevelSet::compact`; the stable ranking of `[G; GI]` |
| `split`, `getSubset`, `splitDepFactor`, `splitLongestGen` | `split` with the interval `I` (`ConPolyZono.splitWith`), `getSubset`, `splitDepFactor`, `splitLongestGen` | CORA.cpp's interval cut at `(inf + sup) / 2`, each half's zonotope; the binomial terms of CORALean's `getSubset`, unmerged, a zero term `+0` |
| `interval`, `zonotope`, `polyZonotope`, `isequal`, `representsa_` (point) | the same names | `c -+ sum |G| -+ sum |GI|`; `zonotope("drop")`: both blocks side by side |

The op `zonotope` is CORALean's `ConPolyZono.zonotope`, which ignores the exponents and the constraints; CORA's `zonotope(cPZ, method)` contracts the factor domain first and is `property` (MATLAB values, `test_con_poly_zono_zonotope`) until CORALean defines it.

Not served, and so `property` or not ported: `supportFunc_` (CORALean's bound takes a bound of the
dependent part as an argument; CORA.cpp's is the zonotope's), `vertices_`/plot (split pieces drawn as
zonotopes), `or` (CORALean's union has a slack row), `quadMap` (the error interval absorbed),
`minkDiff`, `isFullDim`, `contains_`, `isIntersecting_`, `enclose`, `reduceConstraints` and
`randPoint_` (`rescale`, `quadMap` and the conversions to `conZonotope`, `ellipsoid` and `polytope`
are ported since PR "polyzono-rest-46", below). `interval -> conPolyZono` is CORA.cpp's through the
interval's zonotope; CORALean's `Interval.conPolyZono` is the point `0` with the interval as its
error interval.

## The rest of the polynomial zonotopes (PR "polyzono-rest-46", part of #46)

The oracle (tag `oracle-20261215-6b1de9859`) now serves `polyZonotope/conPolyZono`,
`polyZonotope/taylm`, `taylm/polyZonotope`, `taylm/conPolyZono`, `polyZonotope/split`,
`conPolyZono/quadMap` and `conPolyZono/rescale`; they are `oracle` rows (bit for bit at `nearest`,
`test_lean_poly_zonotope_split`, `test_lean_taylm_poly_zonotope`,
`test_lean_con_poly_zono_quad_rescale`). `rescale` takes the contracted domain of CORA.cpp's
`priv_contract_poly` in the request. The rows below have a CORALean float or bound definition that
the oracle does not serve (and CORALean's reason); CORA.cpp tests them by their properties (the
result contains random points of the set, the identities hold at sample factors). Each is oracle
debt until served.

| row | CORALean definition | request fields | reply | why it is not served |
|---|---|---|---|---|
| `polyZonotope/containsPointSet` | `PolyZonotope.containsPointSet` (float) | `pZ`, `points`, `splits`, `order` | `res` | CORA's `contains(..., 'exact')` of every reduced zonotope is a halfspace test with a tolerance |
| `polyZonotope/addedTermsHessian` | `PolyZonotope.addedTermsHessian` (float) | `pZ`, `id_diff`, `id_param`, a point | the Hessian at the point | CORA.cpp's `tensor::Expr` derivatives are evaluated in their own order |
| `polyZonotope/polytope` | `PolyZonotope.hPolytope`, `vPolytope` (bound) | `pZ` (and directions) | `P` | the corner hull and the template form bound by sampled extreme points |
| `polyZonotope/ellipsoid` | `PolyZonotope.ellipsoid` (bound) | `pZ`, `method` | `E` | CORA's frame is an eigendecomposition (principal axes) |
| `conPolyZono/conZonotope` | `ConPolyZono.conZonotope` (bound) | `cPZ`, `method` | `cZ` | the contractor forms (`extend`, `linearize`) are not yet in CORALean's order |
| `conPolyZono/polytope` | `ConPolyZono.hPolytope`, `vPolytope` (bound) | `cPZ` | `P` | the polytope of `conZonotope`, sampled extreme points |
| `conPolyZono/ellipsoid` | `ConPolyZono.ellipsoid` (bound) | `cPZ`, `method` | `E` | the frame is an eigendecomposition |

`polyZonotope/approxVolumeRatio` has no CORALean definition: CORA.cpp's is `ported` (a heuristic
with no guarantee about the set).

## Discrete-time linear systems, conformance and identification (PR "dyn/conform-identify", part of #213)

CORA.cpp's `LinearSysDT` (`include/cora/dynamics/linear_sys_dt/`) has the operations below;
CORALean has their definitions, the oracle does not serve them. Until then the rows are oracle debt
and their tests are property tests and comparisons with MATLAB CORA.

| op (proposed) | CORALean definition (`src/CORALean/ContDynamics/`) | request fields | reply |
|---|---|---|---|
| `linearSysDT.computeGO` | `LinearSysDT.computeGOFloat` (`LinearSysDT/Operations/ComputeGOFloat.lean`; interval matrices, points at `nearest`) | `A`, `C`, `D` (matrices), `nk` | `A`, `C` (lists of `nk` matrices), `B`, `D` (`nk` lists of `nk` matrices, `j` inner) |
| `linearSysDT.simulate` | `LinearSysDT.simulate` (`LinearSysDT/Operations/Simulate.lean`) | `A`, `B`, `c`, `C`, `D`, `k`, `x0`, `u` (matrix, a column per step) | `x`, `y` (matrices, a column per time point) |
| `linearSysDT.reach` | `LinearSysDT.reach` (`LinearSysDT/Operations/Reach.lean`) with the float sets of the zonotope | `A`, `B`, `c`, `R0`, `U` (zonotopes), `uTrans` (a column per step), `K`, `zonotopeOrder` | `R` (list of zonotopes) |
| `linearSys.linearSysDT` | `LinearSys.discretizeEnclosureFloat` (`LinearSys/...`: an enclosure of the exponential, not CORA's series) | `A`, `B`, `dt`, `eta` | `A`, `B` as interval matrices (a containment test, `*_enclosure`, not bit-exact: CORA.cpp takes one exponential) |
| `linearSysDT.identify` (`dmd`) | `LinearSysDT.identify`, `identifyCandidate` (`LinearSysDT/Operations/Identify.lean`; real, the SVD as input) | `x`, `xNext`, `u` (matrices), `V`, `s`, `W` (the SVD), `dt` | `A`, `B`, `c` of the chosen rank, the errors of every rank |
| `linearSysDT.isconformDyn` | `LinearSysDT.IsConformDyn`, `conformReach`, `nominalState` (`LinearSysDT/Definitions/IsConformDyn.lean`; a proposition) | a float check of the containment of the deviations in `conformReach` would be needed | `conform` (bool), the deviations |

## Nonlinear identification and the ARX models (PR "dyn/conform-identify-2", part of #213)

CORA.cpp's `NonlinearSysDT.identify`, `NonlinearSys.identify`, `LinearARX`, `NonlinearARX` and
`LinearSysDT.linear_arx` (`include/cora/dynamics/linear_arx/`, `nonlinear_arx/`) have the
operations below; CORALean has their definitions, the oracle does not serve them. Until then the
rows are oracle debt and their tests are property tests and comparisons with MATLAB CORA.

| op (proposed) | CORALean definition (`src/CORALean/ContDynamics/`) | request fields | reply |
|---|---|---|---|
| `linearARX.simulate` | `LinearARX.simulate` (`LinearARX/Operations/Simulate.lean`) | `Abar` (`p` matrices), `Bbar` (`p + 1` matrices), `y0` (the window, `p q`), `u` (a column per time point) | `y` (a column per time point) |
| `linearARX.computeGO` | `LinearARX.computeGOFloat` (`LinearARX/Operations/ComputeGOFloat.lean`; interval matrices, points at `nearest`) | `Abar`, `Bbar`, `nk` | `C` (`nk` matrices), `D` (`nk` lists of `nk` matrices) |
| `linearARX.reach` | `LinearARX.reachOutExact` (`LinearARX/Definitions/ReachOutExact.lean`; a set, real) | `Abar`, `Bbar`, `Y0`, `U` (zonotopes), `u`, `nk` | the output zonotopes (a containment test, `*_enclosure`, until a float definition exists) |
| `linearARX.identify` (`dmd`) | `LinearARX.identify`, `identifyCandidate`, `identifyRegressor` (`LinearARX/Operations/Identify*.lean`; real, the SVD as input) | `y`, `u` (a column per time point, per trajectory), `p`, the SVD of the regressors | `Abar`, `Bbar` of the chosen rank, the errors of every rank |
| `linearSysDT.linearARX` | `LinearARX.ofObserver`, `LinearARX.ofCharpoly` (`LinearARX/Operations/OfObserver.lean`, `OfCharpoly.lean`; real) | `A`, `B`, `C`, `D`, `p` (observer) | `Abar`, `Bbar` (a tolerance test: CORA.cpp's observer form is one of the deadbeat models) |
| `nonlinearARX.simulate` | `NonlinearARX.simulate` (`NonlinearARX/Operations/Simulate.lean`) | `f` (the expression tree of `Expr::to_json`), `q`, `m`, `p`, `y0`, `u` | `y` |
| `nonlinearARX.computeGO` | `NonlinearARX.computeGOFloat` (`NonlinearARX/Operations/ComputeGOFloat.lean`) | `f`, its Jacobian, `y0`, `u`, `nk` | `C`, `D`, `E` |
| `nonlinearARX.nonlinearSysDT` | `NonlinearARX.toNonlinearSysDTFloat` (`NonlinearARX/Operations/ToNonlinearSysDTFloat.lean`) | `f`, `q`, `m`, `p`, a state and an input | the step of the converted system |
| `nonlinearSysDT.identify` (`dmd`) | `NonlinearSysDT.identify`, `identifyCandidate` (`NonlinearSysDT/Operations/Identify*.lean`; real, phi and the SVD as input) | the data points, the templates as expressions, the SVD | Theta of the chosen rank, the errors of every rank |
| `nonlinearSys.identify` (`dmd`) | `NonlinearSys.identify`, `identifyCandidate` (`NonlinearSys/Operations/Identify*.lean`; real) | as above, with the derivatives and the times | as above (CORA.cpp ranks by Runge-Kutta steps, CORALean by its own `lt`) |

## Conformance of nonlinear systems, its options, hybrid identification (PR "dyn/conform-identify-3", part of #213)

CORA.cpp's `NonlinearSysDT.general_output_model` and `conform`, the outlier search of `conform`,
`LinearARX.conform` and `NonlinearARX.conform` have CORALean definitions for the parts below; the
oracle does not serve them. Until then the rows are oracle debt and their tests are property tests
and comparisons with MATLAB CORA. `HybridAutomaton.simulate`, `identify`, `best_initial_location`,
The active-set program of `"frob"` and k-means have no CORALean definition (CORA.cpp only).

| op (proposed) | CORALean definition (`src/CORALean/ContDynamics/`) | request fields | reply |
|---|---|---|---|
| `nonlinearSysDT.computeGO` | `NonlinearSysDT.computeGOFloat` (`NonlinearSysDT/Operations/ComputeGOFloat.lean`; interval matrices, points at `nearest`) | `f`, `g` (expression trees of `Expr::to_json`) with their Jacobians, `x0`, `u` (a column per time point), `nk` | `C` (`nk` matrices), `D` (`nk` lists of `nk` matrices), `y` |
| `conform.searchOutliers` | `Conform.searchOutliers` (`Conform/Operations/SearchOutliers.lean`; the cost and the boundary points as arguments, with `searchOutliers_optimal`) | the costs and boundary test cases of the nodes (a replay of CORA.cpp's programs) | the least leaf cost and its outliers |
| `nonlinearARX.conform` (the window selection) | `Conform.narxE`, `narxAext`, `narxBext` (`Conform/Operations/Narx*.lean`) | `q`, `p`, `m` | the selection matrices of the window |

## Probabilistic zonotopes (PR "probzono-46", part of #46)

`ProbZonotope` composes a `Zonotope` (the means) and the covariance `Sigma` as a matrix, with
`gamma`; CORALean's float `ProbZonotope` (`src/CORALean/ContSet/ProbZonotope/Float/`) keeps the
covariance as an interval matrix. Since `oracle-20261215-d56273a2a` (CORALean !995; op class `probZonotope`,
operand `{"Z", "cov"}`) the oracle serves the constructor (the generators one per column), `plus`,
`mtimes`, `abs`, `project`, `reduce`, `mean`, `sigma` and `representsa`, bit for bit at `nearest`
(`test_lean_prob_zonotope`), and `zonotope`, `interval`, `sup`, `max`, `vertices` and `polytope` as
outer bounds at every dtype, which CORA.cpp's answer lies inside at `binary64`
(`test_lean_prob_zonotope_enclosure`: CORALean's radius is `m sqrt(n Sigma_ii)` per coordinate,
CORA.cpp's takes the eigenvectors of `Sigma`). The oracle has no op for `from_covariance`.

The rows that stay oracle debt, with CORALean's reasons:

| op (proposed) | CORALean definition (`Float/Operations/`) | request fields | reply | why not served |
|---|---|---|---|---|
| `probZonotope.generators`, `pyramid` | `PyramidOuter`, `PyramidNotGeProb` (proved, no float definition) | `P` (and `m`, `Q`) | the generators, the probability | they use `eigh` of `Sigma` (Eigen's iteration), which no float operation of CORALean computes |
| `probZonotope.enclose` | `ProbZonotope.enclose` (`Enclose.lean`) | `P`, `Ar` (matrix), `Rtrans` (vector) | `Z`, `cov` | CORA.cpp maps the confidence set through `expm` (Eigen's Pade solve), CORALean's float `enclose` maps the means alone, so the two neither agree nor nest |

`probReduce` is the identity in CORALean and CORA.cpp (out of scope, docs/coverage/out-of-scope.md).
`pyramid` and `generators` have real definitions and theorems (`PyramidOuter`, `PyramidNotGeProb`)
but no float definition; `enclosingProbability`, `randPoint_`, `generateRandom` and `display` are
out of scope in CORALean.

## Logic signals and atomic propositions (PR "spec-signals", #598)

The oracle serves no signal operation, so these rows are tested by properties (seeded random
signals on the grid of halves, the semantics checked at the eighths) and CORA's unit-test values.
A signal is `{"timePoints", "values"}` (point-segment, values per point and interval after it,
`0/1`, Kleene `0..2`, four-valued `0..3` in CORA's codes) or `{"time", "value"}` (finite); an
interval is `{"lb","ub","lc","rc"}`. All definitions are under `src/CORALean/Specification/`.

| op (proposed) | CORALean definition | request fields | reply |
|---|---|---|---|
| `kleene.{and,or,not,fromBool}` | `Kleene.and` (`Kleene/Operations/And.lean`), `Kleene.or` (`Or.lean`), `Kleene.not`, `Kleene.fromBool` (`Basic.lean`) | `a`, `b` | `value` |
| `fourValued.{and,or,not,fromBool,fromKleene}` | `FourValued.and` (`FourValued/Operations/And.lean`), `FourValued.or` (`Or.lean`), `FourValued.not` (`Not.lean`), `FourValued.fromBool`, `FourValued.fromKleene` (`Basic.lean`) | `a`, `b` | `value` |
| `pointSegmentSignal.{at,indicator,set,combine,findIntervals,findLast,allTrue,anyTrue,cutAtFirstFallingEdge}` | `PointSegmentSignal.at`, `.indicator`, `.set`, `.combine`, `.findIntervals`, `.findLast`, `.allTrue`, `.anyTrue`, `.cutAtFirstFallingEdge` (`PointSegmentSignal/Operations/<Name>.lean`), `.not`, `.eq` (`Basic.lean`) | `sig`, the interval, `value` or the operation by name (`and`, `or`, `xor`) and `sigs` | `sig`, `intervals`, `value`, or `time` and `closed` |
| `pointSegmentSignal.until` | `PointSegmentSignal.until` (`Until.lean`), the float form `PointSegmentSignal.untilFloat` (`UntilFloat.lean`, inward rounding: bit-exact only where the shifts are exact) | `lhs`, `interval`, `rhs` | `sig` |
| `kleeneSignal.{at,indicator,set,not,and_,or_,combine,findIntervals,fromBoolSignal,toBoolSignal,until}` | `KleeneSignal.at`, `.indicator`, `.set`, `.not`, `.fromBoolSignal`, `.eq` (`KleeneSignal/Operations/Basic.lean`), `.and_`, `.or_`, `.combine`, `.findIntervals`, `.toBoolSignal`, `.until`/`.untilFloat` (`<Name>.lean`) | as above, `mapUnknownTo` | `sig`, `intervals`, `value` |
| `fourValuedSignal.{at,indicator,uniformSignal,set,not,and_,or_,combine,findIntervals,fromKleeneSignal,toKleeneSignal,merge,conclusiveInterval,until}` | `FourValuedSignal.at`, `.indicator`, `.uniformSignal`, `.set`, `.not`, `.fromKleeneSignal`, `.eq` (`FourValuedSignal/Operations/Basic.lean`), `.and_`, `.or_`, `.combine`, `.findIntervals`, `.toKleeneSignal`, `.merge`, `.conclusiveInterval`, `.until`/`.untilFloat` (`<Name>.lean`) | as above, `ignore`, `mapInconclusiveTo` | `sig`, `intervals`, `interval`, `value` |
| `finiteSignal.{mk,at,combine,cutoff,findIntervals,indicator,max,set,until}` | `FiniteSignal.mk` (`FiniteSignal/Operations/Mk.lean`), `.at`, `.combine`, `.cutoff`, `.findIntervals`, `.indicator`, `.max`, `.set?` (`<Name>.lean`), `.until?` (`Until.lean`, Boolean) and `.untilFloat` (`UntilFloat.lean`) | `time`, `value`, the interval, `dur`, the operation by name, `low`, `up` | `sig`, `intervals`, `value` |
| `tentativeKleeneSignal.{emptySignal,observe,setInvalid,getInterval}` | `TentativeKleeneSignal.emptySignal`, `.setInvalid` (`TentativeKleeneSignal/Operations/Basic.lean`), `.observe`, `.getInterval`, `.toFourValued` (`<Name>.lean`) | `canBeTrue`, `canBeFalse`, the interval, `value` | `canBeTrue`, `canBeFalse` or `sig` |
| `finiteKleeneSignalBuilder.{mk,setPossiblyTrue,setPossiblyFalse,kleeneSignal}` | `FiniteKleeneSignalBuilder.mk`, `.setPossiblyTrue`, `.setPossiblyFalse`, `.kleeneSignal` (`FiniteKleeneSignalBuilder/Operations/<Name>.lean`) | `dur`, the intervals marked true and false, in order | `sig` |
| `atomicProposition.{containsLoc,evaluatePoint,canBeTrue,canBeFalse}` | `AtomicProposition.containsLoc` (`AtomicProposition/Operations/Basic.lean`), `.evaluatePoint`, `.canBeTrue`, `.canBeFalse` (`<Name>.lean`) | the set (zonotope, polytope), `dims`, `locs`, `x` or `S`, `loc` | `value` |

## The float primitives and the exponent algebra (PR "cert-batch3", part of #602)

Needs an oracle tag that includes the CORALean MR of this batch (`floatPrimitives.calls`,
`polyZonotope.mul`, `polyZonotope.compactGens`).

| op | tested | against |
|---|---|---|
| `floatPrimitives.calls` | bit for bit, `nearest` | `MatExp.factorialDown`, `powUp`, `taylorCoeffBounds`, `expRemainderBound`, `corrCoeffLowTight` (and the Bernoulli bound outside order 2 to 1024), `half^[s]`, `normUpperBound` (interval and dense), `Interval.smul` (the box and the number scaling), `Interval.matMul` and `matMulUp`, `absolute`, `maximum`, `minimum`, `half`, `sumUp`, `maximumOver`, and the interval `plus`, `minus`, negation, meet, `times`, square on seeded finite inputs: `priv_float_scalars.h`, `priv_krylov_rounding.h`, `scalar_interval.h` (`test_lean_float_primitives`) |
| `polyZonotope.mul` | bit for bit | `PolyZonotope.mul`: `priv_multiply`, the products of all pairs of columns with the center, the exponents added (`test_lean_poly_zonotope_exponents`) |
| `polyZonotope.compactGens` | bit for bit | `PolyZonotope.compactGens`: `priv_least_equal_column` through `compact_gens`, on sets that keep their equal columns |

Where CORA.cpp's primitives differ from CORALean's and the test stays off the difference (the first
one is deliberate): a `0 * Inf` corner is 0 in `times_zero_inf` and the interval product
(`priv_times`) and NaN in `Interval.mulLo`; `priv_float_halved` of a subnormal result is the
subnormal where `half` is NaN; `priv_float_corr_coeff_low(0)` is `-1` where `i - 1` is `0` in the
naturals (no caller passes 0); the signed zero is not on the wire. `priv_lin_comb` orders its
generators as the closed-form step does and is compared through `test_lean_linear_sys_closed_form_step`.
A group of polynomial-zonotope columns that sums to zero is kept by CORA's constructor and the
oracle's, and dropped by CORA.cpp's (`docs/cora-differences.md`); `test_lean_poly_zonotope_exponents`
compares it after `compact`.

## Symbolic expressions (PR "cert-batch7", part of #602)

Needs an oracle tag that includes the CORALean MR of this batch (`global.expr`).

| op | tested | against |
|---|---|---|
| `global.expr` | bit for bit, `nearest` | `ExprData.plusFloat`, `minusFloat`, `timesFloat`, `rdivideFloat`, `negFloat`, `powIntFloat`, `powRealFloat` (the folding constructors of `operators.cpp`, `plus.cpp`, `times.cpp`, `rdivide.cpp`, `pow.cpp`, `expr.cpp`, `basic.cpp`) and `diffFloat` (`diff.cpp`): every tree and every error; `evalFloat`, `evalMatrixFloat` (`Evaluator<Tensor>`, `priv_apply`, `priv_power`, `eval`, `eval_tensor`, `eval_matrix`, `variable_columns`) and `encloseFloat`, `encloseNonzeroFloat` (`Evaluator<Range>`, `priv_div`, `priv_pow`, `priv_rpow`, `priv_trig`, `priv_tan`, `priv_has_peak`; `square` of a range against the range of `x^2`) on the fields, Jacobians and Hessians of nonlinear systems (`test_lean_expr`) |

The oracle refuses the machine's `std::pow` (a real power other than 1/2, at a point or over a box)
and `std::atanh`; those values are not compared, and every other value is. A zero is compared up to
its sign and a NaN up to its payload: the wire's scalars carry neither. `to_json` and `to_string`
print an expression and are not compared.

### The normalization and first compaction of a polytope's rows

Needs the same oracle tag (`polytope.compactRows`).

| op | tested | against |
|---|---|---|
| `polytope.compactRows` | bit for bit, `nearest` | `HalfspaceRows.normalizeOffsetsFloat`, `normalizeRowsFloat`, `equalityToInequalityFloat`, `compactZerosFloat`, `compactToEqualityFloat` (`priv_normalize_offsets`, `priv_normalize_rows`, `priv_equality_to_inequality`, `priv_compact_zeros`, `priv_compact_to_equality` of `priv_compact.cpp`) on seeded rows with zero rows, opposite pairs and equalities, at two tolerances (`test_lean_polytope_compact_rows`) |

A zero is compared up to its sign. The relative branch of `within_tol` never decides here: every
test compares with 0.

### The sets of a partitioned state

Needs the same oracle tag (`zonotope.encloseCut`).

| op | tested | against |
|---|---|---|
| `zonotope.encloseCut` | bit for bit, `nearest` | `Zonotope.encloseCut`: `Zonotope::enclose` in its generator order (`zonotope.enclose` is CORALean's sound `linComb`, in another order) |
| `zonotope.project`, `cartProd`, `mtimes`, `mtimesInterval`, `plus`, `origin`, `encloseCut` | bit for bit, `nearest` | called in `priv_block.cpp`'s order (the own block first): `priv_decompose`, `priv_recompose`, `priv_block_mtimes`, `priv_block_plus`, `priv_block_enclose`, `priv_block_origin` (`test_lean_block_ops`) |

### The derivatives of nonlinear systems

Needs the same oracle tag (`global.expr` with `system`).

| op | tested | against |
|---|---|---|
| `global.expr` with `system` | bit for bit, `nearest` | `ExprData.systemDerivativesFloat`, `thirdDerivativesFloat` (`NonlinearSys`: the constructor's Jacobian and Hessian, the third derivatives on first use) and `jacobianFloat`, `secondDerivativesFloat` (`NonlinDASys`), evaluated by `dynamics` (one point and a batch), `jacobian`, `hessian`, `enclosure`, `hessian_enclosure`, `third_order_enclosure`, and for the DAE `dynamics`, `constraints`, `jacobian`, `hessian_enclosure` (`test_lean_system_derivatives`) |

No system of the test raises while differentiating, so the order of the errors is not exercised.

### Trajectories

Needs the same oracle tag (`global.trajectory`).

| op | tested | against |
|---|---|---|
| `global.trajectory` | bit for bit, `nearest` | `TrajectoryFloat.lean`: the constructor (time points, sampling time, constant steps, counts, checks), `from_points`, `points_at`, `initial_state`, `data_points` (finite differences), `uniform_time_step` (linear interpolation) and `concat` (NaN padding) (`test_lean_trajectory`) |

Whether an operation raises is compared, not its message. The constructor's checks of the array
shapes are not modelled: no request breaks them. A NaN agrees up to its payload. `display` and
`operator<<` print and are not compared. The hybrid locations are not part of the model.

## Analyzers, RTL and STL model checking (PR "spec-analyzers", #598)

The oracle serves the RTL formulas, both analyzers of reachable sets and trajectories, the online
analyzer, `polytope2stl`, `in`, `convert2set`, `consistentTimeStep`, `sampledTime` and `stl2rtl`
(CORALean's `Ops/RtlOps.lean`, `AnalyzerOps.lean`, `OnlineAnalyzerOps.lean`, `StlOps.lean`;
`test_lean_spec_analyzers` bit for bit, the analyzers' sets boxes; `test_lean_spec_sampled` the
windows in steps, sampled time and RTL on random nested formulas); the other rows are tested by
properties (seeded random formulas and trajectories; the verdict on a reachable set of point sets is
the verdict of the trace) and CORA's unit-test cases. A formula is the STL record of
`Stl::to_string`; a reachable set is the JSON record of `ReachSet`; a signal as in the section
above. All definitions are under `src/CORALean/Specification/`. The STL rows evalPredicates, masks,
evaluateSignal, combineAtomicPropositions and modelCheckReachSet have no definition and are
formalization requests as well.

| op (proposed) | CORALean definition | request fields | reply |
|---|---|---|---|
| `rtl.{rtl,and,or,next}` | served: `Rtl.all`, `Rtl.and?`, `Rtl.or?`, `Rtl.nextFloat?` (`Rtl/Operations/<Name>.lean`; the test draws exact multiples of 0.5 and clear non-multiples, as CORA's 1e-8 test is one-sided) | `phi` or `lhs`, `rhs`, `time` | the formula, or none |
| `reachSetAnalyzer.{reachSetAnalyzer,analyzeTimeInterval,analyzeSingle,analyze,signals}` | served: `ReachSetAnalyzer.mk?`, `.analyzeTimeInterval`, `.analyzeSingle`, `.analyze`, `.signals` (`ReachSetAnalyzer/Operations/<Name>.lean`), the sets boxes | `aps` (name, set, locations), `dur`, `masks`, the reachable set | the Kleene signals by name |
| `trajectoryAnalyzer.analyze` | served: `TrajectoryAnalyzer.analyze` (`TrajectoryAnalyzer/Operations/Analyze.lean`), the propositions boxes | `aps`, `dur`, `t`, `x`, `loc` | the Boolean signals by name |
| `onlineAnalyzerNode.{mk,observeSet,propagate,setPropagated}` | through `onlineReachSetAnalyzer` only; `OnlineAnalyzerNode.mk?`, `.observeSet`/`.observeSetFloat`, `.propagate`/`.propagateFloat`, `.setPropagated`/`.setPropagatedFloat` | the node, the set, the interval, the location, the signals of the children | the node and the propagated interval |
| `onlineReachSetAnalyzer.{onlineReachSetAnalyzer,observeSet,forcePropagation,getVerdict}` | served at `nearest`: `OnlineReachSetAnalyzer.mk?`, `.observeSetFloat`, `.forcePropagationFloat`, `.getVerdict`, the propositions boxes | `phi`, `propFreq`, a list of observations (set, interval, location) | the verdict (`0..3`) |
| `stl.{consistentTimeStep,sampledTime,stl2rtl}` | served at `nearest`: `STL.Tree.scaleTimeFloat`, `sampledTimeFloat` (CORA.cpp's `Rewriter` without predicate tables), `stl2rtlFloat` (`STL/Operations/Tree<Name>Float.lean`); `tol` is `kStepMultiple` | `phi`, `dt`, `tol`, `nnf`, `isSampled` | the formula, or the RTL formula and its clauses |
| `stl.evalPredicates` (and `sampledTime` with tables) | none: the tables are read by the identifiers of the parts, which `STL.Tree` does not carry through the rewriting | `phi`, the predicate tables | the formula |
| `stl.convert2set` | served at `nearest` for a linear predicate: `STL.Tree.convert2setFloat` (`STL/Operations/TreeConvert2setFloat.lean`, CORA.cpp's `aux_affine` rounded in its order); the level set of a nonlinear predicate not | `phi` | the polytope |
| `stl.{masks,evaluateSignal,combineAtomicPropositions}` | none | `phi`, `dom`, `val`, the signals, `dur` | the masks, the signal, the formula |
| `stl.modelCheckReachSet` | none | `phi`, the reachable set, `method` | `true`/`false` |
| `stl.nonlinearOperator` | none: `STL/Definitions/Expr.lean` does not model the functions `sin`, ..., `tanh` | the expression with `op`, a state | the value of the expression, the truth of a comparison of it |
| `stl.{in,polytope2stl}` | served: `STL.Tree.inFloat`, `polytope2stlFloat` in CORA.cpp's row order (`A`, then `Ae <=`, then `Ae >=`; `STL/Operations/Tree<Name>Float.lean`); the set's polytope by `Interval.hPolytope`, `Zonotope.hPolytopeFacets`, `ZonoBundle.hPolytopeAll` (a zonotope bit for bit on the lean pass) | the set, the state names | the formula |
| `levelSet.tightenDomain` (every syntax-tree node) | `SyntaxTree.backpropagationFloat` with `funHan<Op>Float` of every operation | `eq` (expression tree), `I` (interval) | the contracted interval, or none |

## Set-based observers (PR "observers", #615)

Needs the oracle tag of the CORALean MR that adds `linearSysDT.observeStripBased`,
`observePropagation` and `observeInterval` (`Ops/LinearSysDTOps.lean`, `nearest` only): CORALean
definitions in CORA.cpp's order with `c`, `k`, `D`, `E`, `F` and a noise set off the origin
(`LinearSysDT/Operations/Observe*CoraFloat.lean`, the data `ObserveDataCoraFloat`).

| observers | tested | against |
|---|---|---|
| FRad-A, PRad-A to PRad-D, FRad-B, VolMin-B | bit for bit, `nearest` | `observeStripBasedCoraFloat` (`test_lean_linear_sys_dt_observe`); FRad-B's gains (an inverse) and VolMin-B's choices (singular values) recomputed by the test from CORA.cpp's estimates and sent as inputs |
| PRad-E, Nom-G, FRad-C | bit for bit, `nearest` | `observePropagationCoraFloat`; FRad-C's gains (a solve) as inputs |
| Hinf-G | bit for bit, `nearest` | `observeIntervalCoraFloat` |

Still debt:

| op (proposed) | CORALean definition | request fields | reply |
|---|---|---|---|
| VolMin-A | `observeStripBased` with `cut: columns` would take the gains, but `alamo-volume` solves a linear program per strip inside `Zonotope::intersect_strip` and CORA.cpp does not expose the gain, so a test cannot send it | as `observeStripBased` | `R` |
| `linearSysDT.observeEso` | `LinearSysDT.observeEsoA`, `observeEsoB` (`ObserveEsoA.lean`, `ObserveEsoB.lean`; real only, a float version in CORA.cpp's order is missing) at the trace-optimal `p` | `A`, `B`, `C`, `R0`, `W`, `V` (ellipsoids), `u`, `y` | `R`: the ellipsoids |
| `linearSysDT.observeCzn` | CZN-A and CZN-B: a float definition in CORA.cpp's order (`conZonotope` intersection with the strips, the gain by a solve as input) is missing | `A`, `B`, `C`, `R0`, `W`, `V`, `u`, `y`, the gains | `R`: the constrained zonotopes |

## The continuous-time system of a discrete-time one (PR "observers", #615)

| op (proposed) | CORALean definition | request fields | reply |
|---|---|---|---|
| `linearSysDT.linearSys` | `LinearSysDT.toLinearSys` (`src/CORALean/ContDynamics/LinearSysDT/Operations/ToLinearSys.lean`): real only, CORA's `(A_d - I)^-1` branch, the logarithm an argument; a float logarithm of `[A_d B_d; 0 I]` (inverse scaling and squaring, as CORA.cpp computes it) is missing | `A`, `B`, `C`, `dt` | `A`, `B`, `C` of the `LinearSys` |

## Ellipsoid cuts, distances and directions (PR "ellipsoid-port", part of #617)

CORALean has no definition of these yet (its ellipsoid operations are point cuts, strips, sums by
Halder's weights and the factor-based float definitions). Each row needs a definition in
`Ellipsoid/Real/Operations` or `Float/Operations` before the CORA.cpp test can become an oracle
test; until then the tests compare by containment of sampled points and CORA's printed values
(`tests/sets/ellipsoid/test_ellipsoid_*`), and the coverage rows are oracle debt.

| op | needs | CORA.cpp test |
|---|---|---|
| `ellipsoid/and_` (hyperplane, halfspace, `priv_andHyperplane`, `priv_andPolytope`) | the section and the two caps of the unit ball and their affine images | `test_ellipsoid_intersect_cut` |
| `ellipsoid/and_` (two ellipsoids, `priv_andEllipsoidOA`, `priv_rootfnc`, `priv_compIntersectionParam`) | the Kurzhanski-Varaiya family, the derivative of its volume and its least-volume member | `test_ellipsoid_intersect_cut` |
| `ellipsoid/distance` (`priv_distanceHyperplane`, `priv_distanceEllipsoid`, `priv_distancePolytope`) | the signed distances and the least measure of one ellipsoid against another (secular equation) | `test_ellipsoid_distance_set` |
| `ellipsoid/contains_` (`priv_containsEllipsoid`, `priv_venumZonotope`) | the maximum of a convex quadratic over a ball | `test_ellipsoid_contains_ellipsoid` |
| `ellipsoid/lplus`, `lminkDiff`, `plus`, `minkDiff` with directions | the support-matched sum and difference along a direction (`vecalign` as CORA's reflector product) | `test_ellipsoid_lplus`, `test_ellipsoid_lmink_diff` |
| `ellipsoid/priv_boundary` | the points of the equal-area partition of the sphere | `test_ellipsoid_boundary`, `test_eq_point_set` |

Two conversions of an ellipsoid are certified in CORA.cpp's order by `test_lean_ellipsoid_conversions`:
`ellipsoid/conPolyZono` (`Ellipsoid.conPolyZonoCora`) and `ellipsoid/polyZonotope` (`Ellipsoid.polyZonotopeCora`),
both from the backend's `svd` of `Q` as an input. Two stay oracle debt: `ellipsoid/levelSet` (CORALean's
`Ellipsoid.levelSet` is exact, CORA.cpp's form needs the backend's inverse of `Q` and is an expression, which
the oracle does not compare) and `ellipsoid/polygon` (`Ellipsoid.polygon`, float; CORA.cpp's builds `Polygon(V)`
from the equal-area points of `boundary`, and neither `Polygon(V)` nor `eq_point_set` has a definition in
CORA.cpp's order). Their CORA.cpp tests are `test_ellipsoid_level_set` and `test_ellipsoid_polygon`.

## Polygons, zonotope bundles and intervals (PR "polyzono-port", part of #621)

Four rows have a CORALean definition and are oracle debt until the request is served:
`interval/stlInterval` (`Interval/Real/Operations/StlInterval.lean`: a one-dimensional interval as the
closed time interval, so the request holds `inf` and `sup` and the reply the two bounds and their
closure), `polygon/hausdorffDist` (`Polygon/Real/Operations/HausdorffDist.lean`: the request holds two
polygons or a polygon and points, the reply one number; CORA.cpp's `Polygon::hausdorff_distance`
follows CORA's vertex rule, the definition is the exact distance, so the test compares by containment
until the float definition exists), `zonoBundle/conPolyZono`
(`Conversion/Float/Operations/ZonoBundle_to_ConPolyZono.lean`: the request holds the bundle, the
reply the center, the generators, the exponents and the constraint of the conversion) and
`zonoBundle/convHull_` (the same hull of two bundles). Their CORA.cpp tests are
`test_stl_interval_stl_interval`, `test_polygon_hausdorff_distance`,
`test_zono_bundle_con_poly_zono` and `test_zono_bundle_convex_hull`.


## Enclosures of constrained polynomial zonotopes and zonotope bundles (PR "polyzono-port2", part of #621)

Two more rows have a CORALean definition and are oracle debt: `conPolyZono/enclose` (the request holds
two sets of one structure, the reply the enclosure with its extra factor) and `zonoBundle/encloseTight`
(the request holds two bundles and the frames, the reply the bundle). Their CORA.cpp tests are
`test_con_poly_zono_enclose` and `test_zono_bundle_enclose_tight`.

## Inner approximation and backward reachable sets (PR "inner-backward", #626)

The rows are open requests: CORALean has no definition of these sets in the form CORA.cpp computes.

| op (proposed) | CORALean definition | request fields | reply |
|---|---|---|---|
| `linearSys.reachBackward` (`backward_ae`, `backward_ea`, time point) | none for the continuous-time sets; `Examples/BackwardReach.lean` and `BackwardReachExists.lean` treat a discrete-time example, and `Examples/Oracle/Ops/LinearSysOps.lean` lists `reachBackward` as not served; CORA.cpp's order also needs `particularSolution_timeVarying` (property only), the backend's `expm` of `-A t_final` and, for the constrained zonotope, an emptiness test by linear program | `A`, `B`, `target` (A, b), `U`, `W`, `dt`, `t_final`, the variant | the offsets of the halfspaces of the set at `-t_final`, or the constrained zonotope |
| `nonlinearSys.reachInner` (`alg::InnerMinkdiff`), `contDynamics.linReachInner` | none: `Examples` has no inner approximation of a nonlinear system and no Minkowski difference of a polytope and a zonotope; the pieces (`PolyZonotope` and `Zonotope` operations of `reach`) are outer | `f`, `A`, `b` of the start polytope, `U`, `dt`, `t_final`, `tensor_order` | the halfspace offsets of the polytope at step `k` and the box of the constrained zonotope over it |

## The generic operations of contSet (PR "contset-generic", #631)

| op (proposed) | CORALean definition | request fields | reply |
|---|---|---|---|
| `contSet.polygon` (the conversion `Polygon(S)` of any set of the plane) | `ContSet.polygon`, `ContSet.toSet_polygon` (the class-specific `Zonotope.polygon`, `Ellipsoid.polygon`, ... exist; no op serves the generic conversion) | `S` (a set of the plane, its class and fields) | the vertices of the polygon, in order |

## One range of the sine and the cosine (PR "cert/follow-clpoly", #641)

CORALean has two. The plant dynamics (`DynExpr`, so `linReachPolyLoopFloat` and the closed loop) take
`Interval.sin`/`cos` (`sinRange`, `cosRange`), and so does `Expr::enclose` now. `ExprData.encloseFloat`
(the ops of `expr` and of the derivatives of a system) and `Taylm.step_rangeTrig` still take the end
values with +-1 past a peak (CORA.cpp's earlier range; the Taylor models keep it, `trig_over_peaks`).
The two differ only on a box around an extremal point and near a zero. Request: `ExprData.encloseFloat`
takes `sinRange` and `cosRange`, so that the `expr` ops agree with `Expr::enclose` there too.

## Served by oracle batch 15, but not what CORA.cpp computes

- `conZonotope.supportFunc`, `zonoBundle.supportFunc` with `lambda` (`boundDotDual`): CORA.cpp's `support_function` returns the
  value of its linear program (`priv_support`), not the bound at its dual vector. It would have to hand over the dual and add in
  the op's order.
- `zonotope.zonotopeNorm`, `zonotopeNormAt`: lower bounds; CORA.cpp's `zonotope_norm` is the minimum of a linear program, and it
  has no norm at a given direction.
- `atomicProposition.canBeTrue`: CORA.cpp's `is_intersecting` of two boxes carries the repository tolerance, so boxes one double
  apart meet there and not in the op (its 'false' is the stricter one). `evaluatePoint` and `canBeFalse` are exact on boxes and
  certified; under a tolerance scope `can_be_false` answers false for a set that leaves the box by up to the tolerance, which is
  no proof. Other set classes have no op.
- `polytope.compact` `AtoAe` is bit for bit (`test_lean_polytope_maps`); the row `polytope/compact_` stays uncertified, the
  default method `all` has no op.


## Matrix polytopes (PR "port/matrix-sets")

CORA.cpp holds a matrix polytope as the polytope of its stacked vertices (`VPolytope.vec`), so the
sum, the interval matrix, a numeric factor and the corner matrices are tested bit for bit through
`polytope.plus`, `polytope.interval`, `polytope.mtimes`, `matZonotope.vertices` and
`intervalMatrix.vertices` (`test_lean_matrix_polytope`). Missing:

| op (proposed) | CORALean definition | request fields | reply |
|---|---|---|---|
| `matPolytope.mtimes` | `VPolytope.matMul` (`VPolytope/Float/Operations/MatMul.lean`) | `V`, `V2` (arrays of vertex matrices) | `V` (vertex matrices), `E` (error interval matrix) |
| `matPolytope.mpower` | `VPolytope.mpower` (`Mpower.lean`) | `V`, `exponent` | as `matPolytope.mtimes` |
| `polytope.vec` | `VPolytope.vec`, `VPolytope.matPolytope` (`Vec.lean`, `MatPolytope.lean`): no arithmetic | `V` | `V` |

`VPolytope.matZonotope` and `MatExp.expmIndPolytope` have real definitions only, so `mat_zonotope` and the
exponential of a matrix polytope are property tests.

## Grid partitions (PR "port/matrix-sets")

`cora::dynamics::Partition` follows CORALean's `GridPartition` (`src/CORALean/DiscrDynamics/GridPartition/`),
which the oracle does not serve. Request `partition`: `dividers` (one array per dimension), `cells` or
`segments`; CORALean numbers cells from 1 and writes the outside as 0.

| op (proposed) | CORALean definition | request fields | reply |
|---|---|---|---|
| `gridPartition.cellIntervals` | `GridPartition.cellIntervals` (float) | `dividers`, `cells` | `I` (intervals) |
| `gridPartition.cellZonotopes`, `.cellPolytopes` | the float definitions of the same names | `dividers`, `cells` | `Z` (zonotopes), `P` (polytopes) |
| `gridPartition.cellCenter` | `GridPartition.cellCenter` (float brackets) | `dividers`, `cells` | `I` (intervals) |
| `gridPartition.cellSegments`, `.cellIndices`, `.nrOfCells` | the float definitions of the same names (integers only) | `dividers`, `cells` or `segments` | integers |

`ofInterval`, `intersectingCells` and `exactIntersectingCells` have real definitions only, so they are property tests.

## Options of the sets (PR "port/options-1")

| op (proposed) | CORALean definition | request fields | reply |
|---|---|---|---|
| `levelSet.representsa` | `LevelSet.representsa_emptySet`, `LevelSet.representsa_fullspace` (`LevelSet/Float/Operations/`, sufficient only) | the constraints as in `levelSet.decideBox`, `type`, the bounds `lo`, `hi` of the rows over R^n | `value` |
| `polygon.representsa` with `type` `point`, `origin` | none yet: `Polygon.representsaEmptySet` is the only one | `pgon`, `type` | `value` |
| `conPolyZono.interval` with `method` | none: `ConPolyZono.interval` drops the constraint. CORA's 'conZonotope' (the box of `ConPolyZono.con_zonotope`), 'interval' (the zonotope on the contracted domain, served as `conPolyZono.rescale` at a given domain) and 'split' (the hull over `splitLongestGen`) | `cPZ`, `method`, the domain or the domains `D` that the contractor found | `I` |
| `conZonotope.zonotope` with `method` `nullSpace` | none: `ConZonotope.zonotope` drops the constraint, so `zonotope.and` returns the first zonotope. With the null space and the ranges of its coordinates as certificates, the default `Zonotope::intersect` could be compared | `cZ`, `T`, `p`, the ranges | `Z` |
| `zonotope.volume` with `method` `reduce` | none: `Zonotope.volume` is real only; the reduction is `Zonotope.reducePCA` at a rotation `U` | `Z`, `order`, `U` | `value`, an upper bound |
| `conZonotope.innerZonotope` | none: the step of `zonotope.minkDiff` with 'inner:conZonotope' after the intersections (served as `conZonotope.and`) | `cZ`, `T`, `p`, the box of the program | `Z`, `null` where the check fails |

The float ops `supportFunc` take the `type` "upper" only: the tests compare the lower value with
`-h(-d)` of the op.

## Options of the sets, second batch (PR "port/options-2")

| op (proposed) | CORALean definition | request fields | reply |
|---|---|---|---|
| `polyZonotope.cartProd` with a second polynomial zonotope | `PolyZonotope.cartProd`; the op takes a zonotope `Z` only | `P`, `P2` | `P`, as now |
| `zonotope.reduce` with the methods 'combastel', 'methA' to 'methF', 'scott', 'valero', 'redistribute', 'cluster', 'minVolume', ... | none for these methods | `Z`, `method`, `order` | `Z` |
| `conZonotope.reduce` with `method` | `ConZonotope.reduce` is Girard's rule on the lifted zonotope | `cZ`, `method`, `order` | `cZ` |
| `ellipsoid.zonotope` with `method` 'outer:norm', 'inner:norm' | none: with the directions and the scale as certificates the enclosure is a check of one number | `E`, `P` (directions), `s`, the root `T` | `Z` |
| `zonotope.reduceAdaptive` with the error and the reduced generators | `Zonotope.reduceAdaptive` replies the zonotope only | as now | `Z`, `dHerror`, `gredIdx` |
| `conZonotope.mtimesInterval`, `polytope.mtimesInterval` | none for an interval matrix: `Zonotope.mtimesInterval` on the generators is the first one | `cZ` or `P`, `M` | `cZ`, `P` |
| `supportFunc` with the point `x` | the values are proven; the point is the solution of the solver, with the value `d'x` it could be checked | the set, `d`, `x` | `value` |

## Several enclosures of one value (PR "port/classes")

`Zoo` applies the operations of `Interval` and `Taylm` member by member, as CORALean's float `Zoo`
(`src/CORALean/ContSet/Zoo/Float/Operations/`), whose members are one Taylor model and one interval; the operations of
the members have oracle ops and bit-exact tests of their own. A zoo is `{"T": model, "I": interval}` in the encodings of
`taylm.*` and `interval.*`.

| op (proposed) | CORALean definition | request fields | reply |
|---|---|---|---|
| `zoo.plus`, `zoo.minus`, `zoo.times`, `zoo.rdivide` | `Zoo.plus`, `Zoo.minus`, `Zoo.times`, `Zoo.rdivide` (`Basic.lean`, `Plus.lean`) | `Z1`, `Z2` | `Z` |
| `zoo.uminus` | `Zoo.uminus` (`Basic.lean`) | `Z` | `Z` |
| `zoo.interval` | `Zoo.interval` (`Basic.lean`; the model by the bounds of its monomials, "taylm(int)") | `Z` | `I` |

## Systems with parameters and algebraic variables (PR "port/classes")

CORA.cpp's `NonlinParamSys::reach` with `alg::Linearization` runs `NonlinearSys::reach` on the system with the
parameters as states, as CORALean's proven `NonlinParamSys.reachFloat`: its sets are checked bit for bit against the
lifted `NonlinearSys` (`test_nonlin_param_sys_reach.cpp`), whose steps have oracle ops. An op of its own would check
the lift too. CORALean has the adaptive reach of `NonlinDASys` over the reals only.

| op (proposed) | CORALean definition | request fields | reply |
|---|---|---|---|
| `nonlinParamSys.reach` | `NonlinParamSys.reachFloat` (`ContDynamics/NonlinParamSys/Operations/ReachFloat.lean`) | those of `nonlinearSys.reach`, the dynamics over `x`, `u`, `p`, and `P` (a zonotope) | those of `nonlinearSys.reach` |
| `nonlinParamSys.linearize` | `NonlinParamSys.linearizeFloat` (`LinearizeFloat.lean`) | the dynamics, `R`, `U`, `P`, `timeStep` | the point, the value and the Jacobians |
| `nonlinDASys.outputSet` | `NonlinDASys.OutputFloatModel.outputSetLinearFloat` (`OutputSetLinearFloat.lean`) | the output equation, `R`, `R_y`, `U` | `Y` |

## Linear systems with white noise (PR "port/classes")

| op (proposed) | CORALean definition | request fields | reply |
|---|---|---|---|
| `linProbSys.noiseCovariance` | `noiseCovariance` (real layer; `noiseCovariance_add` and `LinProbSys.post_cov` prove the recursion that CORA.cpp's `reach` uses): a float definition with a proven bound of its error is wanted | `A`, `C`, `t` | `Sigma` |

## Markov chains (PR "port/classes")

| op (proposed) | CORALean definition | request fields | reply |
|---|---|---|---|
| `markovChain.convertTransitionMatrix` | `MarkovChain.convertTransitionMatrix` (over the reals; a float form is wanted) | the matrices per input, `gamma` | `T`, `OT`, `projMat`, `GammaFull` |
| `markovChain.stretch` | `MarkovChain.stretch` (over the reals; a float form is wanted) | `T`, `OT`, `factor` | `T`, `OT` |

## Guard intersections without an intersection (PR "port/classes")

| op (proposed) | CORALean definition | request fields | reply |
|---|---|---|---|
| `location.guardIntersectHyperplaneMap` | `Location.guardIntersectHyperplaneMapFloat` (proved outer) | `A`, `U`, the normal, `d`, `R0`, `tmax`, `taylorTerms`, `guardOrder`, `zonotopeOrder`, `p` | the zonotope or none |
| `location.guardIntersectPancake` | `NonlinearSys.WithSteps.guardIntersectPancake` (over the reals; a float form is wanted) | the flow, `R0`, the guard, the step sizes | the sets |

## Spectrahedral shadows (PR "port/classes")

`SpectraShadow` follows CORALean's float layer (`src/CORALean/ContSet/SpectraShadow/Float/Operations/`) without
the error box, block by block; a set is `A` (`m + 1` matrices), `c`, `G` and the box `I_error`.

| op (proposed) | CORALean definition | request fields | reply |
|---|---|---|---|
| `spectraShadow.plus`, `.inter`, `.cartProd`, `.convHull`, `.or` | `SpectraShadow.plus`, `.inter`, `.cartProd`, `.convHull_`, `.or` | `S1`, `S2` | `S` |
| `spectraShadow.mtimes`, `.project` | `SpectraShadow.mtimes`, `.project` | `S`, `M` or `dims` | `S` |
| `spectraShadow.generateESumRep` | `SpectraShadow.generateESumRep` | `S` | `B`, `C` |
| `zonotope.spectraShadow`, `conZonotope.spectraShadow`, `polytope.spectraShadow`, `ellipsoid.spectraShadow`, `capsule.spectraShadow`, `interval.spectraShadow`, `zonoBundle.spectraShadow` | the definitions of these names in `ContSet/Conversion/Float/Operations/` | the set | `S` |
