// priv_verify_ra_krylov - reach-avoid verification of a high-dimensional system by Krylov supports
//
// Every halfspace a'y <= d of a specification becomes a direction l (a safe set: a; an unsafe set:
// -a, avoided where the support function stays below -d). With z(t) = e^{A' t} C' l the support
// function of y = C x is z'c + sum |z'g| over R0 plus the integral of the same over B U; z lives in
// restart windows of Krylov subspaces of A' (KrylovWindows: their plan is tuning, each window with
// a sound error bound). On each step every group needs a direction whose sound bound
// (priv_verify_krylov.h) stays below its limit. The step starts at t_final / 1000 and is halved
// until the pass holds, no finer step can help, it is below min_time_step, or a halving would take
// more than kKrylovMaxSteps steps (a warning; tuning, like the plan): then it is undecided.
//
// Where the states have unbalanced units the run is in the states S^-1 x (priv_krylov_scale); the
// halfspaces are of the outputs and stay. Where a direction has no windows there, S = I.
//
// The scheme is that of the reach-avoid verification by support functions of the ARCH-COMP
// copy of the toolbox, on the Krylov machinery of reach with a support function bound per step.
//
// Syntax:
//           res = priv_verify_ra_krylov(sys, R0, U, t_final, specs, alg);
//           res = priv_verify_ra_krylov(sys, R0, U, t_final, specs, alg, trace);
//
// Inputs:
//           sys - the system, A dense or sparse
//           R0 - the initial set
//           U - the input set
//           t_final - the final time
//           specs - safe sets and unsafe sets
//           alg - the options
//           trace - optional: receives the bounds and decisions of every pass, for tests
//
// Outputs:
//           res - verified (false if undecided at min_time_step or at the limit of the steps), the
//                 passes, the last step size, its steps
//
// See also: LinearSys::verify, priv_reach_krylov
//
// References:
//    [1] M. Althoff. "Reachability analysis of large linear systems with uncertain inputs in the
//        Krylov subspace", IEEE TAC 65(2), 2020, pp. 477-492.
//    [2] T. Jawecki, W. Auzinger, O. Koch. "Computable upper error bounds for Krylov
//        approximations to matrix exponentials and associated phi-functions", BIT Numerical
//        Mathematics, 2020.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA.cpp only: ARCH-COMP26's rand04-06 call reachSuppFuncsKrylov, not in CORA v2026.1.0
// CORA.cpp: coracpp/linearSys/verify_ra_krylov
// CORALean: ContDynamics/LinearSys/Operations/VerifyKrylovPassFloat.lean
// CORALean: ContDynamics/LinearSys/Theorems/InputReachDiagScaling.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/algorithms/reach_avoid_krylov.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/progress.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/interval/interval.h"
#include "cora/specification/specification.h"
#include "dynamics/linear_sys/private/priv_krylov.h"
#include "dynamics/linear_sys/private/priv_krylov_reach.h"
#include "dynamics/linear_sys/private/priv_krylov_rounding.h"
#include "dynamics/linear_sys/private/priv_krylov_scaling.h"
#include "dynamics/linear_sys/private/priv_verify.h"
#include "dynamics/linear_sys/private/priv_verify_krylov.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

using namespace cora::sets;
using namespace cora::specification;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Directions --------------------------------------------------------------------------------------

/// One direction l = C' (normal) with the support value its set must stay below.
struct Direction {
    std::vector<double> w;             ///< C' l in the state space
    std::vector<KrylovWindow> windows; ///< the restart windows of z(t) = e^{A' t} C' l
    double limit = 0;                  ///< the support function must stay below this
    bool strict = true;                ///< below, else at most
    bool zero = false;                 ///< the direction is zero: the support function is 0
    size_t group = 0; ///< the specification of the direction: one of its rows must hold per step
};


// The pass ----------------------------------------------------------------------------------------

/// How a pass ends: every group holds on every step, or some step fails (for good if no finer step
/// size can help: the points and the subspace error alone exceed the limit of every direction).
enum class Pass { holds, fails, hopeless };

/// LinearSys.verifyKrylovPassFloat with CORA.cpp's tuning: the steps in order, stopping at the
/// first step on which a group has no direction whose sound bound holds; a bound that is not
/// computed fails the pass. Whether a finer step can help is tuning (the floor of the stepper).
Pass aux_pass(const std::vector<Direction> &dirs, size_t groups, const VerifyKrylovVectors &vec,
              double dt, int64_t ratio, int64_t steps) {
    std::vector<VerifyKrylovStepper> steppers;
    steppers.reserve(dirs.size());
    for (const Direction &dir : dirs) {
        steppers.emplace_back(vec, dir.windows, ratio, dt);
    }
    std::vector<char> held(groups), hope(groups);
    for ([[maybe_unused]] const std::size_t step : progress(steps, "steps")) {
        std::fill(held.begin(), held.end(), 0);
        std::fill(hope.begin(), hope.end(), 0);
        // a direction holds the step, or leaves hope that a finer step will
        for (size_t d = 0; d < dirs.size(); ++d) {
            const Direction &dir = dirs[d];
            if (dir.zero) {
                if (dir.strict ? 0.0 < dir.limit : 0.0 <= dir.limit) {
                    held[dir.group] = 1;
                }
                hope[dir.group] = 1;
                continue;
            }
            const std::optional<double> b = steppers[d].next();
            if (!b) {
                return Pass::fails;
            }
            if (dir.strict ? *b < dir.limit : *b <= dir.limit) {
                held[dir.group] = 1;
            }
            const double floor = steppers[d].floor();
            if (dir.strict ? floor < dir.limit : floor <= dir.limit) {
                hope[dir.group] = 1;
            }
        }
        if (std::all_of(held.begin(), held.end(), [](char c) { return c != 0; })) {
            continue;
        }
        const bool hopeful = std::all_of(hope.begin(), hope.end(), [](char c) { return c != 0; });
        return hopeful ? Pass::fails : Pass::hopeless;
    }
    return Pass::holds;
}


// The halving -------------------------------------------------------------------------------------

/// The directions of a run, the groups they form and what their windows told.
struct Directions {
    std::vector<Direction> list;
    size_t groups = 0;     ///< one per safe-set halfspace, one per unsafe set
    bool sound = true;     ///< every window's error bound is the sound one
    bool weighted = false; ///< some window has a Lyapunov weight
};

/// The last pass of the halving: its step size, the ratio to the first one, the halvings, the
/// steps.
struct LastPass {
    double dt = 0;
    int64_t ratio = 1, halvings = 0, steps = 0;
};

/// What the restart windows of a direction need from the run.
struct WindowPlan {
    double dt0;
    int64_t steps0;
    const alg::ReachAvoidKrylov &alg;
    const Tensor &like;
};

/// The data of the support functions: A', which steps z(t) = e^{A' t} C' l, the vectors, and the
/// exponents of S if all of it is in the states S^-1 x (empty: S = I).
struct Data {
    HostMatVec At;
    VerifyKrylovVectors vectors;
    std::vector<int> scales;
};

/// The matrix of columns as a list of columns.
std::vector<std::vector<double>> aux_columns(const Tensor &M) {
    const int64_t r = M.shape()[0], c = M.shape()[1];
    const std::vector<double> d = M.data();
    std::vector<std::vector<double>> out(static_cast<size_t>(c),
                                         std::vector<double>(static_cast<size_t>(r)));
    for (int64_t j = 0; j < c; ++j) {
        for (int64_t i = 0; i < r; ++i) {
            out[size_t(j)][size_t(i)] = d[size_t(i * c + j)];
        }
    }
    return out;
}

/// The vectors whose dot products with z(t) the support function needs: [c G] and [u GU].
VerifyKrylovVectors aux_support_vectors(const LinearSys &sys, const Zonotope &R0,
                                        const Zonotope &U) {
    const CanonicalInput input = priv_canonical_input(sys, U);
    return priv_verify_krylov_vectors(R0.center().data(),
                                      aux_columns(R0.generators().matrix_transpose()),
                                      input.u_trans.data(), aux_columns(input.GU));
}

/// A' (sparse or dense) as the matrix-vector product that steps z(t) = e^{A' t} C' l.
HostMatVec aux_dual_matvec(const LinearSys &sys, const Tensor &like) {
    const LinearSys dual =
        sys.A_sparse() ? LinearSys(sys.A_sparse()->transpose(), like.zeros_like({sys.dim(), 1}))
                       : LinearSys(sys.A().matrix_transpose());
    return priv_state_matvec(dual);
}

/// One direction C' l of a halfspace (safe set: a, unsafe set: -a) without its windows.
Direction aux_direction(const SpecRow &row, bool unsafe, size_t group, const LinearSys &sys,
                        const Tensor &like) {
    Direction dir;
    dir.group = group;
    const double sign = unsafe ? -1.0 : 1.0;
    // the output direction l, and C' l in the state space
    std::vector<double> l(row.a);
    for (double &x : l) {
        x *= sign;
    }
    const Tensor lt = Tensor::like(like, l, {int64_t(l.size()), 1});
    const Tensor d = sys.C() ? sys.C()->matrix_transpose().matmul(lt) : lt;
    dir.limit = sign * row.b;
    dir.strict = unsafe;
    dir.w = d.data();
    // LinearSys.verifyKrylovBoundsFloat's zero direction: every entry 0
    dir.zero =
        std::all_of(dir.w.begin(), dir.w.end(), [](double x) { return x <= 0.0 && 0.0 <= x; });
    return dir;
}

/// One direction C' l per halfspace of the specifications, without windows.
Directions aux_directions(const LinearSys &sys, const std::vector<Specification> &specs,
                          const Tensor &like) {
    Directions out;
    for (const Specification &spec : specs) {
        const bool unsafe = spec.type() == SpecType::unsafe_set;
        // an unsafe set is avoided where a halfspace of it is, every halfspace of a safe set holds
        const size_t first_group = out.groups;
        for (const SpecRow &row : priv_spec_rows(spec)) {
            const size_t group = unsafe ? first_group : out.groups++;
            out.list.push_back(aux_direction(row, unsafe, group, sys, like));
        }
        if (unsafe) {
            ++out.groups;
        }
    }
    return out;
}


// The states S^-1 x -------------------------------------------------------------------------------

/// The vectors c, G, uc, GU as the rows that meet z(t).
KrylovOutputs aux_rows_of(const VerifyKrylovVectors &v, int64_t n) {
    KrylovOutputs out;
    out.n = n;
    out.row_ptr.push_back(0);
    const auto add = [&](const std::vector<double> &x) {
        for (size_t i = 0; i < x.size(); ++i) {
            out.col.push_back(int64_t(i));
            out.val.push_back(x[i]);
        }
        out.row_ptr.push_back(int64_t(out.col.size()));
        ++out.o;
    };
    add(v.c);
    std::for_each(v.G.begin(), v.G.end(), add);
    add(v.uc);
    std::for_each(v.GU.begin(), v.GU.end(), add);
    return out;
}

/// The vectors c, G, uc, GU from their rows, h of them in G.
VerifyKrylovVectors aux_vectors_of(const KrylovOutputs &rows, size_t h) {
    std::vector<std::vector<double>> v;
    v.reserve(size_t(rows.o));
    for (int64_t r = 0; r < rows.o; ++r) {
        v.emplace_back(rows.val.begin() + std::ptrdiff_t(rows.row_ptr[size_t(r)]),
                       rows.val.begin() + std::ptrdiff_t(rows.row_ptr[size_t(r + 1)]));
    }
    const auto u = v.begin() + std::ptrdiff_t(1 + h);
    return priv_verify_krylov_vectors(v[0], {v.begin() + 1, u}, *u, {u + 1, v.end()});
}

/// Moves the data and the directions to the states S^-1 x where that is a gain. For A' this is
/// priv_krylov_scale with S^-1: S A' S^-1, the start vectors S C' l and the rows (S^-1 v)'.
void aux_scale(Data &data, Directions &dirs, double horizon) {
    std::vector<std::vector<double>> w;
    w.reserve(dirs.list.size());
    for (const Direction &dir : dirs.list) {
        w.push_back(dir.w);
    }
    KrylovOutputs rows = aux_rows_of(data.vectors, data.At.n);
    data.scales = priv_krylov_scale(data.At, w, rows, horizon);
    if (data.scales.empty()) {
        return;
    }
    for (int &e : data.scales) {
        e = -e;
    }
    for (size_t d = 0; d < w.size(); ++d) {
        dirs.list[d].w = std::move(w[d]);
    }
    data.vectors = aux_vectors_of(rows, data.vectors.G.size());
}


// The windows and the trace -----------------------------------------------------------------------

/// z(t) of every direction but zero in restart windows of the first step size, a whole number of
/// its steps each; the order of the last window is the first try of the next direction.
void aux_windows(Directions &dirs, const HostMatVec &At, const WindowPlan &plan) {
    int64_t order = 15;
    for (Direction &dir : dirs.list) {
        if (dir.zero) {
            continue;
        }
        KrylovWindows trajectory(At, dir.w, plan.dt0, plan.steps0, plan.alg.krylov_error,
                                 plan.alg.krylov_step, order, plan.like);
        while (!trajectory.done()) {
            dir.windows.push_back(trajectory.next());
            order = dir.windows.back().order;
        }
        dirs.sound = dirs.sound && trajectory.sound();
        dirs.weighted = dirs.weighted || trajectory.certificate().has_value();
    }
}

/// The problem of a run: what the data and the directions are formed from.
struct Problem {
    const LinearSys &sys;
    const Zonotope &R0, &U;
    double t_final;
    const std::vector<Specification> &specs;
};

/// A', which steps z(t) = e^{A' t} C' l, the vectors z(t) meets ([c G] and [u GU]) and one
/// direction C' l per halfspace; with `scaled` in the states S^-1 x of a diagonal S where that is a
/// gain.
std::pair<Data, Directions> aux_data(const Problem &P, bool scaled) {
    const Tensor &like = P.R0.center();
    Data data{aux_dual_matvec(P.sys, like), aux_support_vectors(P.sys, P.R0, P.U), {}};
    Directions dirs = aux_directions(P.sys, P.specs, like);
    if (scaled) {
        aux_scale(data, dirs, P.t_final);
    }
    return {std::move(data), std::move(dirs)};
}

/// The data and the directions with their windows. S is a free choice and must refuse nothing:
/// where the windows do not exist or are not sound in the states S^-1 x, S = I.
std::pair<Data, Directions> aux_plan(const Problem &P, const WindowPlan &plan) {
    std::pair<Data, Directions> run = aux_data(P, true);
    if (!run.first.scales.empty()) {
        try {
            aux_windows(run.second, run.first.At, plan);
            if (run.second.sound) {
                return run;
            }
        } catch (const Error &error) {
            if (error.id() != Error::not_converged) {
                std::rethrow_exception(std::current_exception());
            }
        }
        run = aux_data(P, false);
    }
    aux_windows(run.second, run.first.At, plan);
    return run;
}

/// A number as the warning prints it: 1e-10, not 0.000000.
std::string aux_number(double value) {
    std::ostringstream out;
    out << value;
    return out.str();
}

/// Records the pass on the step size of `last`: counted, with its number of steps.
void aux_record_pass(VerifyResult &res, LastPass &last, double t_final) {
    ++res.iterations;
    last.steps = int64_t(std::ceil(t_final / last.dt));
    res.time_step = last.dt;
    res.num_steps = int(std::min<int64_t>(last.steps, std::numeric_limits<int>::max()));
}

/// The step size halves: the ratio to the first one doubles. False, with a warning and the step
/// size as it is, if the next pass would take more than kKrylovMaxSteps steps.
bool aux_halve(LastPass &last, double t_final, double min_time_step) {
    // 1. the next step size: one below min_time_step ends the loop without a pass
    const double dt = lean_half(last.dt);
    // 2. too many steps: undecided
    if (dt >= min_time_step && std::ceil(t_final / dt) > numerics::kKrylovMaxSteps) {
        warn(Warning::unreliable,
             "the specification is reported as not verified, though it was not decided: steps of " +
                 aux_number(dt) + " are above min_time_step = " + aux_number(min_time_step) +
                 ", but the horizon takes more of them than the limit of " +
                 std::to_string(int64_t(numerics::kKrylovMaxSteps)) +
                 " steps per pass; a shorter horizon takes fewer, and a first time_step runs "
                 "whatever its number of steps");
        return false;
    }
    // 3. the halving
    last.dt = dt;
    last.ratio *= 2;
    ++last.halvings;
    return true;
}

/// The last pass for the oracle: its directions, windows, bounds and the weight.
VerifyKrylovTrace aux_trace(const Directions &dirs, const Data &data, const LastPass &last,
                            double dt0, bool verified) {
    VerifyKrylovTrace trace;
    trace.scales = data.scales;
    trace.groups = int64_t(dirs.groups);
    trace.halvings = last.halvings;
    trace.steps = last.steps;
    trace.dt0 = dt0;
    trace.verified = verified;
    const LyapunovSlot &slot = *data.At.lyapunov_slot;
    if (dirs.weighted && slot.formed) {
        trace.P = slot.P;
        trace.L = slot.L;
        trace.a = slot.a;
        trace.growth = slot.growth;
    }
    // per direction: its plan, its windows and its bounds on the last pass
    for (const Direction &dir : dirs.list) {
        VerifyKrylovTraceDirection td{
            dir.w, {}, dir.limit, dir.strict, int64_t(dir.group), dir.windows, std::nullopt};
        for (const KrylovWindow &w : dir.windows) {
            td.plan.emplace_back(w.order, w.steps);
        }
        td.bounds = priv_verify_krylov_bounds(data.vectors, dir.zero, dir.windows, last.ratio,
                                              last.dt, last.steps);
        trace.dirs.push_back(std::move(td));
    }
    return trace;
}

} // namespace


// ===========================================  MAIN  =========================================== //

// NOLINT(length): the halving loop, one call per step
VerifyResult priv_verify_ra_krylov(const LinearSys &sys, const Zonotope &R0, const Zonotope &U,
                                   double t_final, const std::vector<Specification> &specs,
                                   const alg::ReachAvoidKrylov &alg, VerifyKrylovTrace *trace) {
    // 1. the start of the measured computation time
    const auto start = std::chrono::steady_clock::now();
    // 2. the first step size, the grid of the restart windows of every direction
    const double dt0 = alg.time_step > 0 ? alg.time_step : t_final / 1000.0;
    const WindowPlan plan{dt0, int64_t(std::ceil(t_final / dt0)), alg, R0.center()};
    // 3. A', the vectors z(t) = e^{A' t} C' l meets, and the directions C' l with their windows
    const auto [data, dirs] = aux_plan(Problem{sys, R0, U, t_final, specs}, plan);
    // 4. the first pass: the step size dt0, no halvings
    VerifyResult res;
    LastPass last{dt0, 1, 0, int64_t(std::ceil(t_final / dt0))};
    // 5. the step is halved until a pass decides, dt < min_time_step or the steps are too many
    while (dirs.sound && last.dt >= alg.min_time_step) {
        // a. the pass is counted, with its step size and number of steps
        aux_record_pass(res, last, t_final);
        // b. one pass on this step size
        const Pass pass =
            aux_pass(dirs.list, dirs.groups, data.vectors, last.dt, last.ratio, last.steps);
        // c. every direction holds on it: verified by a certified pass
        res.verified = pass == Pass::holds;
        res.decided_by = res.verified ? std::optional(VerifyLoop::certified) : std::nullopt;
        // d. a pass that fails halves the step size, up to the limit of the steps; others decide
        if (pass != Pass::fails || !aux_halve(last, t_final, alg.min_time_step)) {
            break;
        }
    }
    // 6. the measured computation time
    res.computation_time = priv_seconds_since(start);
    // 7. the last pass for the oracle: directions, windows, bounds and the weight
    if (trace) {
        *trace = aux_trace(dirs, data, last, dt0, res.verified);
    }
    // 8. the verdict
    return res;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
