// priv_conform_setup - the suite, the augmented system and the data of a conformance problem
//
// The disturbance w and the noise v become inputs:
// B' = [B E 0], D' = [D 0 F] with E = I, F = I when the system has none, and U' = U x W x V; a
// system with inputs but no U gets the zero set as U. The test cases give the nominal initial
// states and inputs (padded with zeros to K time points, zeros for w and v) and the measured
// outputs. priv_conform_data then builds, from the general output matrices of every test case at
// the centers of the sets, the generators of every reachable output set and the deviations of the
// measurements from the nominal outputs; priv_conform_result scales the sets by the solution, and
// priv_general_output_time_varying gives the general output matrices of a linearized run.
//
// Syntax:
//           ConformSuite s = priv_conform_suite(suite, problem, dims, like);
//           ConformData d = priv_conform_data(priv_conform_setup(sys, suite, problem));
//
// See also: conform, isconform, priv_conform_white
//
// References:
//    [1] L. Luetzow, M. Althoff. "Reachset-conformant system identification", IEEE TAC 71(5),
//        2026.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Laura Luetzow
// CORA: contDynamics/@contDynamics/conform.m
// CORA: contDynamics/@linearSysDT/private/priv_conform_unifyTrajectories.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/conform.h"
#include "cora/dynamics/dynamics/algorithms/conform_white.h"
#include "cora/dynamics/dynamics/conformance.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "dynamics/linear_sys_dt/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The columns joined side by side; parts that are absent are left out.
std::optional<Tensor> aux_columns(const std::vector<std::optional<Tensor>> &parts) {
    std::vector<Tensor> present;
    for (const std::optional<Tensor> &p : parts) {
        if (p) {
            present.push_back(*p);
        }
    }
    if (present.empty()) {
        return std::nullopt;
    }
    return Tensor::concat(present, 1);
}

/// The nominal inputs (M, K, m + extra): the given ones padded with zeros to m components and K
/// time points, then zeros for w and v.
Tensor aux_inputs(const Trajectory &suite, const Tensor &like, int64_t M, int64_t K, int64_t m,
                  int64_t extra) {
    Tensor u = like.zeros_like(Shape{M, K, m + extra});
    if (m == 0 || !suite.u()) {
        return u;
    }
    if (suite.u()->shape()[2] > m) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string("the test inputs have more components than the system"));
    }
    // the given inputs, padded with zeros to m components and K time points
    Tensor given = suite.u()->slice(1, 0, std::min(K, suite.u()->shape()[1]));
    if (given.shape()[2] < m) {
        given = Tensor::concat(
            {given, given.zeros_like(Shape{M, given.shape()[1], m - given.shape()[2]})}, 2);
    }
    if (given.shape()[1] < K) {
        given = Tensor::concat({given, given.zeros_like(Shape{M, K - given.shape()[1], m})}, 1);
    }
    return extra > 0 ? Tensor::concat({given, given.zeros_like(Shape{M, K, extra})}, 2) : given;
}

/// Refuses a conformance problem whose sets, test cases or sampling time do not fit the system.
void aux_check_suite(const Trajectory &suite, const ReachProblem<> &problem,
                     const ConformDims &dims, const std::optional<Tensor> &x0) {
    const int64_t n = dims.n, p = dims.p, m = dims.m;
    if (!problem.initial_set || problem.initial_set->dim() != n) {
        CORA_FAIL(Error::dimension_mismatch, "the initial set R0 of the states is required");
    }
    if (problem.input_set && problem.input_set->dim() != m) {
        CORA_FAIL(Error::dimension_mismatch, "U must have the input dimension");
    }
    if ((!x0 && !suite.x()) || !suite.y()) {
        CORA_FAIL(Error::wrong_value, "the test cases need the initial states and outputs");
    }
    // the test cases: dimensions and sampling time
    if (suite.y()->shape()[3] != p || (!x0 && suite.x()->shape()[3] != n)) {
        CORA_FAIL(Error::dimension_mismatch, "the test cases have other dimensions");
    }
    if (suite.num_steps() > 1 &&
        std::abs(suite.time_step() - dims.time_step) > numerics::kSamplingMatch) {
        CORA_FAIL(Error::wrong_value, "the test cases have another sampling time (" +
                                          std::to_string(suite.time_step()) + ")");
    }
    const std::optional<Zonotope> &W = problem.disturbance_set, &V = problem.noise_set;
    if (W && W->dim() != dims.r) {
        CORA_FAIL(Error::dimension_mismatch, "W must have the columns of E");
    }
    if (V && V->dim() != dims.s) {
        CORA_FAIL(Error::dimension_mismatch, "V must have the columns of F");
    }
}

/// The number of time points of the test cases, at most those of the final time of the problem.
int64_t aux_time_points(const Trajectory &suite, const ReachProblem<> &problem,
                        const ConformDims &dims) {
    int64_t K = suite.num_steps();
    if (problem.t_final > 0 && std::isfinite(problem.t_final)) {
        K = std::min(K, priv_steps(dims.time_step, problem.t_final) + 1);
    }
    return K;
}

/// U' = U x W x V, the zero set standing in for an absent U of a system with inputs; none if the
/// system has no input, disturbance and noise.
std::optional<Zonotope> aux_joint_input_set(const ReachProblem<> &problem, const Tensor &like,
                                            int64_t m) {
    std::vector<Zonotope> parts;
    if (m > 0) {
        parts.push_back(problem.input_set
                            ? *problem.input_set
                            : Zonotope(like.zeros_like(Shape{m}), like.zeros_like(Shape{1, m})));
    }
    if (problem.disturbance_set) {
        parts.push_back(*problem.disturbance_set);
    }
    if (problem.noise_set) {
        parts.push_back(*problem.noise_set);
    }
    if (parts.empty()) {
        return std::nullopt;
    }
    Zonotope U = parts.front();
    for (std::size_t i = 1; i < parts.size(); ++i) {
        U = U.cart_prod(parts[i]);
    }
    return U;
}

/// The nominal data of the test cases: the initial states, the outputs and the inputs.
void aux_nominal_data(ConformSuite &s, const Trajectory &suite, const std::optional<Tensor> &x0,
                      const Tensor &like) {
    const int64_t M = suite.num_trajectories(), K = s.K;
    s.x0 = x0 ? *x0 : suite.initial_state();
    s.y = suite.y()->slice(2, 0, K);
    if (s.m + s.r + s.s > 0) {
        s.u = aux_inputs(suite, like, M, K, s.m, s.r + s.s);
    }
}

/// The matrices of the disturbance W and of the noise V: E and F, or the identity when the system
/// has none; none for a set that is absent.
std::pair<std::optional<Tensor>, std::optional<Tensor>>
aux_disturbance_matrices(const LinearSysDT &sys, const ReachProblem<> &problem) {
    const Tensor &A = sys.A();
    std::optional<Tensor> E, F;
    if (problem.disturbance_set) {
        E = sys.E() ? *sys.E() : A.eye_like(sys.dim());
    }
    if (problem.noise_set) {
        F = sys.F() ? *sys.F() : A.eye_like(sys.output_dim());
    }
    return {E, F};
}

/// The augmented matrices B' = [B E 0] and D' = [D 0 F].
std::pair<std::optional<Tensor>, std::optional<Tensor>>
aux_augmented_matrices(const LinearSysDT &sys, const std::optional<Tensor> &E,
                       const std::optional<Tensor> &F, const ConformSuite &s) {
    const Tensor &A = sys.A();
    const int64_t n = sys.dim(), p = sys.output_dim(), m = sys.input_dim();
    const auto zeros = [&](int64_t rows, int64_t cols) -> std::optional<Tensor> {
        if (cols == 0) {
            return std::nullopt;
        }
        return A.zeros_like(Shape{rows, cols});
    };
    const std::optional<Tensor> B =
        m > 0 ? aux_columns({sys.B() ? sys.B() : zeros(n, m), E, zeros(n, s.s)})
              : aux_columns({E, zeros(n, s.s)});
    const std::optional<Tensor> D =
        m > 0 ? aux_columns({sys.D() ? sys.D() : zeros(p, m), zeros(p, s.r), F})
              : aux_columns({zeros(p, s.r), F});
    return {B, D};
}

/// The generators of the output sets: C G_X, and with an input set D_kj G_U for every j, side by
/// side; Q is C, and with an input set joined by the row sums of D.
ConformData aux_output_generators(const ConformSuite &s, const Tensor &C,
                                  const std::optional<Tensor> &D) {
    const int64_t K = s.K, Mg = C.shape()[0], p = C.shape()[2];
    const Tensor GX = s.X0.generators().matrix_transpose(); // (n, eta_x)
    ConformData out;
    out.eta_x = GX.shape()[1];
    Tensor gens = C.matmul(GX); // (Mg, K, p, eta_x)
    Tensor Q = C;               // (Mg, K, p, n)
    if (s.U) {
        // D_kj G_U for every j, side by side: (Mg, K, p, K eta_u)
        const Tensor GU = s.U->generators().matrix_transpose();
        out.eta_u = GU.shape()[1];
        const Tensor DG =
            D->matmul(GU).permute_dims({0, 1, 3, 2, 4}).reshape(Shape{Mg, K, p, K * out.eta_u});
        gens = Tensor::concat({gens, DG}, -1);
        Q = Tensor::concat({Q, D->sum(2)}, -1);
    }
    out.G = gens;
    out.Q = Q;
    return out;
}

/// The header of a result: the sets as given, the feasibility, cost, factors and outliers.
ConformResult aux_result_header(const ReachProblem<> &problem, const ConformData &data,
                                const ConformSolution &solution) {
    ConformResult result;
    result.sets = problem;
    result.feasible = solution.feasible;
    result.cost = solution.cost;
    result.scaling = solution.alpha;
    result.deviations = data.deviations;
    result.outliers = solution.outliers;
    return result;
}

/// The deviations from the moved centers, if the solution moves them.
void aux_move_deviations(ConformResult &result, const ConformData &data,
                         const ConformSolution &solution) {
    if (data.Q.has_value()) {
        result.deviations =
            data.deviations - data.Q->matmul(solution.dc.reshape(Shape{solution.dc.shape()[0], 1}))
                                  .squeeze(-1)
                                  .expand_dims(1);
    }
}

/// R0, then the parts of U' one after the other: their factors and their center moves.
void aux_scale_sets(ConformResult &result, const ReachProblem<> &problem, const ConformSuite &s,
                    const ConformData &data, const ConformSolution &solution) {
    const Tensor &alpha = solution.alpha;
    const bool moved = data.Q.has_value();
    const int64_t n = s.X0.dim(), eta_x = data.eta_x;
    const auto moved_center = [&](const Zonotope &Z, int64_t at) {
        return moved ? Z.center() + solution.dc.slice(0, at, at + Z.dim()) : Z.center();
    };
    // the initial set with its factors and center move
    result.sets.initial_set =
        Zonotope(moved_center(s.X0, 0),
                 s.X0.generators().multiply(alpha.slice(0, 0, eta_x).reshape(Shape{eta_x, 1})));
    int64_t gen = eta_x, dim = n;
    // a part of U': its factors and its center move, the next columns after it
    const auto scaled = [&](const Zonotope &Z) {
        const int64_t h = Z.nr_generators();
        Zonotope S(moved_center(Z, dim),
                   Z.generators().multiply(alpha.slice(0, gen, gen + h).reshape(Shape{h, 1})));
        gen += h;
        dim += Z.dim();
        return S;
    };
    // the input set, if the system has inputs
    if (s.m > 0) {
        const Zonotope U =
            problem.input_set
                ? scaled(*problem.input_set)
                : scaled(Zonotope(alpha.zeros_like(Shape{s.m}), alpha.zeros_like(Shape{1, s.m})));
        if (problem.input_set) {
            result.sets.input_set = U;
        }
    }
    // the disturbance and noise sets
    if (problem.disturbance_set) {
        result.sets.disturbance_set = scaled(*problem.disturbance_set);
    }
    if (problem.noise_set) {
        result.sets.noise_set = scaled(*problem.noise_set);
    }
}

/// What the linearized run has computed up to a time point: the maps from every earlier point.
struct TimeVarying {
    std::vector<Tensor> phi, As, Cs, Bs, Ds;
    Tensor I;
};

/// Time point k: the maps to it from every j <= k, then one step further: Phi(k + 1, j) = A_k
/// Phi(k, j).
void aux_time_point(TimeVarying &tv, const Tensor &A, const std::optional<Tensor> &B,
                    const Tensor &C, const std::optional<Tensor> &D, int64_t k) {
    const int64_t K = A.shape()[0], n = A.shape()[1], p = C.shape()[1];
    const int64_t m = B ? B->shape()[2] : 0;
    const Tensor &I = tv.I;
    const Tensor Ak = A.slice(0, k, k + 1).squeeze(0), Ck = C.slice(0, k, k + 1).squeeze(0);
    tv.phi.push_back(I);
    tv.Cs.push_back(Ck.matmul(tv.phi.front()));
    for (int64_t j = 0; j < K && m > 0; ++j) {
        const Tensor Bj = B->slice(0, j, j + 1).squeeze(0);
        tv.Ds.push_back(j == k ? D->slice(0, k, k + 1).squeeze(0)
                               : (j < k ? Ck.matmul(tv.phi[std::size_t(j + 1)]).matmul(Bj)
                                        : I.zeros_like(Shape{p, m})));
    }
    // one step further: Phi(k + 1, j) = A_k Phi(k, j)
    for (Tensor &P : tv.phi) {
        P = Ak.matmul(P);
    }
    tv.As.push_back(tv.phi.front());
    for (int64_t j = 0; j < K && m > 0; ++j) {
        const Tensor Bj = B->slice(0, j, j + 1).squeeze(0);
        tv.Bs.push_back(j < k ? tv.phi[std::size_t(j + 1)].matmul(Bj)
                              : (j == k ? Bj : I.zeros_like(Shape{n, m})));
    }
}

/// The model of the time points stacked: A and C, and B and D if there are inputs.
GeneralOutputModel aux_stack_model(const TimeVarying &tv, int64_t K, int64_t n, int64_t p,
                                   int64_t m) {
    GeneralOutputModel G;
    G.A = Tensor::stack(tv.As, 0);
    G.C = Tensor::stack(tv.Cs, 0);
    if (m > 0) {
        G.B = Tensor::stack(tv.Bs, 0).reshape(Shape{K, K, n, m});
        G.D = Tensor::stack(tv.Ds, 0).reshape(Shape{K, K, p, m});
    }
    return G;
}

/// The group mg of the output sets at time point k: whether the deviations lie in the set of
/// R0 and the inputs up to step k.
Tensor aux_group_flags(const ConformData &data, int64_t k, int64_t mg, Tol tol) {
    const int64_t M = data.deviations.shape()[0], S = data.deviations.shape()[1];
    const int64_t Mg = data.G.shape()[0], p = data.G.shape()[2];
    const Tensor G = data.G.slice(0, mg, mg + 1)
                         .slice(1, k, k + 1)
                         .reshape(Shape{p, data.G.shape()[3]})
                         .slice(1, 0, data.eta_x + (k + 1) * data.eta_u);
    const Zonotope Y(G.zeros_like(Shape{p}), G.matrix_transpose());
    const int64_t first = Mg == 1 ? 0 : mg, count = Mg == 1 ? M : 1;
    const Tensor points = data.deviations.slice(0, first, first + count)
                              .slice(2, k, k + 1)
                              .reshape(Shape{count * S, p});
    return priv_conform_contains(Y, points, tol).reshape(Shape{count, S});
}


/// Whether each of the points (N, n) is in Z on its measured entries, those where nan is 0: Z is
/// projected to them. A point without a measured entry counts as inside.
Tensor aux_contains_measured(const Zonotope &Z, const Tensor &points, const Tensor &nan,
                             double tol) {
    const int64_t N = points.shape()[0], n = points.shape()[1];
    const std::vector<double> missing = nan.data();
    // the rows of every pattern of measured entries
    std::map<std::vector<int64_t>, std::vector<int64_t>> rows;
    for (int64_t i = 0; i < N; ++i) {
        std::vector<int64_t> measured;
        for (int64_t j = 0; j < n; ++j) {
            if (missing[std::size_t(i * n + j)] == 0) {
                measured.push_back(j);
            }
        }
        rows[measured].push_back(i);
    }
    // each pattern against the set in its entries
    std::vector<double> in(std::size_t(N), 1.0);
    for (const auto &[dims, of] : rows) {
        if (dims.empty()) {
            continue;
        }
        const Zonotope P(Z.center().take(dims, 0), Z.generators().take(dims, 1));
        const Tensor part = points.take(of, 0).take(dims, 1);
        const std::vector<double> flags = P.contains(part, "exact", tol).tensor().data();
        for (std::size_t k = 0; k < of.size(); ++k) {
            in[std::size_t(of[k])] = flags[k];
        }
    }
    return Tensor::like(points, in, {N});
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The Suite ---------------------------------------------------------------------------------------

ConformSuite priv_conform_suite(const Trajectory &suite, const ReachProblem<> &problem,
                                const ConformDims &dims, const Tensor &like,
                                const std::optional<Tensor> &x0) {
    // 1. the sets, the test cases and the sampling time fit the system
    aux_check_suite(suite, problem, dims, x0);
    // 2. the suite starts with the initial set
    ConformSuite s{.X0 = *problem.initial_set};
    // 3. the numbers of inputs, disturbances and noises
    s.m = dims.m;
    s.r = problem.disturbance_set ? dims.r : 0;
    s.s = problem.noise_set ? dims.s : 0;
    // 4. the time points of the test cases, up to the final time
    s.K = aux_time_points(suite, problem, dims);
    // 5. U' = U x W x V, the zero set standing in for an absent U of a system with inputs
    s.U = aux_joint_input_set(problem, like, dims.m);
    // 6. the nominal data of the test cases
    aux_nominal_data(s, suite, x0, like);
    // 7. the suite
    return s;
}


// The Augmented Problem ---------------------------------------------------------------------------

ConformSetup priv_conform_setup(const LinearSysDT &sys, const Trajectory &suite,
                                const ReachProblem<> &problem) {
    // 1. the dimensions of the system
    const int64_t n = sys.dim(), p = sys.output_dim(), m = sys.input_dim();
    // 2. W and V: their matrices, or the identity when the system has none
    const auto [E, F] = aux_disturbance_matrices(sys, problem);
    // 3. the dimensions of the problem, with the columns of E and F
    const ConformDims dims{.n = n,
                           .p = p,
                           .m = m,
                           .r = E ? E->shape()[1] : 0,
                           .s = F ? F->shape()[1] : 0,
                           .time_step = sys.time_step()};
    // 4. the suite of the test cases
    ConformSuite s = priv_conform_suite(suite, problem, dims, sys.A());
    // 5. the augmented matrices B' = [B E 0] and D' = [D 0 F]
    const auto [B, D] = aux_augmented_matrices(sys, E, F, s);
    // 6. the system with the disturbance and the noise as inputs
    return ConformSetup{std::move(s), LinearSysDT(sys.A(), B, sys.c(), sys.C(), D, sys.k(),
                                                  std::nullopt, std::nullopt, sys.time_step())};
}


// The Output Sets ---------------------------------------------------------------------------------

ConformData priv_conform_data(const ConformSuite &s, const Tensor &C,
                              const std::optional<Tensor> &D, const Tensor &y_nom, bool moves) {
    // 1. the generators of the output sets of every test case, and Q
    ConformData out = aux_output_generators(s, C, D);
    // 2. Q is for the center moves only
    if (!moves) {
        out.Q.reset();
    }
    // 3. the nominal outputs, and the deviations of the measurements from them
    out.nominal = y_nom;
    out.deviations = s.y - y_nom.expand_dims(1);
    // 4. the data
    return out;
}

ConformData priv_conform_data(const ConformSetup &s) {
    // 1. the nominal input at the center of U'
    std::optional<Tensor> u_nom;
    // 2. none without an input set
    if (s.U) {
        u_nom = s.u + s.U->center();
    }
    // 3. the nominal run from the centers of the sets
    const GeneralOutputModel G = s.sys.general_output_model(s.K, s.x0 + s.X0.center(), u_nom);
    // 4. the feedthrough
    std::optional<Tensor> D;
    // 5. none without an input set
    if (s.U) {
        D = G.D.expand_dims(0);
    }
    // 6. the data of the model
    return priv_conform_data(s, G.C.expand_dims(0), D, *G.y, true);
}


// The Conformant Sets -----------------------------------------------------------------------------

ConformResult priv_conform_result(const ReachProblem<> &problem, const ConformSuite &s,
                                  const ConformData &data, const ConformSolution &solution) {
    // 1. the sets as given, the feasibility, the cost, the factors and the outliers
    ConformResult result = aux_result_header(problem, data, solution);
    // 2. an infeasible problem has no sets
    if (!solution.feasible) {
        return result;
    }
    // 3. the deviations from the moved centers
    aux_move_deviations(result, data, solution);
    // 4. R0, then the parts of U' one after the other: their factors and their center moves
    aux_scale_sets(result, problem, s, data, solution);
    // 5. the conformant sets
    return result;
}

ConformModels priv_conform_stack(const std::vector<Tensor> &Cs, const std::vector<Tensor> &Ds,
                                 const std::vector<Tensor> &ys) {
    // 1. the feedthroughs
    std::optional<Tensor> D;
    // 2. none without an input
    if (!Ds.empty()) {
        D = Tensor::stack(Ds, 0);
    }
    // 3. the models stacked
    return {Tensor::stack(Cs, 0), Tensor::stack(ys, 0), D};
}

ConformResult priv_conform_models_result(const ReachProblem<> &problem, const ConformSuite &s,
                                         const ConformModels &models, const alg::Conform &alg) {
    // 1. the data of the models
    const ConformData data = priv_conform_data(s, models.C, models.D, models.y, false);
    // 2. the options of the white-box algorithm
    const alg::ConformWhite &a = std::get<alg::ConformWhite>(alg);
    // 3. the sets of the program of the data
    return priv_conform_result(problem, s, data, priv_conform_program(data, a));
}


// The Linearized Runs -----------------------------------------------------------------------------

GeneralOutputModel priv_general_output_time_varying(const Tensor &A, const std::optional<Tensor> &B,
                                                    const Tensor &C,
                                                    const std::optional<Tensor> &D) {
    // 1. the number of time points, states and outputs, and of inputs
    const int64_t K = A.shape()[0], n = A.shape()[1], p = C.shape()[1];
    const int64_t m = B ? B->shape()[2] : 0;
    // 2. phi[j] holds Phi(k, j) = A_(k-1) .. A_j for the current time point k
    TimeVarying tv;
    tv.I = A.eye_like(n);
    // 3. the maps to every time point k from every j <= k
    for (int64_t k = 0; k < K; ++k) {
        aux_time_point(tv, A, B, C, D, k);
    }
    // 4. the model of the time points stacked, with the inputs if there are any
    return aux_stack_model(tv, K, n, p, m);
}


// The Checks of the Data --------------------------------------------------------------------------

Tensor priv_conform_contains(const Zonotope &Z, const Tensor &points, Tol tol) {
    // 1. the number of points and whether an entry was not measured (NaN)
    const int64_t N = points.shape()[0];
    const Tensor nan = points.detach().isnan();
    // 2. the tolerance: an identified set touches its measurements
    const double within = resolve_tol(tol, points.dtype());
    // 3. every entry measured: all points at once
    if (nan.numel() == 0 || nan.max().item() == 0) {
        return Z.contains(points, "exact", within).tensor().reshape(Shape{N});
    }
    // 4. else the points of one pattern of measured entries together, against the projected set
    return aux_contains_measured(Z, points, nan, within);
}

Tensor priv_conform_inside(const ConformData &data, Tol tol) {
    // 1. the number of time points and of groups of test cases
    const int64_t Mg = data.G.shape()[0], K = data.G.shape()[1];
    // 2. the flags of every time point
    std::vector<Tensor> flags;
    // 3. at time point k: the output set of every group, R0 and the inputs up to step k
    for (int64_t k = 0; k < K; ++k) {
        std::vector<Tensor> groups;
        groups.reserve(std::size_t(Mg));
        for (int64_t mg = 0; mg < Mg; ++mg) {
            groups.push_back(aux_group_flags(data, k, mg, tol));
        }
        flags.push_back(Tensor::concat(groups, 0));
    }
    // 4. the flags stacked over the time points
    return Tensor::stack(flags, 2);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
