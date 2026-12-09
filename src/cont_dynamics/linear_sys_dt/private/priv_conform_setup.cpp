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
//           ConformSuite s = priv_conform_suite(suite, problem, dims, like, "conform");
//           ConformData d = priv_conform_data(priv_conform_setup(sys, suite, problem, "conform"));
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

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_sys_dt/private/priv.h"
#include "cora/cont_dynamics/algorithms/conform.h"
#include "cora/cont_dynamics/algorithms/conform_white.h"
#include "cora/cont_dynamics/conformance.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/cont_dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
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
                  int64_t extra, const std::string &name) {
    Tensor u = like.zeros_like(Shape{M, K, m + extra});
    if (m == 0 || !suite.u()) {
        return u;
    }
    if (suite.u()->shape()[2] > m) {
        CORA_FAIL(Error::dimension_mismatch,
                  name + ": the test inputs have more components than the system");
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

} // namespace


// ===========================================  MAIN  =========================================== //

// The Suite ---------------------------------------------------------------------------------------

ConformSuite priv_conform_suite(const Trajectory &suite, const ReachProblem<> &problem,
                                const ConformDims &dims, const Tensor &like, const char *op,
                                const std::optional<Tensor> &x0) {
    const std::string name = op;
    const int64_t n = dims.n, p = dims.p, m = dims.m;
    if (!problem.initial_set || problem.initial_set->dim() != n) {
        CORA_FAIL(Error::dimension_mismatch,
                  name + ": the initial set R0 of the states is required");
    }
    if (problem.input_set && problem.input_set->dim() != m) {
        CORA_FAIL(Error::dimension_mismatch, name + ": U must have the input dimension");
    }
    if ((!x0 && !suite.x()) || !suite.y()) {
        CORA_FAIL(Error::wrong_value,
                  name + ": the test cases need the initial states and outputs");
    }
    // the test cases: dimensions and sampling time
    if (suite.y()->shape()[3] != p || (!x0 && suite.x()->shape()[3] != n)) {
        CORA_FAIL(Error::dimension_mismatch, name + ": the test cases have other dimensions");
    }
    if (suite.num_steps() > 1 &&
        std::abs(suite.time_step() - dims.time_step) > numerics::kSamplingMatch) {
        CORA_FAIL(Error::wrong_value, name + ": the test cases have another sampling time (" +
                                          std::to_string(suite.time_step()) + ")");
    }
    const std::optional<Zonotope> &W = problem.disturbance_set, &V = problem.noise_set;
    if (W && W->dim() != dims.r) {
        CORA_FAIL(Error::dimension_mismatch, name + ": W must have the columns of E");
    }
    if (V && V->dim() != dims.s) {
        CORA_FAIL(Error::dimension_mismatch, name + ": V must have the columns of F");
    }
    ConformSuite s{.X0 = *problem.initial_set};
    s.m = m;
    s.r = W ? dims.r : 0;
    s.s = V ? dims.s : 0;
    s.K = suite.num_steps();
    if (problem.t_final > 0 && std::isfinite(problem.t_final)) {
        s.K = std::min(s.K, priv_steps(dims.time_step, problem.t_final, op) + 1);
    }
    // U' = U x W x V, the zero set standing in for an absent U of a system with inputs
    std::vector<Zonotope> parts;
    if (m > 0) {
        parts.push_back(problem.input_set
                            ? *problem.input_set
                            : Zonotope(like.zeros_like(Shape{m}), like.zeros_like(Shape{1, m})));
    }
    if (W) {
        parts.push_back(*W);
    }
    if (V) {
        parts.push_back(*V);
    }
    if (!parts.empty()) {
        Zonotope U = parts.front();
        for (std::size_t i = 1; i < parts.size(); ++i) {
            U = U.cart_prod(parts[i]);
        }
        s.U = U;
    }
    // the nominal data of the test cases
    const int64_t M = suite.num_trajectories(), K = s.K;
    s.x0 = x0 ? *x0 : suite.initial_state();
    s.y = suite.y()->slice(2, 0, K);
    if (m + s.r + s.s > 0) {
        s.u = aux_inputs(suite, like, M, K, m, s.r + s.s, name);
    }
    return s;
}


// The Augmented Problem ---------------------------------------------------------------------------

ConformSetup priv_conform_setup(const LinearSysDT &sys, const Trajectory &suite,
                                const ReachProblem<> &problem, const char *op) {
    const int64_t n = sys.dim(), p = sys.output_dim(), m = sys.input_dim();
    // W and V: their matrices, or the identity when the system has none
    const Tensor &A = sys.A();
    std::optional<Tensor> E, F;
    if (problem.disturbance_set) {
        E = sys.E() ? *sys.E() : A.eye_like(n);
    }
    if (problem.noise_set) {
        F = sys.F() ? *sys.F() : A.eye_like(p);
    }
    const ConformDims dims{.n = n,
                           .p = p,
                           .m = m,
                           .r = E ? E->shape()[1] : 0,
                           .s = F ? F->shape()[1] : 0,
                           .time_step = sys.time_step()};
    ConformSuite s = priv_conform_suite(suite, problem, dims, A, op);
    // the augmented matrices B' = [B E 0] and D' = [D 0 F]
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
    return ConformSetup{std::move(s), LinearSysDT(A, B, sys.c(), sys.C(), D, sys.k(), std::nullopt,
                                                  std::nullopt, sys.time_step())};
}


// The Output Sets ---------------------------------------------------------------------------------

ConformData priv_conform_data(const ConformSuite &s, const Tensor &C,
                              const std::optional<Tensor> &D, const Tensor &y_nom, bool moves) {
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
    if (moves) {
        out.Q = Q;
    }
    out.nominal = y_nom;
    out.deviations = s.y - y_nom.expand_dims(1);
    return out;
}

ConformData priv_conform_data(const ConformSetup &s) {
    // the nominal run from the centers of the sets
    std::optional<Tensor> u_nom;
    if (s.U) {
        u_nom = s.u + s.U->center();
    }
    const GeneralOutputModel G = s.sys.general_output_model(s.K, s.x0 + s.X0.center(), u_nom);
    std::optional<Tensor> D;
    if (s.U) {
        D = G.D.expand_dims(0);
    }
    return priv_conform_data(s, G.C.expand_dims(0), D, *G.y, true);
}


// The Conformant Sets -----------------------------------------------------------------------------

ConformResult priv_conform_result(const ReachProblem<> &problem, const ConformSuite &s,
                                  const ConformData &data, const ConformSolution &solution) {
    ConformResult result;
    result.sets = problem;
    result.feasible = solution.feasible;
    result.cost = solution.cost;
    result.scaling = solution.alpha;
    result.deviations = data.deviations;
    result.outliers = solution.outliers;
    if (!solution.feasible) {
        return result;
    }
    const Tensor &alpha = solution.alpha;
    // the deviations from the moved centers
    const bool moved = data.Q.has_value();
    if (moved) {
        result.deviations =
            data.deviations - data.Q->matmul(solution.dc.reshape(Shape{solution.dc.shape()[0], 1}))
                                  .squeeze(-1)
                                  .expand_dims(1);
    }
    // R0, then the parts of U' one after the other: their factors and their center moves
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
    return result;
}

ConformModels priv_conform_stack(const std::vector<Tensor> &Cs, const std::vector<Tensor> &Ds,
                                 const std::vector<Tensor> &ys) {
    std::optional<Tensor> D;
    if (!Ds.empty()) {
        D = Tensor::stack(Ds, 0);
    }
    return {Tensor::stack(Cs, 0), Tensor::stack(ys, 0), D};
}

ConformResult priv_conform_models_result(const ReachProblem<> &problem, const ConformSuite &s,
                                         const ConformModels &models, const alg::Conform &alg) {
    const ConformData data = priv_conform_data(s, models.C, models.D, models.y, false);
    const alg::ConformWhite &a = std::get<alg::ConformWhite>(alg);
    return priv_conform_result(problem, s, data, priv_conform_program(data, a));
}


// The Linearized Runs -----------------------------------------------------------------------------

GeneralOutputModel priv_general_output_time_varying(const Tensor &A, const std::optional<Tensor> &B,
                                                    const Tensor &C,
                                                    const std::optional<Tensor> &D) {
    const int64_t K = A.shape()[0], n = A.shape()[1], p = C.shape()[1];
    const int64_t m = B ? B->shape()[2] : 0;
    // phi[j] holds Phi(k, j) = A_(k-1) .. A_j for the current time point k
    std::vector<Tensor> phi, As, Cs, Bs, Ds;
    const Tensor I = A.eye_like(n);
    for (int64_t k = 0; k < K; ++k) {
        // the maps to time point k from every j <= k
        const Tensor Ak = A.slice(0, k, k + 1).squeeze(0), Ck = C.slice(0, k, k + 1).squeeze(0);
        phi.push_back(I);
        Cs.push_back(Ck.matmul(phi.front()));
        for (int64_t j = 0; j < K && m > 0; ++j) {
            const Tensor Bj = B->slice(0, j, j + 1).squeeze(0);
            Ds.push_back(j == k ? D->slice(0, k, k + 1).squeeze(0)
                                : (j < k ? Ck.matmul(phi[std::size_t(j + 1)]).matmul(Bj)
                                         : I.zeros_like(Shape{p, m})));
        }
        // one step further: Phi(k + 1, j) = A_k Phi(k, j)
        for (Tensor &P : phi) {
            P = Ak.matmul(P);
        }
        As.push_back(phi.front());
        for (int64_t j = 0; j < K && m > 0; ++j) {
            const Tensor Bj = B->slice(0, j, j + 1).squeeze(0);
            Bs.push_back(j < k ? phi[std::size_t(j + 1)].matmul(Bj)
                               : (j == k ? Bj : I.zeros_like(Shape{n, m})));
        }
    }
    GeneralOutputModel G;
    G.A = Tensor::stack(As, 0);
    G.C = Tensor::stack(Cs, 0);
    if (m > 0) {
        G.B = Tensor::stack(Bs, 0).reshape(Shape{K, K, n, m});
        G.D = Tensor::stack(Ds, 0).reshape(Shape{K, K, p, m});
    }
    return G;
}


// The Checks of the Data --------------------------------------------------------------------------

Tensor priv_conform_contains(const Zonotope &Z, const Tensor &points, Tol tol) {
    const int64_t N = points.shape()[0];
    const Tensor nan = points.detach().isnan().any(1);
    const Tensor clean = Tensor::where(points.detach().isnan(), points.zeros_like(), points);
    const Tensor in = Z.contains(clean, "exact", tol).tensor().reshape(Shape{N});
    return Tensor::where(nan, nan.ones_like(), in);
}

Tensor priv_conform_inside(const ConformData &data, Tol tol) {
    const int64_t M = data.deviations.shape()[0], S = data.deviations.shape()[1];
    const int64_t Mg = data.G.shape()[0], K = data.G.shape()[1], p = data.G.shape()[2];
    std::vector<Tensor> flags;
    for (int64_t k = 0; k < K; ++k) {
        // the output set at time point k of every group: R0 and the inputs up to step k
        std::vector<Tensor> groups;
        for (int64_t mg = 0; mg < Mg; ++mg) {
            const Tensor G = data.G.slice(0, mg, mg + 1)
                                 .slice(1, k, k + 1)
                                 .reshape(Shape{p, data.G.shape()[3]})
                                 .slice(1, 0, data.eta_x + (k + 1) * data.eta_u);
            const Zonotope Y(G.zeros_like(Shape{p}), G.matrix_transpose());
            const int64_t first = Mg == 1 ? 0 : mg, count = Mg == 1 ? M : 1;
            const Tensor points = data.deviations.slice(0, first, first + count)
                                      .slice(2, k, k + 1)
                                      .reshape(Shape{count * S, p});
            groups.push_back(priv_conform_contains(Y, points, tol).reshape(Shape{count, S}));
        }
        flags.push_back(Tensor::concat(groups, 0));
    }
    return Tensor::stack(flags, 2);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
