// priv_conform_setup - the augmented system and the data of a conformance problem
//
// The disturbance w and the noise v become inputs (CORA's augment_u_with_w, augment_u_with_v):
// B' = [B E 0], D' = [D 0 F] with E = I, F = I when the system has none, and U' = U x W x V; a
// system with inputs but no U gets the zero set as U. The test cases give the nominal initial
// states and inputs (padded with zeros to K time points, zeros for w and v) and the measured
// outputs. priv_output_generators then builds, from the GO model at the centers of the sets, the
// generators of every reachable output set and the deviations of the measurements from the
// nominal outputs (CORA's aux_computeCostConstraints and priv_conform_unifyTrajectories).
//
// Syntax:   ConformSetup s = priv_conform_setup(sys, suite, problem, "conform");
//           OutputGenerators g = priv_output_generators(s);
// Inputs:   sys - the system, suite - the test cases, problem - R0, U, W, V and t_final
// Outputs:  s - the augmented problem, g - the generators and the deviations
// See also: conform, isconform
// References:
//    [1] L. Luetzow, M. Althoff. "Reachset-conformant system identification", IEEE TAC 71(5),
//        2026.
//    [2] M. Althoff, J. M. Dolan. "Reachability computation of low-order models for the safety
//        verification of high-order road vehicle models", ACC 2012, pp. 3559-3566.
//
// CORA: contDynamics/@contDynamics/conform.m
// CORA authors: Matthias Althoff, Laura Luetzow
// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

#include "cont_dynamics/linear_sys_dt/private/priv.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tolerance.h"

#include <algorithm>
#include <cmath>
#include <vector>

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The columns joined side by side; parts that are absent are left out.
std::optional<Tensor> aux_columns(const std::vector<std::optional<Tensor>> &parts) {
    std::vector<Tensor> present;
    for (const std::optional<Tensor> &p : parts)
        if (p) present.push_back(*p);
    if (present.empty()) return std::nullopt;
    return Tensor::concat(present, 1);
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The Augmented Problem ---------------------------------------------------------------------------

ConformSetup priv_conform_setup(const LinearSysDT &sys, const Trajectory &suite,
                                const DiscreteProblem &problem, const char *op) {
    const std::string name = op;
    const int64_t n = sys.dim(), p = sys.output_dim(), m = sys.input_dim();
    if (!problem.initial_set || problem.initial_set->dim() != n)
        CORA_FAIL(Error::dimension_mismatch,
                  name + ": the initial set R0 of the states is required");
    if (problem.input_set && problem.input_set->dim() != m)
        CORA_FAIL(Error::dimension_mismatch, name + ": U must have the input dimension");
    if (!suite.x() || !suite.y())
        CORA_FAIL(Error::wrong_value,
                  name + ": the test cases need the initial states and outputs");
    if (suite.y()->shape()[3] != p || suite.x()->shape()[3] != n)
        CORA_FAIL(Error::dimension_mismatch, name + ": the test cases have other dimensions");
    if (suite.num_steps() > 1 &&
        std::abs(suite.time_step() - sys.time_step()) > numerics::kSamplingMatch)
        CORA_FAIL(Error::wrong_value, name + ": the test cases have another sampling time (" +
                                          std::to_string(suite.time_step()) + ")");
    // W and V: their matrices, or the identity when the system has none
    const std::optional<Zonotope> &W = problem.disturbance_set, &V = problem.noise_set;
    const Tensor &A = sys.A();
    std::optional<Tensor> E, F;
    if (W) E = sys.E() ? *sys.E() : A.eye_like(n);
    if (V) F = sys.F() ? *sys.F() : A.eye_like(p);
    if (W && W->dim() != E->shape()[1])
        CORA_FAIL(Error::dimension_mismatch, name + ": W must have the columns of E");
    if (V && V->dim() != F->shape()[1])
        CORA_FAIL(Error::dimension_mismatch, name + ": V must have the columns of F");
    ConformSetup s{.sys = sys, .X0 = *problem.initial_set};
    s.m = m;
    s.r = W ? W->dim() : 0;
    s.s = V ? V->dim() : 0;
    s.K = suite.num_steps();
    if (problem.t_final > 0 && std::isfinite(problem.t_final))
        s.K = std::min(s.K, priv_steps(sys, problem.t_final, op) + 1);
    // the augmented matrices B' = [B E 0] and D' = [D 0 F]
    const auto zeros = [&](int64_t rows, int64_t cols) -> std::optional<Tensor> {
        if (cols == 0) return std::nullopt;
        return A.zeros_like(Shape{rows, cols});
    };
    const std::optional<Tensor> B =
        m > 0 ? aux_columns({sys.B() ? sys.B() : zeros(n, m), E, zeros(n, s.s)})
              : aux_columns({E, zeros(n, s.s)});
    const std::optional<Tensor> D =
        m > 0 ? aux_columns({sys.D() ? sys.D() : zeros(p, m), zeros(p, s.r), F})
              : aux_columns({zeros(p, s.r), F});
    s.sys = LinearSysDT(A, B, sys.c(), sys.C(), D, sys.k(), std::nullopt, std::nullopt,
                        sys.time_step());
    // U' = U x W x V, the zero set standing in for an absent U of a system with inputs
    std::vector<Zonotope> parts;
    if (m > 0)
        parts.push_back(problem.input_set
                            ? *problem.input_set
                            : Zonotope(A.zeros_like(Shape{m}), A.zeros_like(Shape{1, m})));
    if (W) parts.push_back(*W);
    if (V) parts.push_back(*V);
    if (!parts.empty()) {
        Zonotope U = parts.front();
        for (std::size_t i = 1; i < parts.size(); ++i) U = U.cart_prod(parts[i]);
        s.U = U;
    }
    // the nominal data of the test cases
    const int64_t M = suite.num_trajectories(), K = s.K;
    s.x0 = suite.initial_state();
    s.y = suite.y()->slice(2, 0, K);
    const int64_t mm = m + s.r + s.s;
    if (mm > 0) {
        Tensor u = A.zeros_like(Shape{M, K, mm});
        if (m > 0 && suite.u()) {
            if (suite.u()->shape()[2] > m)
                CORA_FAIL(Error::dimension_mismatch, name + ": the test inputs have more "
                                                            "components than the system");
            // the nominal inputs padded with zeros to m components and K points, then w and v
            Tensor given = suite.u()->slice(1, 0, std::min(K, suite.u()->shape()[1]));
            if (given.shape()[2] < m)
                given = Tensor::concat(
                    {given, given.zeros_like(Shape{M, given.shape()[1], m - given.shape()[2]})}, 2);
            if (given.shape()[1] < K)
                given =
                    Tensor::concat({given, given.zeros_like(Shape{M, K - given.shape()[1], m})}, 1);
            u = mm > m ? Tensor::concat({given, given.zeros_like(Shape{M, K, mm - m})}, 2) : given;
        }
        s.u = u;
    }
    return s;
}

// The Output Sets ---------------------------------------------------------------------------------

OutputGenerators priv_output_generators(const ConformSetup &s) {
    const int64_t K = s.K;
    const Tensor GX = s.X0.generators().matrix_transpose(); // (n, eta_x)
    // the nominal run from the centers of the sets
    std::optional<Tensor> u_nom;
    if (s.U) u_nom = s.u + s.U->center();
    const GOModel G = s.sys.compute_go(K, s.x0 + s.X0.center(), u_nom);
    OutputGenerators out;
    out.eta_x = GX.shape()[1];
    Tensor gens = G.C.matmul(GX); // (K, p, eta_x)
    Tensor Q = G.C;               // (K, p, n)
    if (s.U) {
        // D_kj G_U for every j, side by side: (K, p, K eta_u)
        const Tensor GU = s.U->generators().matrix_transpose();
        out.eta_u = GU.shape()[1];
        const int64_t p = gens.shape()[1];
        const Tensor DG =
            G.D.matmul(GU).permute_dims({0, 2, 1, 3}).reshape(Shape{K, p, K * out.eta_u});
        gens = Tensor::concat({gens, DG}, -1);
        Q = Tensor::concat({Q, G.D.sum(1)}, -1);
    }
    out.G = gens;
    out.Q = Q;
    out.deviations = s.y - G.y->expand_dims(1);
    return out;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
