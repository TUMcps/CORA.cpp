// conform - reachset conformance synthesis of a nonlinear ARX model, as CORA's conform
//
// The model is linearized along the nominal run of every test case (from its first p measured
// outputs plus the center of R0, under u + c(U)); the reachable outputs of the linearization are
// the zonotopes of its GO model (compute_go), so the sets are found as for a linear system
// (priv_conform_white). The noise v(k) adds to the output y(k) like the linearization error l(k),
// so its matrices are E of the GO model (CORA's augment_u_with_v), and the center of V moves the
// nominal outputs through E. As in CORA the centers do not move. The options, outliers and
// recursion are those of LinearSysDT::conform.
//
// Syntax:
//           r = sys.conform(suite, problem);
//           r = sys.conform(suite, problem, alg);
//
// Inputs:
//           suite - the test cases (u, outputs y; the first p outputs give the window)
//           problem - R0 (p q), U, V and t_final
//           alg - alg::ConformWhite
//
// Outputs:
//           r - the conformant sets, the cost, the scaling factors, the deviations, feasibility
//
// See also: compute_go, cont_dynamics/linear_arx/conform.cpp
//
// References:
//    [1] L. Luetzow, M. Althoff. "Reachset-conformant system identification", IEEE TAC 71(5),
//        2026.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Laura Luetzow
// CORA: contDynamics/@contDynamics/conform.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_arx/private/priv.h"
#include "cora/cont_dynamics/nonlinear_arx/nonlinear_arx.h"
#include "cora/global/error.h"

#include <variant>
#include <vector>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NonlinearARX::conform are wrong.
void aux_check_inputs(const ReachProblem<> &problem) {
    if (!(problem.t_final >= 0))
        CORA_FAIL(Error::wrong_value,
                  std::string("conform: t_final must be >= 0 (0: the whole suite)"));
}

} // namespace


// ===========================================  MAIN  =========================================== //

ConformResult NonlinearARX::conform(const Trajectory &test_suite, const ReachProblem<> &problem,
                                    const alg::Conform &alg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) std::visit([](const auto &a) { a.validate(); }, alg);

    if (checks.on()) aux_check_inputs(problem);

    const int64_t p = order(), q = output_dim(), m = input_dim();
    // the backend of the data (a suite without outputs is refused below)
    const Tensor like = test_suite.y() ? *test_suite.y() : Tensor();
    const ConformSuite s =
        priv_arx_conform_suite(test_suite, problem, p, q, m, time_step_, like, "conform");
    // the GO model of every test case at the centers of the sets: D of u, then E of v
    const int64_t M = s.x0.shape()[0];
    std::vector<Tensor> Cs, Ds, ys;
    for (int64_t i = 0; i < M; ++i) {
        const Tensor y0 = (s.x0.slice(0, i, i + 1).squeeze(0) + s.X0.center()).reshape(Shape{p, q});
        std::optional<Tensor> u;
        if (m > 0) u = (s.u.slice(0, i, i + 1).squeeze(0) + s.U->center()).slice(1, 0, m);
        const GOModel G = compute_go(s.K, y0, u);
        Cs.push_back(G.C);
        std::vector<Tensor> parts;
        if (m > 0) parts.push_back(G.D);
        if (s.s > 0) parts.push_back(*G.E);
        if (!parts.empty()) Ds.push_back(Tensor::concat(parts, 3));
        // the center of V moves the nominal outputs, to first order through E
        Tensor y = G.y->squeeze(0);
        if (s.s > 0) {
            const Tensor c_v = s.U->center().slice(0, m, m + q).reshape(Shape{q, 1});
            y = y + G.E->sum(1).matmul(c_v).squeeze(-1);
        }
        ys.push_back(y);
    }
    std::optional<Tensor> D;
    if (!Ds.empty()) D = Tensor::stack(Ds, 0);
    const ConformData data =
        priv_conform_data(s, Tensor::stack(Cs, 0), D, Tensor::stack(ys, 0), false);
    const alg::ConformWhite &a = std::get<alg::ConformWhite>(alg);
    return priv_conform_result(problem, s, data, priv_conform_program(data, a));
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
