// test_lean_nonlinear_sys_dt_observe - the set-based observers of NonlinearSysDT against CORALean
//
// NonlinearSysDT::observe with FRad-A, FRad-B, VolMin-A and VolMin-B on the lean backend against
// the oracle's nonlinearSysDT.observeStripBased (NonlinearSysDT.observeStripBasedCoraFloat: every
// estimate holds the true state), bit for bit at nearest: the prediction by one linearized step,
// the strips and their cuts, the reduction. The output is linear, y = C x + D u + k + v. FRad-B's
// gains (a matrix inverse), VolMin-A's (a linear program) and VolMin-B's choice of the generator
// (singular values) are inputs,
// recomputed here by CORA.cpp's own operations from its estimates.

// Authors:       Claude Sonnet 5.6
// Written:       29-December-2026
// Last update:   29-December-2026
// Reviewed:      ---

// ORACLE: contDynamics/@nonlinearSysDT/executeObserver.m
// ORACLE: contDynamics/@nonlinearSysDT/private/priv_observe_FRadA.m
// ORACLE: contDynamics/@nonlinearSysDT/private/priv_observe_FRadB.m
// ORACLE: contDynamics/@nonlinearSysDT/private/priv_observe_volMinB.m
// ORACLE: contDynamics/@nonlinearSysDT/private/priv_observe_volMinA.m
// ORACLE: contDynamics/@contDynamics/observe.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys_dt/algorithms/f_rad_a.h"
#include "cora/dynamics/linear_sys_dt/algorithms/f_rad_b.h"
#include "cora/dynamics/linear_sys_dt/algorithms/linear_observe.h"
#include "cora/dynamics/linear_sys_dt/algorithms/observe_problem.h"
#include "cora/dynamics/linear_sys_dt/algorithms/vol_min_a.h"
#include "cora/dynamics/linear_sys_dt/algorithms/vol_min_b.h"
#include "cora/dynamics/nonlinear_sys_dt/algorithms/discrete_linearization.h"
#include "cora/dynamics/nonlinear_sys_dt/nonlinear_sys_dt.h"
#include "cora/global/expr.h"
#include "cora/global/json.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/nonlinear_sys_dt/private/priv.h"
#include "observe_oracle_testing.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::tensor;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Vars = std::vector<Expr>;

/// Two states, one input: nonlinear in both.
Vars aux_field(const Vars &x, const Vars &u) {
    return {x[0] + 0.1 * x[1] + 0.05 * u[0], 0.9 * x[1] - 0.1 * sin(x[0]) + 0.02 * x[0] * x[1]};
}

/// The output equation C x + D u + k, two outputs.
Vars aux_output(const Vars &x, const Vars &u) {
    return {x[0] + 0.5 * x[1] + 0.25 * u[0] + 0.125, 0.25 * x[0] - x[1] - 0.5};
}

Json aux_wire(const Tensor &x) { return cora::lean::Wire(cora::lean::Tensor(x)).json; }
Json aux_wire(const Zonotope &Z) { return cora::lean::Wire(cora::lean::Zonotope(Z)).json; }

/// The sets, the inputs and the measurements of a run.
struct Case {
    Zonotope X0, W, V;
    Tensor u, y;
};

/// The request of the oracle: the trees of the field and the output matrices.
Json aux_request(const Case &c, const char *cut, int64_t order) {
    // the field as trees, each constant exact
    Json trees = Json::array();
    for (const Expr &e : aux_field({Expr::var(0), Expr::var(1)}, {Expr::var(2)})) {
        trees.push(
            Json::parse(e.to_json(2, [](double v) { return cora::lean::Tensor::encode(v); })));
    }
    return Json::object()
        .set("op", "nonlinearSysDT.observeStripBased")
        .set("dtype", cora::lean::dtype())
        .set("n", int64_t(2))
        .set("m", int64_t(1))
        .set("f", trees)
        .set("C", aux_wire(Tensor::from_data({1.0, 0.5, 0.25, -1.0}, {2, 2})))
        .set("D", aux_wire(Tensor::from_data({0.25, 0.0}, {2, 1})))
        .set("kout", aux_wire(Tensor::from_data({0.125, -0.5}, {2})))
        .set("u", aux_wire(c.u))
        .set("y", aux_wire(c.y))
        // the sets, the cut and the orders of the run
        .set("X0", aux_wire(c.X0))
        .set("W", aux_wire(c.W))
        .set("V", aux_wire(c.V))
        .set("cut", cut)
        .set("tensorOrder", int64_t(2))
        .set("errorOrder", int64_t(1))
        .set("order", order);
}

/// The estimates of CORA.cpp against those of the oracle.
void aux_compare(const std::string &what, const ReachSet<Set> &R, const Json &reply) {
    // one zonotope per measurement, none if the model failed
    const Json &out = reply.at("R");
    test::check(!out.is_null() && out.size() == R.time_point.size(),
                what + ": one estimate per measurement");
    for (std::size_t k = 0; !out.is_null() && k < out.size() && k < R.time_point.size(); ++k) {
        const std::string tag = what + ", estimate " + std::to_string(k);
        test::check(oracle::agree(tag, R.time_point[k].as<Zonotope>(),
                                  cora::lean::Zonotope::from_json(cora::lean::dtype(), out[k])),
                    tag);
    }
}

/// The zonotope that step k cuts: X0, then the prediction from the estimate k - 1.
Zonotope aux_cut_zonotope(const NonlinearSysDT &sys, const Case &c, const ReachSet<Set> &R,
                          std::size_t k, int order) {
    if (k == 0) {
        return c.X0;
    }
    const Tensor u = c.u.slice(0, int64_t(k) - 1, int64_t(k)).squeeze(0);
    const std::optional<Zonotope> U(Zonotope(u, u.zeros_like({0, 1})));
    alg::DiscreteLinearization steps;
    steps.zonotope_order = order;
    return priv_lin_reach(sys, R.time_point[k - 1].as<Zonotope>(), U, steps).first.plus(c.W);
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("nonlinearSysDT.observeStripBased", [](oracle::Random &rnd) {
        const NonlinearSysDT sys(aux_field, 2, 1, 0.1, aux_output, 2);
        const int64_t K = 5;
        const Case c{rnd.zonotope(2, 3) * 0.2, rnd.zonotope(2, 2) * 0.02, rnd.zonotope(2, 2) * 0.05,
                     rnd.matrix(K, 1), rnd.matrix(K, 2)};
        const ObserveProblem problem{c.X0, c.W, c.V, c.y, c.u};
        // FRad-A, its gains formed by the oracle
        const ReachSet<Set> RA = sys.observe(problem, alg::FRadA{.zonotope_order = 3});
        aux_compare("FRad-A", RA, cora::lean::call(aux_request(c, "alamoFRad", 3)));
        // FRad-B: the gain of each step from the zonotope it cuts
        const ReachSet<Set> RB = sys.observe(problem, alg::FRadB{.zonotope_order = 3});
        const Tensor C = Tensor::from_data({1.0, 0.5, 0.25, -1.0}, {2, 2});
        const Tensor F = c.V.generators().matrix_transpose();
        Json gains = Json::array();
        for (std::size_t k = 0; k < RB.time_point.size(); ++k) {
            const Tensor G = aux_cut_zonotope(sys, c, RB, k, 3).generators().matrix_transpose();
            const Tensor P = G.matmul(G.matrix_transpose());
            const Tensor S =
                C.matmul(P).matmul(C.matrix_transpose()) + F.matmul(F.matrix_transpose());
            gains.push(aux_wire(P.matmul(C.matrix_transpose()).matmul(S.inv())));
        }
        Json wang = aux_request(c, "gain", 3);
        wang.set("gains", gains);
        aux_compare("FRad-B", RB, cora::lean::call(wang));
        // VolMin-B: the choice of each strip from the zonotope it cuts
        const ReachSet<Set> RV = sys.observe(problem, alg::VolMinB{.zonotope_order = 3});
        // the strips of the box of V, and the output without D u + k + the center of V
        const Tensor sigma = c.V.generators().abs().sum(0);
        const Tensor D = Tensor::from_data({0.25, 0.0}, {2, 1});
        const Tensor offset = Tensor::from_data({0.125, -0.5}, {2});
        Json choices = Json::array();
        // the choice of every step, strip after strip
        for (std::size_t k = 0; k < RV.time_point.size(); ++k) {
            Zonotope Z = aux_cut_zonotope(sys, c, RV, k, 3);
            const Tensor u = c.u.slice(0, int64_t(k), int64_t(k) + 1).squeeze(0);
            const Tensor y = c.y.slice(0, int64_t(k), int64_t(k) + 1).squeeze(0) -
                             D.matmul(u.reshape(Shape{1, 1})).reshape(Shape{2}) - offset -
                             c.V.center();
            Json step = Json::array();
            for (int64_t i = 0; i < 2; ++i) {
                const Tensor Ci = C.slice(0, i, i + 1), si = sigma.slice(0, i, i + 1);
                step.push(test::observe::bravo_choice(Z, Ci, si.expand_dims(-1)));
                Z = Z.intersect_strip(Ci, si, y.slice(0, i, i + 1), "bravo");
            }
            choices.push(std::move(step));
        }
        Json bravo = aux_request(c, "bravo", 3);
        bravo.set("choices", std::move(choices));
        aux_compare("VolMin-B", RV, cora::lean::call(bravo));
        // VolMin-A: the gain of each strip from the zonotope it cuts, by its linear program
        const ReachSet<Set> RL = sys.observe(problem, alg::VolMinA{.zonotope_order = 3});
        Json volume = Json::array();
        for (std::size_t k = 0; k < RL.time_point.size(); ++k) {
            const Tensor u = c.u.slice(0, int64_t(k), int64_t(k) + 1).squeeze(0);
            const Tensor y = c.y.slice(0, int64_t(k), int64_t(k) + 1).squeeze(0) -
                             D.matmul(u.reshape(Shape{1, 1})).reshape(Shape{2}) - offset -
                             c.V.center();
            volume.push(aux_wire(
                test::observe::volume_gains(aux_cut_zonotope(sys, c, RL, k, 3), C, sigma, y)));
        }
        Json alamo = aux_request(c, "columns", 3);
        alamo.set("gains", volume);
        aux_compare("VolMin-A", RL, cora::lean::call(alamo));
    });
    return test::finish("lean nonlinear_sys_dt observe");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
