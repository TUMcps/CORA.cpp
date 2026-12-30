// test_lean_lin_prob_steps - the steps of a linear system with white noise against CORALean
//
// The covariance of the noise over a time (CORALean's LinProbSys.noiseCovarianceFloat, theorem
// mem_noiseCovarianceFloat, and Interval.loewnerUpper), and init_reach and post
// (LinProbSys.probStepFloat, theorem probStepFloat_outer): the means and the covariances over a
// step and at its end, bit for bit at nearest, from the first step and from the end of a step, with
// inputs and without, for noise of fewer and more sources than states.

// Authors:       Claude Opus 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contDynamics/@linProbSys/private/priv_inputSolution.m
// ORACLE: contDynamics/@linProbSys/private/priv_tie.m
// ORACLE: contDynamics/@linProbSys/private/priv_pexpm.m
// ORACLE: contDynamics/@linProbSys/initReach.m
// ORACLE: contDynamics/@linProbSys/post.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/lin_prob_sys/algorithms/prob_standard.h"
#include "cora/dynamics/lin_prob_sys/lin_prob_sys.h"
#include "cora/global/json.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/lin_prob_sys/private/priv.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The halvings of the noise as priv_noise chooses them: the norm of [-A CC'; 0 A'] t.
int aux_halvings(const LinProbSys &sys, double t) {
    const Tensor CC = sys.C().matmul(sys.C().matrix_transpose());
    const Tensor &A = sys.A();
    const Tensor rows = Tensor::concat({A.abs() + CC.abs(), A.matrix_transpose().abs()}, 0) * t;
    const double norm = rows.sum(-1).max().item();
    return norm > 1 ? int(std::ceil(std::log2(norm))) : 0;
}

/// A number of a request, exactly.
lean::Wire aux_number(double v) { return lean::Wire(Json(lean::Tensor::encode(v)), ""); }

/// The covariance of the noise over the time t.
void aux_noise(const std::string &name, const LinProbSys &sys, double t) {
    const lean::Reply r =
        lean::ask("linProbSys.noiseCovariance", {{"A", lean::Tensor(sys.A())},
                                                 {"C", lean::Tensor(sys.C())},
                                                 {"time", aux_number(t)},
                                                 {"halvings", aux_halvings(sys, t)},
                                                 {"order", 20}});
    const Noise mine = priv_noise(sys.A(), sys.C(), t);
    oracle::check(name + ": noise", mine.covariance, r.get<lean::Interval>("noise"));
    oracle::check(name + ": flow", mine.flow, r.get<lean::Interval>("flow"));
    oracle::check(name + ": above", sys.noise_covariance(t), r.get<lean::Tensor>("above"));
}

/// A step from the laws R against the oracle's.
void aux_step(const std::string &name, const LinProbSys &sys, const ProbZonotope &R,
              const std::optional<Zonotope> &U, const alg::ProbStandard &alg,
              const ProbStep &mine) {
    const Tensor &c = R.center();
    std::vector<lean::Operand> request{
        {"A", lean::Tensor(sys.A())},
        {"C", lean::Tensor(sys.C())},
        {"x0", lean::Tensor(c.expand_dims(-1))},
        {"G0", lean::Tensor(R.mean().generators().matrix_transpose())},
        {"sigma", lean::Tensor(R.sigma())},
        {"gamma", aux_number(R.gamma())},
        {"timeStep", aux_number(alg.time_step)},
        {"zonotopeOrder", alg.zonotope_order},
        {"halvings", aux_halvings(sys, alg.time_step)},
        {"order", 20},
        {"precision", 50}};
    if (U) {
        request.push_back({"B", lean::Tensor(*sys.B())});
        request.push_back({"uc", lean::Tensor(U->center().expand_dims(-1))});
        request.push_back({"GU", lean::Tensor(U->generators().matrix_transpose())});
        // a constant input: the curvature that alg::Standard then chooses
        request.push_back({"curvature", lean::Wire(Json("speed"), "")});
    }
    const lean::Reply r = lean::ask("linProbSys.step", request);
    oracle::check(name + ": over", mine.time_interval.mean(),
                  r.get<lean::Zonotope>("timeInterval"));
    oracle::check(name + ": end", mine.time_point.mean(), r.get<lean::Zonotope>("timePoint"));
    oracle::check(name + ": covariance over", mine.time_interval.sigma(),
                  r.get<lean::Tensor>("sigmaInterval"));
    oracle::check(name + ": covariance at the end", mine.time_point.sigma(),
                  r.get<lean::Tensor>("sigmaPoint"));
}

/// Three steps of a random system of n states with m inputs (0: none) and q sources of noise.
void aux_steps(oracle::Random &rnd, int64_t n, int64_t m, int64_t q, int order) {
    const std::string name = "n = " + std::to_string(n) + ", m = " + std::to_string(m) +
                             ", q = " + std::to_string(q) + ", order " + std::to_string(order);
    const std::optional<Tensor> B = m > 0 ? std::optional(rnd.matrix(n, m)) : std::nullopt;
    const LinProbSys sys(rnd.matrix(n, n) - Tensor::eye(n) * 0.5, B, rnd.matrix(n, q));
    const std::optional<Zonotope> U =
        m > 0 ? std::optional<Zonotope>(rnd.zonotope(m, 2) * 0.1) : std::nullopt;
    const ProbZonotope R0(rnd.zonotope(n, n + 1), rnd.matrix(n + 1, n) * 0.25, 3);
    const alg::ProbStandard alg{.time_step = 0.125, .zonotope_order = order};
    aux_noise(name, sys, 0.125);
    aux_noise(name + ", a longer time", sys, 2.5);
    ProbStep step = sys.init_reach(R0, U, alg);
    aux_step(name + ": first step", sys, R0, U, alg, step);
    for (int k = 0; k < 2; ++k) {
        const ProbStep next = sys.post(step, U, alg);
        aux_step(name + ": next step", sys, step.time_point, U, alg, next);
        step = next;
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("linProbSys.step", [](oracle::Random &rnd) {
        aux_steps(rnd, 1, 1, 1, 50);
        aux_steps(rnd, 2, 0, 2, 50);
        aux_steps(rnd, 2, 2, 1, 2);
        aux_steps(rnd, 3, 1, 4, 3);
    });
    return test::finish("lean lin_prob_sys steps");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
