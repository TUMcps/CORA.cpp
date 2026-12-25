// test_lean_linear_sys_verify_support_hidden - when verify gives up the log norm for a weight
//
// The certified loop of verify's support function algorithm runs with the growth bound of the log
// norm until the errors that it scales hide a distance at a time point that is not verified. Then
// smaller steps do not help, and the run starts again with a Lyapunov weight. Here the distances
// and their errors are those of the trace of linearSys.verifySupportFunc: the weight follows the
// first pass where an error hides a distance of the oracle, for errors of the initial set alone,
// of a constant and a varying input alone, and of both, from above and from below.

// Authors:       Claude Opus 5.6
// Written:       25-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contDynamics/@linearSys/private/priv_verifyRA_supportFunc.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/algorithms/reach_avoid_support_function.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/oracle/linear_sys.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "dynamics/linear_sys/private/priv_verify.h"
#include "dynamics/linear_sys/private/priv_verify_correction.h"
#include "oracle_testing.h"
#include "spec_testing.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::specification;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The factor of the step size: a run that misses the hidden distance soon has too many steps.
constexpr double kShrink = 0x1p-10;

/// Whether an error alone keeps the oracle's distances of a pass of one row from an answer at some
/// time point: with it the upper distance is not below 0 or the lower one not above, without it
/// one of them is. The error is E_k beta_x + sum_{j < k} E_j (beta_w + beta_u).
bool aux_hides(const lean::VerifySupportPass &pass, double beta_x) {
    const std::vector<double> E = pass.E.data(), up = pass.up.data(), cov = pass.cov.data(),
                              low = pass.low.data();
    double share = 0.0;
    // cov and low begin at the end of the first step
    for (std::size_t k = 0; k < low.size(); ++k) {
        share += E[k] * (pass.beta_w + pass.beta_u);
        const double error = E[k + 1] * beta_x + share, upper = up[k + 1] + cov[k];
        if ((0 <= upper && upper - error < 0) || (low[k] <= 0 && 0 < low[k] + error)) {
            return true;
        }
    }
    return false;
}

/// verify of a x_1 <= d for x' = A x + B u from R0: whether a weight follows the first pass.
void aux_reach_of_log_norm(const std::string &name, const Tensor &A, const Tensor &B,
                           const Zonotope &R0, const Zonotope &U, double a, double d,
                           double t_final, bool hidden) {
    // 1. CORA.cpp's passes
    alg::ReachAvoidSupportFunction options;
    options.steps = 64;
    options.shrink = kShrink;
    std::vector<VerifySupportPassRecord> passes;
    priv_trace_verify_support(&passes);
    LinearSys(A, B).verify({R0, U, t_final},
                           {Specification::safe_set(test::halfspace(test::column({a, 0.0}), d))},
                           options);
    priv_trace_verify_support(nullptr);
    const bool taken = passes.size() > 1 && passes[1].weighted;
    // 2. the first pass of the oracle, and beta_x, the start point in the scales of the errors
    const lean::VerifySupportRun theirs = lean::LinearSys(A, B).verify_support_func(
        R0.center().expand_dims(-1), R0.generators().matrix_transpose(),
        Tensor::from_data({a, 0.0}, {1, 2}), Tensor::from_data({d}, {1, 1}), t_final,
        numerics::kMinTimeStep, 1, U, {}, lean::VerifyStepGrid{64, kShrink}, true);
    const std::vector<double> x0 = R0.center().data(), s = priv_verify_balance_scales(A.data(), 2);
    const double beta_x = std::max(std::abs(x0[0]) / s[0], std::abs(x0[1]) / s[1]);
    // 3. the weight follows it where the oracle's error hides a distance, and nowhere else
    test::check(theirs.trace.size() == 1 && aux_hides(theirs.trace[0], beta_x) == hidden,
                name + (hidden ? ": hidden" : ": not hidden") + " by the oracle's error");
    test::check(taken == hidden, name + ": a weight is " + (hidden ? "taken" : "not needed"));
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    test::oracle::run("linearSys.verifySupportFunc", [](test::oracle::Random &) {
        // the shear's log norm is far above 0, but its states and errors decay
        const Tensor A({{-1.0, 8.0}, {0.0, -1.0}}), B({{0.0}, {1.0}});
        const Zonotope rest(Tensor({0.0, 0.0}), Tensor::zeros({0, 2}));
        const Zonotope start(Tensor({1.0, 1.0}), Tensor::zeros({0, 2}));
        const Zonotope none(Tensor({0.0}), Tensor::zeros({0, 1}));
        const Zonotope constant(Tensor({0.1}), Tensor::zeros({0, 1}));
        const Zonotope varying(Tensor({0.0}), Tensor({{0.1}}));
        for (const double t_final : {2.0, 20.0}) {
            const std::string at = " to " + std::to_string(int(t_final));
            const bool far = t_final > 10;
            aux_reach_of_log_norm("initial set" + at, A, B, start, none, 1.0, 3.8, t_final, far);
            aux_reach_of_log_norm("constant input" + at, A, B, rest, constant, 1.0, 0.85, t_final,
                                  far);
            aux_reach_of_log_norm("varying input" + at, A, B, rest, varying, 1.0, 1.5, t_final,
                                  far);
            // x_1 >= 1e-6 is violated late
            aux_reach_of_log_norm("late" + at, A, B, start, none, -1.0, -1e-6, t_final, far);
            aux_reach_of_log_norm("both" + at, A, B, start, constant, 1.0, 4.5, t_final, far);
        }
    });
    return test::finish("lean linearSys verify support hidden");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
