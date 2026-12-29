// test_linear_sys_verify_paths_property - verify on large banded and on many-dimensional systems
//
// The output c' x(t) of x' = A x from a box has the largest value max_t c' e^{At} x_c + |c' e^{At}|
// r in closed form. A bound above the peak is verified and one below it falsified, for a banded
// system of 130 states (support functions) and for one of 12 states, all with a radius
// (zonotopes); a constant input whose Taylor series has no remainder bound is refused.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Matthias Althoff
// CORA: contDynamics/@linearSys/verify.m
// CORA: contDynamics/@linParamSys/private/priv_inputSolution.m
// PROPERTY: contDynamics/@linearSys/verify.m
// PROPERTY: contDynamics/@linParamSys/private/priv_inputSolution.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "dynamics/lin_param_sys/private/priv.h"
#include "spec_testing.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Vector = std::vector<double>;

/// The largest c' x(t) over the box x_c +- r, at 200 times up to t_final.
double aux_peak(const Tensor &A, const Vector &c, const Vector &center, const Vector &radius,
                double t_final) {
    const auto n = int64_t(c.size());
    const Tensor step = (A * (t_final / 200)).expm();
    Tensor row = Tensor::from_data(c, {1, n});
    double peak = -1e300;
    for (int k = 0; k <= 200; ++k) {
        const Vector v = row.data();
        double value = 0;
        for (std::size_t i = 0; i < v.size(); ++i) {
            value += v[i] * center[i] + std::abs(v[i]) * radius[i];
        }
        peak = std::max(peak, value);
        row = row.matmul(step);
    }
    return peak;
}

/// Both verdicts of the output c' x about the peak, by the algorithm.
template <class Alg>
void aux_verdicts(const std::string &name, const Tensor &A, const Vector &c, const Vector &center,
                  const Vector &radius, const Alg &alg) {
    const auto n = int64_t(c.size());
    const double peak = aux_peak(A, c, center, radius, 1.0), margin = 0.05 * (std::abs(peak) + 1);
    const LinearSys sys(A, Tensor::zeros({n, 1}), Tensor::from_data(c, {1, n}));
    Vector G(std::size_t(n * n), 0.0);
    for (int64_t i = 0; i < n; ++i) {
        G[std::size_t(i * n + i)] = radius[std::size_t(i)];
    }
    const Zonotope X0(Tensor::from_data(center, {n}), Tensor::from_data(G, {n, n}));
    const Zonotope U(Tensor::zeros({1}), Tensor::zeros({0, 1}));
    const auto run = [&](double bound) {
        return sys.verify({X0, U, 1.0},
                          {Specification::safe_set(test::halfspace(test::column({1.0}), bound))},
                          alg);
    };
    check(run(peak + margin).verified, name + ": verified above the peak");
    const VerifyResult hit = run(peak - margin);
    check(!hit.verified && hit.falsification.has_value(), name + ": falsified below the peak");
}

/// A banded stable A of 130 states, and a full one of 12.
void verdicts_about_the_peak() {
    Rng rng(61);
    for (const int64_t n : {130, 12}) {
        Vector A(std::size_t(n * n), 0.0);
        for (int64_t i = 0; i < n; ++i) {
            for (int64_t j = std::max<int64_t>(0, i - 1); j <= std::min(n - 1, i + 1); ++j) {
                A[std::size_t(i * n + j)] = i == j ? rng.uniform(-2.0, -1.0) : rng.uniform(0, 0.4);
            }
        }
        const Vector c = rng.uniform(std::size_t(n), 0.0, 1.0),
                     center = rng.uniform(std::size_t(n), 0.5, 1.0),
                     radius = rng.uniform(std::size_t(n), 0.05, 0.2);
        const Tensor At = Tensor::from_data(A, {n, n});
        if (n > 100) {
            aux_verdicts("banded", At, c, center, radius, alg::ReachAvoidSupportFunction{});
        } else {
            aux_verdicts("twelve", At, c, center, radius, alg::ReachAvoidZonotope{});
        }
    }
}

/// norm(A) r / (taylor_terms + 2) >= 1: the curvature of the constant input has no bound, at
/// whatever step the matrix series was formed.
void a_series_without_remainder_is_refused() {
    Rng rng(62);
    for (int t = 0; t < 4; ++t) {
        const double rate = rng.uniform(50.0, 500.0);
        const LinParamSys sys(Zonotope::matrix(Tensor::eye(2) * -rate,
                                               Tensor::from_data({0.1, 0, 0, 0.1}, {1, 2, 2})),
                              Tensor({{0.0}, {1.0}}), Tensor({0.0, rng.uniform(2.0, 5.0)}),
                              ParamType::varying);
        const LinParamSeries series = priv_mapping_matrix(sys, 1e-3, 4, 2);
        const Zonotope U(Tensor({0.0}), Tensor({{0.1}}));
        check(test::raises(
                  [&] { (void)priv_input_solution(sys, series, U, Tensor({0.0}), 1.0, 4, 100); },
                  Error::reach_set_explosion),
              "linParamSys: a Taylor order too low is refused");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    verdicts_about_the_peak();
    a_series_without_remainder_is_refused();
    return test::finish("linear_sys verify paths");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
