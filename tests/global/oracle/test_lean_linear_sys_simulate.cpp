// test_lean_linear_sys_simulate - the default simulation of a linear system against CORALean
//
// LinearSys::simulate with the algorithm exact maps the state, with the constant input appended,
// once per time step by the exponential of [A B; 0 0] dt. The test computes that exponential with
// the same backend call, hands it to the oracle (linearSys.simulateExact:
// LinearSys.simulateExact) and compares every point: bit for bit on lean, within 1e-12 on
// the other backends; with an input and without one. A parametric linear system at given
// parameters p is the linear system of its member A(p). The exponential is certified by
// linearSys.sampledDistance: it is within a distance of rounding size of the exact one.

// Authors:       Claude Sonnet 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contDynamics/@linearSys/simulate.m [reals]
// ORACLE: contDynamics/@linParamSys/simulate.m [reals]

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/dynamics/linear_sys/algorithms/exact.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/json.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "sampled_oracle_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether the column of the reply holds the numbers as its first entries: exactly in the pass on
/// lean, within 1e-12 on a backend with its own rounding.
bool aux_starts_with(const cora::Json &column, const std::vector<double> &mine) {
    const cora::Json &data = column.at("data");
    bool same = data.size() >= mine.size();
    for (std::size_t i = 0; same && i < mine.size(); ++i) {
        const double theirs = cora::lean::Tensor::decode(data[i].text);
        same = oracle::pass() == "lean"
                   ? data[i].text == cora::lean::Tensor::encode(mine[i])
                   : std::abs(mine[i] - theirs) <= 1e-12 * (1 + std::abs(theirs));
    }
    return same;
}

/// One system of n states and m inputs (none for m = 0), simulated from one point.
void aux_case(oracle::Random &rnd, int64_t n, int64_t m) {
    // 1. a stable system, its start point and the input
    const Tensor A = rnd.matrix(n, n) * 0.5 - Tensor::eye(n);
    const Tensor x0 = rnd.matrix(1, n);
    const double dt = 0.25;
    const int steps = 6;
    std::optional<Tensor> B, u;
    if (m > 0) {
        B = rnd.matrix(n, m);
        u = rnd.point(m);
    }
    const LinearSys sys = m > 0 ? LinearSys(A, *B) : LinearSys(A);
    // 2. CORA.cpp's points
    SimulationProblem problem{.initial_state = x0, .input = u, .t_final = dt * steps};
    const std::vector<Tensor> points = sys.simulate(problem, alg::Exact{.time_step = dt}).points();
    // 3. the matrix of a step, by the same call, and the start point with the input appended
    Tensor M = A;
    Tensor z = x0.matrix_transpose();
    if (m > 0) {
        M = Tensor::concat({Tensor::concat({A, *B}, -1), A.zeros_like({m, n + m})}, -2);
        z = Tensor::concat({z, u->expand_dims(-1)}, -2);
    }
    const Tensor E = (M * dt).expm();
    // (the proven distance is slow at directed rounding: small systems only)
    if (n <= 2) {
        oracle::check_sampled_distance(M, std::nullopt, dt, E,
                                       "simulate, n = " + std::to_string(n));
    }
    // 4. the oracle's points begin with CORA.cpp's states
    const cora::Json theirs =
        lean::ask("linearSys.simulateExact",
                  {{"E", lean::Tensor(E)}, {"z", lean::Tensor(z)}, {"steps", steps}})
            .get<cora::Json>("points");
    test::check(theirs.size() == points.size(), "simulate: the number of points");
    for (std::size_t k = 0; k < points.size() && k < theirs.size(); ++k) {
        test::check(aux_starts_with(theirs[k], points[k].data()),
                    "simulate: point " + std::to_string(k) + ", n = " + std::to_string(n) +
                        ", m = " + std::to_string(m));
    }
}

/// A parametric system at given parameters: its points are those of the member A(p), with the
/// default step of at most 1e-3, here 2^-10.
void aux_parametric(oracle::Random &rnd, int64_t n, int64_t m) {
    // 1. a matrix zonotope of two generators, the parameters and the inputs
    const Tensor center = rnd.matrix(n, n) * 0.5 - Tensor::eye(n);
    const Tensor G = Tensor::stack({rnd.matrix(n, n) * 0.1, rnd.matrix(n, n) * 0.1}, 0);
    const Tensor B = rnd.matrix(n, m), x0 = rnd.matrix(1, n), u = rnd.point(m);
    const LinParamSys sys(sets::Zonotope::matrix(center, G), B);
    const Tensor p = Tensor::from_data({rnd.uniform(-1.0, 1.0), rnd.uniform(-1.0, 1.0)}, {2});
    const double dt = 0x1p-10;
    const int steps = 8;
    // 2. CORA.cpp's points of the parametric system
    SimulationProblem problem{.initial_state = x0, .input = u, .t_final = dt * steps};
    problem.parameter = p;
    const std::vector<Tensor> points = sys.simulate(problem).points();
    // 3. the oracle's, from the matrix of a step of the member A(p)
    const Tensor A = sys.at(p).A();
    const Tensor M = Tensor::concat({Tensor::concat({A, B}, -1), A.zeros_like({m, n + m})}, -2);
    const Tensor z = Tensor::concat({x0.matrix_transpose(), u.expand_dims(-1)}, -2);
    const Tensor E = (M * dt).expm();
    if (n <= 2) {
        oracle::check_sampled_distance(M, std::nullopt, dt, E,
                                       "parametric, n = " + std::to_string(n));
    }
    const cora::Json theirs =
        lean::ask("linearSys.simulateExact",
                  {{"E", lean::Tensor(E)}, {"z", lean::Tensor(z)}, {"steps", steps}})
            .get<cora::Json>("points");
    test::check(theirs.size() == points.size(), "parametric: the number of points");
    for (std::size_t k = 0; k < points.size() && k < theirs.size(); ++k) {
        test::check(aux_starts_with(theirs[k], points[k].data()),
                    "parametric: point " + std::to_string(k) + ", n = " + std::to_string(n));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (oracle::available()) {
        oracle::run("linearSys.simulateExact", [](oracle::Random &rnd) {
            for (const int64_t n : {1, 2, 3, 5}) {
                for (const int64_t m : {0, 1, 3}) {
                    aux_case(rnd, n, m);
                }
                aux_parametric(rnd, n, 2);
            }
        });
    }
    return test::finish("test_lean_linear_sys_simulate");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
