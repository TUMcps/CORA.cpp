// test_linear_sys_dt_isconform - isconform of linearSysDT: suites of known sets, both horizons
//
// A suite simulated with initial states in R0, inputs in u_nom + U, disturbances in W and noise in
// V (fixed seed) conforms to these sets; a moved measurement is flagged where it is; without U the
// same suite does not conform (CORA's isconform_dyn leaves U out); for the infinite horizon the
// first step decides (Corollary 1 of Liu et al.); wrong problems are refused. Measurements exactly
// on the boundary of a set with many facets conform, as an identified set touches them.

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       30-November-2026
// Last update:   29-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@contDynamics/isconform.m
// CORA: contDynamics/@linearSysDT/isconform_dyn.m
// PROPERTY: contDynamics/@contDynamics/isconform.m
// PROPERTY: contDynamics/@linearSysDT/isconform_dyn.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/conformance.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys_dt/private/priv.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A system with an input, an offset, a disturbance and noise.
LinearSysDT aux_system() {
    return LinearSysDT(Tensor({{0.9, 0.1}, {-0.1, 0.9}}), Tensor({{0.0}, {0.1}}),
                       test::vec({0.01, 0.0}), Tensor({{1.0, 0.0}}), Tensor({{0.2}}),
                       test::vec({0.5}), Tensor({{1.0}, {0.5}}), Tensor({{1.0}}), 0.1);
}

/// The true sets: R0, U, W and V.
ReachProblem<> aux_sets() {
    ReachProblem<> P;
    P.initial_set = Zonotope(test::vec({0.0, 0.0}), Tensor({{0.05, 0.0}, {0.0, 0.05}}));
    P.input_set = Zonotope(test::vec({0.0}), Tensor({{0.2}}));
    P.disturbance_set = Zonotope(test::vec({0.0}), Tensor({{0.02}}));
    P.noise_set = Zonotope(test::vec({0.0}), Tensor({{0.01}}));
    return P;
}

/// M test cases of S realizations of K points, with the measured states.
Trajectory aux_suite(Rng &rng, int64_t M, int64_t S, int64_t K) {
    const LinearSysDT sys = aux_system();
    const ReachProblem<> P = aux_sets();
    const Tensor u =
        Zonotope(test::vec({0.0}), Tensor({{1.0}})).rand_point(M * K, rng).reshape(Shape{M, K, 1});
    const Tensor x0 = Zonotope(test::vec({0.0, 0.0}), Tensor::eye(2)).rand_point(M, rng);
    std::vector<Tensor> ys;
    for (int64_t s = 0; s < S; ++s) {
        // one realization: a point of every set
        const Trajectory T = sys.simulate(
            x0 + P.initial_set->rand_point(M, rng), double(K - 1) * 0.1,
            u + P.input_set->rand_point(M * K, rng).reshape(Shape{M, K, 1}),
            P.disturbance_set->rand_point(M * (K - 1), rng).reshape(Shape{M, K - 1, 1}),
            P.noise_set->rand_point(M * K, rng).reshape(Shape{M, K, 1}));
        ys.push_back(T.y()->squeeze(1));
    }
    // the states start at x0 + a point of R0: the initial state of the suite is x0
    return Trajectory(u, x0.reshape(Shape{M, 1, 1, 2}), Tensor::stack(ys, 1), {}, 0.1);
}

/// Known sets conform.
void known_sets_conform(const std::string &b) {
    const LinearSysDT sys = aux_system();
    Rng rng(12);
    const Trajectory suite = aux_suite(rng, 3, 4, 6);
    const ConformCheck c = sys.isconform(suite, aux_sets(), 1e-9);
    check(c.conform && c.inside.shape() == std::vector<int64_t>{3, 4, 6}, b + ": conform");
    // a measurement moved by one: its flag is 0, the others 1
    std::vector<double> bump(std::size_t(suite.y()->numel()), 0.0);
    bump[std::size_t(((1 * 4 + 2) * 6 + 3))] = 1.0;
    const Trajectory moved(suite.u(), suite.x(),
                           *suite.y() + Tensor::like(*suite.y(), bump, suite.y()->shape()), {},
                           0.1);
    const ConformCheck m = sys.isconform(moved, aux_sets(), 1e-9);
    const std::vector<double> flags = m.inside.data();
    check(!m.conform && flags[std::size_t((1 * 4 + 2) * 6 + 3)] == 0 && flags[0] == 1,
          b + ": the moved measurement");
    // without U the inputs leave the sets
    ReachProblem<> no_input = aux_sets();
    no_input.input_set = std::nullopt;
    check(!sys.isconform(suite, no_input, 1e-9).conform, b + ": U is part of the check");
}

/// The infinite horizon.
void the_infinite_horizon(const std::string &b) {
    // the measured states of every time point: x(1) - (A x(0) + B u(0) + c) lies in E W
    const LinearSysDT sys = aux_system();
    const ReachProblem<> P = aux_sets();
    Rng rng(13);
    const int64_t M = 5;
    const Tensor x0 = Zonotope(test::vec({0.0, 0.0}), Tensor::eye(2)).rand_point(M, rng);
    const Tensor u =
        Zonotope(test::vec({0.0}), Tensor({{1.0}})).rand_point(M * 2, rng).reshape(Shape{M, 2, 1});
    const Trajectory T =
        sys.simulate(x0, 0.1, u, P.disturbance_set->rand_point(M, rng).reshape(Shape{M, 1, 1}),
                     P.noise_set->rand_point(M * 2, rng).reshape(Shape{M, 2, 1}));
    ReachProblem<> forever = P;
    forever.t_final = std::numeric_limits<double>::infinity();
    check(sys.isconform(T, forever, 1e-9).conform, b + ": conform for every horizon");
    forever.disturbance_set = Zonotope(test::vec({0.0}), Tensor({{0.001}}));
    check(!sys.isconform(T, forever, 1e-9).conform, b + ": a smaller W does not");
}

/// Stated property: vertices and points of faces of a zonotope of 20 generators in 4 dimensions
/// (more than 300 facets), exact in the dtype, conform to it; a point twice as far does not.
void measurements_on_the_boundary(const std::string &b) {
    Rng rng(3);
    const int64_t n = 4, m = 20, N = 40;
    std::vector<double> G(std::size_t(n * m)), h(std::size_t(n * N));
    rng.uniform(G.data(), n * m, -8.0, 8.0);
    rng.uniform(h.data(), n * N, -1.0, 1.0);
    for (double &g : G) {
        g = std::round(g);
    }
    std::vector<double> points(std::size_t(N * n), 0.0);
    // every other direction is orthogonal to the first generator, so that its face holds it
    double length = 0;
    for (int64_t i = 0; i < n; ++i) {
        length += G[std::size_t(i)] * G[std::size_t(i)];
    }
    for (int64_t k = 1; k < N; k += 2) {
        double first = 0;
        for (int64_t i = 0; i < n; ++i) {
            first += h[std::size_t(k * n + i)] * G[std::size_t(i)];
        }
        for (int64_t i = 0; i < n; ++i) {
            h[std::size_t(k * n + i)] -= first / length * G[std::size_t(i)];
        }
    }
    for (int64_t k = 0; k < N; ++k) {
        for (int64_t j = 0; j < m; ++j) {
            double d = 0;
            for (int64_t i = 0; i < n; ++i) {
                d += h[std::size_t(k * n + i)] * G[std::size_t(j * n + i)];
            }
            // on that face the first generator may stand anywhere: halfway
            const double factor = k % 2 == 1 && j == 0 ? 0.5 : d > 0 ? 1.0 : -1.0;
            for (int64_t i = 0; i < n; ++i) {
                points[std::size_t(k * n + i)] += factor * G[std::size_t(j * n + i)];
            }
        }
    }
    const Zonotope Z(Tensor::zeros({n}), Tensor::from_data(G, {m, n}));
    const Tensor measured = Tensor::from_data(points, {N, n});
    check(priv_conform_contains(Z, measured, std::nullopt).min().item() == 1.0, b + ": boundary");
    check(priv_conform_contains(Z, measured * 2.0, std::nullopt).max().item() == 0.0,
          b + ": outside");
}


/// While the programs are checked, exact factors decide: x+ = x / 2 from [-1, 1] at tolerance 0.
void proofs_at_the_boundary(const std::string &b) {
    const LinProgCheckScope checked("on");
    const LinearSysDT sys(Tensor({{0.5}}), 0.1);
    ReachProblem<> P;
    P.initial_set = Zonotope(test::vec({0.0}), Tensor({{1.0}}));
    const double above = std::nextafter(0.25, 1.0);
    const Tensor y = Tensor::from_data({1.0, 0.5, 0.25, -1.0, -0.5, above}, Shape{1, 2, 3, 1});
    const Trajectory suite(std::nullopt, Tensor::zeros({1, 1, 1, 1}), y, {}, 0.1);
    check(sys.isconform(suite, P, 0.0).inside.data() ==
              std::vector<double>{1.0, 1.0, 1.0, 1.0, 1.0, 0.0},
          b + ": the last output is above its bound");
    check(sys.isconform(suite, P, 1e-12).conform, b + ": up to a tolerance");
}

/// Wrong problems are refused.
void wrong_problems_are_refused(const std::string &b) {
    const LinearSysDT sys = aux_system();
    Rng rng(14);
    const Trajectory suite = aux_suite(rng, 2, 2, 3);
    ReachProblem<> P = aux_sets();
    P.initial_set = Zonotope(test::vec({0.0}), Tensor({{1.0}}));
    check(test::raises([&] { sys.isconform(suite, P); }, Error::dimension_mismatch),
          b + ": R0 of the wrong dimension");
    ReachProblem<> forever = aux_sets();
    forever.t_final = std::numeric_limits<double>::infinity();
    check(test::raises([&] { sys.isconform(suite, forever); }, Error::wrong_value),
          b + ": the infinite horizon needs the states");
    const bool on = sys.isconform(suite, aux_sets()).conform;
    ChecksScope off(false);
    check(sys.isconform(suite, aux_sets()).conform == on, b + ": the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        known_sets_conform(b);
        the_infinite_horizon(b);
        measurements_on_the_boundary(b);
        proofs_at_the_boundary(b);
        wrong_problems_are_refused(b);
    });
    return test::finish("linearSysDT isconform");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
