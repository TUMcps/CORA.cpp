// test_linear_sys_dt_isconform - isconform of linearSysDT: suites of known sets, both horizons
//
// A suite simulated with initial states in R0, inputs in u_nom + U, disturbances in W and noise in
// V (fixed seed) conforms to these sets; a moved measurement is flagged where it is; without U the
// same suite does not conform (CORA's isconform_dyn leaves U out); for the infinite horizon the
// first step decides (Corollary 1 of Liu et al.); wrong problems are refused.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@contDynamics/isconform.m
// CORA: contDynamics/@linearSysDT/isconform_dyn.m
// PROPERTY: contDynamics/@contDynamics/isconform.m
// PROPERTY: contDynamics/@linearSysDT/isconform_dyn.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/conformance.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/cont_dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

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
        wrong_problems_are_refused(b);
    });
    return test::finish("linearSysDT isconform");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
