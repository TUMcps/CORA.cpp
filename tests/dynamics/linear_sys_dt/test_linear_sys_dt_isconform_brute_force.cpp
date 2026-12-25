// test_linear_sys_dt_isconform_brute_force - isconform of linearSysDT by the reachable sets
//
// The brute-force check (reach and output_set per test case) flags the same measurements as the
// closed form "dyn": a suite of known sets conforms, a moved measurement is flagged where it is,
// without U the suite does not conform; the sets that conform synthesizes for the pedestrian
// suite of the MATLAB reference make it conform under both; reduced output sets accept at least
// as much; the algorithm is chosen by name too.

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// PROPERTY: contDynamics/@contDynamics/private/priv_isconform_BF.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/conformance.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys_dt/algorithms/isconform_brute_force.h"
#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/linear_sys_dt/conform_testing.h"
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

/// M test cases of S realizations of K points, with the measured initial states.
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
    return Trajectory(u, x0.reshape(Shape{M, 1, 1, 2}), Tensor::stack(ys, 1), {}, 0.1);
}

/// The flags of brute force are those of dyn.
void same_flags_as_dyn(const std::string &b) {
    const LinearSysDT sys = aux_system();
    Rng rng(12);
    const Trajectory suite = aux_suite(rng, 3, 4, 6);
    const alg::IsconformBruteForce bf{};
    const ConformCheck c = sys.isconform(suite, aux_sets(), bf, 1e-9);
    const ConformCheck d = sys.isconform(suite, aux_sets(), 1e-9);
    check(c.conform && c.inside.shape() == std::vector<int64_t>{3, 4, 6}, b + ": conform");
    check(test::close(c.deviations, d.deviations, 1e-12), b + ": the deviations of dyn");
    // a measurement moved by one: its flag is 0, the others 1
    std::vector<double> bump(std::size_t(suite.y()->numel()), 0.0);
    bump[std::size_t(((1 * 4 + 2) * 6 + 3))] = 1.0;
    const Trajectory moved(suite.u(), suite.x(),
                           *suite.y() + Tensor::like(*suite.y(), bump, suite.y()->shape()), {},
                           0.1);
    const ConformCheck m = sys.isconform(moved, aux_sets(), bf, 1e-9);
    check(!m.conform && test::close(m.inside, sys.isconform(moved, aux_sets(), 1e-9).inside, 0.0),
          b + ": the moved measurement, flagged as dyn flags it");
    // without U the inputs leave the sets
    ReachProblem<> no_input = aux_sets();
    no_input.input_set = std::nullopt;
    check(!sys.isconform(suite, no_input, bf, 1e-9).conform, b + ": U is part of the check");
    // a box of the output sets accepts at least as much
    const ConformCheck box = sys.isconform(
        moved, aux_sets(), alg::IsconformBruteForce{.post_processing_order = 1}, 1e-9);
    check((box.inside - m.inside).min().item() >= 0, b + ": reduced sets accept at least as much");
}

/// The sets that conform synthesizes make the suite conform, by both checks.
void synthesized_sets_conform(const std::string &b) {
    const LinearSysDT sys = test::conform::pedestrian();
    const Trajectory suite = test::conform::pedestrian_suite();
    const ConformResult r = sys.conform(suite, test::conform::estimate(4, 4));
    check(sys.isconform(suite, r.sets, 1e-7).conform, b + ": dyn: conform");
    check(sys.isconform(suite, r.sets, alg::IsconformBruteForce{}, 1e-7).conform,
          b + ": brute force: conform");
    // the sets scaled down by half do not
    ReachProblem<> half = r.sets;
    half.input_set = Zonotope(r.sets.input_set->center(), r.sets.input_set->generators() * 0.5);
    half.initial_set =
        Zonotope(r.sets.initial_set->center(), r.sets.initial_set->generators() * 0.5);
    check(!sys.isconform(suite, half, alg::IsconformBruteForce{}, 1e-7).conform,
          b + ": half the sets do not conform");
}

/// The algorithm by name, and its options checked.
void by_name() {
    const LinearSysDT sys = aux_system();
    Rng rng(13);
    const Trajectory suite = aux_suite(rng, 2, 2, 4);
    check(sys.isconform(suite, aux_sets(), "brute_force", {{"zonotope_order", 20}}, 1e-9).conform,
          "brute_force by name");
    check(sys.isconform(suite, aux_sets(), "dyn", {}, 1e-9).conform, "dyn by name");
    check(test::raises(
              [&] {
                  sys.isconform(suite, aux_sets(),
                                alg::IsconformBruteForce{.post_processing_order = -1});
              },
              Error::wrong_value),
          "a negative order is refused");
}

/// Measured outputs that are NaN throughout leave nothing to check.
void nothing_measured() {
    const LinearSysDT sys = aux_system();
    Rng rng(3);
    Trajectory suite = aux_suite(rng, 1, 1, 3);
    const Tensor y = *suite.y() + std::numeric_limits<double>::quiet_NaN();
    const Trajectory blank(*suite.u(), *suite.x(), y, {}, 0.1);
    check(test::raises([&] { sys.isconform(blank, aux_sets()); }, Error::empty_set) &&
              test::raises([&] { sys.isconform(blank, aux_sets(), alg::IsconformBruteForce{}); },
                           Error::empty_set),
          "isconform: every measured output NaN raises");
}

/// A point with one of two outputs not measured: the measured one is still checked.
void one_output_missing() {
    const Tensor I = Tensor::eye(2), zero = test::vec({0.0, 0.0});
    const LinearSysDT sys(I * 0.5, Tensor({{1.0}, {0.0}}), zero, I, Tensor({{0.0}, {0.0}}), zero, I,
                          I, 0.1);
    ReachProblem<> sets;
    sets.initial_set = Zonotope(zero, I * 0.1);
    sets.input_set = Zonotope(test::vec({0.0}), Tensor({{0.1}}));
    sets.disturbance_set = Zonotope(zero, I * 0.01);
    sets.noise_set = Zonotope(zero, I * 0.01);
    // one test case of three points at rest, but for the outputs (first, second) of the second one
    const auto conform = [&](double first, double second) {
        const std::vector<double> y{0.0, 0.0, first, second, 0.0, 0.0};
        const Trajectory suite(Tensor::zeros({1, 3, 1}), Tensor::zeros({1, 1, 1, 2}),
                               Tensor::from_data(y, {1, 1, 3, 2}), {}, 0.1);
        const bool brute = sys.isconform(suite, sets, alg::IsconformBruteForce{}).conform;
        check(sys.isconform(suite, sets).conform == brute, "isconform: dyn as brute force");
        return brute;
    };
    const double nan = std::numeric_limits<double>::quiet_NaN();
    check(conform(0.0, 0.0) && conform(nan, 0.0) && conform(0.0, nan) && conform(nan, nan),
          "isconform: an output not measured excuses itself");
    check(!conform(nan, 50.0) && !conform(50.0, nan), "isconform: and not the other output");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        same_flags_as_dyn(b);
        synthesized_sets_conform(b);
    });
    by_name();
    nothing_measured();
    one_output_missing();
    return test::finish("linearSysDT isconform brute force");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
