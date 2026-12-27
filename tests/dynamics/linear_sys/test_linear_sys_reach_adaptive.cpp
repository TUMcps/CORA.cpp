// test_linear_sys_reach_adaptive - the algorithm "adaptive" of reach

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@linearSys/private/priv_reach_adaptive.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/algorithms/adaptive.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;
using namespace cora::dynamics;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// An oscillator with an input, an offset and one output.
LinearSys oscillator() {
    return LinearSys(Tensor({{-0.1, 2.0}, {-2.0, -0.1}}), Tensor({{1.0}, {0.5}}));
}

ReachProblem<> problem() {
    ReachProblem<> p;
    p.initial_set = Zonotope(vec({1.0, 0.0}), Tensor({{0.1, 0.0}, {0.0, 0.1}}));
    p.input_set = Zonotope(vec({0.1}), Tensor({{0.05}}));
    p.t_final = 1.5;
    return p;
}

/// The exact support function of the autonomous scalar x' = -x from [1, 2]: the sets lie within the
/// error, and a smaller error takes more steps.
void scalar(const std::string &b) {
    const LinearSys sys(Tensor({{-1.0}}));
    ReachProblem<> p;
    p.initial_set = Zonotope(vec({1.5}), Tensor({{0.5}}));
    p.t_final = 1.0;
    std::size_t last = 0;
    for (const double error : {0.1, 0.01, 0.001}) {
        const ReachSet<> R = sys.reach(p, alg::Adaptive{.error = error});
        check(R.time.size() == R.time_interval.size() + 1 && R.time_point.size() == R.time.size() &&
                  R.time.front() == 0.0 && R.time.back() == 1.0,
              b + ": the steps cover the horizon");
        // the exact sets are [e^-t, 2 e^-t]
        for (std::size_t k = 0; k < R.time_interval.size(); ++k) {
            const Interval I = R.time_interval[k].interval(), E = R.time_point[k + 1].interval();
            const double hi = 2.0 * std::exp(-R.time[k]), lo = std::exp(-R.time[k + 1]);
            check(I.sup().item() >= hi - 1e-12 && I.sup().item() <= hi + error &&
                      I.inf().item() <= lo + 1e-12 && I.inf().item() >= lo - error,
                  b + ": over the step");
            check(E.sup().item() <= 2.0 * lo + error && E.sup().item() >= 2.0 * lo - 1e-12,
                  b + ": at its end");
        }
        check(R.time_interval.size() > last, b + ": a smaller error, more steps");
        last = R.time_interval.size();
    }
}

/// Simulations lie in the sets, also with outputs, an offset and noise.
void simulations(const std::string &b) {
    const LinearSys sys = oscillator();
    const ReachSet<> R = sys.reach(problem(), "adaptive", {{"error", 0.02}});
    Rng rng(3);
    const Trajectory T = sys.simulate_random(problem(), "standard", 5, rng, {{"time_step", 0.05}});
    const std::vector<double> x = T.x()->data();
    std::size_t k = 0;
    for (std::size_t s = 0; s < std::size_t(T.num_steps()); ++s) {
        while (k + 1 < R.time_interval.size() && R.time[k + 1] < T.t()[s]) {
            ++k;
        }
        for (std::size_t run = 0; run < 5; ++run) {
            const std::size_t at = (run * std::size_t(T.num_steps()) + s) * 2;
            check(R.time_interval[k].contains(vec({x[at], x[at + 1]}), "exact", 1e-6).all(),
                  b + ": a simulated state");
        }
    }
    // y = x1 + 3 + v: the set of the states projected, moved and widened
    const LinearSys out(sys.A(), sys.B(), std::nullopt, Tensor({{1.0, 0.0}}), std::nullopt,
                        vec({3.0}), std::nullopt, Tensor({{1.0}}));
    ReachProblem<> noisy = problem();
    noisy.noise_set = Zonotope(vec({0.0}), Tensor({{0.5}}));
    const ReachSet<> Y = out.reach(noisy, alg::Adaptive{.error = 0.02});
    check(Y.time_interval.front().dim() == 1, b + ": the outputs with noise");
    check(test::close(Y.time_point.front().interval().sup(), {4.6}) &&
              test::close(Y.time_point.front().interval().inf(), {3.4}),
          b + ": the first output set");
}

/// A bound that no step meets, wrong options and what the proven steps do not read.
void refused() {
    const LinearSys sys = oscillator();
    using test::raises;
    check(raises([&] { sys.reach(problem(), alg::Adaptive{.error = 0.0}); }, Error::wrong_value),
          "no error at all");
    check(
        raises([&] { sys.reach(problem(), alg::Adaptive{.error = 1e-17}); }, Error::special_error),
        "an error below the rounding");
    ReachProblem<> batch = problem();
    batch.initial_set = Zonotope(Tensor({{0.0, 0.0}, {1.0, 1.0}}),
                                 Tensor({{0.1, 0.0}, {0.0, 0.1}}).expand_dims(0).tile({2, 1, 1}));
    check(raises([&] { sys.reach(batch, alg::Adaptive{}); }, Error::not_supported), "a batch");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        scalar(b);
        simulations(b);
    });
    refused();
    return test::finish("linear_sys reach adaptive");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
