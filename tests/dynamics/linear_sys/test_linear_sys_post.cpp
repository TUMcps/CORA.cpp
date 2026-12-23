// test_linear_sys_post - post: the steps after init_reach of standard and wrapping_free
//
// Every step encloses the trajectories, and an algorithm without such steps is refused.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Matthias Althoff
// CORA: contDynamics/@linearSys/post.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/linear_sys_steps_testing.h"
#include "testing.h"

#include <optional>
#include <string>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace test::steps;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

const alg::Standard kStandard{.time_step = kStep, .taylor_terms = kTerms};
const alg::WrappingFree kWrappingFree{.time_step = kStep, .taylor_terms = kTerms};

/// The sets of init_reach and of every post enclose the trajectories, with and without inputs, and
/// the wrapping-free sets keep up with the standard ones.
void the_steps_enclose_the_trajectories(const std::string &b) {
    const Tensor A = diagonal(), B = Tensor::eye(2), u = test::column({0.5, -0.5});
    const LinearSys sys(A, B);
    const Zonotope U(test::vec({0.0, 0.0}), Tensor({{0.1, 0.05}}));
    const Tensor w = u + Tensor({{0.1}, {0.05}});
    for (const alg::LinearReach &a :
         {alg::LinearReach(kStandard), alg::LinearReach(kWrappingFree)}) {
        ReachStep s = sys.init_reach(initial_set(), U, u.squeeze(-1), a);
        for (int k = 1; k <= 3; ++k) {
            // the end of the step k from the corner (2, 2.5) under the constant input w
            const Tensor x = flow(A, k * kStep, test::column({2.0, 2.5})) +
                             A.inv().matmul((A * (k * kStep)).expm() - Tensor::eye(2)).matmul(w);
            check(s.time_point.contains(x.squeeze(-1)), b + ": time point " + std::to_string(k));
            check(s.time_interval.contains(x.squeeze(-1)),
                  b + ": time interval " + std::to_string(k));
            s = sys.post(s.state, a);
        }
    }
}

/// An algorithm without a post, and a different time step than the state came from, are refused.
void checks_and_their_switch(const std::string &b) {
    const LinearSys sys(diagonal(), Tensor::eye(2));
    const ReachStep first = sys.init_reach(initial_set(), origin(2), std::nullopt, kStandard);
    check(test::raises([&] { sys.post(first.state, alg::Decomposition{}); }, Error::not_supported),
          b + ": decomposition has no post");
    check(test::raises([&] { sys.post(first.state, alg::FromStart{.time_step = kStep}); },
                       Error::not_supported),
          b + ": from_start has no post");
    check(test::raises([&] { sys.post(first.state, alg::Standard{.time_step = -1.0}); },
                       Error::wrong_value),
          b + ": a negative step");
    const Tensor on = (sys.post(first.state, kStandard).time_interval).center();
    ChecksScope off(false);
    check(test::close((sys.post(first.state, kStandard).time_interval).center(), on, 0),
          b + ": the same with the checks off");
}

/// Steps of x' = 800 x until the state overflows: the sets before it are finite, init_reach and
/// post returned sets with NaN or infinity after it. Steps of 1 overflow at once.
void sets_that_are_not_finite_are_refused(const std::string &b) {
    const LinearSys sys(Tensor::eye(2) * 800.0, Tensor::eye(2));
    const auto start = [&](const alg::LinearReach &a) {
        return sys.init_reach(initial_set(), std::nullopt, std::nullopt, a);
    };
    for (const alg::LinearReach &a :
         {alg::LinearReach(alg::Standard{.time_step = 0.1, .taylor_terms = 100}),
          alg::LinearReach(alg::WrappingFree{.time_step = 0.1, .taylor_terms = 100})}) {
        ReachStep s = start(a);
        for (int k = 1; k < 8; ++k) {
            s = sys.post(s.state, a);
        }
        check(test::raises([&] { (void)sys.post(s.state, a); }, Error::reach_set_explosion,
                           "lower the time_step"),
              b + ": post, a state that overflows");
    }
    const alg::Standard large{.time_step = 1, .taylor_terms = 1000};
    check(test::raises([&] { (void)start(large); }, Error::reach_set_explosion),
          b + ": init_reach, a state that overflows");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        the_steps_enclose_the_trajectories(b);
        sets_that_are_not_finite_are_refused(b);
        checks_and_their_switch(b);
    });
    return test::finish("linear_sys post");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
