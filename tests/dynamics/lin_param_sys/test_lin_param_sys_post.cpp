// test_lin_param_sys_post - LinParamSys post: the steps after the first, and its checks
//
// The second step of reach is post of init_reach; without time points post maps the set over the
// step only. A step of another system is refused; the checks switch off.

// Authors:       Claude Opus 5.5
// Written:       09-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linParamSys/post.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <optional>
#include <string>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// x' = A x + u with A in [-1 2; -2 -1] +- 0.1 I, or with a third, decoupled state.
LinParamSys aux_sys(bool three = false) {
    if (three) {
        return LinParamSys(
            Zonotope::matrix(Tensor({{-1.0, 2.0, 0.0}, {-2.0, -1.0, 0.0}, {0.0, 0.0, -1.0}}),
                             Tensor::zeros({1, 3, 3})),
            Tensor::ones({3, 1}));
    }
    const Zonotope A = Zonotope::matrix(Tensor({{-1.0, 2.0}, {-2.0, -1.0}}),
                                        Tensor({{0.1, 0.0}, {0.0, 0.1}}).expand_dims(0));
    return LinParamSys(A, Tensor({{0.0}, {1.0}}));
}

/// The second step of reach; no time-point set without them.
void second_step() {
    const LinParamSys sys = aux_sys();
    const Zonotope R0(vec({1.0, 0.5}), Tensor({{0.05, 0.0}}));
    const Zonotope U(vec({0.1}), Tensor({{0.2}}));
    alg::LinParamStandard a;
    a.time_step = 0.05;
    const ReachSet<> R = sys.reach({R0, U, 0.15}, a);
    const LinParamStep second = sys.post(sys.init_reach(R0, U - U.center(), U.center(), a), a);
    check(close(R.time_interval[1].center(), second.time_interval.center(), 0) &&
              close(R.time_interval[1].generators(), second.time_interval.generators(), 0) &&
              close(R.time_point[2].center().expand_dims(-1),
                    second.time_point->center().expand_dims(-1), 0),
          "post: the second sets of reach");
    // without the time-point sets
    a.comp_time_point = false;
    const ReachSet<> ti = sys.reach({R0, U, 0.15}, a);
    const LinParamStep next = sys.post(sys.init_reach(R0, U - U.center(), U.center(), a), a);
    check(ti.time_point.empty() && ti.time_interval.size() == 3 && !next.time_point,
          "post: no time-point sets if they are not computed");
}

/// A step of another dimension is refused; with the checks off the step is the same.
void checks_and_their_switch() {
    const Zonotope R0(vec({1.0, 0.5}), Tensor({{0.05, 0.0}}));
    const Zonotope U(vec({0.0}), Tensor({{0.1}}));
    alg::LinParamStandard a;
    a.time_step = 0.05;
    const LinParamStep first = aux_sys().init_reach(R0, U, vec({0.0}), a);
    check(test::raises([&] { aux_sys(true).post(first, a); }, Error::dimension_mismatch),
          "post: a step of the system's dimension");
    const Tensor on = (aux_sys().post(first, a).time_interval).center();
    ChecksScope off(false);
    check(close((aux_sys().post(first, a).time_interval).center(), on, 0),
          "post: the same with the checks off");
}

/// x' = a x with a in 800 +- 1e-3 overflows after eight steps: reach and post returned sets with
/// NaN or infinity, with the sets at the ends of the steps or without them.
void sets_that_are_not_finite_are_refused() {
    const LinParamSys sys(Zonotope::matrix(Tensor({{800.0}}), Tensor({{1e-3}}).expand_dims(0)));
    const Zonotope R0(vec({1.0}), Tensor({{0.1}})), zero(vec({0.0}), Tensor::zeros({0, 1}));
    for (const bool points : {true, false}) {
        alg::LinParamStandard a;
        a.time_step = 0.1;
        a.taylor_terms = 100;
        a.comp_time_point = points;
        const std::string name = points ? "with time points" : "without time points";
        check(sys.reach({R0, std::nullopt, 0.8}, a).time_interval.size() == 8, "finite: " + name);
        check(test::raises([&] { (void)sys.reach({R0, std::nullopt, 1.0}, a); },
                           Error::reach_set_explosion, "lower the time_step"),
              "reach, not finite: " + name);
        LinParamStep s = sys.init_reach(R0, zero, vec({0.0}), a);
        for (int k = 1; k < 8; ++k) {
            s = sys.post(s, a);
        }
        check(test::raises([&] { (void)sys.post(s, a); }, Error::reach_set_explosion),
              "post, not finite: " + name);
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    second_step();
    sets_that_are_not_finite_are_refused();
    checks_and_their_switch();
    return test::finish("lin_param_sys post");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
