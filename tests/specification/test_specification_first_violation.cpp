// test_specification_first_violation - where a list of specifications fails

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner, Mark Wetzlinger, Niklas Kochdumper
// CORA: specification/@specification/check.m
// CORA: specification/@specification/robustness.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "testing.h"

#include <limits>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using cora::dynamics::ReachSet;
using cora::dynamics::Trajectory;
using test::check;
using test::vec;
using namespace cora::specification;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// x <= 2 always, and x >= 0 over [1, 2].
std::vector<Specification> specs() {
    return {Specification::safe_set(Polytope(Tensor({{1.0}}), vec({2.0}))),
            Specification::safe_set(Polytope(Tensor({{-1.0}}), vec({0.0}))).with_time(1.0, 2.0)};
}

/// Two runs of three samples at t = 0, 1, 2.
Trajectory runs(const std::vector<double> &x) {
    return {std::nullopt, Tensor::from_data(x, {2, 1, 3, 1}), std::nullopt, {0.0, 1.0, 2.0}};
}

/// Points and trajectories by hand.
void points(const std::string &b) {
    check(!first_violation(specs(), Tensor({{-1.0}, {1.0}, {2.0}}), {0.0, 1.0, 2.0}),
          b + ": holds");
    const auto at = first_violation(specs(), Tensor({{-1.0}, {1.0}, {-1.0}}), {0.0, 1.0, 2.0});
    check(at && at->specification == 1 && at->step == 2 && at->trajectory == -1, b + ": a point");
    const Trajectory good = runs({-1.0, 0.0, 1.0, 0.0, 1.0, 2.0});
    check(specs()[0].check(good) && specs()[1].check(good) && !first_violation(specs(), good),
          b + ": trajectories hold");
    const auto bad = first_violation(specs(), runs({-1.0, 0.0, 1.0, 0.0, 3.0, 2.0}));
    check(bad && bad->specification == 0 && bad->step == 1 && bad->trajectory == 1 &&
              bad->sample == 0,
          b + ": the second run at its second sample");
    // a run that ended before the window says nothing about it: a violation without a step
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const auto none = first_violation(specs(), runs({0.0, 1.0, 1.0, 0.0, nan, nan}));
    check(none && none->specification == 1 && none->step == -1, b + ": no sample in the window");
    // the least distance to the bounds over both runs; the second specification from t = 1 on
    check(test::close(robustness(specs(), runs({-1.0, 0.5, 1.0, 0.0, 1.0, 1.75})), 0.25),
          b + ": robustness of trajectories");
}

/// Sets and reachable sets by hand.
void reachable_sets(const std::string &b) {
    const auto box = [](double lo, double hi) { return Zonotope(Interval(vec({lo}), vec({hi}))); };
    check(first_violation({specs()[0]}, box(1.0, 3.0))->specification == 0, b + ": a set");
    check(!first_violation(specs(), box(-1.0, 1.0), TimeSpan{0.0, 0.5}), b + ": before the window");
    ReachSet<> R;
    R.time_step = 1.0;
    R.time_interval = {box(-1.0, 0.0), box(0.0, 1.0), box(1.0, 3.0)};
    const auto at = first_violation(specs(), R);
    check(at && at->specification == 0 && at->step == 2, b + ": the third step");
    R.time_interval[2] = box(1.0, 2.0);
    const auto touch = first_violation(specs(), R);
    check(touch && touch->specification == 1 && touch->step == 0,
          b + ": the first step ends where the window begins");
}

/// A trajectory without values.
void refused() {
    const Trajectory only_u(Tensor::from_data({1.0, 2.0}, {1, 2, 1}), std::nullopt, std::nullopt,
                            {0.0, 1.0});
    check(test::raises([&] { specs()[0].check(only_u); }, Error::wrong_value), "no states");
    check(test::raises([&] { robustness(specs(), only_u); }, Error::wrong_value), "no values");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        points(b);
        reachable_sets(b);
    });
    refused();
    return test::finish("specification first_violation");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
