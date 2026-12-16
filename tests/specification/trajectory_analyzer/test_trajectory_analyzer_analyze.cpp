// test_trajectory_analyzer_analyze - the Boolean signals of atomic propositions along a simulation

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Benedikt Seidl
// CORA: specification/trajectoryAnalyzer.m:trajectoryAnalyzer
// CORA: specification/trajectoryAnalyzer.m:analyze

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/specification/atomic_proposition.h"
#include "cora/specification/finite_signal.h"
#include "cora/specification/trajectory_analyzer.h"
#include "testing.h"

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::specification;
using cora::dynamics::Trajectory;
using cora::sets::Polytope;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The halfspace a x <= c in the plane, as a proposition, in the locations locs (all if empty).
AtomicProposition halfspace(double a1, double a2, double c, std::vector<int64_t> locs = {}) {
    return AtomicProposition(
        Polytope(Tensor::from_data({a1, a2}, {1, 2}), Tensor::from_data({c}, {1})), std::nullopt,
        std::move(locs));
}

/// CORA's points (1.1 l, l) for l = 1, ..., 9 at the times 0, ..., 8, as two trajectories (the
/// second one shifted by 10).
Trajectory points() {
    std::vector<double> x;
    for (int m = 0; m < 2; ++m) {
        for (int l = 1; l <= 9; ++l) {
            x.push_back(1.1 * l + 10 * m);
            x.push_back(l + 10.0 * m);
        }
    }
    return Trajectory(std::nullopt, Tensor::from_data(x, {2, 1, 9, 2}), std::nullopt,
                      {0, 1, 2, 3, 4, 5, 6, 7, 8});
}

/// Whether a signal has the cells and values given.
bool is(const FiniteSignal<bool> &s, const std::vector<double> &t, const std::vector<bool> &v) {
    return s.time() == t && std::vector<bool>(s.value().begin(), s.value().end()) == v;
}

/// CORA's case, another trajectory, the locations, and the invalid inputs.
void run(const std::string &b) {
    const TrajectoryAnalyzer a({{"p1", halfspace(0, 1, 7)}, {"p2", halfspace(1, 1, 9)}}, points());
    const auto s = a.analyze();
    check(is(s.at("p1"), {7, 8}, {true, false}), b + ": CORA's p1");
    check(is(s.at("p2"), {4, 8}, {true, false}), b + ": CORA's p2");
    check(is(a.analyze(1, 0).at("p1"), {8}, {false}), b + ": the second trajectory");
    check(a.aps().size() == 2 && a.trajectory().num_steps() == 9, b + ": the parts");
    // a proposition of location 1 does not hold in location 0
    const Trajectory located = points().with_locations(
        Tensor::from_data({0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {2, 9}));
    const TrajectoryAnalyzer l({{"p", halfspace(0, 1, 7, {1})}}, located);
    check(is(l.analyze().at("p"), {3, 7, 8}, {false, true, false}), b + ": the locations");
    // the invalid inputs
    check(test::raises([&] { (void)a.analyze(2, 0); }, Error::wrong_value), b + ": no trajectory");
    check(test::raises(
              [] {
                  TrajectoryAnalyzer({{"p", halfspace(0, 1, 7)}},
                                     Trajectory(std::nullopt,
                                                Tensor::from_data({1, 2}, {1, 1, 1, 2}),
                                                std::nullopt, {0}));
              },
              Error::wrong_input_in_constructor),
          b + ": one time point");
    ChecksScope off(false);
    check(is(a.analyze().at("p1"), {7, 8}, {true, false}), b + ": checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_trajectory_analyzer_analyze");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
