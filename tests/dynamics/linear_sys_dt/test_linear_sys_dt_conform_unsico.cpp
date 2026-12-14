// test_linear_sys_dt_conform_unsico - the clusters of the recursion 'unsico' of conformance
//
// Property: a clustering only tightens the constraints, so its cost is not below the cost of the
// exact constraints, and the sets still hold the last batch

// Authors:       Claude Sonnet 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Laura Luetzow
// CORA: contDynamics/@contDynamics/private/priv_conform_white.m
// PROPERTY: contDynamics/@contDynamics/private/priv_conform_white.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/conformance.h"
#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/linear_sys_dt/conform_testing.h"
#include "testing.h"

#include <string>
#include <utility>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Clusters of one, two and three constraints, with one and three optimal points kept.
void clusters_only_tighten() {
    const LinearSysDT sys = test::conform::pedestrian();
    const Trajectory suite = test::conform::pedestrian_suite();
    // the last batch: the second test case
    const Trajectory last(suite.u()->slice(0, 1, 2), suite.x()->slice(0, 1, 2),
                          suite.y()->slice(0, 1, 2), {}, 0.01);
    const auto identify = [&](int clusters, int points) {
        return sys.conform(suite, test::conform::estimate(4, 4),
                           alg::ConformWhite{.constraints = "half",
                                             .recursive = "unsico",
                                             .batch_size = 1,
                                             .forgetting_cost = 0.5,
                                             .num_points = points,
                                             .num_clusters = clusters});
    };
    // more clusters than half the constraints: they are kept as they are
    const double exact = identify(1000, 1).cost.item();
    for (const auto &[clusters, points] : {std::pair{1, 1}, std::pair{2, 3}, std::pair{3, 3}}) {
        const ConformResult r = identify(clusters, points);
        const std::string w =
            std::to_string(clusters) + " clusters, " + std::to_string(points) + " points: ";
        check(r.cost.item() >= exact - 1e-9, w + "the cost is not below the exact one");
        check(sys.isconform(last, r.sets, 1e-7).conform, w + "the last batch is conformant");
    }
}

/// The recursion needs the interval cost, and 'unsico' halfspace constraints.
void refusals() {
    const LinearSysDT sys = test::conform::pedestrian();
    const Trajectory suite = test::conform::pedestrian_suite();
    check(test::raises(
              [&] {
                  sys.conform(suite, test::conform::estimate(4, 4),
                              alg::ConformWhite{.cost = "frob", .recursive = "alpha"});
              },
              Error::not_supported),
          "the recursion with the Frobenius cost is refused");
    check(test::raises(
              [&] {
                  sys.conform(suite, test::conform::estimate(4, 4),
                              alg::ConformWhite{.constraints = "gen", .recursive = "unsico"});
              },
              Error::not_supported),
          "'unsico' with generator constraints is refused");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    clusters_only_tighten();
    refusals();
    return test::finish("linear_sys_dt conform unsico");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
