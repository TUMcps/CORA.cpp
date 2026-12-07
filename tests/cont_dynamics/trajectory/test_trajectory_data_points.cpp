// test_trajectory_data_points - the data points of trajectories and their derivatives
//
// x = (0, 1, 4) at t = (0, 1, 2): the pairs of successive states, the inputs, and the forward,
// central and backward differences of CORA's getDataPoints, by hand.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Laura Luetzow
// CORA: global/classes/@trajectory/getDataPoints.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <cmath>
#include <optional>
#include <string>

using namespace cora;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Differences by hand.
void differences_by_hand(const std::string &b) {
    // forward, central and backward differences of x = (0, 1, 4) at t = (0, 1, 2)
    const Trajectory D(Tensor({{1.0}, {2.0}}), Tensor({{0.0}, {1.0}, {4.0}}), std::nullopt,
                       {0.0, 1.0, 2.0});
    const DataPoints P = D.data_points();
    check(test::close(P.x, {0.0, 1.0}) && test::close(P.x_next, {1.0, 4.0}), b + ": the pairs");
    check(test::close(P.dx, {1.0, 2.0}) && test::close(P.u, {1.0, 2.0}), b + ": dx and u");
    check(!D.data_points(false).dx.defined(), b + ": no derivatives unless asked");
    // one realization per trajectory, and two time points at least
    const Trajectory two(std::nullopt, Tensor::from_data({0, 1, 0, 2}, {1, 2, 2, 1}), std::nullopt,
                         {0.0, 1.0});
    check(test::raises([&] { two.data_points(); }, Error::not_supported), b + ": two realizations");
    ChecksScope off(false);
    check(test::close(D.data_points().dx, {1.0, 2.0}), b + ": the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { differences_by_hand(b); });
    return test::finish("trajectory data_points");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
