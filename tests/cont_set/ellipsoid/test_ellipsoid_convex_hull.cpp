// test_ellipsoid_convex_hull - Ellipsoid convex_hull: the hull is unite in mode outer

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/convHull_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/ellipsoid/ellipsoid.h"
#include "cora/cont_set/registry.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <string>


using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A point inside and an empty operand give the ellipsoid; the registry finds the pair.
void convex_hull_known(const std::string &b) {
    const Ellipsoid E(vec({1.0, 2.0}), Tensor({{4.0, 0.0}, {0.0, 1.0}}));
    const Ellipsoid inside(vec({1.0, 2.0}), Tensor::zeros({2, 2}));
    check(E.convex_hull(inside).isequal(E) && E.convex_hull(Ellipsoid::empty(2)).isequal(E),
          b + ": E");
    check(convex_hull(E, inside).is<Ellipsoid>(), b + ": registry");
}

/// Two proper ellipsoids need an SDP and a dimension mismatch is refused; checks off works.
void checks_and_their_switch() {
    const Ellipsoid E(vec({1.0, 2.0}), Tensor({{4.0, 0.0}, {0.0, 1.0}}));
    check(test::raises([&] { E.convex_hull(E); }, Error::not_supported),
          "convex_hull: two proper ones");
    check(
        test::raises([&] { E.convex_hull(Ellipsoid(Tensor::eye(3))); }, Error::dimension_mismatch),
        "convex_hull: dimension");
    ChecksScope off(false);
    check(E.convex_hull(Ellipsoid::empty(2)).isequal(E), "convex_hull: works with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { convex_hull_known(b); });
    checks_and_their_switch();
    return test::finish("ellipsoid convex_hull");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
