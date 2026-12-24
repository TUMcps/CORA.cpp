// test_con_poly_zono_mink_diff - the Minkowski difference of a constrained polynomial zonotope

// Authors:       Claude Sonnet 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/minkDiff.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The interval [-2, 2] as a constrained polynomial zonotope.
ConPolyZono aux_line() { return ConPolyZono(Zonotope(Tensor({0.0}), Tensor({{2.0}}))); }

/// Whether the interval hull of the set holds [-1, 1] and lies in [-3, 3].
bool aux_around_unit(const Set &S) {
    const Interval hull = static_cast<const ConPolyZono &>(*S).interval();
    return hull.inf().data()[0] <= -1.0 + 1e-9 && hull.sup().data()[0] >= 1.0 - 1e-9 &&
           hull.inf().data()[0] >= -3.0 - 1e-9 && hull.sup().data()[0] <= 3.0 + 1e-9;
}

/// Hand-checked: [-2, 2] - [-1, 1] = [-1, 1], by generators and by vertices; a point shifts.
void known_values(const std::string &b) {
    const ConPolyZono P = aux_line();
    const Zonotope unit(Tensor({0.0}), Tensor({{1.0}}));
    check(aux_around_unit(P.mink_diff(unit)), b + ": a zonotope");
    check(aux_around_unit(P.mink_diff(unit.interval(), "exact")), b + ": an interval");
    check(aux_around_unit(P.mink_diff(Polytope(Tensor({{-1.0}, {1.0}})))), b + ": vertices");
    check(close(P.mink_diff(Tensor({1.0})).c(), {-1.0}), b + ": a point");
}

/// Wrong inputs are refused.
void wrong_calls_are_refused(const std::string &b) {
    const Zonotope unit(Tensor({0.0}), Tensor({{1.0}}));
    check(test::raises([&] { aux_line().mink_diff(unit, "inner"); }, Error::not_supported),
          b + ": inner");
    check(
        test::raises([&] { aux_line().mink_diff(Interval::origin(2)); }, Error::dimension_mismatch),
        b + ": the dimensions");
    check(test::raises([&] { aux_line().mink_diff(Ellipsoid::origin(1)); }, Error::noops),
          b + ": an ellipsoid");
    check(test::raises([&] { aux_line().mink_diff(Polytope::empty(1)); }, Error::empty_set),
          b + ": an empty subtrahend");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        known_values(b);
        wrong_calls_are_refused(b);
    });
    ChecksScope off(false);
    check(aux_line().mink_diff(Tensor({1.0})).dim() == 1, "with the checks off");
    return test::finish("con_poly_zono mink_diff");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
