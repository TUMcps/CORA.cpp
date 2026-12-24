// test_polytope_con_poly_zono - the constrained polynomial zonotope of a bounded polytope

// Authors:       Claude Sonnet 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polytope/conPolyZono.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Hand-checked: the interval [1, 3] is the center 2, one generator and two slack factors, and the
/// triangle keeps its hull.
void known_values(const std::string &b) {
    const ConPolyZono line = Polytope(Tensor({{1.0}, {-1.0}}), Tensor({3.0, -1.0})).con_poly_zono();
    check(close(line.c(), {2.0}, 1e-12) && close(line.generators().abs(), {1.0, 0.0, 0.0}, 1e-12),
          b + ": the interval [1, 3]");
    // x, y >= 0 and x + y <= 1
    const Polytope triangle(Tensor({{-1.0, 0.0}, {0.0, -1.0}, {1.0, 1.0}}),
                            Tensor({0.0, 0.0, 1.0}));
    const Interval hull = triangle.con_poly_zono().con_zonotope().interval();
    check(close(hull.inf(), {0.0, 0.0}, 1e-9) && close(hull.sup(), {1.0, 1.0}, 1e-9),
          b + ": the hull of a triangle");
    // a vertex form is turned into rows, and the constructor is the same conversion
    const ConPolyZono corner{Polytope(Tensor({{0.0, 0.0}, {1.0, 0.0}, {0.0, 1.0}}))};
    check(corner.dim() == 2, b + ": a vertex form");
    check(Polytope::empty(2).con_poly_zono().representsa("emptySet"), b + ": the empty set");
}

/// Wrong inputs are refused.
void wrong_calls_are_refused(const std::string &b) {
    check(test::raises([&] { Polytope::inf(2).con_poly_zono(); }, Error::special_error),
          b + ": the whole space");
    const Polytope open(Tensor({{1.0, 0.0}}), Tensor({1.0}));
    check(test::raises([&] { open.con_poly_zono(); }, Error::special_error), b + ": unbounded");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        known_values(b);
        wrong_calls_are_refused(b);
    });
    ChecksScope off(false);
    check(Polytope(Tensor({{1.0}, {-1.0}}), Tensor({3.0, -1.0})).con_poly_zono().dim() == 1,
          "with the checks off");
    return test::finish("polytope con_poly_zono");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
