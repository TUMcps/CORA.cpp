// test_con_zonotope_poly_zonotope - the polynomial zonotope of ConZonotope

// Authors:       Claude Sonnet 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conZonotope/polyZonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Hand-checked: the square [-1, 1]^2 cut by x = y is the diagonal, an interval its two ends.
void known_values(const std::string &b) {
    const ConZonotope diagonal(Tensor({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}}),
                               Tensor({{1.0, -1.0}}), Tensor({0.0}));
    const Interval hull = diagonal.poly_zonotope().interval();
    check(close(hull.inf(), {-1.0, -1.0}, 1e-9) && close(hull.sup(), {1.0, 1.0}, 1e-9),
          b + ": the diagonal");
    check(diagonal.poly_zonotope().num_dependent() == 1, b + ": a segment");
    const PolyZonotope line{ConZonotope(Tensor({2.0}), Tensor({{1.0}}))};
    check(close(line.center(), {2.0}, 1e-12) && close(line.generators().abs(), {1.0}, 1e-12),
          b + ": the interval [1, 3]");
    const PolyZonotope point = ConZonotope::origin(2).poly_zonotope();
    check(close(point.center(), {0.0, 0.0}, 1e-12) && point.num_dependent() == 0, b + ": a point");
    check(test::raises([&] { ConZonotope::empty(2).poly_zonotope(); }, Error::empty_set),
          b + ": the empty set has none");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { known_values(b); });
    ChecksScope off(false);
    check(ConZonotope(Tensor({2.0}), Tensor({{1.0}})).poly_zonotope().dim() == 1,
          "with the checks off");
    return test::finish("con_zonotope poly_zonotope");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
