// test_con_poly_zono_is_intersecting - may a constrained polynomial zonotope meet a set

// Authors:       Claude Sonnet 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/isIntersecting_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The square [-1, 1]^2 as a constrained polynomial zonotope.
ConPolyZono aux_square() {
    return ConPolyZono(Zonotope(Tensor({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}})));
}

/// Hand-checked: a halfspace far away is proven disjoint, one through the square is not.
void known_values(const std::string &b) {
    const ConPolyZono S = aux_square();
    check(!S.is_intersecting(Polytope(Tensor({{-1.0, 0.0}}), Tensor({-3.0}))), b + ": x >= 3");
    check(S.is_intersecting(Polytope(Tensor({{1.0, 0.0}}), Tensor({0.0}))), b + ": x <= 0");
    check(S.is_intersecting(Polytope(Tensor({{1.0, 0.0}}), Tensor({-1.0}))),
          b + ": a touching face");
    check(!S.is_intersecting(Interval(Tensor({2.0, 2.0}), Tensor({3.0, 3.0}))), b + ": a far box");
    check(S.is_intersecting(Interval(Tensor({0.5, 0.5}), Tensor({3.0, 3.0}))),
          b + ": a box that overlaps");
}

/// Wrong inputs are refused.
void wrong_calls_are_refused(const std::string &b) {
    const Polytope line(Tensor({{1.0}}), Tensor({0.0}));
    check(test::raises([&] { aux_square().is_intersecting(line); }, Error::dimension_mismatch),
          b + ": the dimensions");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        known_values(b);
        wrong_calls_are_refused(b);
    });
    ChecksScope off(false);
    check(aux_square().is_intersecting(Polytope(Tensor({{1.0, 0.0}}), Tensor({0.0}))),
          "with the checks off");
    return test::finish("con_poly_zono is_intersecting");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
