// test_con_poly_zono_contains - proven containment in constrained polynomial zonotopes
//
// Points and boxes of a constrained set are proven or left unknown, never claimed outside it.
//
// Syntax:
//           ctest -R test_con_poly_zono_contains

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/contains_.m
// PROPERTY: contSet/@conPolyZono/contains_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/interval/interval.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Proofs on a flat and a full constrained set, and the refusals.
void constrained() {
    // the square with a1 = 0: a segment
    const ConPolyZono seg(vec({0.0, 0.0}), Tensor::eye(2), {{1, 0}, {0, 1}}, Tensor({{1.0}}),
                          vec({0.0}), {{1, 0}}, Tensor::zeros({0, 2}), {1, 2});
    check(!seg.contains(vec({1.0, 0.5}), "approx").all(), "a point off the segment");
    check(!seg.contains(vec({0.5, 0.0}), "approx").all(), "no proof for a flat set");
    // a1 - a2 = 0.5 leaves a full set in one more coordinate: a3 free
    const ConPolyZono S(vec({0.0}), Tensor({{1.0}, {0.0}, {1.0}}),
                        {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}, Tensor({{1.0, -1.0}}), vec({0.5}),
                        {{1, 0, 0}, {0, 1, 0}}, Tensor::zeros({0, 1}), {1, 2, 3});
    // points and a box of it
    check(S.contains(vec({0.3}), "approx").all(), "a point of a constrained set");
    check(!S.contains(vec({2.5}), "approx").all(), "a point beyond");
    const auto [res, certain] = S.contains_certified(Interval(vec({-0.1}), vec({0.1})));
    check(res && certain, "a box in a constrained set");
    // random points beyond the set [-1.5, 2] are never claimed inside
    Rng rng(4);
    for (const double v : rng.uniform(10, 2.1, 3.0)) {
        check(!S.contains(vec({v}), "approx").all(), "beyond the set");
    }
    // the checks off
    {
        ChecksScope off(false);
        check(S.contains(vec({0.3}), "approx").all(), "the checks off");
    }
    check(test::raises([&] { (void)S.contains(vec({0.0})); }, Error::not_supported),
          "no exact method");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    constrained();
    return test::finish("constrained polynomial containment");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
