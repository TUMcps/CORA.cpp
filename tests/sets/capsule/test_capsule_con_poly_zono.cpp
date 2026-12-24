// test_capsule_con_poly_zono - the constrained polynomial zonotope of a capsule

// Authors:       Claude Sonnet 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@capsule/conPolyZono.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/capsule/capsule.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Hand-checked: the segment's generator g, then r times the axes, one constraint on n + 1 factors.
void known_values(const std::string &b) {
    const Capsule C(Tensor({1.0, 0.0}), Tensor({2.0, 0.0}), 0.5);
    const ConPolyZono S = C.con_poly_zono();
    check(close(S.c(), {1.0, 0.0}) && close(S.generators(), {2.0, 0.0, 0.5, 0.0, 0.0, 0.5}),
          b + ": center and generators");
    check(close(S.A(), {-0.5, 1.0, 1.0}) || close(S.A(), {1.0, 1.0, -0.5}), b + ": the constraint");
    check(close(S.b(), {0.5}) && S.independent_generators().shape()[0] == 0, b + ": offset");
    // dimension 1, a point, the constructor
    check(Capsule(Tensor({2.0}), Tensor({1.0}), 1.0).con_poly_zono().dim() == 1, b + ": 1-D");
    const ConPolyZono point{Capsule(Tensor({1.0, 2.0}))};
    check(close(point.c(), {1.0, 2.0}) && close(point.generators().abs().sum(), {0.0}),
          b + ": a point");
}

/// Wrong inputs are refused.
void wrong_calls_are_refused(const std::string &b) {
    check(test::raises([&] { Capsule::empty(2).con_poly_zono(); }, Error::empty_set),
          b + ": the empty set");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        known_values(b);
        wrong_calls_are_refused(b);
    });
    ChecksScope off(false);
    check(Capsule(Tensor({0.0}), Tensor({1.0}), 1.0).con_poly_zono().dim() == 1,
          "with the checks off");
    return test::finish("capsule con_poly_zono");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
