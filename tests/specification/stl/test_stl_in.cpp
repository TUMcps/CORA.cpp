// test_stl_in - the formula that a state lies in a set

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Benedikt Seidl
// CORA: specification/@stl/in.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/set.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/stl.h"
#include "stl_testing.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::specification;
using cora::sets::ConZonotope;
using cora::sets::Ellipsoid;
using cora::sets::Interval;
using cora::sets::Set;
using cora::sets::ZonoBundle;
using cora::sets::Zonotope;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether the formula holds exactly at the grid states in S.
bool agrees(const Stl &phi, const Set &S) {
    for (const auto &s : stl_test::states()) {
        if (stl_test::holds(phi, s) != static_cast<bool>(S->contains(test::vec(s)))) {
            return false;
        }
    }
    return true;
}

/// An interval and a zonotope, an unsupported class and a wrong dimension.
void run(const std::string &b) {
    const auto x = StlExpr::variables("x", 2);
    const Set I = Interval(test::vec({-1, 0}), test::vec({0.5, 1}));
    check(agrees(Stl::in(x, I), I), b + ": an interval");
    const Set Z = Zonotope(test::vec({0, 0}), Tensor::from_data({1, 0.5, 0, 0.5}, {2, 2}));
    check(agrees(Stl::in(x, Z), Z), b + ": a zonotope");
    const Set C =
        ConZonotope(Zonotope(test::vec({0, 0}), Tensor::from_data({1, 0.5, 0, 0.5}, {2, 2})));
    check(agrees(Stl::in(x, C), C), b + ": a constrained zonotope");
    const Set B =
        ZonoBundle({Zonotope(test::vec({0, 0}), Tensor::from_data({1, 0.5, 0, 0.5}, {2, 2})),
                    Zonotope(test::vec({0.2, 0}), Tensor::eye(2))});
    check(agrees(Stl::in(x, B), B), b + ": a zonotope bundle");
    const Set E = Ellipsoid(test::vec({0, 0}), Tensor::eye(2));
    check(test::raises([&] { (void)Stl::in(x, E); }, Error::not_supported), b + ": an ellipsoid");
    check(test::raises([&] { (void)Stl::in(StlExpr::variables("x", 3), I); }, Error::wrong_value),
          b + ": three expressions");
    ChecksScope off(false);
    check(agrees(Stl::in(x, I), I), b + ": checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_stl_in");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
