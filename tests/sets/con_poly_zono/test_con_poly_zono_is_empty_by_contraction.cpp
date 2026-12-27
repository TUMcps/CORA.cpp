// test_con_poly_zono_is_empty_by_contraction - emptiness by the contraction of the factors

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Niklas Kochdumper
// CORA: contSet/@conPolyZono/representsa_.m
// CORA: contSet/@conPolyZono/splitLongestGen.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <optional>
#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The set {a1 | a1^2 + c a1 = b, |a1| <= 1}.
ConPolyZono one_factor(double c, double rhs) {
    return ConPolyZono(vec({0.0}), Tensor({{1.0}}), Exponents{{1}}, Tensor({{1.0, c}}), vec({rhs}),
                       Exponents{{2}, {1}}, vec({0.0}).zeros_like({0, 1}), {1});
}

/// a1^2 = 2 and a1^2 = -1 have no solution in [-1, 1], a1^2 = 1/4 has two.
void by_hand(const std::string &b) {
    for (const auto *method : {"forwardBackward", "interval", "linearize", "all"}) {
        check(one_factor(0.0, 2.0).is_empty_by_contraction(method, 3, 2),
              b + ": a1^2 = 2, " + method);
        check(!one_factor(0.0, 0.25).is_empty_by_contraction(method, 5, 3),
              b + ": a1^2 = 1/4, " + method);
    }
    // a1^2 + a1 = -0.3 needs (a1 + 1/2)^2 < 0: parts of the domain show it, the whole does not
    const ConPolyZono S = one_factor(1.0, -0.3);
    check(!S.is_empty_by_contraction("interval"), b + ": not shown at once");
    check(S.is_empty_by_contraction("interval", 5, 4), b + ": shown by splits");
}

/// Without constraints or factors, and wrong arguments; the factor of the longest generator.
void special() {
    const PolyZonotope P(Zonotope(vec({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 3.0}})));
    check(!ConPolyZono(P).is_empty_by_contraction(), "no constraint");
    check(P.longest_gen_factor() == P.ids()[1], "the longest generator");
    const ConPolyZono C(P);
    check(C.longest_gen_factor() == C.ids()[1], "the same with constraints");
    check(!ConPolyZono(PolyZonotope(Zonotope(vec({1.0}), vec({1.0}).zeros_like({0, 1}))))
               .longest_gen_factor(),
          "no factor");
    using test::raises;
    const ConPolyZono S = one_factor(0.0, 2.0);
    check(raises([&] { S.is_empty_by_contraction("other"); }, Error::wrong_value), "a method");
    check(raises([&] { S.is_empty_by_contraction("all", 0); }, Error::wrong_value), "iterations");
    check(raises([&] { S.is_empty_by_contraction("all", 1, -1); }, Error::wrong_value), "splits");
    const ChecksScope off(false);
    check(S.is_empty_by_contraction("all"), "the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { by_hand(b); });
    special();
    return test::finish("con_poly_zono is_empty_by_contraction");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
