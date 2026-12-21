// test_con_poly_zono_contset - a ConPolyZono through the generic entries of ContSet
//
// reduce, minus (a translation), linear_map, is_bounded and compact of the class are reached by the
// entries of ContSet; their answers must be those of the class's own members.

// Authors:       Claude Sonnet 5.5
// Written:       08-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA calls the methods of the class by MATLAB's dispatch; this is C++'s.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "con_poly_zono_testing.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/set.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::sets;
using namespace test::cpz;
using test::check;
using test::close;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether two sets enclose the same interval.
bool same_box(const ContSet &A, const ContSet &B, double tol = 1e-12) {
    return close(A.interval().inf(), B.interval().inf(), tol) &&
           close(A.interval().sup(), B.interval().sup(), tol);
}

/// The generic entries give the answers of the class.
void entries_agree_with_the_members(const std::string &b) {
    const ConPolyZono S = known();
    const ContSet &G = S;
    check(G.is_bounded(), b + ": a constrained polynomial zonotope is bounded");
    check(G.reduce(1).is<ConPolyZono>() && same_box(G.reduce(1), S.reduce(1)), b + ": reduce");
    const Tensor v = test::vec({1.0, -2.0});
    check(same_box(G.minus(v), S.plus(v * -1.0)), b + ": minus, a translation");
    const Tensor M = Tensor({{0.0, 1.0}, {2.0, 0.0}});
    check(same_box(G.linear_map(M), S.linear_map(M)), b + ": linear_map");
    check(same_box(G.compact(), S.compact()), b + ": compact");
    check(same_box(G.compact("all"), S.compact("all")), b + ": compact, method all");
}

/// The only method of compact is "all".
void compact_refuses_other_methods() {
    const ContSet &G = known();
    check(test::raises([&] { (void)G.compact("states"); }, Error::wrong_value),
          "compact: a method the class does not have");
}

/// Random points of a constrained polynomial zonotope are not ported: refused with not_supported.
void rand_point_is_refused() {
    cora::Rng rng(3);
    check(test::raises([&] { (void)known().rand_point(5, rng); }, Error::not_supported),
          "rand_point: not ported");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { entries_agree_with_the_members(b); });
    compact_refuses_other_methods();
    rand_point_is_refused();
    return test::finish("con_poly_zono contset");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
