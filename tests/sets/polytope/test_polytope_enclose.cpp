// test_polytope_enclose - Polytope::enclose: the convex hull of a set and another
//
// Property: the result is the convex hull of the two sets

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       04-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Matthias Althoff, Viktor Kotsev
// CORA: contSet/@polytope/enclose.m
// PROPERTY: contSet/@polytope/enclose.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/polytope/polytope.h"
#include "polytope_testing.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// enclose is the hull; the Set interface dispatches to it.
void enclosing(const std::string &b) {
    const Polytope S1(Tensor({{0.0, 0.0}, {1.0, 0.0}, {1.0, 1.0}, {0.0, 1.0}}));
    const Polytope S2(Tensor({{2.0, 0.0}, {3.0, 0.0}, {3.0, 1.0}, {2.0, 1.0}}));
    const Polytope E = S1.enclose(S2);
    check(close(E.V(), S1.convex_hull(S2).V(), 0), b + ": the convex hull");
    check(E.contains(vec({1.5, 0.5})), b + ": the gap is inside");
    const ContSet &S = S1;
    check(S.enclose(S2).is<Polytope>(), b + ": the set interface encloses a set");
}

/// Wrong sizes; checks off.
void refusals() {
    const Polytope S(Tensor({{0.0, 0.0}, {1.0, 0.0}, {1.0, 1.0}}));
    // the triangle and itself shifted by (2, 0): their hull reaches x = 3
    const Polytope shift(Tensor({{2.0, 0.0}}));
    check(test::close(S.enclose(Tensor::eye(2), shift).interval().sup(), std::vector<double>{3, 1},
                      1e-9),
          "enclose: M P + Pplus");
    check(test::raises([&] { S.enclose(Polytope::inf(3)); }, Error::dimension_mismatch),
          "enclose: dimensions");
    ChecksScope off(false);
    check(S.enclose(S).V().shape() == Shape{3, 2}, "enclose: the same with the checks off");
}

/// The enclosure of two random vertex sets is their convex hull.
void properties(const std::string &b) {
    Rng rng(4);
    const Tensor first = test::sphere_points(rng, 3, 6),
                 second = test::sphere_points(rng, 3, 6, 0.5, 2.0);
    const Polytope P1(first), P2(second);
    check(test::same_rows(P1.enclose(P2).V(), P1.convex_hull(P2).V()), b + ": the same vertices");
    check(P1.enclose(P2).contains(first, "exact", 1e-8).all() &&
              P1.enclose(P2).contains(second, "exact", 1e-8).all(),
          b + ": it holds both sets");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        enclosing(b);
        properties(b);
    });
    refusals();
    return test::finish("polytope enclose");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
