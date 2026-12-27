// test_con_zonotope_unite - ConZonotope::unite: a set that encloses the union

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Opus 5.6
// Written:       04-November-2026
// Last update:   27-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conZonotope/or.m
// PROPERTY: contSet/@conZonotope/or.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "con_zonotope_testing.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/registry.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Hand-computed: the union of two boxes is enclosed, and the result has no constraints.
void unite_known(const std::string &b) {
    const ConZonotope left(vec({-2.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}}));
    const ConZonotope right(vec({2.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}}));
    const ConZonotope u = left.unite(right);
    check(u.A().numel() == 0, b + ": no constraints");
    check(u.contains(left.interval()) && u.contains(right.interval()),
          b + ": both boxes are inside");
    check(u.contains(vec({0.0, 0.0})), b + ": and the gap, the set is convex");
    check(left.unite(Interval(vec({1.0, -1.0}), vec({3.0, 1.0}))).contains(right.interval()),
          b + ": with an interval");
    check(left.unite(vec({5.0, 5.0})).contains(vec({5.0, 5.0})), b + ": with a point");
    check(left.unite({right, left}).contains(right.interval()), b + ": with a list");
    check((Set(left) | Set(right))->dim() == 2, b + ": the operator");
}

/// Stated property: sampled points of the constrained sets are inside the union.
void unite_property(const std::string &b) {
    cora::Rng rng(48);
    for (int k = 0; k < 3; ++k) {
        const ConZonotope p = test::random_con_zonotope(rng, 2, 4, 1);
        const ConZonotope q = test::random_con_zonotope(rng, 2, 3, 1);
        const ConZonotope u = p.unite(q);
        check(u.contains(test::sample_points(p, rng, 15).matrix_transpose()).all() &&
                  u.contains(test::sample_points(q, rng, 15).matrix_transpose()).all(),
              b + ": both sets are inside");
        // the iterative union reduced to an order first
        for (const int order : {1, 2}) {
            const ConZonotope r = p.unite(q, "linprog", order);
            check(r.contains(test::sample_points(p, rng, 15).matrix_transpose()).all() &&
                      r.contains(test::sample_points(q, rng, 15).matrix_transpose()).all(),
                  b + ": both sets are inside, to an order");
            check(r.generators().size(0) <= 2 * order, b + ": the order");
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        unite_known(b);
        unite_property(b);
    });
    const ConZonotope a(vec({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}}));
    check(test::raises([&] { a.unite(a, "tedrake"); }, Error::not_supported), "unite: tedrake");
    check(test::raises([&] { a.unite(a, "linprog", 0); }, Error::wrong_value), "unite: order 0");
    check(test::raises([&] { a.unite(a, "other"); }, Error::wrong_value), "unite: method");
    check(test::raises([&] { a.unite(ConZonotope::origin(3)); }, Error::dimension_mismatch),
          "unite: dimension");
    ChecksScope off(false);
    check(a.unite(a).dim() == 2, "unite: the same with the checks off");
    return test::finish("con_zonotope unite");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
