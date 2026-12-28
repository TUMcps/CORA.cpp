// test_cont_set_registry_pairs - every pair of the table of binary operations runs on small sets
//
// The table is the one place that says which pairs of classes an operation has; a pair whose
// function does not run (a wrong cast, a missing include) is found here, not by the user.

// Authors:       Claude Sonnet 5.5
// Written:       08-December-2026
// Last update:   17-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA dispatches by MATLAB's method lookup; the table is CORA.cpp's.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/capsule/capsule.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/empty_set/empty_set.h"
#include "cora/sets/fullspace/fullspace.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polygon/polygon.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/registry.h"
#include "cora/sets/set.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <exception>
#include <map>
#include <optional>
#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// One two-dimensional set of every class that the table lists.
std::map<std::string, Set> small_sets() {
    const Zonotope Z(vec({0.5, 1.0}), Tensor({{1.0, 0.0}, {0.0, 0.5}}));
    const Interval box(vec({0.0, 0.0}), vec({1.0, 2.0}));
    std::map<std::string, Set> sets;
    sets.emplace("Zonotope", Set(Z));
    sets.emplace("Interval", Set(box));
    sets.emplace("EmptySet", Set(EmptySet::empty(2)));
    sets.emplace("Fullspace", Set(Fullspace::inf(2)));
    sets.emplace("Polytope", Set(Polytope(box)));
    sets.emplace("Ellipsoid", Set(Ellipsoid(vec({1.0, -1.0}), Tensor::eye(2))));
    sets.emplace("ConZonotope", Set(ConZonotope(Z)));
    sets.emplace("ZonoBundle", Set(ZonoBundle::from(Z)));
    sets.emplace("PolyZonotope", Set(PolyZonotope(Z)));
    sets.emplace("Capsule", Set(Capsule(vec({1.0, -1.0}), vec({1.0, 0.0}), 0.5)));
    sets.emplace("Polygon", Set(Polygon(Z)));
    sets.emplace("ConPolyZono", Set(ConPolyZono(Z)));
    sets.emplace("SpectraShadow", Set(SpectraShadow(Z)));
    // the unit disc around the origin, a level set of the first two states
    const tensor::Expr x = tensor::Expr::var(0), y = tensor::Expr::var(1);
    sets.emplace("LevelSet", Set(LevelSet(x * x + y * y - 1.0, 2, CompOp::le)));
    return sets;
}

/// Every built-in pair answers for sets of its two classes.
void every_pair_runs(const std::string &b) {
    const std::map<std::string, Set> sets = small_sets();
    int pairs = 0;
    for (const BinaryPair &p : binary_pairs()) {
        if (p.custom) {
            continue;
        }
        const std::string what =
            b + ": " + binary_op_name(p.op) + "(" + p.left + ", " + p.right + ")";
        check(sets.count(p.left) == 1 && sets.count(p.right) == 1, what + ": no set of the class");
        if (sets.count(p.left) == 0 || sets.count(p.right) == 0) {
            continue;
        }
        const ContSet &S1 = *sets.at(p.left), &S2 = *sets.at(p.right);
        const bool predicate = p.op == BinaryOp::contains || p.op == BinaryOp::is_intersecting ||
                               p.op == BinaryOp::isequal;
        // the pair answers, or refuses as not supported (two ellipsoids need an SDP solver)
        bool answers = true;
        try {
            if (predicate) {
                (void)sets::detail::lookup(p.op, S1, S2, std::nullopt);
            } else {
                (void)sets::detail::lookup(p.op, S1, S2);
            }
        } catch (const Error &e) {
            answers = e.id() == Error::not_supported;
        } catch (const std::exception &) {
            answers = false;
        }
        check(answers, what + ": the function of the pair fails");
        ++pairs;
    }
    check(pairs > 100, b + ": the table lists its pairs");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { every_pair_runs(b); });
    return test::finish("cont_set registry pairs");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
