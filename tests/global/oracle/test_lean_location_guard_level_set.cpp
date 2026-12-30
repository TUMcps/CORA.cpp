// test_lean_location_guard_level_set - a level set guard crossing against the CORALean oracle
//
// The enclosure of CORA.cpp's guardIntersect_levelSet of the zonotopes of a crossing is the
// oracle's location.guardIntersect_levelSet (Location.guardIntersectLevelSetFloat), bit for bit:
// every set's interval cut to the guard, their union, and its intersection with the level set.
// Lines, circles, products and elementary functions, crossings of one to three sets that the guard
// cuts, and one that it misses.

// Authors:       Claude Sonnet 5.6
// Written:       30-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: hybridDynamics/@location/guardIntersect_levelSet.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"
#include "cora/global/oracle/level_set.h"
#include "cora/global/oracle/poly_zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/hybrid_automaton/location/private/priv.h"
#include "oracle_testing.h"
#include "sets/level_set/level_set_testing.h"
#include "testing.h"

#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::tensor;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Both enclosures of the crossing of the zonotopes with the guard f = 0; whether it is empty.
bool aux_compare(const std::string &what, const Expr &f, const std::vector<Zonotope> &R) {
    const std::vector<Set> sets(R.begin(), R.end());
    const std::optional<Set> mine =
        dynamics::priv_guard_intersect_level_set(sets, LevelSet(f, R[0].dim(), CompOp::eq));
    const lean::LevelSetIntersection theirs =
        lean::level_set_guard_intersect(f, R, resolve_tol(std::nullopt));
    test::check(mine.has_value() == theirs.has_value(), what + ": empty on both or neither");
    if (!mine || !theirs) {
        return true;
    }
    const PolyZonotope &P = mine->as<PolyZonotope>();
    if (std::holds_alternative<Interval>(*theirs)) {
        oracle::check_renamed(what, P,
                              lean::PolyZonotope(PolyZonotope(std::get<Interval>(*theirs))));
    } else {
        oracle::check_renamed(what, P, std::get<lean::PolyZonotope>(*theirs));
    }
    return false;
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("location.guardIntersect_levelSet", [&](oracle::Random &rnd) {
        const Expr x = Expr::var(0), y = Expr::var(1);
        const std::vector<std::pair<std::string, Expr>> guards = {
            {"line", x + 0.5 * y - 0.25}, {"circle", test::circle(0, 0, 1.0)},
            {"parabola", y - x * x},      {"product", x * y - 0.3},
            {"sine", y - sin(x)},         {"exp", y - exp(x * 0.5)},
            {"root", y - sqrt(x + 3.0)},
        };
        for (const auto &[name, f] : guards) {
            for (int k = 0; k < 6; ++k) {
                // the sets of a crossing: small zonotopes along a line through the box
                const Tensor c = rnd.point(2), d = rnd.point(2) * 0.25;
                std::vector<Zonotope> R;
                for (int j = 0; j <= k % 3; ++j) {
                    R.emplace_back(c + d * double(j), rnd.matrix(3, 2) * (k < 3 ? 0.125 : 0.5));
                }
                aux_compare(name + " " + std::to_string(k), f, R);
            }
        }
        const Zonotope far(test::vec({3.0, 3.0}), rnd.matrix(2, 2) * 0.125);
        test::check(aux_compare("missed", test::circle(0, 0, 1), {far}),
                    "guardIntersect_levelSet: a set far from the guard gives none");
    });
    return test::finish("test_lean_location_guard_level_set");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
