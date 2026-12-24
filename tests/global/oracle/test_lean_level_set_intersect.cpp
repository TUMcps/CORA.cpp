// test_lean_level_set_intersect - LevelSet::intersect against the CORALean oracle
//
// The oracle's levelSet.intersectSound (LevelSet.intersectSoundFloat at nearest), bit for bit:
// empty, the box (a flat or coarse expansion, a derivative not certified defined) or the polynomial
// zonotope that solves f = 0 for the state of the largest partial derivative (center, dependent and
// independent generators, exponents). Parabolas, circles on random boxes, cubic surfaces in three
// states, the sine, cosine, exponential, logarithm, square root, tangent, arctangent, quotient and
// negative power guards on fixed and random boxes, sets with factors and independent generators,
// a flat equation, a missed circle and points on and off a line.

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       16-December-2026
// Last update:   22-December-2026
// Reviewed:      ---

// ORACLE: contSet/@levelSet/and_.m
// ORACLE: coracpp/expr/enclose

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"
#include "cora/global/oracle/level_set.h"
#include "cora/global/oracle/poly_zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "sets/level_set/level_set_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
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

/// Whether the interval has a coordinate with the lower bound above the upper one.
bool aux_inverted(const Interval &I) {
    const std::vector<double> lo = I.inf().data(), hi = I.sup().data();
    for (std::size_t i = 0; i < lo.size(); ++i) {
        if (lo[i] > hi[i]) {
            return true;
        }
    }
    return false;
}

/// intersect of the level set and the set against the oracle.
void aux_compare(const std::string &what, const Expr &f, const PolyZonotope &S) {
    const LevelSet ls(f, S.dim(), CompOp::eq);
    const std::optional<PolyZonotope> mine = ls.intersect(S);
    const lean::LevelSetIntersection theirs =
        lean::level_set_intersect_sound(f, S, resolve_tol(std::nullopt));
    // an empty box of the oracle's (inf above sup) is none here
    const bool box = theirs && std::holds_alternative<Interval>(*theirs);
    const bool none = !theirs || (box && aux_inverted(std::get<Interval>(*theirs)));
    test::check(mine.has_value() != none, what + ": empty");
    if (!mine || none) {
        return;
    }
    if (box) {
        const PolyZonotope expected{std::get<Interval>(*theirs)};
        oracle::check_renamed(what, *mine, lean::PolyZonotope(expected));
    } else {
        oracle::check_renamed(what, *mine, std::get<lean::PolyZonotope>(*theirs));
    }
}

/// The same for the set of a box.
void aux_compare(const std::string &what, const Expr &f, const std::vector<double> &lo,
                 const std::vector<double> &hi) {
    aux_compare(what, f, PolyZonotope(test::box(lo, hi)));
}

/// Guards of two states on random boxes.
void aux_guards(oracle::Random &rnd) {
    const Expr x = Expr::var(0), y = Expr::var(1);
    const std::vector<std::pair<std::string, Expr>> guards = {
        {"circle", test::circle(0.5, -0.25, 1.0)},
        {"parabola", y + x * x},
        {"sine", y - sin(x)},
        {"cosine", y - cos(x) * 0.5},
        {"exp", y - exp(x * 0.5)},
        {"log", y - log(x + 3.0)},
        {"sqrt", y - sqrt(x + 3.0)},
        {"tan", y - tan(x * 0.25)},
        {"atan", y - atan(x * 2.0)},
        {"quotient", y - 1.0 / (x + 4.0)},
        {"negative power", y - pow(x + 4.0, -2)},
        {"odd", pow(x, 3) - y + 0.5 * x * y},
        {"product", x * y - 0.3},
        {"difference", -(x - y) * (x + y) - 0.2},
    };
    // three small and three wide boxes per guard
    for (const auto &[name, f] : guards) {
        for (int k = 0; k < 6; ++k) {
            const double cx = rnd.uniform(-1.5, 1.5), cy = rnd.uniform(-1.5, 1.5);
            const double w = k < 3 ? rnd.uniform(0.01, 0.2) : rnd.uniform(0.3, 1.2);
            aux_compare(name + " " + std::to_string(k), f, {cx - w, cy - w}, {cx + w, cy + w});
        }
    }
}

/// The set of a point with dependent generators of zero exponents (no extent).
PolyZonotope aux_point(const std::vector<double> &c, const std::vector<std::vector<double>> &gens) {
    const auto n = int64_t(c.size()), h = int64_t(gens.size());
    if (h == 0) {
        return PolyZonotope(Zonotope(test::vec(c), Tensor::zeros({0, n})));
    }
    std::vector<double> G;
    Exponents E;
    for (const std::vector<double> &g : gens) {
        G.insert(G.end(), g.begin(), g.end());
        E.emplace_back(1, 0);
    }
    return {test::vec(c), Tensor::from_data(G, {h, n}), Tensor::zeros({0, n}), E, {1}};
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("levelSet.intersectSound", [&](oracle::Random &rnd) {
        const Expr x1 = Expr::var(0), x2 = Expr::var(1), x3 = Expr::var(2);
        aux_compare("parabola", x2 + x1 * x1, {-1, -2}, {1, 2});
        aux_compare("tilted", x2 - 0.3 * x1 * x1 + 0.7 * x1 - 0.1, {-0.5, -1}, {0.75, 1.5});
        aux_guards(rnd);
        // cubic surfaces in three states: third derivatives, the cross terms
        const Expr cubic = x1 * x1 * x1 + x2 * x3 - 2.0 * x3 + 0.5 * x1 * x2 + 0.25;
        aux_compare("cubic", cubic, {-0.5, -0.25, -1}, {0.5, 0.75, 1});
        aux_compare("cubic, wide", cubic, {-2, -2, -2}, {2, 1, 3});
        // cubics with a wide remainder: the midpoint of the solved range rounds
        const PolyZonotope pz(test::vec({0.5, 0.25}),
                              Tensor::from_data({0.25, 0.1, 0.05, 0.3}, {2, 2}),
                              Tensor::from_data({0.05, 0.02}, {1, 2}), {{1, 0}, {1, 1}}, {1, 2});
        aux_compare("circle, factors", test::circle(0, 0, 0.6), pz);
        // a flat equation, a circle that misses the box, a square root outside its domain
        // cubics with a wide remainder: the range of the solved state crosses binades, and its
        // midpoint rounds
        for (int k = 0; k < 100; ++k) {
            const double a = rnd.uniform(0.1, 0.9), c = rnd.uniform(-0.2, 0.2);
            const double m = rnd.uniform(-0.3, 0.3), w = rnd.uniform(0.2, 0.7);
            aux_compare("cubic " + std::to_string(k), x2 - a * pow(x1, 3) - c, {m - w, -3},
                        {m + w, 3});
        }
        aux_compare("flat", pow(x1, 2) - 1.0, {-1}, {1});
        aux_compare("missed", test::circle(0, 0, 1), {3, 3}, {4, 4});
        aux_compare("irregular", x2 - sqrt(x1), {-1, -1}, {1, 1});
        // points on and off a line, with and without generators of no extent
        const Expr line = x1 - 1.0;
        aux_compare("on the line", line, aux_point({1.0, 0.0}, {}));
        aux_compare("off the line", line, aux_point({2.0, 0.0}, {}));
        aux_compare("on, generators", line, aux_point({0.75, 0.5}, {{0.125, 1}, {0.125, -2}}));
        aux_compare("below, generators", line, aux_point({0.25, 0.5}, {{0.125, 1}}));
    });
    return test::finish("LevelSet::intersect against the oracle");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
