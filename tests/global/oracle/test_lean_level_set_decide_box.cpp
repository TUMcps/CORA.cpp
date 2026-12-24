// test_lean_level_set_decide_box - LevelSet fun_han, contains and is_intersecting against CORALean
//
// The oracle's levelSet.decideBox (LevelSet.funHanFloat, containsBoxFloat, isIntersectingBoxFloat
// at nearest), bit for bit on the range of each constraint and on both verdicts: random boxes and
// points for the operations of CORALean's trees with every comparison, two constraints, boxes on
// which a constraint is not defined, and boundary points.

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@levelSet/contains_.m
// ORACLE: contSet/@levelSet/isIntersecting_.m
// ORACLE: contSet/@levelSet/empty.m
// ORACLE: contSet/@levelSet/Inf.m
// ORACLE: coracpp/levelSet/functions

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"
#include "cora/global/oracle/level_set.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/level_set/level_set.h"
#include "oracle_testing.h"
#include "sets/level_set/level_set_testing.h"
#include "sets/level_set/private/priv_bounds.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::tensor;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kTol = 1e-9;

/// The ranges and verdicts of the constraints on the box against the oracle's.
void aux_compare(const std::string &what, const std::vector<Expr> &eq,
                 const std::vector<CompOp> &ops, const std::vector<double> &lo,
                 const std::vector<double> &hi) {
    const auto n = int64_t(lo.size());
    const Interval I = test::box(lo, hi);
    const LevelSet ls(eq, n, ops);
    const lean::LevelSetBoxDecision theirs = lean::level_set_decide_box(eq, ops, I, kTol);
    const auto [lo_mine, hi_mine] = priv_level_bounds(eq, I);
    test::check(theirs.values.size() == eq.size(), what + ": the ranges");
    for (std::size_t i = 0; i < theirs.values.size(); ++i) {
        const Tensor a = Tensor::from_data({lo_mine[i]}, {1}),
                     b = Tensor::from_data({hi_mine[i]}, {1});
        if (theirs.values[i]) {
            oracle::check(what + ".lo", a, theirs.values[i]->first);
            oracle::check(what + ".hi", b, theirs.values[i]->second);
        } else {
            test::check(std::isinf(a.item()) && std::isinf(b.item()), what + ": no range");
        }
    }
    test::check(ls.contains(I) == theirs.contains, what + ": contains");
    // a box is its own enclosure; a level set meets it where no constraint fails
    test::check(ls.is_intersecting(I, kTol) == theirs.is_intersecting, what + ": is_intersecting");
    // a point is the box with equal ends
    if (lo == hi) {
        const Tensor p = Tensor::from_data(lo, {n});
        test::check(ls.contains(p).all() == theirs.contains, what + ": the point");
    }
}

/// One constraint of every operation on random boxes and points, with every comparison.
void aux_operations(oracle::Random &rnd) {
    const Expr x = Expr::var(0), y = Expr::var(1);
    const std::vector<std::pair<std::string, Expr>> all = {
        {"add", x + y - 1.0},
        {"sub", x - y - 0.5},
        {"mul", x * y - 0.4},
        {"div", x / (y + 5.0) - 0.2},
        {"neg", -x - y * y},
        {"square", pow(x, 2) + pow(y, 2) - 1.0},
        {"negative power", pow(x + 5.0, -2) - y * 0.1},
        {"sqrt", sqrt(x + 4.0) - y},
        {"exp", exp(x) - y - 1.0},
        {"log", log(x + 4.0) - y},
        {"sin", sin(x) - y * 0.5},
        {"cos", cos(x) - y * 0.5},
        {"tan", tan(x * 0.2) - y},
        {"atan", atan(x) - y},
    };
    // random boxes, the first two of a kind points
    for (const auto &[name, f] : all) {
        for (const CompOp op : {CompOp::le, CompOp::lt, CompOp::eq}) {
            for (int k = 0; k < 8; ++k) {
                const double cx = rnd.uniform(-2, 2), cy = rnd.uniform(-2, 2);
                const double w = k < 2 ? 0.0 : rnd.uniform(0.01, k < 5 ? 0.3 : 3);
                aux_compare(name + " " + std::to_string(k), {f}, {op}, {cx - w, cy - w},
                            {cx + w, cy + w});
            }
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("levelSet.decideBox", [&](oracle::Random &rnd) {
        const Expr x = Expr::var(0), y = Expr::var(1);
        aux_operations(rnd);
        const std::vector<CompOp> both{CompOp::le, CompOp::eq};
        aux_compare("two", {test::circle(0, 0, 1), x - y}, both, {-0.5, -0.5}, {0.5, 0.5});
        aux_compare("two, outside", {test::circle(0, 0, 1), x - y}, both, {2, 2}, {3, 3});
        // boundary points and boxes: no tolerance
        for (const CompOp op : {CompOp::le, CompOp::lt, CompOp::eq}) {
            aux_compare("boundary", {test::circle(0, 0, 1)}, {op}, {1, 0}, {1, 0});
            aux_compare("just outside", {x}, {op}, {1e-12, 0}, {1e-12, 0});
        }
        // the empty set and the whole space
        for (const LevelSet &s : {LevelSet::empty(2), LevelSet::inf(2)}) {
            aux_compare("empty or all", s.equations(), s.comp_ops(), {-1, 2}, {0, 3});
        }
        // a constraint of a state that the set has not
        test::check(test::throws([] {
                        LevelSet(std::vector<Expr>{Expr::var(2) - 1.0}, 2,
                                 std::vector<CompOp>{CompOp::le});
                    }),
                    "a state beyond the states");
        // not defined on the box: no range
        aux_compare("log of 0", {log(x) - y}, {CompOp::le}, {-1, -1}, {1, 1});
        aux_compare("divisor of 0", {y / x}, {CompOp::le}, {-1, -1}, {1, 1});
    });
    return test::finish("LevelSet on boxes against the oracle");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
