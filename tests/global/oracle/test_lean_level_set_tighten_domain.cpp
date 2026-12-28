// test_lean_level_set_tighten_domain - LevelSet::tighten_domain against the CORALean oracle
//
// The oracle's levelSet.tightenDomain (LevelSet.tightenDomainFloat at nearest), bit for bit, on the
// trees of CORALean: random boxes for one constraint of every operation (sums, products, quotients,
// negation, odd and even powers, a negative power, square root, exponential, logarithm, sine,
// cosine, tangent, arctangent, the sums, products and entries of matrix products of several
// expressions, the square of one), periodic boxes far from 0 and systems of two constraints. An
// empty box of the oracle's (a lower bound above the upper one) is none here. Ranges that overflow
// are checked on our side alone.

// Authors:       Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   27-December-2026
// Reviewed:      ---

// ORACLE: contSet/@levelSet/tightenDomain.m
// ORACLE: specification/syntaxTree.m
// ORACLE: specification/syntaxTree.m:backpropagation
// ORACLE: specification/syntaxTree.m:plus
// ORACLE: specification/syntaxTree.m:minus
// ORACLE: specification/syntaxTree.m:times
// ORACLE: specification/syntaxTree.m:power
// ORACLE: specification/syntaxTree.m:sqrt
// ORACLE: specification/syntaxTree.m:exp
// ORACLE: specification/syntaxTree.m:log
// ORACLE: specification/syntaxTree.m:sin
// ORACLE: specification/syntaxTree.m:cos
// ORACLE: specification/syntaxTree.m:tan
// ORACLE: specification/syntaxTree.m:atan
// ORACLE: specification/syntaxTree.m:uminus
// ORACLE: specification/syntaxTree.m:uplus
// ORACLE: specification/syntaxTree.m:sum
// ORACLE: specification/syntaxTree.m:prod
// ORACLE: specification/syntaxTree.m:mtimes
// ORACLE: specification/syntaxTree.m:mpower
// ORACLE: coracpp/expr/enclose
// ORACLE: coracpp/levelSet/functions

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"
#include "cora/global/oracle/level_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/level_set/level_set.h"
#include "oracle_testing.h"
#include "sets/level_set/level_set_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::tensor;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// tighten_domain of the constraints on the box against the oracle.
void aux_compare(const std::string &what, const std::vector<Expr> &eq,
                 const std::vector<double> &lo, const std::vector<double> &hi) {
    const Interval I = test::box(lo, hi);
    const auto n = int64_t(lo.size());
    const LevelSet ls(eq, n, std::vector<CompOp>(eq.size(), CompOp::eq));
    const std::optional<Interval> mine = ls.tighten_domain(I);
    std::optional<Interval> theirs = lean::level_set_tighten_domain(eq, I);
    if (theirs) {
        const std::vector<double> a = theirs->inf().data(), b = theirs->sup().data();
        for (std::size_t i = 0; i < a.size(); ++i) {
            if (a[i] > b[i]) {
                theirs = std::nullopt;
                break;
            }
        }
    }
    test::check(mine.has_value() == theirs.has_value(), what + ": empty");
    if (mine && theirs) {
        oracle::check(what + ".inf", mine->inf(), theirs->inf());
        oracle::check(what + ".sup", mine->sup(), theirs->sup());
    }
}

/// exp overflows in the box and 0 times Inf is NaN: such a step cuts nothing, the box stays. Our
/// side alone: the oracle cuts to NaN. aux_compare("overflow", ...) once it cuts nothing.
void aux_overflow() {
    const Expr x = Expr::var(0), y = Expr::var(1);
    // overflow in the second factor, in the first, and a NaN first of two that a minimum compares
    const std::vector<std::pair<Expr, Interval>> all = {
        {exp(x) * y - 1.0, test::box({0, 0}, {1000, 1})},
        {x * exp(y) - 2.0, test::box({0, 0}, {1, 1000})},
        {exp(y) * x - 2.0, test::box({0, 0}, {1, 1000})},
        {exp(x) * (2.0 * y), test::box({2, -1}, {800, 0})}};
    for (std::size_t k = 0; k < all.size(); ++k) {
        const auto &[f, I] = all[k];
        const std::optional<Interval> mine = LevelSet(f, 2, CompOp::eq).tighten_domain(I);
        test::check(mine && mine->inf().data() == I.inf().data() &&
                        mine->sup().data() == I.sup().data(),
                    "overflow " + std::to_string(k) + ": the box stays");
    }
}

/// One constraint of every operation on random boxes.
void aux_operations(oracle::Random &rnd) {
    const Expr x = Expr::var(0), y = Expr::var(1);
    const std::vector<std::pair<std::string, Expr>> all = {
        {"add", x + y - 1.0},
        {"sub", x - y - 0.5},
        {"mul", x * y - 0.4},
        // both factors exclude 0, so that each is cut by a quotient
        {"mul, positive", (x + 6.5) * (y + 6.7) - 43.0},
        {"mul, negative", (x - 6.5) * (y - 6.9) - 45.0},
        {"div", x / (y + 5.0) - 0.2},
        {"neg", -x - y * y},
        {"square", pow(x, 2) + pow(y, 2) - 1.0},
        {"cube", pow(x, 3) - y},
        {"fourth", pow(x - 0.3, 4) - y},
        {"negative power", pow(x + 5.0, -2) - y * 0.1},
        {"sqrt", sqrt(x + 4.0) - y},
        {"exp", exp(x) - y - 1.0},
        {"exp, large", exp(x * 20.0) - y},
        {"log", log(x + 4.0) - y},
        {"sin", sin(x) - y * 0.5},
        {"cos", cos(x) - y * 0.5},
        {"tan", tan(x * 0.2) - y},
        {"atan", atan(x) - y},
        // uplus is the operand itself
        {"uplus", x * y - 0.4},
        // the sum and the product of an array, an entry of a matrix product, a squared scalar
        {"sum", (x + y) + 0.5 * x - 0.3},
        {"prod", (x * y) * (x + 5.0) - 0.3},
        {"mtimes", (2.0 * x + y * y) + x * 3.0 - 1.0},
        {"mpower", pow(x + y, 2) - 0.7},
    };
    // six small and six wide boxes per operation
    for (const auto &[name, f] : all) {
        for (int k = 0; k < 12; ++k) {
            const double cx = rnd.uniform(-2, 2), cy = rnd.uniform(-2, 2);
            const double w = k < 6 ? rnd.uniform(0.05, 0.6) : rnd.uniform(0.6, 4);
            aux_compare(name + " " + std::to_string(k), {f}, {cx - w, cy - w}, {cx + w, cy + w});
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("levelSet.tightenDomain", [&](oracle::Random &rnd) {
        const Expr x = Expr::var(0), y = Expr::var(1);
        aux_operations(rnd);
        aux_overflow();
        // branches far from 0: whole periods are counted
        for (const double c : {-31.0, -9.5, 7.0, 100.25}) {
            const std::string at = " at " + std::to_string(c);
            aux_compare("sin" + at, {sin(x) - 0.5}, {c, -1}, {c + 5, 1});
            aux_compare("cos" + at, {cos(x) - y}, {c, 0.2}, {c + 4, 0.4});
        }
        // two constraints: the second on the box of the first
        aux_compare("system", {test::circle(0, 0, 1), x - y}, {-2, -2}, {2, 2});
        aux_compare("system, none", {test::circle(0, 0, 1), x + y - 5.0}, {-2, -2}, {2, 2});
        aux_compare("irregular", {sqrt(x) - y}, {-1, -1}, {1, 1});
        aux_compare("constant", {Expr(1.0) + 0.0 * x}, {-1}, {1});
        // a negative power whose base crosses 0: the tree is not certified on the box
        aux_compare("negative power over 0", {pow(x, -2) - y}, {-1, -1}, {1, 2});
        aux_compare("odd negative power over 0", {pow(x, -3) - y}, {-1, -1}, {1, 2});
    });
    return test::finish("LevelSet::tighten_domain against the oracle");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
