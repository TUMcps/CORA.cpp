// test_expr_range_property - Expr::enclose against the ranges of CORALean trees, and its values
//
// On random boxes, Expr::enclose (the rules of priv_apply_range) is bit for bit the CORALean
// interval extension (priv_dyn_range, which the level set tests compare with the oracle) for + - *
// /, negation, the powers 2, 3 and -2, exp, log, atan and tan; for sin and cos it lies inside the
// CORALean wider midpoint form (the gap that keeps these rules without a certificate); for the
// square root and the power 5 the two agree up to rounding. Every range holds the values at random
// points of its box.

// Authors:       Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// PROPERTY: coracpp/expr/range

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "global/expr/private/priv_dyn_expr.h"
#include "global/nearest_interval.h"
#include "testing.h"

#include <cmath>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::tensor;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// How Expr::enclose relates to CORALean range.
enum class Relation { same, inside, rounding };

/// Whether [lo, hi] stands in the relation to v.
bool aux_related(Relation how, double lo, double hi, const Iv &v) {
    if (how == Relation::same) {
        return lo == v.lo && hi == v.hi;
    }
    const double slack = 1e-12 * (1 + std::fabs(v.lo) + std::fabs(v.hi));
    if (how == Relation::inside) {
        return v.lo - slack <= lo && hi <= v.hi + slack;
    }
    return std::fabs(lo - v.lo) <= slack && std::fabs(hi - v.hi) <= slack;
}

/// The relation and the values of f on random boxes of two states.
void aux_boxes(const std::string &name, const Expr &f, Relation how, Rng &rng) {
    const DynExpr tree = *priv_dyn_expr(f);
    bool related = true, holds = true;
    for (int k = 0; k < 200; ++k) {
        std::vector<double> mid(2), rad(2), at(2);
        rng.uniform(mid.data(), 2, -1.0, 1.0);
        rng.uniform(rad.data(), 2, 0.0, 1.5);
        rng.uniform(at.data(), 2, -1.0, 1.0);
        const std::vector<Iv> box = {{mid[0] - rad[0], mid[0] + rad[0]},
                                     {mid[1] - rad[1], mid[1] + rad[1]}};
        std::vector<Range> z;
        z.reserve(box.size());
        for (const Iv &b : box) {
            z.emplace_back(Tensor::from_data({b.lo}, {1, 1}), Tensor::from_data({b.hi}, {1, 1}));
        }
        // the two ranges of this box, and the value at one of its points
        const Range r = f.enclose(z);
        const double lo = r.lo.item(), hi = r.hi.item();
        DynRanges ranges;
        related = related && aux_related(how, lo, hi, priv_dyn_range(tree, box, ranges));
        const double y = f.eval({mid[0] + at[0] * rad[0], mid[1] + at[1] * rad[1]});
        const double slack = 1e-12 * (1 + std::fabs(y));
        holds = holds && lo - slack <= y && y <= hi + slack;
    }
    check(related, name + ": the relation to CORALean range");
    check(holds, name + ": the range holds the values");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &) {
        Rng rng(5);
        const Expr x = Expr::var(0), y = Expr::var(1);
        const std::vector<std::pair<std::string, Expr>> same = {
            {"sum", x + y},        {"difference", x - y}, {"product", x * y},
            {"scaled", x * 0.3},   {"negation", -x},      {"quotient", x / (y + 5.0)},
            {"square", pow(x, 2)}, {"cube", pow(x, 3)},   {"negative power", pow(x + 5.0, -2)},
            {"exp", exp(x)},       {"log", log(x + 5.0)}, {"atan", atan(x)},
            {"tan", tan(x * 0.2)}};
        for (const auto &[name, f] : same) {
            aux_boxes(name, f, Relation::same, rng);
        }
        aux_boxes("sin", sin(x * 2.0), Relation::inside, rng);
        aux_boxes("cos", cos(x * 2.0), Relation::inside, rng);
        aux_boxes("square root", sqrt(x + 5.0), Relation::rounding, rng);
        aux_boxes("fifth power", pow(x, 5), Relation::rounding, rng);
    });
    return test::finish("expression ranges against CORALean trees");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
