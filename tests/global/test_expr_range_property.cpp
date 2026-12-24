// test_expr_range_property - Expr::enclose against the ranges of CORALean trees, and its values
//
// On random boxes, Expr::enclose (the rules of priv_apply_range) is bit for bit the interval
// extension of the trees (priv_dyn_range, which the level set tests compare with the oracle) for
// every operation of the trees: + - * /, negation, the integer powers, the square root, sin, cos,
// tan, atan, exp and log. On torch the square root and the functions are torch's own, which agree
// up to 2 ulp (docs/tensor.md): there the bounds of these are compared within 2 ulp. Every range
// holds the values at random points of its box.

// Authors:       Claude Sonnet 5.6, Claude Opus 5.6
// Written:       22-December-2026
// Last update:   23-December-2026
// Reviewed:      ---

// PROPERTY: coracpp/expr/range
// PROPERTY: coracpp/expr/range_arithmetic

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "global/expr/private/priv_dyn_expr.h"
#include "global/nearest_interval.h"
#include "testing.h"

#include <cmath>
#include <limits>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::tensor;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether a bound is that of the tree: the same bits, or within 2 ulp of the larger of the bound
/// and 1, the size of the terms of sin and cos.
bool aux_same(double a, double b, bool bits) {
    const double ulp = std::numeric_limits<double>::epsilon() * std::fmax(1.0, std::fabs(b));
    return bits ? a == b : std::fabs(a - b) <= 2 * ulp;
}

/// The equality (bit for bit, or up to rounding) and the values of f on random boxes of two states.
void aux_boxes(const std::string &name, const Expr &f, bool bits, Rng &rng) {
    const DynExpr tree = *priv_dyn_expr(f);
    bool same = true, holds = true;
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
        const Iv v = priv_dyn_range(tree, box, ranges);
        same = same && aux_same(lo, v.lo, bits) && aux_same(hi, v.hi, bits);
        const double y = f.eval({mid[0] + at[0] * rad[0], mid[1] + at[1] * rad[1]});
        const double slack = 1e-12 * (1 + std::fabs(y));
        holds = holds && lo - slack <= y && y <= hi + slack;
    }
    check(same, name + ": the range is that of the tree");
    check(holds, name + ": the range holds the values");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &backend) {
        // every operation of the trees on the same boxes of two states
        Rng rng(5);
        const Expr x = Expr::var(0), y = Expr::var(1);
        const std::vector<std::pair<std::string, Expr>> arithmetic = {
            {"sum", x + y},
            {"difference", x - y},
            {"product", x * y},
            {"scaled", x * 0.3},
            {"negation", -x},
            {"quotient", x / (y + 5.0)},
            {"square", pow(x, 2)},
            {"cube", pow(x, 3)},
            {"fourth power", pow(x, 4)},
            {"fifth power", pow(x, 5)},
            {"sixth power", pow(x, 6)},
            {"seventh power", pow(x, 7)},
            // negative powers
            {"negative power", pow(x + 5.0, -2)},
            {"power -3", pow(x + 5.0, -3)}};
        // the functions, which torch computes with its own library
        const std::vector<std::pair<std::string, Expr>> functions = {
            {"exp", exp(x)},
            {"log", log(x + 5.0)},
            {"atan", atan(x)},
            {"tan", tan(x * 0.2)},
            {"sin", sin(x * 2.0)},
            {"cos", cos(x * 2.0)},
            {"square root", sqrt(x + 5.0)}};
        // each expression on 200 random boxes
        for (const auto &[name, f] : arithmetic) {
            aux_boxes(name, f, true, rng);
        }
        for (const auto &[name, f] : functions) {
            aux_boxes(name, f, backend == "eigen", rng);
        }
    });
    return test::finish("expression ranges against CORALean trees");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
