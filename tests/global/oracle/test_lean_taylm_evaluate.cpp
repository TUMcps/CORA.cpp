// test_lean_taylm_evaluate - Taylm::evaluate against the CORALean oracle's operations of models
//
// The walk of Taylm::evaluate over polynomial expressions against the same expression composed of
// CORALean's operations of Taylor models (the `taylm.*` ops: plus, minus, uminus, times, power),
// bit for bit at nearest: constants, variables, sums, differences, products, negations, powers of
// a nonnegative exponent, a shared subtree, and a division by a constant (the product with its
// inverse). Each operation is proven to enclose. The other operations take the ranges of their
// operands (coracpp/taylm/evaluate_range), which this test does not cover.

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   24-December-2026
// Reviewed:      ---

// ORACLE: coracpp/taylm/evaluate

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/taylm.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/taylm/taylm.h"
#include "oracle_testing.h"
#include "testing.h"

#include <array>
#include <cstddef>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::tensor;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// CORA.cpp's model against the oracle's: the terms in order and the remainder.
void aux_check(const std::string &what, const sets::Taylm &mine, const lean::Taylm &theirs) {
    const auto &terms = theirs.terms();
    test::check(mine.get_coef().size() == terms.size(), what + ": the number of terms");
    std::size_t i = 0;
    for (const auto &[m, c] : mine.get_coef()) {
        if (i >= terms.size()) {
            break;
        }
        test::check(m == terms[i].first, what + ": the monomials in the map's order");
        oracle::check(what + " coefficient " + std::to_string(i), c, terms[i].second);
        ++i;
    }
    oracle::check(what + " remainder inf", mine.remainder()[0], theirs.remainder()[0]);
    oracle::check(what + " remainder sup", mine.remainder()[1], theirs.remainder()[1]);
}

/// Three models with remainders at both ends: products truncated at the order.
std::vector<sets::Taylm> aux_models(oracle::Random &rnd, int order) {
    const std::vector<sets::Taylm> x = sets::Taylm::from_interval(rnd.box(3), order);
    return {x[0].times(x[1]).plus(x[2]).power(order + 1),
            x[2].times(x[2]).times(x[0].minus(x[1])).power(2),
            x[0].plus(x[1]).power(order + 1).plus(x[2])};
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("taylm.times", [](oracle::Random &rnd) {
        for (const int order : {2, 3, 4}) {
            const std::vector<sets::Taylm> x = aux_models(rnd, order);
            const Expr a = Expr::var(0), b = Expr::var(1), c = Expr::var(2);
            const lean::Taylm A(x[0]), B(x[1]), C(x[2]);
            const auto number = [&](double v) {
                return lean::Taylm(sets::Taylm::constant(v, x[0].num_vars(), order));
            };
            const auto eval = [&](const Expr &f) { return sets::Taylm::evaluate(f, x); };
            const std::string tag = "order " + std::to_string(order) + " ";
            aux_check(tag + "var", eval(a), A);
            aux_check(tag + "constant", eval(Expr(1.5)), number(1.5));
            aux_check(tag + "sum", eval(a * b + c), A.times(B, order).plus(C));
            aux_check(tag + "difference", eval(a - b * c), A.minus(B.times(C, order)));
            aux_check(tag + "negation", eval(-(a * b)), A.times(B, order).uminus());
            aux_check(tag + "power", eval(pow(a - c, 3)), A.minus(C).power(3));
            // a node used twice, constants and the divisions by a constant
            const Expr s = a * b;
            const lean::Taylm S = A.times(B, order);
            aux_check(tag + "shared", eval(s * s + s), S.times(S, order).plus(S));
            aux_check(tag + "constant term", eval(a + 2.0), A.plus(number(2.0)));
            aux_check(tag + "by a half", eval((a + b) / 2.0), A.plus(B).times(0.5));
            aux_check(tag + "by three", eval((a + b) / 3.0), A.plus(B).times(1.0 / 3.0));
            // a model as divisor, here of two terms: the quotient of the ranges as a constant
            const std::vector<sets::Taylm> y = sets::Taylm::from_interval(
                sets::Interval(Tensor::ones({1}), Tensor::ones({1}) * 2.0), order);
            const std::array<double, 2> d = lean::Taylm(y[0]).bounds();
            const lean::Interval one(sets::Interval(Tensor::ones({1}), Tensor::ones({1})));
            const auto [lo, hi] =
                one.rdivide(lean::Interval(sets::Interval(Tensor::from_data({d[0]}, {1}),
                                                          Tensor::from_data({d[1]}, {1}))))
                    .gather();
            aux_check(tag + "by a model", sets::Taylm::evaluate(1.0 / a, y),
                      lean::taylm_from_range(lo.data()[0], hi.data()[0], y[0].num_vars(), order));
        }
    });
    return test::finish("lean taylm evaluate");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
