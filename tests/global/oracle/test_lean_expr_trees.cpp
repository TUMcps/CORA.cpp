// test_lean_expr_trees - the trees of Expr and of Expr::diff against CORALean's ExprData

// Authors:       Claude Sonnet 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: coracpp/expr/build
// ORACLE: coracpp/expr/diff

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"
#include "cora/global/json.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/tensor/tensor.h"
#include "expr_program.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <string>
#include <vector>

using cora::Json;
using namespace cora::tensor;
namespace oracle = test::oracle;
using test::expr::Program;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Each tree and each error of the program is the oracle's.
void aux_compare(const std::string &name, const Program &p) {
    Json request = Json::object();
    request.set("op", "global.expr").set("dtype", cora::lean::dtype()).set("program", p.steps);
    const Json reply = cora::lean::call(request);
    for (std::size_t k = 0; k < p.built.size(); ++k) {
        const std::string what = name + " step " + std::to_string(k);
        const bool raised = !reply.at("raised")[k].is_null();
        test::check(raised == !p.built[k], what + ": raises as the oracle");
        if (p.built[k] && !raised) {
            const Json &tree = reply.at("trees")[k];
            test::check(test::expr::tree(*p.built[k]) == tree.text,
                        what + ": the oracle's tree " + tree.text);
        }
    }
}

/// Every operation and every function, their first and second derivatives by both variables.
void aux_operations() {
    Program p;
    const int x = p.var(0), y = p.var(1), two = p.c(2.0), half = p.c(0.5);
    std::vector<int> f = {p.plus(x, y),   p.minus(x, y),
                          p.times(x, y),  p.rdivide(x, y),
                          p.neg(x),       p.pow(p.times(two, x), 3),
                          p.pow(y, -2),   p.rpow(x, 0.5),
                          p.rpow(x, 1.5), p.rdivide(p.minus(x, half), p.plus(y, two))};
    for (const auto &[op, name] : test::expr::functions()) {
        f.push_back(p.fn(op, p.plus(p.times(half, x), p.times(y, y))));
    }
    for (const int fi : f) {
        for (int j = 0; j < 2; ++j) {
            const int d = p.diff(fi, j);
            p.diff(d, 0), p.diff(d, 1);
        }
    }
    aux_compare("operations", p);
}

/// The folds: 0, 1 and negation, two constants where the result is exact and where it is not, and
/// the derivative of a real power whose p - 1 is a double or not.
void aux_folds() {
    Program p;
    const int x = p.var(0), zero = p.c(0.0), one = p.c(1.0), tiny = p.c(0x1p-60);
    const int u = p.c(1.0 + 0x1p-52), a = p.c(0.1), b = p.c(0.2), big = p.c(1e308);
    const int small = p.c(0x1p-500), vanishing = p.c(0x1p-600);
    p.plus(zero, x), p.plus(x, zero), p.minus(x, zero), p.times(zero, x), p.times(x, zero);
    p.times(one, x), p.times(x, one), p.rdivide(zero, x), p.rdivide(x, one), p.rdivide(x, zero);
    p.neg(a), p.pow(x, 0), p.pow(x, 1), p.rpow(x, 2.0), p.rpow(x, -1.0);
    p.plus(one, one), p.minus(u, one), p.times(one, u), p.times(u, a), p.times(small, small);
    p.plus(a, b), p.minus(a, b), p.times(a, b), p.rdivide(a, b), p.plus(one, tiny);
    p.minus(one, tiny), p.times(u, u), p.plus(big, big), p.times(big, big);
    p.times(vanishing, vanishing), p.rpow(p.c(2.0), 0.5), p.rpow(one, 1.5);
    for (const double e : {1.5, 0.1, -0.3, 0.75, -1.5, 0x1p-60}) {
        p.diff(p.rpow(x, e), 0), p.diff(p.rpow(p.times(u, x), e), 0), p.diff(p.rpow(zero, e), 0);
    }
    p.diff(p.fn(ExprOp::log, zero), 0), p.diff(p.rdivide(one, p.times(a, x)), 0);
    aux_compare("folds", p);
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("global.expr", [](oracle::Random &) {
        if (oracle::pass() != "lean") {
            return; // the trees are those of the expressions, on every backend
        }
        aux_operations();
        aux_folds();
        // a constant at a batch of points has one value per point
        const std::vector<Tensor> x{Tensor::from_data({1.0, 2.0, 3.0}, {3, 1})};
        test::check(Expr(2.0).eval_tensor(x).shape() == x[0].shape(), "a constant per point");
    });
    return test::finish("lean expr trees");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
