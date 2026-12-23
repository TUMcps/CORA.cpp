// test_lean_expr_substitute - substitute against CORALean's ExprData (global.exprSubstitute)
//
// The expressions f and the values are steps of one program, built here by CORA.cpp's constructors
// and in the oracle by CORALean's. substitute of each f, one at a time and all at once, gives the
// oracle's tree (ExprData.substituteFloat), constants folded alike, bit for bit. Where the oracle
// reports `exact` (ExprData.substituteExact: no fold rounds), the tree is the composition
// (ExprData.eval_substituteFloat); both kinds of cases are here. An expression with a variable that
// has no value raises on both sides.

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: coracpp/expr/substitute

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"
#include "cora/global/json.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/scalars.h"
#include "cora/global/tensor/tensor.h"
#include "expr_program.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <exception>
#include <string>
#include <vector>

using cora::Json;
using namespace cora::tensor;
namespace oracle = test::oracle;
using test::expr::Program;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Compares substitute of the steps `f` with the steps `values`; `exact` is what is expected of
/// the oracle's flag for each f.
void aux_compare(const std::string &name, const Program &p, const std::vector<int> &f,
                 const std::vector<int> &values, const std::vector<bool> &exact) {
    Json fs = Json::array(), vs = Json::array();
    std::vector<Expr> mine, theirs_values;
    for (const int k : f) {
        fs.push(k);
        mine.push_back(p.at(k));
    }
    for (const int k : values) {
        vs.push(k);
        theirs_values.push_back(p.at(k));
    }
    Json request = Json::object();
    request.set("op", "global.exprSubstitute")
        .set("dtype", cora::lean::dtype())
        .set("program", p.steps)
        .set("f", fs)
        .set("values", vs);
    const Json reply = cora::lean::call(request);
    // each expression alone: the tree, whether it raises and the flag
    for (std::size_t i = 0; i < mine.size(); ++i) {
        const std::string tag = name + " " + std::to_string(i);
        bool raised = false;
        std::string tree;
        try {
            tree = test::expr::tree(substitute(mine[i], theirs_values));
        } catch (const std::exception &) {
            raised = true;
        }
        test::check(raised == !reply.at("raised")[i].is_null(), tag + ": raises as the oracle");
        if (!raised) {
            test::check(tree == reply.at("trees")[i].text,
                        tag + ": the oracle's tree " + reply.at("trees")[i].text);
        }
        test::check(reply.at("exact")[i].boolean == exact[i], tag + ": the flag exact");
    }
    // all at once, where none raises
    bool any_raised = false;
    for (std::size_t i = 0; i < mine.size(); ++i) {
        any_raised = any_raised || !reply.at("raised")[i].is_null();
    }
    if (!any_raised) {
        const std::vector<Expr> all = substitute(mine, theirs_values);
        test::check(all.size() == mine.size(), name + ": one result per expression");
        for (std::size_t i = 0; i < all.size(); ++i) {
            test::check(test::expr::tree(all[i]) == reply.at("trees")[i].text,
                        name + " " + std::to_string(i) + ": the oracle's tree at once");
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("global.exprSubstitute", [](oracle::Random &rnd) {
        // 1. variables renamed (the flows of a parallel hybrid automaton): every operation, no fold
        {
            Program p;
            const int x = p.var(0), y = p.var(1), c = p.c(rnd.uniform(0.5, 2.0));
            const int a = p.plus(p.times(x, y), p.minus(x, c));
            const int b = p.rdivide(p.neg(y), p.pow(x, 3));
            const int s = p.fn(ExprOp::sin, p.plus(p.rpow(x, 0.5), p.fn(ExprOp::exp, y)));
            const int u = p.var(4), v = p.var(3);
            aux_compare("renamed", p, {a, b, s, p.plus(a, s)}, {u, v}, {true, true, true, true});
        }
        // 2. composition with expressions and constants: folds that are exact
        {
            Program p;
            const int x = p.var(0), y = p.var(1);
            const int f = p.plus(p.times(x, y), p.times(p.c(2.0), x));
            const int g = p.minus(p.pow(y, 2), x);
            const int zero = p.c(0.0), one = p.c(1.0), two = p.c(2.0), half = p.c(0.5);
            aux_compare("zero", p, {f, g}, {zero, one}, {true, true});
            aux_compare("exact folds", p, {f, g}, {two, half}, {true, true});
            const int w = p.var(2), h = p.times(w, w);
            aux_compare("composed", p, {f, g}, {h, p.plus(w, one)}, {true, true});
        }
        // 3. a fold that rounds: the same tree, flagged as not exact
        {
            Program p;
            const int x = p.var(0), y = p.var(1);
            const int f = p.times(x, y);
            aux_compare("rounded", p, {f, x}, {p.c(0.1), p.c(0.3)}, {false, true});
        }
        // 4. a variable without a value
        {
            Program p;
            const int x = p.var(0), y = p.var(1);
            aux_compare("no value", p, {p.plus(x, y), x}, {p.var(2)}, {false, true});
        }
    });
    return test::finish("lean expr substitute");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
