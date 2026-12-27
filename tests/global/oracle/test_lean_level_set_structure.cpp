// test_lean_level_set_structure - lift, split_equality and complement of LevelSet against CORALean
//
// The constraints as programs of expressions, their trees and comparisons compared exactly: every
// operation of an expression, several constraints with each comparison and in every order, shared
// expressions, a repeated state, one state lifted into more, a part without constraints. The
// complement of one '<=' and one '<', and its refusal of an equality and of two constraints.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@levelSet/lift_.m
// ORACLE: contSet/@levelSet/splitEquality.m
// ORACLE: contSet/@levelSet/not.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"
#include "cora/global/json.h"
#include "cora/global/oracle/request.h"
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/set.h"
#include "expr_program.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::tensor;
using test::expr::Program;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A level set of n states: the steps f of a program with their comparisons.
struct Sample {
    std::string name;
    Program p;
    std::vector<int> f;
    std::vector<CompOp> ops;
    int64_t n = 2;
};

/// The oracle's name of a comparison.
const char *aux_name(CompOp op) { return op == CompOp::le ? "le" : op == CompOp::lt ? "lt" : "eq"; }

/// The set of the sample.
LevelSet aux_set(const Sample &s) {
    std::vector<Expr> eq;
    eq.reserve(s.f.size());
    for (const int k : s.f) {
        eq.push_back(s.p.at(k));
    }
    return {eq, s.n, s.ops};
}

/// The operands of the sample's set.
std::vector<lean::Operand> aux_operands(const Sample &s) {
    Json f = Json::array(), ops = Json::array();
    for (const int k : s.f) {
        f.push(k);
    }
    for (const CompOp op : s.ops) {
        ops.push(aux_name(op));
    }
    return {{"program", lean::Wire(s.p.steps, "")},
            {"f", lean::Wire(f, "")},
            {"ops", lean::Wire(ops, "")}};
}

/// The set as the oracle prints it: its trees and comparisons, null for none.
Json aux_print(const std::optional<LevelSet> &L) {
    if (!L) {
        return {};
    }
    Json trees = Json::array(), ops = Json::array();
    for (const Expr &f : L->equations()) {
        trees.push(test::expr::tree(f));
    }
    for (const CompOp op : L->comp_ops()) {
        ops.push(aux_name(op));
    }
    return Json::object().set("ops", ops).set("trees", trees);
}

/// Every operation of an expression in one constraint each, sums and products of shared parts.
Sample aux_operations() {
    Sample s{"operations", {}, {}, {}, 2};
    Program &p = s.p;
    const int x = p.var(0), y = p.var(1), two = p.c(2.0);
    s.f = {p.plus(x, y),    p.minus(x, two),          p.times(x, y), p.rdivide(y, two),
           p.rdivide(y, x), p.neg(p.times(two, x)),   p.pow(x, 3),   p.pow(y, -2),
           p.rpow(x, 0.5),  p.rpow(p.plus(x, y), 1.5)};
    for (const auto &[op, name] : test::expr::functions()) {
        s.f.push_back(p.fn(op, p.times(y, p.plus(x, two))));
    }
    // the comparisons in turn
    for (std::size_t i = 0; i < s.f.size(); ++i) {
        s.ops.push_back(i % 3 == 0 ? CompOp::eq : i % 3 == 1 ? CompOp::le : CompOp::lt);
    }
    return s;
}

/// Constraints of random coefficients with random comparisons, in one to three states.
Sample aux_random(oracle::Random &rnd, int64_t n, int count) {
    Sample s{"random " + std::to_string(n) + " " + std::to_string(count), {}, {}, {}, n};
    for (int i = 0; i < count; ++i) {
        int sum = s.p.c(rnd.scalar());
        for (int64_t j = 0; j < n; ++j) {
            const int x = s.p.var(int(j));
            sum = s.p.plus(sum, s.p.times(s.p.c(rnd.scalar()), s.p.pow(x, 1 + i % 3)));
        }
        s.f.push_back(sum);
        const double u = rnd.uniform(0, 3);
        s.ops.push_back(u < 1 ? CompOp::eq : u < 2 ? CompOp::le : CompOp::lt);
    }
    return s;
}

/// The samples: all operations, only equalities, only inequalities, random ones.
std::vector<Sample> aux_samples(oracle::Random &rnd) {
    std::vector<Sample> all{aux_operations()};
    for (const CompOp op : {CompOp::eq, CompOp::le, CompOp::lt}) {
        Sample s = aux_random(rnd, 2, 2);
        s.name = std::string("only ") + aux_name(op);
        s.ops = {op, op};
        all.push_back(s);
    }
    for (int64_t n = 1; n <= 3; ++n) {
        for (const int count : {1, 2, 5}) {
            all.push_back(aux_random(rnd, n, count));
        }
    }
    return all;
}

/// The lift of the sample into N states against the oracle's.
void aux_lift(const Sample &s, int64_t N, const std::vector<int64_t> &dims) {
    std::vector<lean::Operand> operands = aux_operands(s);
    operands.push_back({"N", N});
    operands.push_back({"dims", dims});
    const LevelSet mine = Set(aux_set(s))->lift(N, dims).as<LevelSet>();
    test::check(mine.dim() == N, s.name + ": the lifted dimension");
    oracle::check(aux_print(mine), lean::ask("levelSet.lift", operands).get<Json>("L"));
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("levelSet.lift", [](oracle::Random &rnd) {
        for (const Sample &s : aux_samples(rnd)) {
            // the same states, the last ones of more, and in the opposite order
            std::vector<int64_t> same, last, reversed;
            for (int64_t j = 0; j < s.n; ++j) {
                same.push_back(j);
                last.push_back(j + 2);
                reversed.push_back(2 * (s.n - 1 - j));
            }
            aux_lift(s, s.n, same);
            aux_lift(s, s.n + 2, last);
            aux_lift(s, 2 * s.n, reversed);
        }
    });
    // the equalities apart from the inequalities
    oracle::run("levelSet.splitEquality", [](oracle::Random &rnd) {
        for (const Sample &s : aux_samples(rnd)) {
            const auto [eq, ineq] = aux_set(s).split_equality();
            const lean::Reply r = lean::ask("levelSet.splitEquality", aux_operands(s));
            oracle::check(aux_print(eq), r.get<Json>("eq"));
            oracle::check(aux_print(ineq), r.get<Json>("ineq"));
        }
    });
    // only one inequality has a complement
    oracle::run("levelSet.complement", [](oracle::Random &rnd) {
        for (const CompOp op : {CompOp::le, CompOp::lt, CompOp::eq}) {
            for (const int count : {1, 2}) {
                Sample s = aux_random(rnd, 2, count);
                s.ops.assign(std::size_t(count), op);
                const bool refused = op == CompOp::eq || count == 2;
                const auto theirs = [&s] {
                    return lean::ask("levelSet.complement", aux_operands(s)).get<Json>("L");
                };
                // both refuse, or both give the same set
                if (refused) {
                    test::check(test::throws([&] { return aux_set(s).complement(); }) &&
                                    test::throws(theirs),
                                "complement: refused alike");
                } else {
                    oracle::check(aux_print(aux_set(s).complement()), theirs());
                }
            }
        }
    });
    return test::finish("lean level set structure");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
