// test_lean_expr - the trees and ranges of expressions against CORALean's ExprData (global.expr)
//
// The oracle builds the same programs by CORA.cpp's constructors (ExprData.plusFloat, timesFloat,
// rdivideFloat, minusFloat, negFloat, powIntFloat, powRealFloat, diffFloat): every tree, folded
// constants included, and every error is the oracle's. The ranges over boxes (enclose of one and of
// many, enclose_nonzero) agree bit for bit on the lean pass, a zero up to its sign and a NaN up to
// its payload (the wire carries neither); square of a range against the oracle's range of x^2, the
// same value. The programs: test::expr::samples. The ranges of a tree with a square root or a power
// above order 3, a sine or a cosine are not compared here: ExprData takes them by other rules than
// the trees (test_lean_expr_elementary compares Expr::enclose there). The values at points:
// test_lean_expr_points. to_json and to_string print an expression and are not compared.

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       17-December-2026
// Last update:   25-December-2026
// Reviewed:      ---

// CORA.cpp: coracpp/expr/build
// CORA.cpp: coracpp/expr/diff

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"
#include "cora/global/json.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/scalars.h"
#include "cora/global/tensor/tensor.h"
#include "expr_program.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using cora::Json;
using cora::Tensor;
using namespace cora::tensor;
namespace oracle = test::oracle;
using test::expr::Program;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether the oracle's ExprData ranges f by another rule than Expr::enclose: a sine, a cosine, a
/// square root or a power of an order above 3, which Expr::enclose takes as CORALean's trees
/// (DynExpr) do and ExprData does not: a wide box of a sine is narrower there.
bool aux_other_rules(const Expr &f) {
    const ExprView v = f.view();
    if (v.op == ExprOp::constant || v.op == ExprOp::var) {
        return false;
    }
    if (v.op == ExprOp::sin || v.op == ExprOp::cos || v.op == ExprOp::rpow ||
        (v.op == ExprOp::pow && std::abs(v.index) > 3)) {
        return true;
    }
    const bool binary =
        v.op == ExprOp::add || v.op == ExprOp::sub || v.op == ExprOp::mul || v.op == ExprOp::div;
    return aux_other_rules(v.a) || (binary && aux_other_rules(v.b));
}

/// Each tree and error is the oracle's.
void aux_check_trees(const Program &p, const Json &reply) {
    for (std::size_t k = 0; k < p.built.size(); ++k) {
        const Json &tree = reply.at("trees")[k];
        const bool raised = !reply.at("raised")[k].is_null();
        test::check(raised == !p.built[k], "step " + std::to_string(k) + ": raises as the oracle");
        if (p.built[k] && !raised) {
            test::check(test::expr::tree(*p.built[k]) == tree.text,
                        "step " + std::to_string(k) + ": the oracle's tree " + tree.text);
        }
    }
}

/// The ranges over the boxes: each expression, and the program at once.
int aux_check_ranges(const Program &p, const Json &reply, const std::vector<Range> &X) {
    std::vector<Expr> all;
    std::vector<std::pair<std::vector<double>, std::vector<double>>> theirs;
    int compared = 0;
    // each step the oracle did not refuse
    for (std::size_t k = 0; k < p.built.size(); ++k) {
        const Json &r = reply.at("ranges")[k];
        if (!p.built[k] || test::expr::refused(r) || aux_other_rules(*p.built[k])) {
            continue;
        }
        const std::string what = "step " + std::to_string(k);
        std::optional<Range> mine;
        try {
            mine = p.built[k]->enclose(X);
        } catch (const std::exception &) {
            mine = std::nullopt; // CORA.cpp raised: the oracle must have raised too
        }
        test::check(mine.has_value() == r.at("raised").is_null(),
                    what + ": encloses as the oracle");
        if (!mine || !r.at("raised").is_null()) {
            continue;
        }
        const std::vector<double> lo = cora::lean::read_scalars(r.at("box").at("lo")),
                                  hi = cora::lean::read_scalars(r.at("box").at("hi"));
        test::expr::same_values(what + ": enclose lo", mine->lo.data(), lo);
        test::expr::same_values(what + ": enclose hi", mine->hi.data(), hi);
        all.push_back(*p.built[k]);
        theirs.emplace_back(lo, hi);
        ++compared;
    }
    // the program at once
    const std::vector<Range> ranges = Expr::enclose(all, X);
    for (std::size_t k = 0; k < ranges.size(); ++k) {
        test::expr::same_values("enclose of many, " + std::to_string(k), ranges[k].lo.data(),
                                theirs[k].first);
        test::expr::same_values("enclose of many, " + std::to_string(k), ranges[k].hi.data(),
                                theirs[k].second);
    }
    return compared;
}

/// The ranges of the nonzero entries of the Jacobian.
void aux_check_nonzero(const Program &p, const Json &reply, const std::vector<int> &jac,
                       const std::vector<Range> &X) {
    // the entries of the Jacobian
    std::vector<Expr> exprs;
    exprs.reserve(jac.size());
    for (const int k : jac) {
        exprs.push_back(*p.built[std::size_t(k)]);
    }
    // the nonzero entries' ranges
    const Json &z = reply.at("nonzero");
    test::check(z.at("raised").is_null() || test::expr::refused(z), "the ranges of the Jacobian");
    if (!z.at("raised").is_null()) {
        return;
    }
    const std::vector<std::optional<Range>> mine = Expr::enclose_nonzero(exprs, X);
    for (std::size_t k = 0; k < mine.size(); ++k) {
        const Json &r = z.at("ranges")[k];
        test::check(mine[k].has_value() == !r.is_null(), "enclose_nonzero: the same zeros");
        if (mine[k] && !r.is_null() && !aux_other_rules(exprs[k])) {
            const std::vector<double> lo = cora::lean::read_scalars(r.at("lo")),
                                      hi = cora::lean::read_scalars(r.at("hi"));
            test::expr::same_values("enclose_nonzero lo", mine[k]->lo.data(), lo);
            test::expr::same_values("enclose_nonzero hi", mine[k]->hi.data(), hi);
        }
    }
}

/// One program against the oracle: the ranges over random boxes, of each expression and of the
/// nonzero entries of the Jacobian; the trees and the errors; with `square`, the square of the
/// first variable's range against the oracle's range of that step (x^2, the same value).
void aux_compare(const test::expr::Sample &s, oracle::Random &rnd) {
    const auto &[name, p, n, jac, rows, lo, hi, width, square] = s;
    // 1. boxes in the domain
    std::vector<std::vector<double>> blo(2, std::vector<double>(std::size_t(n))), bhi = blo;
    for (std::size_t b = 0; b < blo.size(); ++b) {
        for (std::size_t i = 0; i < std::size_t(n); ++i) {
            blo[b][i] = rnd.uniform(lo, hi - width);
            bhi[b][i] = blo[b][i] + rnd.uniform(0.0, width);
        }
    }
    // 2. the request
    Json boxes = Json::array(), ids = Json::array();
    for (std::size_t b = 0; b < blo.size(); ++b) {
        boxes.push(Json::object()
                       .set("lo", cora::lean::wire_scalars(blo[b]))
                       .set("hi", cora::lean::wire_scalars(bhi[b])));
    }
    for (const int k : jac) {
        ids.push(k);
    }
    Json request = test::expr::request(s);
    request.set("boxes", boxes);
    if (!jac.empty()) {
        request.set("nonzero", ids);
    }
    const Json reply = cora::lean::call(request);
    // 3. the trees and the ranges; the boxes of the variables as (b, 1) ranges
    aux_check_trees(p, reply);
    std::vector<Range> X;
    for (int i = 0; i < n; ++i) {
        std::vector<double> l, h;
        for (std::size_t b = 0; b < blo.size(); ++b) {
            l.push_back(blo[b][std::size_t(i)]);
            h.push_back(bhi[b][std::size_t(i)]);
        }
        X.emplace_back(Tensor::from_data(l, {int64_t(l.size()), 1}),
                       Tensor::from_data(h, {int64_t(h.size()), 1}));
    }
    test::check(aux_check_ranges(p, reply, X) > 0, name + ": ranges compared");
    if (!jac.empty()) {
        aux_check_nonzero(p, reply, jac, X);
    }
    // 4. the square of a range
    if (square >= 0) {
        const Json &r = reply.at("ranges")[std::size_t(square)].at("box");
        const Range S = cora::tensor::square(X[0]);
        test::expr::same_values("square lo", S.lo.data(), cora::lean::read_scalars(r.at("lo")));
        test::expr::same_values("square hi", S.hi.data(), cora::lean::read_scalars(r.at("hi")));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("global.expr", [](oracle::Random &rnd) {
        if (oracle::pass() != "lean") {
            return; // the trees are the backend's own; the values are compared on lean
        }
        for (const test::expr::Sample &s : test::expr::samples()) {
            aux_compare(s, rnd);
        }
    });
    return test::finish("lean expr");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
