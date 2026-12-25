// test_lean_expr_points - the values of expressions at points against CORALean (global.expr)
//
// eval, eval_tensor of one expression and of many and eval_matrix agree bit for bit with CORALean's
// ExprData.evalFloat and evalMatrixFloat on the lean pass, a zero up to its sign and a NaN up to
// its payload (the wire carries neither), and raise where they do. The programs:
// test::expr::samples. CORALean refuses std::pow (a real power other than 1/2) and atanh; those
// values are not compared.

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       25-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: coracpp/expr/evalPoint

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

/// The variables of the points as columns (b, 1) of the lean pass's backend.
std::vector<Tensor> aux_columns(const std::vector<std::vector<double>> &points, int n) {
    std::vector<double> X;
    for (int i = 0; i < n; ++i) {
        for (const auto &pt : points) {
            X.push_back(pt[std::size_t(i)]);
        }
    }
    return variable_columns(Tensor::from_data(X, {n, int64_t(points.size())}));
}

/// The values at the points: each expression, the program at once, and eval at the first point.
int aux_check_values(const Program &p, const Json &reply,
                     const std::vector<std::vector<double>> &points, int n) {
    const std::vector<Tensor> x = aux_columns(points, n);
    std::vector<Expr> all;
    std::vector<std::vector<double>> theirs;
    int compared = 0;
    for (std::size_t k = 0; k < p.built.size(); ++k) {
        const Json &r = reply.at("values")[k];
        if (!p.built[k] || test::expr::refused(r)) {
            continue;
        }
        // an error of the oracle is one of CORA.cpp
        if (!r.at("raised").is_null()) {
            bool raised = false;
            try {
                p.built[k]->eval_tensor(x);
            } catch (const std::exception &) {
                raised = true;
            }
            test::check(raised, "step " + std::to_string(k) + ": raises as the oracle");
            continue;
        }
        const std::vector<double> lean = cora::lean::read_scalars(r.at("v"));
        const std::string what = "step " + std::to_string(k);
        test::expr::same_values(what + ": eval_tensor", p.built[k]->eval_tensor(x).data(), lean);
        test::expr::same_values(what + ": eval", {p.built[k]->eval(points[0])}, {lean[0]});
        all.push_back(*p.built[k]);
        theirs.push_back(lean);
        ++compared;
    }
    // the program at once: the evaluator shares what the expressions have in common
    const std::vector<Tensor> values = Expr::eval_tensor(all, x);
    for (std::size_t k = 0; k < values.size(); ++k) {
        test::expr::same_values("eval_tensor of many, " + std::to_string(k), values[k].data(),
                                theirs[k]);
    }
    return compared;
}

/// The Jacobian at each point by eval_matrix, and the ranges of its nonzero entries.
void aux_check_matrix(const Program &p, const Json &reply, const std::vector<int> &jac, int rows,
                      int n, const std::vector<std::vector<double>> &points) {
    // the entries of the Jacobian
    std::vector<Expr> exprs;
    exprs.reserve(jac.size());
    for (const int k : jac) {
        exprs.push_back(*p.built[std::size_t(k)]);
    }
    const Json &m = reply.at("matrices");
    test::check(m.at("raised").is_null() || test::expr::refused(m),
                "the Jacobian evaluates in the oracle");
    for (std::size_t q = 0; q < points.size() && m.at("raised").is_null(); ++q) {
        const std::vector<Tensor> x = aux_columns({points[q]}, n);
        const Tensor M = Expr::eval_matrix(exprs, 0, rows, n, x, x[0]);
        test::check(M.ndim() == 2 && M.shape()[0] == rows && M.shape()[1] == n,
                    "eval_matrix: rows x n");
        test::expr::same_values("eval_matrix at point " + std::to_string(q), M.data(),
                                cora::lean::read_scalars(m.at("m")[q]));
    }
}

/// One program against the oracle: the values at random points, of each expression and of the
/// Jacobian.
void aux_compare(const test::expr::Sample &s, oracle::Random &rnd) {
    const auto &[name, p, n, jac, rows, lo, hi, width, square] = s;
    // 1. points in the domain
    std::vector<std::vector<double>> points(3, std::vector<double>(std::size_t(n)));
    for (auto &pt : points) {
        for (double &v : pt) {
            v = rnd.uniform(lo, hi);
        }
    }
    // 2. the request
    Json pts = Json::array(), ids = Json::array();
    for (const auto &pt : points) {
        pts.push(cora::lean::wire_scalars(pt));
    }
    for (const int k : jac) {
        ids.push(k);
    }
    Json request = test::expr::request(s);
    request.set("points", pts);
    if (!jac.empty()) {
        request.set(
            "matrix",
            Json::object().set("exprs", ids).set("first", 0).set("rows", rows).set("cols", n));
    }
    const Json reply = cora::lean::call(request);
    // 3. the values
    test::check(aux_check_values(p, reply, points, n) > 0, name + ": values compared");
    if (!jac.empty()) {
        aux_check_matrix(p, reply, jac, rows, n, points);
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
            return; // the values are compared on lean
        }
        for (const test::expr::Sample &s : test::expr::samples()) {
            aux_compare(s, rnd);
        }
    });
    return test::finish("lean expr points");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
