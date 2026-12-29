// spaceex_oracle_testing - what the certificate tests of the SpaceEx converter share

// Authors:       Claude Sonnet 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"
#include "cora/global/json.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/spaceex/private/priv.h"
#include "expr_program.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace test::spaceex {

using cora::Json;
using cora::tensor::Expr;
using cora::tensor::ExprOp;
using cora::tensor::ExprView;
using test::expr::Program;

/// The steps of the program that build the tree of e, as it is.
inline int step(Program &p, const Expr &e) {
    const ExprView v = e.view();
    switch (v.op) {
    case ExprOp::constant:
        return p.c(v.value);
    case ExprOp::var:
        return p.var(v.index);
    case ExprOp::add:
        return p.plus(step(p, v.a), step(p, v.b));
    case ExprOp::sub:
        return p.minus(step(p, v.a), step(p, v.b));
    case ExprOp::mul:
        return p.times(step(p, v.a), step(p, v.b));
    case ExprOp::div:
        return p.rdivide(step(p, v.a), step(p, v.b));
    case ExprOp::neg:
        return p.neg(step(p, v.a));
    case ExprOp::pow:
        return p.pow(step(p, v.a), v.index);
    case ExprOp::rpow:
        return p.rpow(step(p, v.a), v.value);
    default:
        return p.fn(v.op, step(p, v.a));
    }
}

/// The steps of several expressions.
inline Json steps(Program &p, const std::vector<Expr> &es) {
    Json out = Json::array();
    for (const Expr &e : es) {
        out.push(step(p, e));
    }
    return out;
}

/// A request of the op with the program.
inline Json request(const std::string &op, const Program &p) {
    Json out = Json::object();
    out.set("op", op).set("dtype", cora::lean::dtype()).set("program", p.steps);
    return out;
}

/// A list of integers.
inline Json integers(const std::vector<int> &values) {
    Json out = Json::array();
    for (const int v : values) {
        out.push(v);
    }
    return out;
}

/// Whether the numbers of the tensor are those of the reply, a vector or a matrix, bit for bit.
inline bool equal(const cora::Tensor &mine, const Json &reply) {
    const std::vector<double> data = mine.data();
    std::vector<std::string> theirs;
    for (const Json &row : reply.items) {
        if (row.kind == Json::Kind::array) {
            for (const Json &x : row.items) {
                theirs.push_back(x.text);
            }
        } else {
            theirs.push_back(row.text);
        }
    }
    if (data.size() != theirs.size()) {
        return false;
    }
    for (std::size_t i = 0; i < data.size(); ++i) {
        if (cora::lean::Tensor::encode(data[i]) != theirs[i]) {
            return false;
        }
    }
    return true;
}

/// The name of a comparison, as the oracle's.
inline const char *compare_name(cora::dynamics::Compare compare) {
    using cora::dynamics::Compare;
    switch (compare) {
    case Compare::le:
        return "le";
    case Compare::lt:
        return "lt";
    case Compare::ge:
        return "ge";
    case Compare::gt:
        return "gt";
    case Compare::eq:
        return "eq";
    case Compare::always:
        return "always";
    default:
        return "never";
    }
}

/// The relations of a formula as the oracle takes them.
inline Json relations(Program &p, const cora::dynamics::Conjunction &conjunction) {
    Json out = Json::array();
    for (const cora::dynamics::Relation &r : conjunction) {
        const int lhs = step(p, r.lhs.value), rhs = step(p, r.rhs.value);
        out.push(Json::object()
                     .set("cmp", compare_name(r.compare))
                     .set("lhs", lhs)
                     .set("rhs", rhs));
    }
    return out;
}

/// The text of a formula at a place of no file.
inline cora::Text text(const std::string &formula) { return {formula, {}}; }

/// The conjunction of a formula over the names, in the order of their indices.
inline cora::dynamics::Conjunction parse(const std::string &formula,
                                         const std::vector<std::string> &names) {
    const cora::dynamics::Lookup lookup = [&](const std::string &name, const cora::Place &) {
        for (std::size_t i = 0; i < names.size(); ++i) {
            if (names[i] == name) {
                return Expr::var(int(i));
            }
        }
        test::check(false, "unknown name " + name);
        return Expr(0.0);
    };
    return cora::dynamics::priv_parse_formula(text(formula), lookup).front();
}

} // namespace test::spaceex

// ---------------------------------------  END OF CODE  ---------------------------------------- //
