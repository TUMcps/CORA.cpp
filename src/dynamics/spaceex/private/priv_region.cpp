// priv_region - the set that the conditions of an invariant, a guard or a forbidden region describe
//
// Affine conditions give a polytope, others a level set. Strict inequalities are closed. Two
// opposite inequalities a <= 0 and -a <= 0 are the equality a == 0 (CORA: up to 1e-12 for a
// polytope, never for a level set), and a repeated row is kept once. A condition that holds for no
// point makes the set empty.
//
// Syntax:
//           region = priv_region(conditions, index, n);
//
// Inputs:
//           conditions - the conditions f <= 0, f < 0 or f == 0 on the global variables
//           index - the dimension of each global variable
//           n - the dimension of the set
//
// Outputs:
//           region - the set, all of the space without conditions
//
// See also: priv_formalize, priv_apply_config

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Johann Schoepfer
// CORA: converter/spaceex2cora/phase1/step5/eq2set.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/region.h"
#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/polytope/polytope.h"
#include "dynamics/spaceex/private/priv.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

using cora::sets::CompOp;
using cora::sets::LevelSet;
using cora::sets::Polytope;
using cora::tensor::Expr;
using cora::tensor::ExprOp;
using cora::tensor::ExprView;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Polytopes ---------------------------------------------------------------------------------------

/// The row a x <= b, or a x == b.
struct Row {
    std::vector<double> a;
    double b;
    bool equality;

    bool operator==(const Row &other) const = default;
};

/// Whether the two rows are a x <= b and -a x <= -b.
bool aux_opposite(const Row &p, const Row &q) {
    if (p.equality || q.equality || p.b != -q.b) {
        return false;
    }
    return std::equal(p.a.begin(), p.a.end(), q.a.begin(),
                      [](double x, double y) { return x == -y; });
}

/// Adds a row: not twice, and as an equality if its opposite is there.
void aux_add_row(std::vector<Row> &rows, Row row) {
    for (Row &r : rows) {
        if (aux_opposite(r, row)) {
            r.equality = true;
            return;
        }
        const Row equality{row.a, row.b, true};
        if (r == row || r == equality) {
            return;
        }
    }
    rows.push_back(std::move(row));
}

/// The matrix of the rows of one kind and their right-hand sides.
CORA_FROM_NUMBERS std::pair<Tensor, Tensor> aux_matrix(const std::vector<Row> &rows, bool equality,
                                                       int64_t n) {
    std::vector<double> A, b;
    for (const Row &r : rows) {
        if (r.equality == equality) {
            A.insert(A.end(), r.a.begin(), r.a.end());
            b.push_back(r.b);
        }
    }
    const auto m = int64_t(b.size());
    return {Tensor::from_data(A, {m, n}), Tensor::from_data(b, {m})};
}

/// The polytope of affine conditions; none if one is not affine.
std::optional<Polytope> aux_polytope(const std::vector<Condition> &conditions,
                                     const std::vector<int> &index, int64_t n) {
    std::vector<Row> rows;
    bool empty = false;
    for (const Condition &c : conditions) {
        const std::optional<Affine> f = priv_affine(c.f);
        if (!f) {
            return std::nullopt;
        }
        // a condition without variables holds everywhere or nowhere
        if (f->a.empty()) {
            empty = empty || (c.equality ? f->c != 0.0 : f->c > 0.0);
            continue;
        }
        Row row{std::vector<double>(std::size_t(n), 0.0), f->c == 0.0 ? 0.0 : -f->c, c.equality};
        for (const auto &[v, a] : f->a) {
            row.a[std::size_t(index[std::size_t(v)])] = a;
        }
        aux_add_row(rows, std::move(row));
    }
    if (empty) {
        return Polytope::empty(n);
    }
    auto [A, b] = aux_matrix(rows, false, n);
    auto [Ae, be] = aux_matrix(rows, true, n);
    return Polytope(std::move(A), std::move(b), std::move(Ae), std::move(be));
}


// Level sets --------------------------------------------------------------------------------------

/// The level set of the conditions.
LevelSet aux_level_set(const std::vector<Condition> &conditions, const std::vector<int> &index,
                       int64_t n) {
    // the dimensions of the variables in place of the variables
    std::vector<Expr> values;
    values.reserve(index.size());
    for (const int i : index) {
        values.push_back(Expr::var(std::max(i, 0)));
    }
    std::vector<Expr> f;
    std::vector<CompOp> ops;
    for (const Condition &c : conditions) {
        const Expr local = tensor::substitute(c.f, values);
        const auto opposite = std::find_if(f.begin(), f.end(), [&](const Expr &g) {
            return !c.equality && priv_opposite(g, local);
        });
        if (opposite != f.end()) {
            ops[std::size_t(opposite - f.begin())] = CompOp::eq;
            continue;
        }
        // a repeated constraint once, an equality before its inequality
        const auto repeated =
            std::find_if(f.begin(), f.end(), [&](const Expr &g) { return priv_same(g, local); });
        if (repeated != f.end()) {
            CompOp &op = ops[std::size_t(repeated - f.begin())];
            op = c.equality ? CompOp::eq : op;
            continue;
        }
        f.push_back(local);
        ops.push_back(c.equality ? CompOp::eq : CompOp::le);
    }
    return LevelSet(std::move(f), n, std::move(ops));
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool priv_opposite(const Expr &f, const Expr &g) {
    // 1. both are differences, of the same terms the other way round
    const ExprView p = f.view(), q = g.view();
    return p.op == ExprOp::sub && q.op == ExprOp::sub && priv_same(p.a, q.b) && priv_same(p.b, q.a);
}

Region priv_region(const std::vector<Condition> &conditions, const std::vector<int> &index,
                   int64_t n) {
    // 1. a polytope if every condition is affine
    if (std::optional<Polytope> P = aux_polytope(conditions, index, n)) {
        return std::move(*P);
    }
    // 2. else a level set
    return aux_level_set(conditions, index, n);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
