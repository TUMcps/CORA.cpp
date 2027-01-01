// reduce_sadraddini - order reduction by linear programs, after Sadraddini and Tedrake
//
// The template is the reduction by principal axes; its generators are scaled so that it holds the
// set, which a matrix T with G = G_red T and rows of 1-norm at most 1 witnesses. Ten linear
// programs then move the template [1, Proposition 6]: G = G_red T, linearized about the last G_red
// and T, while delta, how far G_red is from G T_1 with ||T_1||_inf <= 1, is minimized and each
// entry moves at most a tenth of the largest generator. A last program scales the generators so
// that the set is held again, up to the accuracy of the program. A step that fails is not taken.
//
// Syntax:
//           Zred = Z.reduce_sadraddini();
//           Zred = Z.reduce_sadraddini(order);
//
// Inputs:
//           Z - a zonotope of dimension n, not a batch
//           order - the largest number of generators per dimension, at least 1; optional, default 1
//
// Outputs:
//           Zred - a zonotope that contains Z; Z itself if it has few enough generators
//
// Guarantee: outer
//
// See also: reduce, reduce_pca, reduce_scale
//
// References:
//    [1] S. Sadraddini, R. Tedrake. "Linear encodings for polytope containment problems", CDC
//        2019.

// Authors:       Claude Sonnet 5.6
// Written:       01-January-2027
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/private/priv_reduceSadraddini.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/zonotope/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Programs ----------------------------------------------------------------------------------------

/// The number of linearized programs, and how far an entry moves in one of them.
constexpr int kSteps = 10;
constexpr double kMove = 0.1;

/// A template (n x r) and the witness T (r x m) with G = template * T, both row-major.
struct Template {
    std::vector<double> G, T;
};

/// Raises if the inputs of Zonotope::reduce_sadraddini are wrong.
void aux_check_inputs(const Tensor &c, const Tensor &G, int order) {
    if (!(order >= 1)) {
        CORA_FAIL(Error::wrong_value,
                  "the zonotope order must be at least 1, got " + std::to_string(order));
    }
    if (!(c.ndim() == 1 && G.ndim() == 2)) {
        CORA_FAIL(Error::not_supported, std::string("not for a batch of zonotopes"));
    }
}

/// Appends the row of the entries (column, value) and its bound.
void aux_row(std::vector<double> &rows, std::vector<double> &bounds, int64_t n,
             const std::vector<std::pair<int64_t, double>> &entries, double bound) {
    const std::size_t start = rows.size();
    rows.resize(start + std::size_t(n), 0.0);
    for (const auto &[column, value] : entries) {
        rows[start + std::size_t(column)] += value;
    }
    bounds.push_back(bound);
}

/// |x_first+j| <= x_at+j, and the rows of the r x m block: sum_j x_at+j <= bound, or
/// <= the variable `bound_column` if that is not negative.
void aux_norm_rows(LinProg &lp, int64_t first, int64_t at, int64_t rows, int64_t cols,
                   int64_t bound_column, double bound) {
    for (int64_t i = 0; i < rows; ++i) {
        std::vector<std::pair<int64_t, double>> sum;
        for (int64_t j = 0; j < cols; ++j) {
            const int64_t x = first + i * cols + j, a = at + i * cols + j;
            aux_row(lp.Aineq, lp.bineq, lp.n, {{x, 1.0}, {a, -1.0}}, 0.0);
            aux_row(lp.Aineq, lp.bineq, lp.n, {{x, -1.0}, {a, -1.0}}, 0.0);
            sum.emplace_back(a, 1.0);
        }
        if (bound_column >= 0) {
            sum.emplace_back(bound_column, -1.0);
        }
        aux_row(lp.Aineq, lp.bineq, lp.n, sum, bound);
    }
}

/// The solution, or none where the program has no optimum.
std::optional<std::vector<double>> aux_solve(const LinProg &lp) {
    const LinProgResult r = linprog(linprog_scale_rows(lp), false);
    if (r.status != LinProgResult::Status::optimal) {
        return std::nullopt;
    }
    return r.x;
}


// Steps -------------------------------------------------------------------------------------------

/// The template V (n x r) with its generators scaled to hold G (n x m): the program in (s, T, |T|),
/// min sum ||v_i|| s_i, G = V T, sum_j |T_ij| <= s_i.
std::optional<Template> aux_scaled(const std::vector<double> &G, const std::vector<double> &V,
                                   int64_t n, int64_t r, int64_t m) {
    LinProg lp;
    lp.n = int(r + 2 * r * m);
    lp.f.assign(std::size_t(lp.n), 0.0);
    for (int64_t i = 0; i < r; ++i) {
        double square = 0;
        for (int64_t k = 0; k < n; ++k) {
            square += V[std::size_t(k * r + i)] * V[std::size_t(k * r + i)];
        }
        lp.f[std::size_t(i)] = std::sqrt(square);
    }
    for (int64_t k = 0; k < n; ++k) {
        for (int64_t j = 0; j < m; ++j) {
            std::vector<std::pair<int64_t, double>> row;
            row.reserve(std::size_t(r));
            for (int64_t i = 0; i < r; ++i) {
                row.emplace_back(r + i * m + j, V[std::size_t(k * r + i)]);
            }
            aux_row(lp.Aeq, lp.beq, lp.n, row, G[std::size_t(k * m + j)]);
        }
    }
    // s >= 0 and sum_j |T_ij| <= s_i
    for (int64_t i = 0; i < r; ++i) {
        aux_row(lp.Aineq, lp.bineq, lp.n, {{i, -1.0}}, 0.0);
        std::vector<std::pair<int64_t, double>> sum{{i, -1.0}};
        for (int64_t j = 0; j < m; ++j) {
            const int64_t x = r + i * m + j, a = r + r * m + i * m + j;
            aux_row(lp.Aineq, lp.bineq, lp.n, {{x, 1.0}, {a, -1.0}}, 0.0);
            aux_row(lp.Aineq, lp.bineq, lp.n, {{x, -1.0}, {a, -1.0}}, 0.0);
            sum.emplace_back(a, 1.0);
        }
        aux_row(lp.Aineq, lp.bineq, lp.n, sum, 0.0);
    }
    const std::optional<std::vector<double>> x = aux_solve(lp);
    if (!x) {
        return std::nullopt;
    }
    Template out{V, std::vector<double>(std::size_t(r * m), 0.0)};
    for (int64_t i = 0; i < r; ++i) {
        const double s = std::max((*x)[std::size_t(i)], 0.0);
        for (int64_t k = 0; k < n; ++k) {
            out.G[std::size_t(k * r + i)] *= s;
        }
        // a generator that holds nothing has no row in T
        for (int64_t j = 0; j < m && s > 0; ++j) {
            out.T[std::size_t(i * m + j)] = (*x)[std::size_t(r + i * m + j)] / s;
        }
    }
    return out;
}

/// One linearized program about the template: variables (delta, V, T0, T1, D, and their absolute
/// values). None without a solution.
std::optional<Template> aux_step(const std::vector<double> &G, const Template &at, int64_t n,
                                 int64_t r, int64_t m) {
    const int64_t V = 1, T0 = V + n * r, T1 = T0 + r * m, D = T1 + m * r, A0 = D + n * r,
                  A1 = A0 + r * m, AD = A1 + m * r;
    LinProg lp;
    lp.n = int(AD + n * r);
    lp.f.assign(std::size_t(lp.n), 0.0);
    lp.f[0] = 1.0;
    // G + V_old T_old = V T_old + V_old T0
    for (int64_t k = 0; k < n; ++k) {
        for (int64_t j = 0; j < m; ++j) {
            std::vector<std::pair<int64_t, double>> row;
            double value = G[std::size_t(k * m + j)];
            for (int64_t i = 0; i < r; ++i) {
                row.emplace_back(V + k * r + i, at.T[std::size_t(i * m + j)]);
                row.emplace_back(T0 + i * m + j, at.G[std::size_t(k * r + i)]);
                value += at.G[std::size_t(k * r + i)] * at.T[std::size_t(i * m + j)];
            }
            aux_row(lp.Aeq, lp.beq, lp.n, row, value);
        }
    }
    // V = G T1 + D, T1 (m x r)
    for (int64_t k = 0; k < n; ++k) {
        for (int64_t i = 0; i < r; ++i) {
            std::vector<std::pair<int64_t, double>> row{{V + k * r + i, -1.0},
                                                        {D + k * r + i, 1.0}};
            for (int64_t j = 0; j < m; ++j) {
                row.emplace_back(T1 + j * r + i, G[std::size_t(k * m + j)]);
            }
            aux_row(lp.Aeq, lp.beq, lp.n, row, 0.0);
        }
    }
    // ||T0||_inf <= 1, ||T1||_inf <= 1, ||D||_inf <= delta, delta >= 0
    aux_norm_rows(lp, T0, A0, r, m, -1, 1.0);
    aux_norm_rows(lp, T1, A1, m, r, -1, 1.0);
    aux_norm_rows(lp, D, AD, n, r, 0, 0.0);
    aux_row(lp.Aineq, lp.bineq, lp.n, {{0, -1.0}}, 0.0);
    // |V - V_old| <= the move
    for (int64_t e = 0; e < n * r; ++e) {
        aux_row(lp.Aineq, lp.bineq, lp.n, {{V + e, 1.0}}, at.G[std::size_t(e)] + kMove);
        aux_row(lp.Aineq, lp.bineq, lp.n, {{V + e, -1.0}}, kMove - at.G[std::size_t(e)]);
    }
    const std::optional<std::vector<double>> x = aux_solve(lp);
    if (!x) {
        return std::nullopt;
    }
    return Template{{x->begin() + std::ptrdiff_t(V), x->begin() + std::ptrdiff_t(T0)},
                    {x->begin() + std::ptrdiff_t(T0), x->begin() + std::ptrdiff_t(T1)}};
}

/// The generators (n x r) around G (n x m) from the template of principal axes V.
std::vector<double> aux_improved(const std::vector<double> &G, const std::vector<double> &V,
                                 int64_t n, int64_t r, int64_t m) {
    const std::optional<Template> first = aux_scaled(G, V, n, r, m);
    if (!first) {
        CORA_FAIL(Error::solver_issue, "the template does not scale around the set");
    }
    Template at = *first;
    for (int step = 0; step < kSteps; ++step) {
        const std::optional<Template> next = aux_step(G, at, n, r, m);
        if (!next) {
            break;
        }
        at = *next;
    }
    // the moved template scaled around the set again; the first one where that fails
    const std::optional<Template> last = aux_scaled(G, at.G, n, r, m);
    return last ? last->G : first->G;
}

/// The generators (rows) of the moved template around G, from the template V of the principal axes:
/// the programs run in generators of the size one.
Tensor aux_moved(const Tensor &G, const Tensor &V) {
    const double size = G.detach().abs().max().item();
    const int64_t n = G.size(-1), m = G.size(-2), r = V.size(-2);
    const std::vector<double> columns = (G.matrix_transpose() / size).data();
    const std::vector<double> axes = (V.matrix_transpose() / size).data();
    const std::vector<double> out = aux_improved(columns, axes, n, r, m);
    return Tensor::like(G, out, {n, r}).matrix_transpose() * size;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zonotope Zonotope::reduce_sadraddini(int order) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(c_, G_, order);
    }

    // 1. the reduction by principal axes
    const Zonotope pca = reduce_pca(order);
    // 2. with few generators it keeps them all: the set itself
    if (pca.nr_generators() >= priv_nonzero_generators(G_).size(0)) {
        return *this;
    }
    // 3. the moved template, scaled around the set, as rows
    return priv_untied({c_, aux_moved(G_, pca.generators())}, has_ids());
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
