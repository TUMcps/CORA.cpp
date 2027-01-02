// priv_union_tedrake - the union of zonotopes as a zonotope, by the Sadraddini-Tedrake conditions
//
// The generators of the enclosure, of unit length, are Y. Every set <x, X> lies in <Y c, Y diag(r)>
// if there are Gamma and y with Y Gamma = X, Y y = x and |y - c| + |Gamma| 1 <= r, since a point of
// the set is then Y (y + Gamma b) with each factor within c +- r [1]. One linear program in c, r
// and every Gamma and y finds the least sum of r.
//
// Syntax:
//           Zonotope Zu = priv_union_tedrake(enclosure, sets);
//
// Inputs:
//           enclosure - a zonotope that contains every set of the union (the iterative union)
//           sets - the sets of the union
//
// Outputs:
//           Zu - the generators of the enclosure, unit length, scaled, with the center moved (the
//             enclosure itself where the program has no solution)
//
// See also: Zonotope::unite, priv_union_linprog
//
// References:
//    [1] S. Sadraddini, R. Tedrake. "Linear encodings for polytope containment problems", CDC
//        2019.

// Authors:       Claude Sonnet 5.6
// Written:       01-January-2027
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@zonotope/or.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/linprog.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/zonotope/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A sparse row of the program: pairs of variable and coefficient.
using Row = std::vector<std::pair<int, double>>;

/// Appends the row to the dense matrix of m variables.
void aux_append(std::vector<double> &M, std::vector<double> &rhs, const Row &row, double value,
                int m) {
    const std::size_t at = M.size();
    M.resize(at + std::size_t(m), 0.0);
    for (const auto &[j, v] : row) {
        M[at + std::size_t(j)] += v;
    }
    rhs.push_back(value);
}

/// The program of the sets in the frame Y (n x ny, unit columns, row-major): the variables are c,
/// r, and per set Gamma (ny x q), y (ny), |Gamma| (ny x q) and |y - c| (ny).
LinProg aux_program(const std::vector<double> &Y, int n, int ny,
                    const std::vector<Zonotope> &sets) {
    LinProg lp;
    lp.n = 2 * ny;
    for (const Zonotope &Z : sets) {
        lp.n += 2 * ny * (int(Z.generators().shape()[0]) + 1);
    }
    lp.f.assign(std::size_t(lp.n), 0.0);
    std::fill(lp.f.begin() + ny, lp.f.begin() + 2 * ny, 1.0);
    int base = 2 * ny;
    for (const Zonotope &Z : sets) {
        const int q = int(Z.generators().shape()[0]);
        const std::vector<double> x = Z.center().data(), X = Z.generators().data();
        // column j of [Gamma, y] and of its absolute value
        const auto gamma = [&](int k, int j) { return base + k * (q + 1) + j; };
        const auto bound = [&](int k, int j) { return base + ny * (q + 1) + k * (q + 1) + j; };
        for (int j = 0; j <= q; ++j) {
            for (int i = 0; i < n; ++i) {
                Row row;
                for (int k = 0; k < ny; ++k) {
                    row.emplace_back(gamma(k, j),
                                     Y[(std::size_t(i) * std::size_t(ny)) + std::size_t(k)]);
                }
                // the generators are rows (q, n)
                aux_append(lp.Aeq, lp.beq, row,
                           j < q ? X[(std::size_t(j) * std::size_t(n)) + std::size_t(i)]
                                 : x[std::size_t(i)],
                           lp.n);
            }
        }
        for (int k = 0; k < ny; ++k) {
            Row sum{{ny + k, -1.0}};
            for (int j = 0; j <= q; ++j) {
                // |Gamma| and |y - c| by two rows each
                for (const double sign : {1.0, -1.0}) {
                    Row row{{gamma(k, j), sign}, {bound(k, j), -1.0}};
                    if (j == q) {
                        row.emplace_back(k, -sign);
                    }
                    aux_append(lp.Aineq, lp.bineq, row, 0.0, lp.n);
                }
                sum.emplace_back(bound(k, j), 1.0);
            }
            aux_append(lp.Aineq, lp.bineq, sum, 0.0, lp.n);
        }
        base += 2 * ny * (q + 1);
    }
    return lp;
}

/// The enclosure scaled by the containment conditions of every set.
Zonotope aux_union(const Zonotope &iterative, const std::vector<Zonotope> &sets) {
    // 1. the nonzero generators of the enclosure, of unit length, as columns
    const Zonotope enclosure = iterative.compact("zeros", 0.0);
    const Tensor G0 = enclosure.generators().matrix_transpose();
    const Tensor length = G0.square().sum(-2, true).sqrt();
    const std::vector<double> lengths = length.data();
    if (lengths.empty() || !std::ranges::all_of(lengths, [](double v) {
            return v > 0 && v < std::numeric_limits<double>::infinity();
        })) {
        return iterative;
    }
    const Tensor Y = G0.divide(length);
    const int n = int(Y.shape()[0]), ny = int(Y.shape()[1]);
    // 2. the program
    const LinProgResult result = linprog(aux_program(Y.data(), n, ny, sets));
    if (result.status != LinProgResult::Status::optimal) {
        return iterative;
    }
    // 3. <Y c, Y diag(r)>
    std::vector<double> c(result.x.begin(), result.x.begin() + ny),
        r(result.x.begin() + ny, result.x.begin() + 2 * ny);
    for (double &v : r) {
        v = std::max(v, 0.0);
    }
    const Tensor &like = iterative.center();
    const Tensor center = Y.matmul(Tensor::like(like, c, {ny, 1})).squeeze(-1);
    const Tensor G = Y.multiply(Tensor::like(like, r, {1, ny}));
    return Zonotope(center, G.matrix_transpose());
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zonotope priv_union_tedrake(const Zonotope &iterative, const std::vector<Zonotope> &sets) {
    // 1. the enclosure scaled by the containment conditions of every set
    return aux_union(iterative, sets);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
