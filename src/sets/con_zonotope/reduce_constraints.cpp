// reduce_constraints - fewer constraints for a constrained zonotope
//
// Redundant constraints first: the ranges of the factors are rescaled by the constraints (rescale
// "iter"), and a constraint row that alone keeps a factor in [-1, 1] is solved for that factor,
// which changes nothing but rounding. Then, with nr_con, constraints are eliminated until nr_con
// are left: the factor whose bound costs the least Hausdorff error [1] is solved for and its
// bound dropped, which enlarges the set.
//
// Syntax:
//           ConZonotope cZred = cz.reduce_constraints();
//           ConZonotope cZred = cz.reduce_constraints(nr_con);
//
// Inputs:
//           cz - a constrained zonotope, not a batch
//           nr_con - the number of constraints to keep at most, at least 0; optional: only the
//             redundant constraints are removed
//
// Outputs:
//           cZred - a constrained zonotope that contains cz
//
// Guarantee: outer
//
// See also: reduce, rescale, compact
//
// References:
//    [1] J. K. Scott, D. M. Raimondo, G. R. Marseglia, R. D. Braatz. "Constrained zonotopes: a new
//        tool for set-based estimation and fault detection", Automatica 69, 2016, pp. 126-136.

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper
// CORA: contSet/@conZonotope/reduceConstraints.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "sets/con_zonotope/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The set on the host -----------------------------------------------------------------------------

/// The generators (one column per factor, as rows here) and the constraints A x = b (row-major).
struct Parts {
    std::vector<double> c, b;
    std::vector<std::vector<double>> G, A;
};

/// The set as host numbers.
Parts aux_parts(const ConZonotope &cz) {
    const auto n = std::size_t(cz.dim()), m = std::size_t(cz.nr_generators());
    const std::vector<double> G = cz.generators().data(), A = cz.A().data();
    Parts P{cz.c().data(), cz.b().data(), {}, {}};
    for (std::size_t k = 0; k < m; ++k) {
        P.G.emplace_back(G.begin() + std::ptrdiff_t(k * n), G.begin() + std::ptrdiff_t(k * n + n));
    }
    for (std::size_t i = 0; i < P.b.size(); ++i) {
        P.A.emplace_back(A.begin() + std::ptrdiff_t(i * m), A.begin() + std::ptrdiff_t(i * m + m));
    }
    return P;
}

/// The set of the parts, on the backend of `like`.
ConZonotope aux_set(const Parts &P, const Tensor &like) {
    std::vector<double> G, A;
    for (const std::vector<double> &g : P.G) {
        G.insert(G.end(), g.begin(), g.end());
    }
    for (const std::vector<double> &row : P.A) {
        A.insert(A.end(), row.begin(), row.end());
    }
    const auto n = int64_t(P.c.size()), m = int64_t(P.G.size()), p = int64_t(P.b.size());
    return {Tensor::like(like, P.c, {n}), Tensor::like(like, G, {m, n}),
            Tensor::like(like, A, {p, m}), Tensor::like(like, P.b, {p})};
}


// Elimination -------------------------------------------------------------------------------------

/// A constraint row, the factor to solve it for, and by how much the row lets the factor leave
/// [-1, 1] (0: it does not, so the elimination is exact).
struct Pivot {
    std::size_t row = 0, factor = 0;
    double excess = INFINITY;
};

/// The row that keeps factor j closest to [-1, 1] with the other factors in [-1, 1].
Pivot aux_pivot(const Parts &P, std::size_t j) {
    Pivot best{0, j, INFINITY};
    for (std::size_t i = 0; i < P.b.size(); ++i) {
        if (P.A[i][j] == 0) {
            continue;
        }
        double sum = std::fabs(P.b[i]);
        for (std::size_t k = 0; k < P.G.size(); ++k) {
            sum = k == j ? sum : sum + std::fabs(P.A[i][k]);
        }
        const double excess = std::max(0.0, sum / std::fabs(P.A[i][j]) - 1);
        if (excess < best.excess) {
            best = {i, j, excess};
        }
    }
    return best;
}

/// The parts without the factor and the row of the pivot: the factor is solved for in the row.
void aux_eliminate(Parts &P, const Pivot &at) {
    const std::vector<double> row = P.A[at.row], g = P.G[at.factor];
    const double a = row[at.factor], b = P.b[at.row];
    for (std::size_t d = 0; d < P.c.size(); ++d) {
        P.c[d] += g[d] * (b / a);
        for (std::size_t k = 0; k < P.G.size(); ++k) {
            P.G[k][d] -= g[d] * (row[k] / a);
        }
    }
    for (std::size_t l = 0; l < P.b.size(); ++l) {
        const double share = P.A[l][at.factor] / a;
        for (std::size_t k = 0; k < P.G.size(); ++k) {
            P.A[l][k] -= share * row[k];
        }
        P.b[l] -= share * b;
    }
    const auto j = std::ptrdiff_t(at.factor), i = std::ptrdiff_t(at.row);
    P.G.erase(P.G.begin() + j);
    for (std::vector<double> &other : P.A) {
        other.erase(other.begin() + j);
    }
    P.A.erase(P.A.begin() + i);
    P.b.erase(P.b.begin() + i);
}

/// The set with rows that change nothing removed, its factor ranges tightened before each.
ConZonotope aux_without_redundant(ConZonotope cz) {
    while (cz.b().numel() > 0) {
        cz = cz.rescale("iter");
        Parts P = aux_parts(cz);
        Pivot at;
        for (std::size_t j = 0; j < P.G.size() && at.excess > 0; ++j) {
            at = aux_pivot(P, j);
        }
        if (at.excess > 0) {
            break;
        }
        aux_eliminate(P, at);
        cz = aux_set(P, cz.c());
    }
    return cz;
}

/// The Hausdorff error of dropping the bound of every factor [1]: |G x|^2 + |x|^2 for the change x
/// of least size that moves the factor by its excess.
std::vector<double> aux_errors(const ConZonotope &cz, const std::vector<Pivot> &pivots) {
    const Tensor &G = cz.generators(), &A = cz.A();
    const int64_t m = G.size(0), p = A.size(0);
    const Tensor top = G.matmul(G.matrix_transpose()) + G.eye_like(m);
    const Tensor Q = Tensor::concat({Tensor::concat({top, A.matrix_transpose()}, -1),
                                     Tensor::concat({A, A.zeros_like({p, p})}, -1)},
                                    -2);
    const std::vector<double> W = Q.lstsq(Q.eye_like(m + p)).data();
    const std::vector<double> gen = G.data();
    const auto n = std::size_t(cz.dim()), h = std::size_t(m), size = std::size_t(m + p);
    std::vector<double> errors(h, INFINITY);
    // factor by factor: the column of the inverse gives the change of least size
    for (std::size_t j = 0; j < h; ++j) {
        const double scale = pivots[j].excess / W[j * size + j];
        double sum = 0;
        std::vector<double> moved(n, 0.0);
        for (std::size_t k = 0; k < h; ++k) {
            const double x = W[k * size + j] * scale;
            sum += x * x;
            for (std::size_t d = 0; d < n; ++d) {
                moved[d] += gen[k * n + d] * x;
            }
        }
        for (const double v : moved) {
            sum += v * v;
        }
        errors[j] = std::isfinite(sum) ? sum : INFINITY;
    }
    return errors;
}

/// The set with one row less, of the least error; none if no factor can be solved for.
std::optional<ConZonotope> aux_drop_one(const ConZonotope &cz) {
    const ConZonotope scaled = cz.rescale("iter");
    Parts P = aux_parts(scaled);
    std::vector<Pivot> pivots;
    pivots.reserve(P.G.size());
    for (std::size_t j = 0; j < P.G.size(); ++j) {
        pivots.push_back(aux_pivot(P, j));
    }
    const std::vector<double> errors = aux_errors(scaled, pivots);
    std::optional<std::size_t> best;
    for (std::size_t j = 0; j < P.G.size(); ++j) {
        if (std::isfinite(pivots[j].excess) && (!best || errors[j] < errors[*best])) {
            best = j;
        }
    }
    if (!best) {
        return std::nullopt;
    }
    aux_eliminate(P, pivots[*best]);
    return aux_set(P, cz.c());
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ConZonotope::reduce_constraints are wrong.
void aux_check_inputs(const ConZonotope &cz, const std::optional<int64_t> &nr_con) {
    if (cz.c().ndim() != 1) {
        CORA_FAIL(Error::not_supported, std::string("a single constrained zonotope, not a batch"));
    }
    if (nr_con && *nr_con < 0) {
        CORA_FAIL(Error::wrong_value, "nr_con must be at least 0, got " + std::to_string(*nr_con));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

ConZonotope ConZonotope::reduce_constraints(std::optional<int64_t> nr_con) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, nr_con);
    }

    // 1. without zero rows and generators, then without the redundant constraints
    ConZonotope cz = aux_without_redundant(priv_compact(*this));
    // 2. down to nr_con constraints
    while (nr_con && cz.b().numel() > *nr_con) {
        const std::optional<ConZonotope> smaller = aux_drop_one(cz);
        if (!smaller) {
            break;
        }
        cz = priv_compact(*smaller);
    }
    // 3. without the zeros that the eliminations left
    return priv_compact(cz);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
