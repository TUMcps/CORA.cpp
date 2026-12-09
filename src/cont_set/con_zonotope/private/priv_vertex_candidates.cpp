// priv_vertex_candidates - points of a constrained zonotope that contain its vertices
//
// x has |x|_inf <= 1 and A x = b, the fixed factors at +-1; each point appears once and K = 0 for
// an empty set. A vertex of the set is among them, and a convex set contains the set if it
// contains them; they are not all vertices. Error::not_supported beyond
// numerics::kVertexCandidates bases (listing the vertices of the polytope of the factors would be
// the alternative).
//
// Syntax:
//           Tensor V = priv_vertex_candidates(cz);
//
// Inputs:
//           cz - a single constrained zonotope
//
// Outputs:
//           V - the images c + G x (n, K) of the factor vectors x that fix all but rank(A) factors
//
// See also: priv_blocks, ConZonotope::isequal
//
// References:
//    [1] J. K. Scott, D. M. Raimondo, G. R. Marseglia, R. D. Braatz. "Constrained zonotopes: a new
//        tool for set-based estimation and fault detection", Automatica 69, 2016, pp. 126-136.
//    [2] C. Lara, J. J. Flores, F. Calderon. "On the hyperbox - hyperplane intersection problem",
//        INFOCOMP Journal of Computer Science, 2009.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conZonotope/private/priv_potVertices.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/con_zonotope/private/priv.h"
#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <set>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Elimination -------------------------------------------------------------------------------------

/// The reduced row echelon form of A x = b: the independent rows (rank x m, row-major) with their
/// right-hand sides, whether the zero rows are consistent.
struct Echelon {
    int64_t rank = 0;
    std::vector<double> R, d;
    bool consistent = true;
};

/// Gauss-Jordan elimination of [A b] with the largest pivot of a column; entries up to
/// kSimplexPivot of the largest entry of A count as zero.
Echelon aux_echelon(const HostConZonotope &H) {
    const int64_t p = H.p, m = H.m, width = m + 1;
    std::vector<double> M(std::size_t(p * width));
    double scale = 0.0;
    for (int64_t i = 0; i < p; ++i) {
        for (int64_t j = 0; j < m; ++j) {
            M[i * width + j] = H.A()[i * m + j];
            scale = std::max(scale, std::abs(H.A()[i * m + j]));
        }
        M[i * width + m] = H.b()[i];
    }
    const double tol = numerics::kSimplexPivot * std::max(scale, 1.0);
    // a pivot is the largest entry of the column among the rows not yet used
    int64_t rank = 0;
    for (int64_t j = 0; j < m && rank < p; ++j) {
        int64_t best = rank;
        for (int64_t i = rank; i < p; ++i) {
            if (std::abs(M[i * width + j]) > std::abs(M[best * width + j])) {
                best = i;
            }
        }
        if (std::abs(M[best * width + j]) <= tol) {
            continue;
        }
        for (int64_t k = 0; k < width; ++k) {
            std::swap(M[rank * width + k], M[best * width + k]);
        }
        const double pivot = M[rank * width + j];
        for (int64_t k = 0; k < width; ++k) {
            M[rank * width + k] /= pivot;
        }
        for (int64_t i = 0; i < p; ++i) {
            if (i == rank) {
                continue;
            }
            const double factor = M[i * width + j];
            for (int64_t k = 0; k < width; ++k) {
                M[i * width + k] -= factor * M[rank * width + k];
            }
        }
        ++rank;
    }
    // keep the independent rows; the others are 0 = d and decide consistency
    Echelon e;
    e.rank = rank;
    for (int64_t i = 0; i < rank; ++i) {
        e.R.insert(e.R.end(), M.begin() + i * width, M.begin() + i * width + m);
        e.d.push_back(M[i * width + m]);
    }
    for (int64_t i = rank; i < p; ++i) {
        e.consistent = e.consistent && std::abs(M[i * width + m]) <= numerics::kSimplexFeasible;
    }
    return e;
}


// Bases -------------------------------------------------------------------------------------------

/// The LU factors (partial pivoting) of the r x r matrix B; false if it is singular.
bool aux_lu(std::vector<double> &B, std::vector<int64_t> &perm, int64_t r) {
    perm.resize(static_cast<std::size_t>(r));
    for (int64_t i = 0; i < r; ++i) {
        perm[i] = i;
    }
    for (int64_t k = 0; k < r; ++k) {
        int64_t best = k;
        for (int64_t i = k; i < r; ++i) {
            if (std::abs(B[i * r + k]) > std::abs(B[best * r + k])) {
                best = i;
            }
        }
        if (std::abs(B[best * r + k]) <= numerics::kSimplexPivot) {
            return false;
        }
        if (best != k) {
            for (int64_t j = 0; j < r; ++j) {
                std::swap(B[k * r + j], B[best * r + j]);
            }
            std::swap(perm[k], perm[best]);
        }
        for (int64_t i = k + 1; i < r; ++i) {
            B[i * r + k] /= B[k * r + k];
            for (int64_t j = k + 1; j < r; ++j) {
                B[i * r + j] -= B[i * r + k] * B[k * r + j];
            }
        }
    }
    return true;
}

/// The solution of B x = rhs from the factors of aux_lu.
std::vector<double> aux_lu_solve(const std::vector<double> &B, const std::vector<int64_t> &perm,
                                 const std::vector<double> &rhs, int64_t r) {
    std::vector<double> x(static_cast<std::size_t>(r));
    for (int64_t i = 0; i < r; ++i) {
        x[i] = rhs[perm[i]];
        for (int64_t j = 0; j < i; ++j) {
            x[i] -= B[i * r + j] * x[j];
        }
    }
    for (int64_t i = r - 1; i >= 0; --i) {
        for (int64_t j = i + 1; j < r; ++j) {
            x[i] -= B[i * r + j] * x[j];
        }
        x[i] /= B[i * r + i];
    }
    return x;
}

/// The number of bases and sign vectors: C(m, r) 2^(m - r).
double aux_count(int64_t m, int64_t r) {
    double count = std::ldexp(1.0, int(m - r));
    for (int64_t i = 1; i <= r; ++i) {
        count = count * double(m - r + i) / double(i);
    }
    return count;
}


// Candidates --------------------------------------------------------------------------------------

/// The r x r matrix of the columns `basic` of the rows R (r x m, row-major) of the echelon form.
std::vector<double> aux_basis_matrix(const Echelon &e, const std::vector<int64_t> &basic,
                                     int64_t m) {
    const int64_t r = e.rank;
    std::vector<double> B(std::size_t(r * r));
    for (int64_t i = 0; i < r; ++i) {
        for (int64_t k = 0; k < r; ++k) {
            B[i * r + k] = e.R[i * m + basic[k]];
        }
    }
    return B;
}

/// The factors of {0, ..., m-1} that are not in the sorted `basic`.
std::vector<int64_t> aux_others(const std::vector<int64_t> &basic, int64_t m) {
    std::vector<int64_t> others;
    for (int64_t j = 0; j < m; ++j) {
        if (!std::binary_search(basic.begin(), basic.end(), j)) {
            others.push_back(j);
        }
    }
    return others;
}

/// Adds to `points` (rows of m factors) every sign vector for the `others` factors, the basic
/// ones solved from the factors (B, perm) of their columns, each point once and inside the
/// interval.
void aux_sign_vectors(const Echelon &e, const std::vector<int64_t> &basic,
                      const std::vector<int64_t> &others, const std::vector<double> &B,
                      const std::vector<int64_t> &perm, int64_t m,
                      std::set<std::vector<int64_t>> &seen, std::vector<double> &points) {
    const int64_t r = e.rank;
    for (int64_t mask = 0; mask < (int64_t{1} << others.size()); ++mask) {
        // the sign vector fixes the other factors at +-1; solve for the basic ones
        std::vector<double> x(std::size_t(m), 0.0), rhs = e.d;
        for (std::size_t k = 0; k < others.size(); ++k) {
            x[others[k]] = ((mask >> k) & 1) ? 1.0 : -1.0;
            for (int64_t i = 0; i < r; ++i) {
                rhs[i] -= e.R[i * m + others[k]] * x[others[k]];
            }
        }
        const std::vector<double> xb = aux_lu_solve(B, perm, rhs, r);
        bool inside = true;
        for (int64_t k = 0; k < r; ++k) {
            inside = inside && std::abs(xb[k]) <= 1.0 + numerics::kSimplexFeasible;
            x[basic[k]] = std::clamp(xb[k], -1.0, 1.0);
        }
        std::vector<int64_t> key(static_cast<std::size_t>(m));
        for (int64_t j = 0; j < m; ++j) {
            key[j] = std::llround(x[j] / numerics::kCornerMerge);
        }
        if (inside && seen.insert(key).second) {
            points.insert(points.end(), x.begin(), x.end());
        }
    }
}

/// Moves `basic` to the next r-subset of {0, ..., m-1} in lexicographic order; false after the
/// last.
bool aux_next_subset(std::vector<int64_t> &basic, int64_t m, int64_t r) {
    int64_t k = r - 1;
    while (k >= 0 && basic[k] == m - r + k) {
        --k;
    }
    if (k < 0) {
        return false;
    }
    ++basic[k];
    for (int64_t j = k + 1; j < r; ++j) {
        basic[j] = basic[j - 1] + 1;
    }
    return true;
}

/// The factor vectors of the candidates, m values per point, one after the other: every set of r
/// factors that the constraints determine, with every sign vector for the others.
std::vector<double> aux_factor_vectors(const Echelon &e, int64_t m) {
    const int64_t r = e.rank;
    std::set<std::vector<int64_t>> seen;
    std::vector<double> points;
    std::vector<int64_t> basic(static_cast<std::size_t>(r)), perm;
    std::iota(basic.begin(), basic.end(), int64_t{0});
    do {
        // the columns of the basic factors, factored once for all sign vectors
        std::vector<double> B = aux_basis_matrix(e, basic, m);
        const std::vector<int64_t> others = aux_others(basic, m);
        // a singular set of columns is no basis
        if (aux_lu(B, perm, r)) {
            aux_sign_vectors(e, basic, others, B, perm, m, seen, points);
        }
    } while (aux_next_subset(basic, m, r));
    return points;
}

/// The images c + G x of the factor vectors x (m values per point) as columns (n, K).
Tensor aux_images(const ConZonotope &cz, const std::vector<double> &points, int64_t m) {
    const int64_t count = int64_t(points.size()) / m;
    // one factor vector per row of `points`: transpose into columns (m, K)
    std::vector<double> X(points.size());
    for (int64_t k = 0; k < count; ++k) {
        for (int64_t j = 0; j < m; ++j) {
            X[j * count + k] = points[k * m + j];
        }
    }
    return cz.c().expand_dims(-1) + cz.generators().matrix_transpose().matmul(
                                        Tensor::like(cz.c().expand_dims(-1), X, {m, count}));
}

} // namespace


// ===========================================  MAIN  =========================================== //

// Candidates --------------------------------------------------------------------------------------

Tensor priv_vertex_candidates(const ConZonotope &cz) {
    // 1. the set and its linear programs on the host
    const HostConZonotope H = priv_host_con_zonotope(cz);
    // 2. the constraints in echelon form: rank independent rows, and whether the rest is consistent
    const Echelon e = aux_echelon(H);
    // 3. inconsistent constraints: the set is empty, without candidates
    if (!e.consistent) {
        return cz.c().expand_dims(-1).zeros_like({H.n, 0});
    }
    // 4. too many bases to enumerate
    if (aux_count(H.m, e.rank) > double(numerics::kVertexCandidates)) {
        CORA_FAIL(Error::not_supported,
                  "vertices: the set has too many bases (more than 2^20) to list its vertices");
    }
    // 5. the factor vectors x: every basis of the constraints with every sign vector for the others
    const std::vector<double> points = aux_factor_vectors(e, H.m);
    // 6. without factors the set is its center
    if (H.m == 0) {
        return cz.c().expand_dims(-1);
    }
    // 7. the points c + G x
    return aux_images(cz, points, H.m);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
