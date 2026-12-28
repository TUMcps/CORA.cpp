// priv_zonotope_facet_normals - the unit normals of the facets of a full-dimensional zonotope
//
// The cross products of the (n-1)-subsets of generators, normalized, without those that vanish
// (dependent generators): the first half of the rows of the zonotope's halfspaces, in the order of
// the subsets in lexicographic order (the oracle lists them in the reverse). Each minor is computed
// by expansion along its first row with the sums nested to the right (memoized over the columns
// left, so the cost is 2^(n-1) rather than (n-1)!), the length by the sum of squares and the
// square root, the normal by division. Its value is exactly that; with gradients tracked it carries
// the gradient of the projection of the cross product onto the orthogonal complement of the
// generators, which has the same value up to rounding.
//
// Syntax:
//           Tensor C = priv_zonotope_facet_normals(Z);
//           Tensor W = priv_zonotope_facet_crosses(Z);
//           double d = priv_zonotope_determinant(A, k);
//           std::vector<double> v = priv_zonotope_cross(Q, n);
//           std::vector<int64_t> S = priv_zonotope_subsets(m, k);
//
// Inputs:
//           Z - a single zonotope without zero generators whose generators span the space
//           A - a square matrix, row-major (k, k)
//           Q - a matrix, row-major (n, n-1)
//           m - the number of generators
//           k - the size of the subsets
//
// Outputs:
//           C - the normals as rows (k, n)
//           W - the cross products before they are normalized, without a gradient (k, n)
//           d - the determinant of A, a number ()
//           v - the cross product of the columns of Q, its length their volume (n)
//           S - the subsets of k of 0..m-1 in lexicographic order, one after the other (N*k)
//
// See also: Zonotope::minnorm, Zonotope::mink_diff, Zonotope::polytope
//
// References:
//    [1] M. Althoff, O. Stursberg, M. Buss. "Computing reachable sets of hybrid systems using a
//        combination of zonotopes and polytopes", Nonlinear Analysis: Hybrid Systems 4(2), 2010.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Opus 5.6
// Written:       03-November-2026
// Last update:   27-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Matthias Althoff
// CORA: contSet/@zonotope/polytope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/zonotope/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Determinants ------------------------------------------------------------------------------------

/// The determinant of the k x k row-major matrix A: the expansion along the first row left,
/// the terms (-1)^p a_p minor_p summed as t_0 + (t_1 + (... + (t_(d-1) + 0))). A minor is the
/// determinant of the later rows over the columns left, so it is kept per set of columns.
double aux_determinant(const std::vector<double> &A, int64_t k) {
    std::vector<double> det(std::size_t(1) << k);
    det[0] = 1.0;
    for (std::size_t mask = 1; mask < det.size(); ++mask) {
        std::vector<int64_t> columns;
        for (int64_t j = 0; j < k; ++j) {
            if (mask >> j & 1) {
                columns.push_back(j);
            }
        }
        const int64_t left = int64_t(columns.size()), row = k - left;
        double sum = 0.0;
        for (int64_t p = left - 1; p >= 0; --p) {
            const double a = A[row * k + columns[p]];
            sum = (p % 2 == 0 ? a : -a) * det[mask ^ (std::size_t(1) << columns[p])] + sum;
        }
        det[mask] = sum;
    }
    return det.back();
}

/// The cross product of the n x (n-1) matrix Q (row-major): entry i is (-1)^i times the
/// determinant of Q without row i.
std::vector<double> aux_cross(const std::vector<double> &Q, int64_t n) {
    const int64_t k = n - 1;
    std::vector<double> v(n), minor(k * k);
    for (int64_t i = 0; i < n; ++i) {
        int64_t row = 0;
        for (int64_t r = 0; r < n; ++r) {
            if (r == i) {
                continue;
            }
            for (int64_t j = 0; j < k; ++j) {
                minor[row * k + j] = Q[r * k + j];
            }
            ++row;
        }
        const double det = aux_determinant(minor, k);
        v[i] = (i % 2 == 0) ? det : -det;
    }
    return v;
}


// Lengths -----------------------------------------------------------------------------------------

/// The vector divided by its length: the squares summed nested to the right.
void aux_normalize(std::vector<double> &v) {
    double sum = 0.0;
    for (std::size_t i = v.size(); i-- > 0;) {
        sum = std::abs(v[i]) * std::abs(v[i]) + sum;
    }
    const double length = std::sqrt(sum);
    for (double &x : v) {
        x /= length;
    }
}


// Subsets -----------------------------------------------------------------------------------------

/// The subsets of k of the m generators in lexicographic order, as one flat list.
std::vector<int64_t> aux_subsets(int64_t m, int64_t k) {
    std::vector<int64_t> subsets, subset(k);
    for (int64_t i = 0; i < k; ++i) {
        subset[i] = i;
    }
    while (m >= k) {
        subsets.insert(subsets.end(), subset.begin(), subset.end());
        int64_t i = k - 1;
        while (i >= 0 && subset[i] == m - k + i) {
            --i;
        }
        if (i < 0) {
            break;
        }
        ++subset[i];
        for (int64_t j = i + 1; j < k; ++j) {
            subset[j] = subset[j - 1] + 1;
        }
    }
    return subsets;
}

/// The subsets whose cross product is not zero: their generator indices (k per subset), the
/// normalized cross products and the cross products themselves (n per subset).
struct Crosses {
    std::vector<int64_t> columns;
    std::vector<double> unit, cross;
};

Crosses aux_nonzero_crosses(const HostZonotope &H, int64_t k) {
    const std::vector<int64_t> subsets = aux_subsets(H.m, k);
    Crosses out;
    for (int64_t s = 0; s < int64_t(subsets.size()) / std::max<int64_t>(k, 1); ++s) {
        std::vector<double> Q(H.n * k);
        for (int64_t r = 0; r < H.n; ++r) {
            for (int64_t j = 0; j < k; ++j) {
                Q[r * k + j] = H.G[r * H.m + subsets[s * k + j]];
            }
        }
        std::vector<double> v = aux_cross(Q, H.n);
        if (std::all_of(v.begin(), v.end(), [](double x) { return x == 0.0; })) {
            continue;
        }
        out.columns.insert(out.columns.end(), subsets.begin() + s * k,
                           subsets.begin() + (s + 1) * k);
        out.cross.insert(out.cross.end(), v.begin(), v.end());
        aux_normalize(v);
        out.unit.insert(out.unit.end(), v.begin(), v.end());
    }
    return out;
}

/// The normals (rows, n): their value, exactly the host values; with gradients tracked, the normals
/// of the projection of the cross products onto the orthogonal complement of the generators, whose
/// value is the same up to rounding, and only it enters the gradient.
Tensor aux_normals(const Tensor &G, const Crosses &crosses, int64_t n, int64_t k) {
    const int64_t rows = int64_t(crosses.columns.size()) / k;
    const Tensor value = Tensor::like(G, crosses.unit, {rows, n});
    if (!G.requires_grad()) {
        return value;
    }
    // the gradient: w - Q (Q'Q)^-1 Q' w, normalized, is the normal up to rounding
    const Tensor Q = G.take(crosses.columns, -1).reshape({n, rows, k}).permute_dims({1, 0, 2});
    const Tensor w = Tensor::like(G, crosses.cross, {rows, n, 1});
    const Tensor Qt = Q.matrix_transpose();
    const Tensor orthogonal = w - Q.matmul(Qt.matmul(Q).solve(Qt.matmul(w)));
    const Tensor projected =
        orthogonal.divide(orthogonal.vector_norm(Tensor::Norm::two, -2, true)).reshape({rows, n});
    return value + (projected - projected.detach());
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor priv_zonotope_facet_normals(const Zonotope &Z) {
    // 1. the zonotope on the host, and its generators as columns
    const HostZonotope H = priv_host_zonotope(Z);
    const Tensor &G = Z.generators().matrix_transpose();
    // 2. in one dimension the only normal is 1
    if (H.n == 1) {
        return Tensor::like(G, {1.0}, {1, 1});
    }
    // 3. the cross products of the subsets of n - 1 generators, the nonzero ones
    const Crosses crosses = aux_nonzero_crosses(H, H.n - 1);
    // 4. no such subset: no facet normals
    if (crosses.columns.empty()) {
        return G.zeros_like({0, H.n});
    }
    // 5. the normals as rows, the unit cross products
    return aux_normals(G, crosses, H.n, H.n - 1);
}

std::vector<int64_t> priv_zonotope_facet_columns(const Zonotope &Z) {
    // 1. the generators of every normal, in the order of the normals
    const HostZonotope H = priv_host_zonotope(Z);
    return aux_nonzero_crosses(H, H.n - 1).columns;
}

Tensor priv_zonotope_facet_crosses(const Zonotope &Z) {
    // 1. the zonotope on the host
    const HostZonotope H = priv_host_zonotope(Z);
    // 2. in one dimension the only normal is 1
    if (H.n == 1) {
        return Tensor::like(Z.generators(), {1.0}, {1, 1});
    }
    // 3. the nonzero cross products of the subsets of n - 1 generators
    const std::vector<double> crosses = aux_nonzero_crosses(H, H.n - 1).cross;
    // 4. as rows
    return Tensor::like(Z.generators(), crosses, {int64_t(crosses.size()) / H.n, H.n});
}


// Shared with intersect_strip ---------------------------------------------------------------------

double priv_zonotope_determinant(const std::vector<double> &A, int64_t k) {
    // 1. the expansion along the first row, memoized over the columns left
    return aux_determinant(A, k);
}

std::vector<double> priv_zonotope_cross(const std::vector<double> &Q, int64_t n) {
    // 1. the signed minors without each row
    return aux_cross(Q, n);
}

std::vector<int64_t> priv_zonotope_subsets(int64_t m, int64_t k) {
    // 1. the subsets in lexicographic order
    return aux_subsets(m, k);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
