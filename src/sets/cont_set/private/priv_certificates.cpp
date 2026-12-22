// priv_certificates - proofs of full dimension and of containment of shapes
//
// The floating-point tests that CORALean proves sound, at round-to-nearest and in the dtype of the
// data. A sum is nested to the right from zero (x0 + (x1 + (... + 0))), a root is the machine's.
//
// Syntax:
//           bool res = priv_zonotope_full_dim_certificate(G);
//           bool res = priv_vertex_full_dim_certificate(V);
//           bool res = priv_ellipsoid_full_dim_certificate(Q);
//           bool res = priv_ellipsoid_bigger_certificate(Q1, Q2);
//
// Inputs:
//           G - generators as rows (h, n)
//           V - vertices as rows (p, n)
//           Q - shape matrix (n, n)
//           Q1 - shape matrix of the outer ellipsoid (n, n)
//           Q2 - shape matrix of the inner ellipsoid (n, n)
//
// Outputs:
//           res - true only if the statement is proved
//
// See also: priv_certificates.h

// Authors:       Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger, Viktor Kotsev, Victor Gassmann
// CORA: contSet/@zonotope/isFullDim.m
// CORA: contSet/@polytope/isFullDim.m
// CORA: contSet/@ellipsoid/isFullDim.m
// CORA: contSet/@ellipsoid/isBigger.m
// CORALean: ContSet/Zonotope/Float/Operations/IsFullDimWith.lean
// CORALean: ContSet/VPolytope/Float/Operations/IsFullDimWith.lean
// CORALean: ContSet/Ellipsoid/Float/Operations/IsBigger.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "sets/cont_set/private/priv_certificates.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"

#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A dense matrix, row-major.
template <class T>
struct Dense {
    std::size_t rows = 0, cols = 0;
    std::vector<T> v;
    Dense(std::size_t r, std::size_t c) : rows(r), cols(c), v(r * c, T(0)) {}
    T &operator()(std::size_t i, std::size_t j) { return v[i * cols + j]; }
    T operator()(std::size_t i, std::size_t j) const { return v[i * cols + j]; }
};


// The scalar operations ---------------------------------------------------------------------------

/// The sum of f(0), ..., f(m-1), nested to the right from zero.
template <class T, class F>
T aux_sum(std::size_t m, F f) {
    T sum = T(0);
    for (std::size_t l = m; l-- > 0;) {
        sum = f(l) + sum;
    }
    return sum;
}

/// The larger of a and b; a NaN stays.
template <class T>
T aux_maximum(T a, T b) {
    return a <= b ? b : (b < a ? a : a + b);
}

/// The largest of f(0), ..., f(m-1), seeded at the last; zero for none.
template <class T, class F>
T aux_maximum_over(std::size_t m, F f) {
    if (m == 0) {
        return T(0);
    }
    T largest = f(m - 1);
    for (std::size_t l = m - 1; l-- > 0;) {
        largest = aux_maximum(f(l), largest);
    }
    return largest;
}

/// Half of a, NaN where it is not a normal number or zero.
template <class T>
T aux_half(T a) {
    const T r = a * T(0.5);
    const bool normal =
        std::isfinite(r) && (r == T(0) || std::numeric_limits<T>::min() <= std::abs(r));
    return (r == T(0) && a != T(0)) || !normal ? std::numeric_limits<T>::quiet_NaN() : r;
}


// The ball certificate ----------------------------------------------------------------------------

/// The inverse of A (n, n) by elimination without pivoting (Zonotope.basisInverse).
template <class T>
Dense<T> aux_basis_inverse(Dense<T> A) {
    const std::size_t n = A.rows;
    Dense<T> B(n, n);
    for (std::size_t i = 0; i < n; ++i) {
        B(i, i) = T(1);
    }
    std::vector<T> row_a(n), row_b(n), f(n);
    for (std::size_t k = 0; k < n; ++k) {
        const T p = A(k, k);
        for (std::size_t j = 0; j < n; ++j) {
            row_a[j] = A(k, j) / p;
            row_b[j] = B(k, j) / p;
            f[j] = A(j, k);
        }
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < n; ++j) {
                A(i, j) = i == k ? row_a[j] : A(i, j) - f[i] * row_a[j];
                B(i, j) = i == k ? row_b[j] : B(i, j) - f[i] * row_b[j];
            }
        }
    }
    return B;
}

/// The candidate right inverse G' (G G')^-1 of G (n, h) (Zonotope.rightInvCandidate).
template <class T>
Dense<T> aux_right_inverse(const Dense<T> &G) {
    const std::size_t n = G.rows, h = G.cols;
    Dense<T> gram(n, n);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            gram(i, j) = aux_sum<T>(h, [&](std::size_t l) { return G(i, l) * G(j, l); });
        }
    }
    const Dense<T> inverse = aux_basis_inverse(gram);
    Dense<T> H(h, n);
    for (std::size_t j = 0; j < h; ++j) {
        for (std::size_t i = 0; i < n; ++i) {
            H(j, i) = aux_sum<T>(n, [&](std::size_t l) { return G(l, j) * inverse(l, i); });
        }
    }
    return H;
}

/// Zonotope.ballCert at the radius B = ballB H delta: G H within 1/2 of the identity in every
/// absolute row sum, and 2 B |H_j| at most delta for every row of H.
template <class T>
bool aux_ball_cert(const Dense<T> &G, T delta) {
    const std::size_t n = G.rows, h = G.cols;
    const Dense<T> H = aux_right_inverse(G);
    // the absolute row sums of the candidate give the radius of the box
    std::vector<T> radius(h);
    for (std::size_t j = 0; j < h; ++j) {
        radius[j] = aux_sum<T>(n, [&](std::size_t i) { return std::abs(H(j, i)); });
    }
    const T M = aux_maximum_over<T>(h, [&](std::size_t j) { return radius[j]; });
    const T B = delta / ((M + M) + (M + M));
    if (!(T(0) < B)) {
        return false;
    }
    const T residual = aux_maximum_over<T>(n, [&](std::size_t i) {
        return aux_sum<T>(n, [&](std::size_t j) {
            const T e = i == j ? T(1) : T(0);
            const T gh = aux_sum<T>(h, [&](std::size_t l) { return G(i, l) * H(l, j); });
            return aux_maximum(std::abs(e - gh), std::abs(e - gh));
        });
    });
    if (!(residual <= T(0.5))) {
        return false;
    }
    for (std::size_t j = 0; j < h; ++j) {
        if (!((B + B) * radius[j] <= delta)) {
            return false;
        }
    }
    return true;
}

/// The rows of a matrix tensor as a dense matrix of the scalar.
template <class T>
Dense<T> aux_dense(const Tensor &M) {
    Dense<T> D(std::size_t(M.shape()[0]), std::size_t(M.shape()[1]));
    const std::vector<double> data = M.data();
    for (std::size_t i = 0; i < data.size(); ++i) {
        D.v[i] = static_cast<T>(data[i]);
    }
    return D;
}

/// Zonotope.isFullDimWith at the candidate inverse; G as rows (h, n).
template <class T>
bool aux_zonotope(const Tensor &G) {
    const Dense<T> rows = aux_dense<T>(G);
    Dense<T> columns(rows.cols, rows.rows);
    for (std::size_t i = 0; i < rows.cols; ++i) {
        for (std::size_t j = 0; j < rows.rows; ++j) {
            columns(i, j) = rows(j, i);
        }
    }
    return aux_ball_cert(columns, T(1));
}

/// VPolytope.isFullDimWith at the candidate inverse; V as rows (p, n).
template <class T>
bool aux_vertices(const Tensor &V) {
    const Dense<T> rows = aux_dense<T>(V);
    const std::size_t k = rows.rows, n = rows.cols;
    if (k < 1) {
        return false;
    }
    const T count = aux_sum<T>(k, [](std::size_t) { return T(1); });
    const T delta = aux_half(T(1) / count);
    if (!(aux_sum<T>(k, [&](std::size_t) { return delta; }) <= T(1))) {
        return false;
    }
    // the bordered matrix: the vertices as columns over a row of ones
    Dense<T> bordered(n + 1, k);
    for (std::size_t i = 0; i <= n; ++i) {
        for (std::size_t j = 0; j < k; ++j) {
            bordered(i, j) = i < n ? rows(j, i) : T(1);
        }
    }
    return aux_ball_cert(bordered, delta);
}


/// Whether the data is single precision: the checks then compute in float.
bool aux_single(const Tensor &x) { return machine_eps(x.dtype()) > std::ldexp(1.0, -40); }


// The Cholesky checks -----------------------------------------------------------------------------

/// Ellipsoid.cholFactor 64 of Q: an approximate Cholesky factor of Q less a margin.
template <class T>
Dense<T> aux_chol_factor(const Dense<T> &Q) {
    const std::size_t n = Q.rows;
    Dense<T> L(n, n);
    std::vector<T> done(n);
    // column by column
    for (std::size_t j = 0; j < n; ++j) {
        // the earlier columns' share of the entries (i, j)
        for (std::size_t i = 0; i < n; ++i) {
            done[i] =
                aux_sum<T>(n, [&](std::size_t k) { return k < j ? L(i, k) * L(j, k) : T(0); });
        }
        // the pivot less the margin, and its root from below
        T tau = std::abs(Q(j, j));
        for (int k = 0; k < 30; ++k) {
            tau = aux_half(tau);
        }
        const T pivot = (Q(j, j) - tau) - done[j];
        const T root = std::sqrt(pivot);
        const T d = T(0) < root ? aux_maximum(T(0), pivot) / root : T(0);
        for (std::size_t i = 0; i < n; ++i) {
            L(i, j) = i == j ? d : (j < i && T(0) < d ? (Q(i, j) - done[i]) / d : T(0));
        }
    }
    return L;
}

/// Ellipsoid.pdCheck (strict) or psdCheck of the point X with its factor: X - L L' is diagonally
/// dominant.
template <class T>
bool aux_dominant(const Dense<T> &X, bool strict) {
    const std::size_t n = X.rows;
    const Dense<T> L = aux_chol_factor(X);
    const auto residual = [&](std::size_t i, std::size_t j) {
        return X(i, j) - aux_sum<T>(n, [&](std::size_t k) { return L(i, k) * L(j, k); });
    };
    for (std::size_t i = 0; i < n; ++i) {
        const T others = aux_sum<T>(n, [&](std::size_t j) {
            if (j == i) {
                return T(0);
            }
            const T r = residual(i, j);
            return aux_maximum(r, -r);
        });
        const T diagonal = residual(i, i);
        if (!(strict ? others < diagonal : others <= diagonal)) {
            return false;
        }
    }
    return true;
}

/// Ellipsoid.isSymm.
template <class T>
bool aux_symmetric(const Dense<T> &Q) {
    for (std::size_t i = 0; i < Q.rows; ++i) {
        for (std::size_t j = 0; j < Q.cols; ++j) {
            if (!(Q(i, j) <= Q(j, i))) {
                return false;
            }
        }
    }
    return true;
}

/// Ellipsoid.isFullDim.
template <class T>
bool aux_positive(const Tensor &Q) {
    const Dense<T> X = aux_dense<T>(Q);
    return aux_symmetric(X) && aux_dominant(X, true);
}

/// Ellipsoid.isBigger.
template <class T>
bool aux_bigger(const Tensor &Q1, const Tensor &Q2) {
    const Dense<T> X = aux_dense<T>(Q1), Y = aux_dense<T>(Q2);
    Dense<T> D(X.rows, X.cols);
    for (std::size_t i = 0; i < D.v.size(); ++i) {
        D.v[i] = X.v[i] - Y.v[i];
    }
    return aux_symmetric(X) && aux_symmetric(Y) && aux_dominant(D, false);
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool priv_zonotope_full_dim_certificate(const Tensor &G) {
    // 1. in the dtype of the generators
    return aux_single(G) ? aux_zonotope<float>(G) : aux_zonotope<double>(G);
}

bool priv_vertex_full_dim_certificate(const Tensor &V) {
    // 1. in the dtype of the vertices
    return aux_single(V) ? aux_vertices<float>(V) : aux_vertices<double>(V);
}

bool priv_ellipsoid_full_dim_certificate(const Tensor &Q) {
    // 1. in the dtype of the shape matrix
    return aux_single(Q) ? aux_positive<float>(Q) : aux_positive<double>(Q);
}

bool priv_ellipsoid_bigger_certificate(const Tensor &Q1, const Tensor &Q2) {
    // 1. in the dtype of the shape matrices
    return aux_single(Q1) ? aux_bigger<float>(Q1, Q2) : aux_bigger<double>(Q1, Q2);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
