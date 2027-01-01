// priv_containment_ah - whether a constrained zonotope lies in another, sufficient test
//
// Each set is an AH-polytope x = c + G z with H z <= h [1]: with p = pinv(A) b and T a basis of the
// null space of A, z holds the coordinates of the factors p + T z in the box [-1, 1]. The inner set
// {x + X z, Hx z <= hx} lies in the outer {y + Y w, Hy w <= hy} if there are Gamma, beta and
// Lambda >= 0 with X = Y Gamma, y - x = Y beta, Lambda Hx = Hy Gamma and Lambda hx <= hy + Hy beta
// [1, Theorem 1]. The linear program minimizes the slack of the last rows; it is zero up to tol if
// the set is held. The condition is sufficient, not necessary.
//
// Syntax:
//           res = priv_containment_ah(outer, inner, tol);
//
// Inputs:
//           outer - a constrained zonotope of dimension n with a point, not a batch
//           inner - a constrained zonotope of dimension n with a point, not a batch
//           tol - the largest slack of a row that counts as none
//
// Outputs:
//           res - true if the program shows that inner lies in outer
//
// See also: ConZonotope::contains
//
// References:
//    [1] S. Sadraddini, R. Tedrake. "Linear encodings for polytope containment problems", CDC
//        2019.

// Authors:       Claude Sonnet 5.6
// Written:       01-January-2027
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conZonotope/private/priv_AHpolytope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/linprog.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "global/blocks.h"
#include "sets/con_zonotope/private/priv.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// An AH-polytope c + G z with H z <= h on the host: G (n x q) and H (r x q) row-major.
struct AhPolytope {
    int64_t n = 0, q = 0, r = 0;
    std::vector<double> c, G, H, h;
};

/// The AH-polytope of a constrained zonotope (priv_AHpolytope of [1]).
AhPolytope aux_ah(const ConZonotope &cz) {
    const Tensor &G = cz.generators().detach(), &A = cz.A().detach();
    const int64_t n = cz.dim(), m = G.shape()[0], p = A.shape()[0];
    // the factors p0 + T z
    const Tensor p0 = p == 0 ? G.zeros_like({m, 1}) : A.pinv().matmul(priv_b_column(cz).detach());
    const Tensor T = p == 0 ? G.zeros_like({m, m}).eye_like(m) : null_space(A);
    const Tensor offset = G.matrix_transpose().matmul(p0);
    AhPolytope out;
    out.n = n;
    out.q = T.shape()[1];
    out.r = 2 * m;
    out.c = (cz.c().detach().expand_dims(-1) + offset).data();
    out.G = G.matrix_transpose().matmul(T).data();
    // -1 <= p0 + T z <= 1
    const std::vector<double> t = T.data(), f = p0.data();
    for (const double sign : {1.0, -1.0}) {
        for (int64_t i = 0; i < m; ++i) {
            for (int64_t j = 0; j < out.q; ++j) {
                out.H.push_back(sign * t[std::size_t(i * out.q + j)]);
            }
            out.h.push_back(1.0 - sign * f[std::size_t(i)]);
        }
    }
    return out;
}

/// Appends a row of n zeros and returns it.
double *aux_row(std::vector<double> &rows, int64_t n) {
    rows.resize(rows.size() + std::size_t(n), 0.0);
    return rows.data() + rows.size() - std::size_t(n);
}

/// The program in (Gamma (qy x qx), Lambda (ry x rx), beta (qy), s (ry)), min sum s.
LinProg aux_program(const AhPolytope &Y, const AhPolytope &X) {
    const int64_t gamma = 0, lambda = Y.q * X.q, beta = lambda + Y.r * X.r, slack = beta + Y.q;
    LinProg lp;
    lp.n = int(slack + Y.r);
    lp.f.assign(std::size_t(lp.n), 0.0);
    std::fill(lp.f.begin() + std::ptrdiff_t(slack), lp.f.end(), 1.0);
    // Y Gamma = X
    for (int64_t i = 0; i < Y.n; ++i) {
        for (int64_t j = 0; j < X.q; ++j) {
            double *row = aux_row(lp.Aeq, lp.n);
            for (int64_t k = 0; k < Y.q; ++k) {
                row[gamma + k * X.q + j] = Y.G[std::size_t(i * Y.q + k)];
            }
            lp.beq.push_back(X.G[std::size_t(i * X.q + j)]);
        }
    }
    // Y beta = y - x
    for (int64_t i = 0; i < Y.n; ++i) {
        double *row = aux_row(lp.Aeq, lp.n);
        for (int64_t k = 0; k < Y.q; ++k) {
            row[beta + k] = Y.G[std::size_t(i * Y.q + k)];
        }
        lp.beq.push_back(Y.c[std::size_t(i)] - X.c[std::size_t(i)]);
    }
    // Hy Gamma - Lambda Hx = 0
    for (int64_t a = 0; a < Y.r; ++a) {
        for (int64_t j = 0; j < X.q; ++j) {
            double *row = aux_row(lp.Aeq, lp.n);
            for (int64_t k = 0; k < Y.q; ++k) {
                row[gamma + k * X.q + j] = Y.H[std::size_t(a * Y.q + k)];
            }
            for (int64_t b = 0; b < X.r; ++b) {
                row[lambda + a * X.r + b] = -X.H[std::size_t(b * X.q + j)];
            }
            lp.beq.push_back(0.0);
        }
    }
    // Lambda hx - Hy beta - s <= hy
    for (int64_t a = 0; a < Y.r; ++a) {
        double *row = aux_row(lp.Aineq, lp.n);
        for (int64_t b = 0; b < X.r; ++b) {
            row[lambda + a * X.r + b] = X.h[std::size_t(b)];
        }
        for (int64_t k = 0; k < Y.q; ++k) {
            row[beta + k] = -Y.H[std::size_t(a * Y.q + k)];
        }
        row[slack + a] = -1.0;
        lp.bineq.push_back(Y.h[std::size_t(a)]);
    }
    // Lambda >= 0 and s >= 0
    for (int64_t v = lambda; v < lp.n; v = v + 1 == beta ? slack : v + 1) {
        double *row = aux_row(lp.Aineq, lp.n);
        row[v] = -1.0;
        lp.bineq.push_back(0.0);
    }
    return lp;
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool priv_containment_ah(const ConZonotope &outer, const ConZonotope &inner, double tol) {
    // 1. both sets as AH-polytopes
    const AhPolytope Y = aux_ah(outer), X = aux_ah(inner);
    // 2. the program of the conditions with the least slack
    const LinProg lp = aux_program(Y, X);
    const LinProgResult r = linprog(linprog_scale_rows(lp), false);
    // 3. no solution: nothing is shown
    if (r.status != LinProgResult::Status::optimal) {
        return false;
    }
    // 4. every slack within tol
    return std::all_of(r.x.end() - std::ptrdiff_t(Y.r), r.x.end(),
                       [tol](double s) { return s <= tol; });
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
