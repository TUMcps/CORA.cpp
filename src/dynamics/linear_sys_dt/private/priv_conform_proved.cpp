// priv_conform_proved - whether exact factors prove the measurements of a conformance test
//
// A measured output conforms if the model has a run to it: factors in the unit box of the
// generators of R0 and, for every step, of U' = U x W x V. The solver proposes the factors of one
// measurement at a time. Whether their run ends at the measured output, up to the tolerance, is
// decided over the rationals from the matrices, the centers and the generators as stored, so
// neither the powers of A nor the nominal run round. Factors that miss it are first moved onto the
// equations of the measured entries. Entries that are NaN were not measured.
//
// Syntax:
//           ConformFactors a = priv_conform_factors(setup, data);
//           Tensor inside = priv_conform_proved(setup, data, tol);
//
// Inputs:
//           setup - the suite and the augmented system of priv_conform_setup
//           data - its generators and deviations in doubles, for the solver
//           tol - how far each output may miss the measured one
//
// Outputs:
//           a - the solver's factors of every measurement (M, S, K), one after the other: those of
//             R0 first, then those of U' step by step; none where it finds none
//           inside - the flags (M, S, K): 1 where factors prove the measurement; 0 proves nothing
//
// See also: isconform, priv_conform_setup, priv_exact_factors
//
// References:
//    [1] S. B. Liu, B. Schuermann, M. Althoff. "Guarantees for real robotic systems: unifying
//        formal controller synthesis and reachset-conformant identification", IEEE T-RO 2023.

// Authors:       Claude Opus 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linearSysDT/isconform_dyn.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/global/linprog.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys_dt/private/priv.h"
#include "global/exact_rational.h"
#include "sets/con_zonotope/private/priv_exact_factors.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Q = ExactRational;
using Rows = std::vector<ExactVector>;

/// The model over the rationals: the output of step k is base[case][k] + slopes[k] a for the
/// factors a, those of R0 and of the steps up to k.
struct Exact {
    std::vector<Rows> slopes, base;
};

/// One measurement: the slopes of its measured entries, and what the run without factors misses.
struct Equations {
    Rows M;
    ExactVector t;
};


// Rationals ---------------------------------------------------------------------------------------

/// The matrix (rows, cols) read exactly, zero if there is none.
Rows aux_rows(const std::optional<Tensor> &A, std::size_t rows, std::size_t cols) {
    Rows out(rows, ExactVector(cols));
    if (!A || rows * cols == 0) {
        return out;
    }
    const std::vector<double> data = A->data();
    for (std::size_t i = 0; i < rows; ++i) {
        for (std::size_t j = 0; j < cols; ++j) {
            out[i][j] = Q::from_double(data[i * cols + j]);
        }
    }
    return out;
}

/// The vector of n entries read exactly, zero if there is none.
ExactVector aux_vector(const std::optional<Tensor> &v, std::size_t n) {
    return aux_rows(v, 1, n).front();
}

/// The product of two matrices, B of `cols` columns.
Rows aux_product(const Rows &A, const Rows &B, std::size_t cols) {
    Rows out(A.size(), ExactVector(cols));
    for (std::size_t i = 0; i < A.size(); ++i) {
        for (std::size_t l = 0; l < B.size(); ++l) {
            for (std::size_t j = 0; j < cols && !A[i][l].is_zero(); ++j) {
                out[i][j] = out[i][j] + A[i][l] * B[l][j];
            }
        }
    }
    return out;
}

/// The sum of the products of a row and a vector.
Q aux_dot(const ExactVector &row, const ExactVector &x) {
    Q sum;
    for (std::size_t j = 0; j < row.size(); ++j) {
        sum = sum + row[j] * x[j];
    }
    return sum;
}

/// M x + N v + c.
ExactVector aux_affine(const Rows &M, const ExactVector &x, const Rows &N, const ExactVector &v,
                       const ExactVector &c) {
    ExactVector out;
    out.reserve(M.size());
    for (std::size_t i = 0; i < M.size(); ++i) {
        out.push_back(aux_dot(M[i], x) + aux_dot(N[i], v) + c[i]);
    }
    return out;
}

/// The sum of two vectors.
ExactVector aux_sum(ExactVector a, const ExactVector &b) {
    for (std::size_t i = 0; i < a.size(); ++i) {
        a[i] = a[i] + b[i];
    }
    return a;
}


// The model ---------------------------------------------------------------------------------------

/// The generators of the set as columns (dim, h).
Rows aux_generators(const Zonotope &Z) {
    return aux_rows(Z.generators().matrix_transpose(), std::size_t(Z.dim()),
                    std::size_t(Z.nr_generators()));
}

/// The matrices of the system read exactly.
struct Matrices {
    std::size_t n, m, p;
    Rows A, B, C, D;
    ExactVector c, k;
};

Matrices aux_matrices(const ConformSetup &s) {
    const auto n = std::size_t(s.sys.dim()), p = std::size_t(s.sys.output_dim());
    const auto m = std::size_t(s.m + s.r + s.s);
    Matrices S{.n = n,
               .m = m,
               .p = p,
               .A = aux_rows(s.sys.A(), n, n),
               .B = aux_rows(s.sys.B(), n, m),
               .C = aux_rows(s.sys.C() ? *s.sys.C() : s.sys.A().eye_like(s.sys.dim()), p, n),
               .D = aux_rows(s.sys.D(), p, m),
               .c = aux_vector(s.sys.c(), n),
               .k = aux_vector(s.sys.k(), p)};
    return S;
}

/// The slopes of the outputs of every step: C A^k G_X, C A^(k-1-j) B G_U for j < k, and D G_U.
std::vector<Rows> aux_slopes(const Matrices &S, const ConformSetup &s) {
    const std::size_t eta_x = std::size_t(s.X0.nr_generators());
    const std::size_t eta_u = s.U ? std::size_t(s.U->nr_generators()) : 0;
    const Rows GX = aux_generators(s.X0);
    const Rows GU = s.U ? aux_generators(*s.U) : Rows(S.m);
    const Rows BG = aux_product(S.B, GU, eta_u), DG = aux_product(S.D, GU, eta_u);
    // of[d] = C A^d B G_U
    std::vector<Rows> out, of;
    Rows P = S.C;
    for (int64_t k = 0; k < s.K; ++k) {
        Rows M = aux_product(P, GX, eta_x);
        // the inputs of step j, then those of step k itself
        for (std::size_t i = 0; i < S.p; ++i) {
            for (std::size_t j = 0; j < of.size(); ++j) {
                const ExactVector &part = of[of.size() - 1 - j][i];
                M[i].insert(M[i].end(), part.begin(), part.end());
            }
            M[i].insert(M[i].end(), DG[i].begin(), DG[i].end());
        }
        out.push_back(std::move(M));
        of.push_back(aux_product(P, BG, eta_u));
        P = aux_product(P, S.A, S.n);
    }
    return out;
}

/// The outputs of the run of the test case from the centers of the sets, every factor zero.
Rows aux_center_run(const Matrices &S, const ConformSetup &s, int64_t test) {
    const auto K = std::size_t(s.K);
    const Rows u =
        aux_rows(S.m > 0 ? std::optional(s.u.slice(0, test, test + 1)) : std::nullopt, K, S.m);
    const ExactVector middle = aux_vector(s.U ? std::optional(s.U->center()) : std::nullopt, S.m);
    ExactVector x =
        aux_sum(aux_vector(s.x0.slice(0, test, test + 1), S.n), aux_vector(s.X0.center(), S.n));
    Rows out;
    for (const ExactVector &at : u) {
        const ExactVector v = aux_sum(at, middle);
        out.push_back(aux_affine(S.C, x, S.D, v, S.k));
        x = aux_affine(S.A, x, S.B, v, S.c);
    }
    return out;
}

Exact aux_exact(const ConformSetup &s) {
    const Matrices S = aux_matrices(s);
    Exact E{.slopes = aux_slopes(S, s), .base = {}};
    for (int64_t test = 0; test < s.y.shape()[0]; ++test) {
        E.base.push_back(aux_center_run(S, s, test));
    }
    return E;
}


// The measurements --------------------------------------------------------------------------------

/// The equations of the factors for the measured entries of y, from the slopes and the outputs of
/// the run without factors.
Equations aux_equations(const Rows &slopes, const ExactVector &base, const double *y) {
    Equations e;
    for (std::size_t i = 0; i < base.size(); ++i) {
        if (!std::isnan(y[i])) {
            e.M.push_back(slopes[i]);
            e.t.push_back(Q::from_double(y[i]) - base[i]);
        }
    }
    return e;
}

/// The solver's factors of m columns for the measurement at `row` of the deviations: those of the
/// generators in doubles, G of `width` columns.
std::optional<std::vector<double>> aux_factors(const double *G, const double *deviation,
                                               std::size_t p, std::size_t width, std::size_t m) {
    LinProg lp;
    lp.n = int(m);
    lp.lb.assign(m, -1.0);
    lp.ub.assign(m, 1.0);
    for (std::size_t i = 0; i < p; ++i) {
        if (!std::isnan(deviation[i])) {
            const double *row = G + std::ptrdiff_t(i * width);
            lp.Aeq.insert(lp.Aeq.end(), row, row + m);
            lp.beq.push_back(deviation[i]);
        }
    }
    // no generator or no measured entry: nothing to solve
    if (m == 0 || lp.beq.empty()) {
        return std::vector<double>(m, 0.0);
    }
    LinProgResult r = linprog(lp, false);
    if (r.status != LinProgResult::Status::optimal) {
        return std::nullopt;
    }
    return std::move(r.x);
}

/// Whether the factors are in the unit box and meet the equations up to tol.
bool aux_explains(const Equations &e, const Q &tol, const ExactVector &a) {
    for (const Q &v : a) {
        if (!(v <= Q(1) && -v <= Q(1))) {
            return false;
        }
    }
    for (std::size_t i = 0; i < e.t.size(); ++i) {
        const Q miss = aux_dot(e.M[i], a) - e.t[i];
        if (!(miss <= tol && -miss <= tol)) {
            return false;
        }
    }
    return true;
}

/// Whether the factors prove the measurement: as they are, else moved onto the equations.
bool aux_proves(const Equations &e, double tol, const std::vector<double> &factors) {
    const Q within = Q::from_double(tol);
    ExactVector a;
    a.reserve(factors.size());
    for (const double v : factors) {
        a.push_back(Q::from_double(v));
    }
    return aux_explains(e, within, a) ||
           aux_explains(e, within, priv_repaired_factors(e.M, e.t, Q(), a)) ||
           aux_explains(e, within, priv_repaired_factors(e.M, e.t, Q::pow2(-40), a));
}

} // namespace


// ===========================================  MAIN  =========================================== //

ConformFactors priv_conform_factors(const ConformSetup &setup, const ConformData &data) {
    // 1. the generators of every time point and the deviations
    const std::vector<double> G = data.G.data(), deviations = data.deviations.data();
    // 2. their sizes
    const auto K = std::size_t(setup.K), p = std::size_t(data.G.shape()[2]);
    const auto width = std::size_t(data.G.shape()[3]);
    // 3. the factors of every measurement
    ConformFactors out;
    out.reserve(deviations.size() / p);
    // 4. at time point k the generators of R0 and of the inputs up to step k
    for (std::size_t at = 0; at * p < deviations.size(); ++at) {
        const std::size_t k = at % K;
        out.push_back(aux_factors(G.data() + std::ptrdiff_t(k * p * width),
                                  deviations.data() + std::ptrdiff_t(at * p), p, width,
                                  std::size_t(data.eta_x) + (k + 1) * std::size_t(data.eta_u)));
    }
    // 5. the factors
    return out;
}

Tensor priv_conform_proved(const ConformSetup &setup, const ConformData &data, double tol) {
    // 1. the solver's factors, the model over the rationals and the measurements
    const ConformFactors factors = priv_conform_factors(setup, data);
    const Exact E = aux_exact(setup);
    const std::vector<double> y = setup.y.data();
    // 2. the sizes
    const Shape shape = setup.y.shape();
    const auto K = std::size_t(shape[2]), each = K * std::size_t(shape[1]);
    // 3. the flag of every measurement
    std::vector<double> inside(factors.size());
    // 4. 1 where the factors prove it
    for (std::size_t at = 0; at < factors.size(); ++at) {
        const Equations e = aux_equations(E.slopes[at % K], E.base[at / each][at % K],
                                          y.data() + std::ptrdiff_t(at) * shape[3]);
        inside[at] = factors[at] && aux_proves(e, tol, *factors[at]) ? 1.0 : 0.0;
    }
    // 5. the flags of the test cases, their realizations and the time points
    return Tensor::like(setup.y, inside, {shape[0], shape[1], shape[2]});
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
