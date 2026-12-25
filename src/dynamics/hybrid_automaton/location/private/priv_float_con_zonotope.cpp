// priv_float_con_zonotope - a zonotope cut by rows on its factors, for the proven guard cuts
//
// A constrained zonotope on the host: <c, G> plus an error box,
// over the factors x in [-1, 1]^h with A x <= b + |slack| and Ae x = be. The operations are
// a proven definition at nearest rounding, bit for bit; every rounding goes outward into the slacks
// or the box, so a cut always holds the states of the set in the guard. Two sets agree in
// equalities that a right inverse of their matrix certifies; without one they agree in the rows of
// a slab.
//
// Syntax:
//           FloatConZono K = priv_float_cut(priv_float_all(bundle), guard);
//           Box I = priv_float_box(priv_float_map(M, K), box, fm_passes);
//           std::optional<FloatZono> Z = priv_float_tighten(Z0, guard);
//
// See also: priv_float_zonotope, priv_sound_cut

// Authors:       Claude Opus 5.6
// Written:       22-December-2026
// Last update:   25-December-2026
// Reviewed:      ---

// CORA.cpp only: the host sets of the proven guard cuts
// CORA.cpp: coracpp/hybridAutomaton/reach_sound
// CORA.cpp: coracpp/location/box_cut
// CORALean: ContSet/ConZonotope/Float/Operations/IntersectHPolytope.lean
// CORALean: ContSet/ConZonotope/Float/Operations/AnchorSlab.lean
// CORALean: ContSet/HPolytope/Float/Operations/AnchorEqsInBox.lean
// CORALean: ContSet/ConZonotope/Float/Operations/RescaleIterFloat.lean
// CORALean: ContSet/Conversion/Float/Operations/ConZonotope_to_IntervalBox.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/hybrid_automaton/location/private/priv_float_con_zonotope.h"
#include "cora/dynamics/hybrid_automaton/algorithms/cut_box.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "dynamics/hybrid_automaton/location/private/priv.h"
#include "dynamics/hybrid_automaton/location/private/priv_float_zonotope.h"
#include "dynamics/linear_sys/private/priv_krylov_rounding.h"
#include "sets/con_zonotope/private/priv.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Rows = std::vector<HostVec>;

/// The rows of a (rows, n) matrix.
Rows aux_split(const Tensor &M) {
    const HostVec data = priv_host_rows(M);
    const auto rows = std::ptrdiff_t(M.shape()[0]), n = std::ptrdiff_t(M.shape()[1]);
    Rows out;
    for (std::ptrdiff_t i = 0; i < rows; ++i) {
        out.emplace_back(data.begin() + i * n, data.begin() + (i + 1) * n);
    }
    return out;
}

/// The rows below each other.
HostVec aux_flat(const Rows &rows) {
    HostVec out;
    for (const HostVec &row : rows) {
        out.insert(out.end(), row.begin(), row.end());
    }
    return out;
}

/// The coordinate i of every generator: the row i of G.
HostVec aux_row(const Rows &G, std::size_t i) {
    HostVec out;
    out.reserve(G.size());
    for (const HostVec &g : G) {
        out.push_back(g[i]);
    }
    return out;
}

/// The zonotope without its rows.
FloatZono aux_zonotope(const FloatConZono &K) { return {K.c, K.G, K.e}; }

/// The zonotope as a set without rows (Zonotope.conZonotope).
FloatConZono aux_con(const FloatZono &Z) { return {Z.c, Z.G, {}, {}, Z.e}; }


// The rows that two sets agree in -----------------------------------------------------------------

/// The Gauss-Jordan inverse of the (q, q) matrix without pivoting (Zonotope.basisInverse); any
/// result is checked by its use.
Rows aux_inverse(Rows A) {
    const std::size_t q = A.size();
    Rows B(q, HostVec(q, 0.0));
    for (std::size_t i = 0; i < q; ++i) {
        B[i][i] = 1.0;
    }
    for (std::size_t k = 0; k < q; ++k) {
        const double p = A[k][k];
        HostVec row_a = A[k], row_b = B[k];
        for (std::size_t j = 0; j < q; ++j) {
            row_a[j] = row_a[j] / p;
            row_b[j] = row_b[j] / p;
        }
        // the column k cleared from every other row
        for (std::size_t i = 0; i < q; ++i) {
            const double f = A[i][k];
            for (std::size_t j = 0; j < q; ++j) {
                const double fa = f * row_a[j], fb = f * row_b[j];
                A[i][j] = i == k ? row_a[j] : A[i][j] - fa;
                B[i][j] = i == k ? row_b[j] : B[i][j] - fb;
            }
        }
    }
    return B;
}

/// Ae' (Ae Ae')^-1, one vector per factor (Zonotope.rightInvCandidate).
Rows aux_right_inverse(const Rows &Ae, std::size_t h) {
    const std::size_t q = Ae.size();
    Rows gram(q, HostVec(q));
    for (std::size_t i = 0; i < q; ++i) {
        for (std::size_t j = 0; j < q; ++j) {
            gram[i][j] = priv_float_dot(Ae[i], Ae[j]);
        }
    }
    const Rows inverse = aux_inverse(std::move(gram));
    Rows M(h, HostVec(q));
    for (std::size_t j = 0; j < h; ++j) {
        const HostVec column = aux_row(Ae, j);
        for (std::size_t i = 0; i < q; ++i) {
            M[j][i] = priv_float_dot(column, aux_row(inverse, i));
        }
    }
    return M;
}

/// The bound of |M|_inf / (1 - |I - Ae M|_inf) (Zonotope.rightInvGain); none if M is no inverse.
std::optional<double> aux_gain(const Rows &Ae, const Rows &M) {
    const auto q = int64_t(Ae.size());
    std::vector<HostVec> columns;
    columns.reserve(Ae.size());
    for (std::size_t j = 0; j < Ae.size(); ++j) {
        columns.push_back(aux_row(M, j));
    }
    const double defect = lean_max_over(q, [&](int64_t i) {
        return lean_sum(q, [&](int64_t j) {
            const double x =
                (i == j ? 1.0 : 0.0) - priv_float_dot(Ae[std::size_t(i)], columns[std::size_t(j)]);
            return lean_maximum(lean_absolute(x), lean_absolute(x));
        });
    });
    const double d = 1.0 - defect;
    if (!(0.0 < d)) {
        return std::nullopt;
    }
    const double size = lean_max_over(int64_t(M.size()), [&](int64_t j) {
        return lean_sum(
            q, [&](int64_t i) { return lean_absolute(M[std::size_t(j)][std::size_t(i)]); });
    });
    return size / d;
}

/// The largest move of the factors that puts them on the equalities, whose residuals are at most
/// eps (HPolytope.anchorEqsInBox); none without a certified right inverse and a point inside.
std::optional<double> aux_anchor_move(const HostRows &P, const HostVec &eps, std::size_t h) {
    const Rows M = aux_right_inverse(P.Ae, h);
    const std::optional<double> gain = aux_gain(P.Ae, M);
    if (!gain) {
        return std::nullopt;
    }
    // the candidate M be, and its residual on the equalities
    HostVec point(h);
    for (std::size_t j = 0; j < h; ++j) {
        point[j] = priv_float_dot(M[j], P.be);
    }
    const double residual = lean_max_over(int64_t(P.Ae.size()), [&](int64_t i) {
        const std::size_t k = std::size_t(i);
        const double x = priv_float_dot(P.Ae[k], point);
        return lean_maximum(x - P.be[k], P.be[k] - x);
    });
    // how far inside the unit box its correction stays
    const double inside =
        1.0 - (lean_max_over(int64_t(h),
                             [&](int64_t j) { return lean_absolute(point[std::size_t(j)]); }) +
               *gain * residual);
    // the step onto the equalities, then the pull back into the box
    const double rho =
        *gain * lean_max_over(int64_t(eps.size()), [&](int64_t i) { return eps[std::size_t(i)]; });
    const double move = rho + (rho / inside) * ((1.0 + 1.0) + rho);
    return 0.0 < inside ? std::optional(move) : std::nullopt;
}

/// The set with the rows lo <= A x <= hi (ConZonotope.anchorSlab): as the equalities A x = hi where
/// they are certified, their residual paid by the slacks and the box; else as the two halves.
FloatConZono aux_anchor_slab(FloatConZono K, const Rows &A, const HostVec &lo, const HostVec &hi) {
    HostRows Q = K.P;
    Q.Ae.insert(Q.Ae.end(), A.begin(), A.end());
    Q.be.insert(Q.be.end(), hi.begin(), hi.end());
    // the old equalities hold exactly, the new ones within hi - lo
    HostVec eps(K.P.be.size(), 0.0);
    for (std::size_t i = 0; i < hi.size(); ++i) {
        eps.push_back(hi[i] - lo[i]);
    }
    if (const std::optional<double> move = aux_anchor_move(Q, eps, K.G.size())) {
        for (std::size_t k = 0; k < Q.A.size(); ++k) {
            const double size = lean_sum(int64_t(Q.A[k].size()), [&](int64_t j) {
                return lean_absolute(Q.A[k][std::size_t(j)]);
            });
            K.slack[k] = lean_absolute(K.slack[k]) + size * *move;
        }
        for (std::size_t i = 0; i < K.c.size(); ++i) {
            const double size = lean_sum(int64_t(K.G.size()), [&](int64_t j) {
                return lean_absolute(K.G[std::size_t(j)][i]);
            });
            K.e.first[i] = K.e.first[i] - size * *move;
            K.e.second[i] = K.e.second[i] + size * *move;
        }
        K.P = std::move(Q);
        return K;
    }
    // no certificate: A x <= hi, then -A x <= -lo
    for (std::size_t i = 0; i < hi.size(); ++i) {
        K.P.A.push_back(A[i]);
        K.P.b.push_back(hi[i]);
    }
    for (std::size_t i = 0; i < lo.size(); ++i) {
        K.P.A.push_back(priv_float_negated(A[i]));
        K.P.b.push_back(-lo[i]);
    }
    K.slack.resize(K.P.b.size(), 0.0);
    return K;
}

/// The set intersected with a zonotope (ConZonotope.intersection): new factors for Z, on which both
/// sets agree up to their error boxes.
FloatConZono aux_intersection(FloatConZono K, const FloatZono &Z) {
    const std::size_t n = K.c.size(), h = K.G.size(), more = Z.G.size();
    // the rows G1 x1 - G2 x2 = c2 - c1 with the new factors x2
    Rows A(n);
    HostVec lo(n), hi(n);
    for (std::size_t i = 0; i < n; ++i) {
        A[i] = aux_row(K.G, i);
        for (const HostVec &g : Z.G) {
            A[i].push_back(-g[i]);
        }
        const double d = Z.c[i] - K.c[i];
        lo[i] = d + (Z.e.first[i] - K.e.second[i]);
        hi[i] = d + (Z.e.second[i] - K.e.first[i]);
    }
    // the new factors move no point and are free in the old rows
    K.G.resize(h + more, HostVec(n, 0.0));
    for (Rows *rows : {&K.P.A, &K.P.Ae}) {
        for (HostVec &row : *rows) {
            row.resize(h + more, 0.0);
        }
    }
    return aux_anchor_slab(std::move(K), A, lo, hi);
}


// The boxes ---------------------------------------------------------------------------------------

/// The slack |s| of each row added to b (HPolytope.bSlackU).
HostVec aux_widened(const FloatConZono &K) {
    HostVec b = K.P.b;
    for (std::size_t i = 0; i < b.size(); ++i) {
        b[i] = b[i] + lean_absolute(K.slack[i]);
    }
    return b;
}

/// The box by Fourier-Motzkin passes (ConZonotope.intervalTight): c + e + G J, J the ranges that
/// the rows leave the factors.
Box aux_box_fm(const FloatConZono &K, int passes) {
    // the rows, then each equality as its two halves
    FactorRows rows;
    rows.h = int64_t(K.G.size());
    rows.a = aux_flat(K.P.A);
    rows.r = aux_widened(K);
    for (const double sign : {1.0, -1.0}) {
        for (std::size_t i = 0; i < K.P.be.size(); ++i) {
            const HostVec row = sign > 0 ? K.P.Ae[i] : priv_float_negated(K.P.Ae[i]);
            rows.a.insert(rows.a.end(), row.begin(), row.end());
            rows.r.push_back(sign * K.P.be[i]);
        }
    }
    const FactorBox J = priv_contract_factors(rows, passes);
    // the box of G J
    const FloatZono factors = priv_float_of_box({J.lo, J.hi});
    HostVec G;
    for (std::size_t i = 0; i < K.c.size(); ++i) {
        const HostVec row = aux_row(K.G, i);
        G.insert(G.end(), row.begin(), row.end());
    }
    Box I{HostVec(K.c.size(), 0.0), HostVec(K.c.size(), 0.0)};
    if (!K.G.empty()) {
        I = priv_float_box(priv_float_map(G, factors));
    }
    // the center with the error box
    for (std::size_t i = 0; i < K.c.size(); ++i) {
        I.first[i] = I.first[i] + (K.c[i] + K.e.first[i]);
        I.second[i] = I.second[i] + (K.c[i] + K.e.second[i]);
    }
    return I;
}

/// A matrix of the rows with `cols` columns.
CORA_FROM_NUMBERS Tensor aux_matrix(const Rows &rows, std::size_t cols) {
    return Tensor::from_data(aux_flat(rows), {int64_t(rows.size()), int64_t(cols)});
}

/// A vector as a tensor.
CORA_FROM_NUMBERS Tensor aux_vector(const HostVec &v) {
    return Tensor::from_data(v, {int64_t(v.size())});
}

/// The box of the bounds that multipliers of the linear programs prove
/// (ConZonotope.intervalCertWith), widened by the error box; inverted if the set is proved empty.
Box aux_box_cert(const FloatConZono &K) {
    const std::size_t n = K.c.size(), h = K.G.size();
    const ConZonotope::Cut cut{aux_vector(K.c),       aux_matrix(K.G, n),
                               aux_matrix(K.P.Ae, h), aux_vector(K.P.be),
                               aux_matrix(K.P.A, h),  aux_vector(aux_widened(K))};
    const std::optional<ConZonotope::Certificate> w = cut.certificate();
    // no certificate: the empty box [1, 0]; ends at infinity would be swapped to the whole space
    if (!w) {
        return {HostVec(n, 1.0), HostVec(n, 0.0)};
    }
    const Interval nominal = cut.interval_cert(*w);
    Box I{nominal.inf().data(), nominal.sup().data()};
    for (std::size_t i = 0; i < n; ++i) {
        I.first[i] = I.first[i] + K.e.first[i];
        I.second[i] = I.second[i] + K.e.second[i];
    }
    return I;
}


// The ranges of the factors -----------------------------------------------------------------------

/// What the row a x <= b leaves the factor j beside the others in their ranges
/// (ConZonotope.step_narrowLe); false if nothing is left.
bool aux_narrow(const HostVec &a, double b, std::size_t j, FactorBox &range) {
    // the least value of the other terms, summed from the first
    double least = 0.0;
    for (std::size_t k = 0; k < a.size(); ++k) {
        if (k != j) {
            least = least + lean_mul_lo(a[k], a[k], range.lo[k], range.hi[k]);
        }
    }
    const double rest = b - least;
    // the quotient by the sign of a_j, through the reciprocal of a_j
    if (0.0 < a[j]) {
        const double r = 1.0 / a[j];
        range.hi[j] = lean_minimum(range.hi[j], lean_mul_hi(rest, rest, r, r));
    } else if (a[j] < 0.0) {
        const double r = -(1.0 / -a[j]);
        range.lo[j] = lean_maximum(range.lo[j], lean_mul_lo(rest, rest, r, r));
    }
    return !(range.hi[j] < range.lo[j]);
}

/// The zonotope over the ranges of its factors, which are moved and scaled to [-1, 1]
/// (ConZonotope.rescale without its rows).
FloatZono aux_rescaled(const FloatZono &Z, const FactorBox &range) {
    const std::size_t n = Z.c.size(), h = Z.G.size();
    HostVec mid(h), radius(h);
    for (std::size_t j = 0; j < h; ++j) {
        mid[j] = lean_half(range.hi[j] + range.lo[j]);
        radius[j] = lean_maximum(range.hi[j] - mid[j], mid[j] - range.lo[j]);
    }
    // c + G mid, and G times the radii; their rounding is 0 at nearest
    FloatZono out = Z;
    for (std::size_t i = 0; i < n; ++i) {
        out.c[i] = Z.c[i] + priv_float_dot(aux_row(Z.G, i), mid);
        const double gap = out.c[i] - out.c[i];
        out.e.first[i] = Z.e.first[i] + gap;
        out.e.second[i] = Z.e.second[i] + gap;
        for (std::size_t j = 0; j < h; ++j) {
            out.G[j][i] = Z.G[j][i] * radius[j];
        }
    }
    return out;
}

/// The row a x <= b with its slack on the factors of the set: a G, and b - a c plus the rounding of
/// the row and the error box.
void aux_add_row(FloatConZono &K, const HostVec &a, double b) {
    HostVec row(K.G.size());
    double gap = 0.0;
    for (std::size_t j = K.G.size(); j-- > 0;) {
        row[j] = priv_float_dot(a, K.G[j]);
        gap = lean_absolute(row[j] - row[j]) + gap;
    }
    // the most that -a e adds over the error box
    const HostVec minus = priv_float_negated(a);
    const double error = lean_sum(int64_t(minus.size()), [&](int64_t j) {
        const std::size_t k = std::size_t(j);
        return lean_maximum(minus[k] * K.e.second[k], minus[k] * K.e.first[k]);
    });
    K.P.b.push_back(((b - priv_float_dot(a, K.c)) + gap) + error);
    K.P.A.push_back(std::move(row));
    K.slack.push_back(0.0);
}

/// The box I met with J.
Box aux_met(Box I, const Box &J) {
    for (std::size_t i = 0; i < I.first.size(); ++i) {
        I.first[i] = lean_maximum(I.first[i], J.first[i]);
        I.second[i] = lean_minimum(I.second[i], J.second[i]);
    }
    return I;
}

/// Narrows each factor by each row, slacks included; false if a factor has no value left.
bool aux_narrow_all(const FloatConZono &K, FactorBox &range) {
    for (std::size_t i = 0; i < K.P.A.size(); ++i) {
        for (std::size_t j = 0; j < K.G.size(); ++j) {
            if (!aux_narrow(K.P.A[i], K.P.b[i] + lean_absolute(K.slack[i]), j, range)) {
                return false;
            }
        }
    }
    return true;
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The rows and the cuts ---------------------------------------------------------------------------

HostRows priv_float_rows(const Polytope &P) {
    // 1. the constraints of the polytope
    const Polytope::Constraints H = P.constraints();
    // 2. row by row on the host
    return {aux_split(H.A), priv_host_rows(H.b), aux_split(H.Ae), priv_host_rows(H.be)};
}

FloatConZono priv_float_all(const FloatBundle &B) {
    // 1. the first member
    FloatConZono K = aux_con(B.front());
    // 2. intersected with each of the others in turn
    for (std::size_t i = 1; i < B.size(); ++i) {
        K = aux_intersection(std::move(K), B[i]);
    }
    // 3. the intersection
    return K;
}

FloatConZono priv_float_cut(FloatConZono K, const HostRows &guard) {
    // 1. the inequalities
    for (std::size_t i = 0; i < guard.A.size(); ++i) {
        aux_add_row(K, guard.A[i], guard.b[i]);
    }
    // 2. the equalities as upper bounds
    for (std::size_t i = 0; i < guard.Ae.size(); ++i) {
        aux_add_row(K, guard.Ae[i], guard.be[i]);
    }
    // 3. and as lower bounds
    for (std::size_t i = 0; i < guard.Ae.size(); ++i) {
        aux_add_row(K, priv_float_negated(guard.Ae[i]), -guard.be[i]);
    }
    // 4. the cut set
    return K;
}

FloatConZono priv_float_map(const HostVec &M, const FloatConZono &K) {
    // 1. the zonotope under M
    FloatZono Z = priv_float_map(M, aux_zonotope(K));
    // 2. with the same rows on the factors
    return {std::move(Z.c), std::move(Z.G), K.P, K.slack, std::move(Z.e)};
}


// The enclosures ----------------------------------------------------------------------------------

Box priv_float_box(const FloatConZono &K, alg::CutBox method, int fm_passes) {
    // 1. the passes alone
    if (method == alg::CutBox::fm) {
        return aux_box_fm(K, fm_passes);
    }
    // 2. the multipliers of the linear programs alone, or met with the passes
    const Box I = aux_box_cert(K);
    return method == alg::CutBox::cert ? I : aux_met(I, aux_box_fm(K, fm_passes));
}

std::optional<FloatZono> priv_float_tighten(const FloatZono &Z, const HostRows &guard) {
    // 1. the rows of the guard on the factors of Z
    const FloatConZono K = priv_float_cut(aux_con(Z), guard);
    // 2. the ranges of the factors, narrowed from the unit box; the zonotope over them
    FactorBox range{HostVec(Z.G.size(), -1.0), HostVec(Z.G.size(), 1.0)};
    return aux_narrow_all(K, range) ? std::optional(aux_rescaled(Z, range)) : std::nullopt;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
