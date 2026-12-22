// priv_containment_sadraddini_tedrake - zonotope in zonotope, a sufficient test and its check
//
// The inner zonotope (c_in, G_in) lies in the outer one if G_in = G_out Gamma and
// c_in - c_out = G_out beta with |[Gamma beta]|_inf (the largest absolute row sum) at most 1
// (Sadraddini and Tedrake, CDC 2019, Thm. 3). A linear program that minimizes that row sum suggests
// the witness [Gamma beta]; a true answer comes only from priv_contains_zonotope, a check
// in directed rounding that is proved sound; a set that touches the boundary of the other fails it.
// The row sum alone, the solver's word within its tolerance, is priv_containment_scaling.
//
// That check takes a right inverse H of G_out and tests Gamma = H G_in. To test any Gamma, the sets
// get further coordinates: with rows R that make [G_out; R] invertible, the lifted sets
//   (c_in, G_in) with the rows (R beta, R Gamma)   and   (c_out, G_out) with the rows (0, R)
// have H = [G_out; R]^-1 with H [G_in; R Gamma] = Gamma. Containment of the lifted sets gives that
// of their projections, the given sets. R picks the generators outside a basis, without rounding.
//
// Syntax:
//           bool res = priv_containment_sadraddini_tedrake(inner, outer);
//           double scaling = priv_containment_scaling(inner, outer);
//           bool res = priv_contains_witness(outer, inner, Gamma);
//           bool res = priv_contains_zonotope(outer, inner, H);
//
// Inputs:
//           inner - the zonotope that is to lie in outer
//           outer - a zonotope
//           Gamma - the suggested witness [Gamma beta] (m_out x (m_in + 1), row-major)
//           H - a suggested right inverse of the generators of outer (m_out x n, row-major)
//
// Outputs:
//           res - true only if inner is proved to be in outer; false proves nothing
//           scaling - the least row sum; up to 1 the solver finds inner in outer
//
// See also: priv_containment_vertex_enumeration
//
// References:
//    [1] S. Sadraddini, R. Tedrake. "Linear encodings for polytope containment problems", CDC
//        2019.
//    [2] A. Kulmburg, L. Schaefer, M. Althoff. "Approximability of the containment problem for
//        zonotopes and ellipsotopes", IEEE TAC, 2025.

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@zonotope/private/priv_zonotopeContainment_SadraddiniTedrake.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/linprog.h"
#include "global/scalar_interval.h"
#include "sets/zonotope/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using cora::detail::add_down;
using cora::detail::add_up;
using cora::detail::div_down;
using cora::detail::mul_down;
using cora::detail::mul_up;
using cora::detail::sub_down;
using cora::detail::sub_up;


// Exact changes of coordinates --------------------------------------------------------------------

/// Whether the coordinate i of the two sets can be shifted by the center of outer without rounding.
bool aux_exact_difference(double a, double b) {
    const double lo = sub_down(a, b);
    return lo == sub_up(a, b);
}

/// The exponent of the power of two that brings the row of G_out into [1, 2), as far as the values
/// of the coordinate in both sets stay exact; 0 for a row of zeros or of values that are not
/// finite.
int aux_exponent(const std::vector<double> &outer_row, const std::vector<double> &all) {
    double largest_out = 0, largest = 0, smallest = 0;
    for (const double x : outer_row) {
        largest_out = std::max(largest_out, std::abs(x));
    }
    for (const double x : all) {
        if (!std::isfinite(x)) {
            return 0;
        }
        largest = std::max(largest, std::abs(x));
        if (x != 0 && (smallest == 0 || std::abs(x) < smallest)) {
            smallest = std::abs(x);
        }
    }
    if (largest_out == 0) {
        return 0;
    }
    const int wanted = -std::ilogb(largest_out);
    return wanted > 0 ? std::min(wanted, 1023 - std::ilogb(largest))
                      : std::max(wanted, std::min(0, -1022 - std::ilogb(smallest)));
}

/// The inner and the outer set in coordinates in which the numbers are of the size one: every
/// coordinate is shifted by the center of outer where that is exact, and multiplied by a power of
/// two. The new sets contain each other exactly if the given ones do.
std::pair<HostZonotope, HostZonotope> aux_normalized(HostZonotope inner, HostZonotope outer) {
    for (int64_t i = 0; i < outer.n; ++i) {
        if (aux_exact_difference(inner.c[i], outer.c[i])) {
            inner.c[i] -= outer.c[i];
            outer.c[i] = 0.0;
        }
        const std::vector<double> row(outer.G.begin() + i * outer.m,
                                      outer.G.begin() + (i + 1) * outer.m);
        std::vector<double> all = row;
        all.insert(all.end(), inner.G.begin() + i * inner.m, inner.G.begin() + (i + 1) * inner.m);
        all.push_back(inner.c[i]);
        all.push_back(outer.c[i]);
        // the values of the coordinate in both sets
        const int e = aux_exponent(row, all);
        inner.c[i] = std::ldexp(inner.c[i], e);
        outer.c[i] = std::ldexp(outer.c[i], e);
        for (int64_t j = 0; j < outer.m; ++j) {
            outer.G[i * outer.m + j] = std::ldexp(outer.G[i * outer.m + j], e);
        }
        for (int64_t j = 0; j < inner.m; ++j) {
            inner.G[i * inner.m + j] = std::ldexp(inner.G[i * inner.m + j], e);
        }
    }
    return {std::move(inner), std::move(outer)};
}

/// The set without the generators that are exactly zero.
HostZonotope aux_without_zeros(const HostZonotope &Z) {
    std::vector<int64_t> kept;
    for (int64_t j = 0; j < Z.m; ++j) {
        bool zero = true;
        for (int64_t i = 0; i < Z.n; ++i) {
            zero = zero && Z.G[i * Z.m + j] == 0;
        }
        if (!zero) {
            kept.push_back(j);
        }
    }
    HostZonotope out{Z.n, int64_t(kept.size()), Z.c, {}};
    for (int64_t i = 0; i < Z.n; ++i) {
        for (const int64_t j : kept) {
            out.G.push_back(Z.G[i * Z.m + j]);
        }
    }
    return out;
}

/// Whether the interval enclosure of inner may lie in that of outer: every coordinate reaches as
/// far. A false needs no proof: it only saves the program.
bool aux_boxes_nested(const HostZonotope &inner, const HostZonotope &outer) {
    for (int64_t i = 0; i < outer.n; ++i) {
        double reach_in = std::abs(inner.c[i] - outer.c[i]), reach_out = 0;
        for (int64_t j = 0; j < inner.m; ++j) {
            reach_in += std::abs(inner.G[i * inner.m + j]);
        }
        for (int64_t j = 0; j < outer.m; ++j) {
            reach_out += std::abs(outer.G[i * outer.m + j]);
        }
        if (!(reach_in <= reach_out) || !std::isfinite(reach_out)) {
            return false;
        }
    }
    return true;
}


// The program -------------------------------------------------------------------------------------

/// The inner generators and the offset of the centers as one matrix (n x (m + 1), row-major).
std::vector<double> aux_inner_matrix(const HostZonotope &inner, const HostZonotope &outer) {
    const int64_t n = inner.n, mi = inner.m + 1;
    std::vector<double> Gin(std::size_t(n * mi));
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j + 1 < mi; ++j) {
            Gin[i * mi + j] = inner.G[i * inner.m + j];
        }
        Gin[i * mi + mi - 1] = inner.c[i] - outer.c[i];
    }
    return Gin;
}

/// The program with the variables Gamma (mc x mi, column by column), Lambda (the same) and tau,
/// minimizing tau.
LinProg aux_program(int64_t block) {
    LinProg lp;
    lp.n = int(2 * block + 1);
    lp.f.assign(lp.n, 0.0);
    lp.f.back() = 1.0;
    return lp;
}

/// The equalities G_out Gamma = G_in, column by column.
void aux_add_equalities(LinProg &lp, const HostZonotope &outer, const std::vector<double> &Gin,
                        int64_t n, int64_t mi) {
    const int64_t mc = outer.m;
    for (int64_t j = 0; j < mi; ++j) {
        for (int64_t i = 0; i < n; ++i) {
            std::vector<double> row(lp.n, 0.0);
            for (int64_t k = 0; k < mc; ++k) {
                row[j * mc + k] = outer.G[i * mc + k];
            }
            lp.Aeq.insert(lp.Aeq.end(), row.begin(), row.end());
            lp.beq.push_back(Gin[i * mi + j]);
        }
    }
}

/// The inequalities |Gamma| <= Lambda, as Gamma - Lambda <= 0 and -Gamma - Lambda <= 0.
void aux_add_absolute_values(LinProg &lp, int64_t block) {
    for (int64_t v = 0; v < block; ++v) {
        for (const double sign : {1.0, -1.0}) {
            std::vector<double> row(lp.n, 0.0);
            row[v] = sign;
            row[block + v] = -1.0;
            lp.Aineq.insert(lp.Aineq.end(), row.begin(), row.end());
            lp.bineq.push_back(0.0);
        }
    }
}

/// The inequalities that the row sums of Lambda are at most tau.
void aux_add_row_sums(LinProg &lp, int64_t block, int64_t mc, int64_t mi) {
    for (int64_t k = 0; k < mc; ++k) {
        std::vector<double> row(lp.n, 0.0);
        for (int64_t j = 0; j < mi; ++j) {
            row[block + j * mc + k] = 1.0;
        }
        row.back() = -1.0;
        lp.Aineq.insert(lp.Aineq.end(), row.begin(), row.end());
        lp.bineq.push_back(0.0);
    }
}

/// The program in Gamma, Lambda and tau: G_out Gamma = G_in, |Gamma| <= Lambda, row sums tau; its
/// rows scaled by powers of two for the absolute tolerances of the solver.
LinProg aux_containment_program(const HostZonotope &inner, const HostZonotope &outer) {
    const int64_t mi = inner.m + 1, mc = outer.m, block = mc * mi;
    LinProg lp = aux_program(block);
    aux_add_equalities(lp, outer, aux_inner_matrix(inner, outer), inner.n, mi);
    aux_add_absolute_values(lp, block);
    aux_add_row_sums(lp, block, mc, mi);
    return linprog_scale_rows(lp);
}

/// The witness [Gamma beta] (m_out x (m_in + 1), row-major) of the least row sum that the solver
/// finds; empty if it finds none.
std::vector<double> aux_suggest(const HostZonotope &inner, const HostZonotope &outer) {
    // 1. the solution of the program
    const int64_t mi = inner.m + 1, mc = outer.m;
    const LinProgResult r = linprog(aux_containment_program(inner, outer));
    if (r.status != LinProgResult::Status::optimal) {
        return {};
    }
    // 2. its first variables, column by column
    std::vector<double> Gamma(std::size_t(mc * mi), 0.0);
    for (int64_t j = 0; j < mi; ++j) {
        for (int64_t k = 0; k < mc; ++k) {
            Gamma[k * mi + j] = r.x[std::size_t(j * mc + k)];
        }
    }
    return Gamma;
}


// The lifting -------------------------------------------------------------------------------------

/// The generators outside a basis of the space, by an elimination that pivots over all entries left
/// of G (n x m); more than m - n of them if G does not span the space.
std::vector<int64_t> aux_outside_basis(std::vector<double> G, int64_t n, int64_t m) {
    std::vector<bool> row_done(std::size_t(n), false), in_basis(std::size_t(m), false);
    for (int64_t step = 0; step < std::min(n, m); ++step) {
        // the largest entry of the rows and generators left
        int64_t p = -1, q = -1;
        double best = 0;
        for (int64_t i = 0; i < n; ++i) {
            for (int64_t j = 0; j < m && !row_done[i]; ++j) {
                if (!in_basis[j] && std::abs(G[i * m + j]) > best) {
                    best = std::abs(G[i * m + j]);
                    p = i;
                    q = j;
                }
            }
        }
        if (p < 0) {
            break;
        }
        // its generator joins the basis and is cleared from the rows left
        row_done[p] = in_basis[q] = true;
        for (int64_t i = 0; i < n; ++i) {
            const double f = row_done[i] ? 0.0 : G[i * m + q] / G[p * m + q];
            for (int64_t j = 0; j < m && f != 0; ++j) {
                G[i * m + j] -= f * G[p * m + j];
            }
        }
    }
    // the generators that never were a pivot
    std::vector<int64_t> outside;
    for (int64_t j = 0; j < m; ++j) {
        if (!in_basis[j]) {
            outside.push_back(j);
        }
    }
    return outside;
}

/// The inverse of A (m x m) by Gauss-Jordan elimination with row pivoting; empty if singular.
std::vector<double> aux_inverse(std::vector<double> A, int64_t m) {
    std::vector<double> B(std::size_t(m * m), 0.0);
    for (int64_t i = 0; i < m; ++i) {
        B[i * m + i] = 1.0;
    }
    for (int64_t k = 0; k < m; ++k) {
        int64_t p = k;
        for (int64_t i = k + 1; i < m; ++i) {
            p = std::abs(A[i * m + k]) > std::abs(A[p * m + k]) ? i : p;
        }
        if (!(std::abs(A[p * m + k]) > 0)) {
            return {};
        }
        std::swap_ranges(A.begin() + p * m, A.begin() + (p + 1) * m, A.begin() + k * m);
        std::swap_ranges(B.begin() + p * m, B.begin() + (p + 1) * m, B.begin() + k * m);
        // the pivot row to a unit pivot, then cleared from every other row
        const double pivot = A[k * m + k];
        for (int64_t j = 0; j < m; ++j) {
            A[k * m + j] /= pivot;
            B[k * m + j] /= pivot;
        }
        for (int64_t i = 0; i < m; ++i) {
            const double f = i == k ? 0.0 : A[i * m + k];
            for (int64_t j = 0; j < m && f != 0; ++j) {
                A[i * m + j] -= f * A[k * m + j];
                B[i * m + j] -= f * B[k * m + j];
            }
        }
    }
    return B;
}

/// Whether the matrix has `size` entries, all finite.
bool aux_is_finite(const std::vector<double> &A, int64_t size) {
    return int64_t(A.size()) == size &&
           std::all_of(A.begin(), A.end(), [](double x) { return std::isfinite(x); });
}

/// The rows (R, 0) that the lifting adds to the outer set of h generators: a unit row for each of
/// the generators `outside` a basis.
std::vector<std::vector<double>> aux_unit_rows(const std::vector<int64_t> &outside, int64_t h) {
    std::vector<std::vector<double>> rows;
    for (const int64_t k : outside) {
        rows.emplace_back(std::size_t(h + 1), 0.0);
        rows.back()[std::size_t(k)] = 1.0;
    }
    return rows;
}

/// The rows (R Gamma, R beta) that it adds to the inner set: the rows `outside` of [Gamma beta],
/// which has mi columns.
std::vector<std::vector<double>> aux_rows_of(const std::vector<double> &Gamma,
                                             const std::vector<int64_t> &outside, int64_t mi) {
    std::vector<std::vector<double>> rows;
    rows.reserve(outside.size());
    for (const int64_t k : outside) {
        rows.emplace_back(Gamma.begin() + k * mi, Gamma.begin() + (k + 1) * mi);
    }
    return rows;
}

/// The set Z with one more coordinate per row of `rows`, which has the values of the generators of
/// Z and then that of its center.
HostZonotope aux_lift(const HostZonotope &Z, const std::vector<std::vector<double>> &rows) {
    HostZonotope lifted = Z;
    lifted.n += int64_t(rows.size());
    for (const std::vector<double> &row : rows) {
        lifted.G.insert(lifted.G.end(), row.begin(), row.end() - 1);
        lifted.c.push_back(row.back());
    }
    return lifted;
}


// Rounded sums ------------------------------------------------------------------------------------

/// The larger of two values, NaN if one of them is.
double aux_maximum(double a, double b) { return a <= b ? b : (b < a ? a : a + b); }

/// The sum f(0) + (f(1) + (... + (f(count - 1) + 0))), every addition rounded up or down.
template <class F>
double aux_sum(int64_t count, bool up, const F &f) {
    double sum = 0.0;
    for (int64_t k = count; k-- > 0;) {
        sum = up ? add_up(f(k), sum) : add_down(f(k), sum);
    }
    return sum;
}

/// The entry (i, j) of A B, A (. x inner) and B (inner x cols) row-major, rounded up or down.
double aux_entry(const std::vector<double> &A, const std::vector<double> &B, int64_t inner,
                 int64_t cols, int64_t i, int64_t j, bool up) {
    return aux_sum(inner, up, [&](int64_t l) {
        const double a = A[i * inner + l], b = B[l * cols + j];
        return up ? mul_up(a, b) : mul_down(a, b);
    });
}

/// A bound of |a - (A B)_ij| (CORALean: step_mulResidual, step_rightInvResidual).
double aux_residual(double a, const std::vector<double> &A, const std::vector<double> &B,
                    int64_t inner, int64_t cols, int64_t i, int64_t j) {
    return aux_maximum(std::abs(sub_down(a, aux_entry(A, B, inner, cols, i, j, true))),
                       std::abs(sub_up(a, aux_entry(A, B, inner, cols, i, j, false))));
}

/// The largest of `count` values, NaN if one of them is; 0 for none.
template <class F>
double aux_largest(int64_t count, const F &f) {
    double largest = count > 0 ? f(count - 1) : 0.0;
    for (int64_t k = count - 1; k-- > 0;) {
        largest = aux_maximum(f(k), largest);
    }
    return largest;
}


// The check ---------------------------------------------------------------------------------------

/// The witness that the check forms from H, and the slack delta: half of 1 less the largest row sum
/// `used` of |[beta Gamma]| (CORALean: stBeta, stGamma, stUsed, stDelta).
struct Budget {
    std::vector<double> beta, Gamma, used;
    double delta = 0;
};

Budget aux_budget(const HostZonotope &outer, const HostZonotope &inner,
                  const std::vector<double> &H) {
    const int64_t n = outer.n, h = outer.m, m = inner.m;
    std::vector<double> offset(std::size_t(n), 0.0);
    for (int64_t l = 0; l < n; ++l) {
        offset[l] = sub_down(inner.c[l], outer.c[l]);
    }
    Budget b;
    for (int64_t k = 0; k < h; ++k) {
        b.beta.push_back(aux_entry(H, offset, n, 1, k, 0, false));
        for (int64_t j = 0; j < m; ++j) {
            b.Gamma.push_back(aux_entry(H, inner.G, n, m, k, j, false));
        }
        b.used.push_back(add_up(std::abs(b.beta[k]), aux_sum(m, true, [&](int64_t j) {
                                    return std::abs(b.Gamma[k * m + j]);
                                })));
    }
    b.delta = 0.5 * sub_down(1.0, aux_largest(h, [&](int64_t k) { return b.used[k]; }));
    return b;
}

/// The row sums of |H| (h x n), rounded up.
std::vector<double> aux_lengths(const std::vector<double> &H, int64_t h, int64_t n) {
    std::vector<double> lengths;
    lengths.reserve(std::size_t(h));
    for (int64_t k = 0; k < h; ++k) {
        lengths.push_back(
            aux_sum(n, true, [&](int64_t i) { return std::abs(H[std::size_t(k * n + i)]); }));
    }
    return lengths;
}

/// Whether every d with |d|_inf <= B is G_out gamma with |gamma|_inf <= delta (CORALean: ballCert):
/// 0 < B, the residual of G_out H at most 1/2, and 2 B |H_j|_1 at most delta. `lengths` are the row
/// sums of |H|.
bool aux_ball(const HostZonotope &outer, const std::vector<double> &H,
              const std::vector<double> &lengths, double B, double delta) {
    const int64_t n = outer.n, h = outer.m;
    // 1. strictly positive: by the margin of CORALean's ltStrict
    if (!(add_up(0.0, 0x1p-64) <= B)) {
        return false;
    }
    // 2. H is a right inverse up to 1/2
    const double residual = aux_largest(n, [&](int64_t i) {
        return aux_sum(n, true, [&](int64_t j) {
            return aux_residual(i == j ? 1.0 : 0.0, outer.G, H, h, n, i, j);
        });
    });
    if (!(residual <= 0.5)) {
        return false;
    }
    // 3. the coefficients that reach the box
    return std::all_of(lengths.begin(), lengths.end(),
                       [&](double length) { return mul_up(add_up(B, B), length) <= delta; });
}

/// What the witness leaves of coordinate i: the distance of the centers and the generators from
/// their images under G_out (CORALean: step_stLeftover, without error boxes).
double aux_leftover(const HostZonotope &outer, const HostZonotope &inner, const Budget &b,
                    int64_t i) {
    const int64_t h = outer.m, m = inner.m;
    const double lo = add_down(outer.c[i], aux_entry(outer.G, b.beta, h, 1, i, 0, false));
    const double hi = add_up(outer.c[i], aux_entry(outer.G, b.beta, h, 1, i, 0, true));
    const double center = aux_maximum(sub_up(inner.c[i], lo), sub_up(hi, inner.c[i]));
    return add_up(center, aux_sum(m, true, [&](int64_t j) {
                      return aux_residual(inner.G[i * m + j], outer.G, b.Gamma, h, m, i, j);
                  }));
}

/// Whether every row sum of the witness leaves the slack delta, and what it leaves of every
/// coordinate is at most B.
bool aux_fits(const HostZonotope &outer, const HostZonotope &inner, const Budget &b, double B) {
    for (const double used : b.used) {
        if (!(add_up(used, b.delta) <= 1.0)) {
            return false;
        }
    }
    for (int64_t i = 0; i < outer.n; ++i) {
        if (!(aux_leftover(outer, inner, b, i) <= B)) {
            return false;
        }
    }
    return true;
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool priv_contains_zonotope(const HostZonotope &outer, const HostZonotope &inner,
                            const std::vector<double> &H) {
    // 1. the witness H (c_in - c_out), H G_in and its slack delta
    const Budget b = aux_budget(outer, inner, H);
    // 2. the row sums of |H|
    const std::vector<double> lengths = aux_lengths(H, outer.m, outer.n);
    // 3. the half-width B of the box that the slack reaches
    const double M = aux_largest(outer.m, [&](int64_t k) { return lengths[std::size_t(k)]; });
    const double B = div_down(b.delta, add_up(add_up(M, M), add_up(M, M)));
    // 4. it is reached, and holds what the witness leaves
    return aux_ball(outer, H, lengths, B, b.delta) && aux_fits(outer, inner, b, B);
}

bool priv_contains_witness(const HostZonotope &outer, const HostZonotope &inner,
                           const std::vector<double> &Gamma) {
    // 1. the sizes of the witness
    const int64_t mi = inner.m + 1, h = outer.m;
    // 2. no witness, one with a NaN or an infinity, or an outer set that cannot span the space
    if (h < outer.n || !aux_is_finite(Gamma, h * mi)) {
        return false;
    }
    // 3. both sets in coordinates of the size one, exactly, and the generators outside a basis
    const auto [in, out] = aux_normalized(inner, outer);
    const std::vector<int64_t> outside = aux_outside_basis(out.G, out.n, h);
    // 4. a flat outer set has no basis
    if (int64_t(outside.size()) != h - outer.n) {
        return false;
    }
    // 5. the lifted sets, and the inverse that maps the inner one to Gamma
    const HostZonotope lifted = aux_lift(out, aux_unit_rows(outside, h));
    const std::vector<double> H = aux_inverse(lifted.G, h);
    // 6. the check on them
    return !H.empty() &&
           priv_contains_zonotope(lifted, aux_lift(in, aux_rows_of(Gamma, outside, mi)), H);
}

bool priv_containment_sadraddini_tedrake(const HostZonotope &inner, const HostZonotope &outer) {
    // 1. both sets without zero generators, in coordinates of the size one, without rounding
    const auto [in, out] = aux_normalized(aux_without_zeros(inner), aux_without_zeros(outer));
    // 2. an inner set that is wider than the outer one needs no program
    if (out.m == 0 || !aux_boxes_nested(in, out)) {
        return false;
    }
    // 3. the witness of the program, which only the check turns into an answer
    return priv_contains_witness(out, in, aux_suggest(in, out));
}

double priv_containment_scaling(const HostZonotope &inner, const HostZonotope &outer) {
    // 1. the program's solution
    const LinProgResult r = linprog(aux_containment_program(inner, outer));
    // 2. the least row sum, or infinity without a solution
    return r.status == LinProgResult::Status::optimal ? r.fval
                                                      : std::numeric_limits<double>::infinity();
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
