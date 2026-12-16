// priv_verify_zonotope_pass - one sound pass of verify's zonotope algorithm on a given grid
//
// Every rounded operation runs at nearest, in a fixed order: a sum over an index from the last
// index down (the products of interval matrices nest to the right), a fold over a list from its
// first element, and the maximum, minimum and absolute value such that the signs of zeros agree.
// The products of point matrices are point boxes at nearest, so one sum serves both ends; zero
// terms of a sum are skipped (a sum that starts at +0 is never -0, so a zero term changes no
// bit). Given a Lyapunov weight of A that the check of priv_krylov_lyapunov accepts (set_weight),
// the errors are also carried in it and the smaller of the two carries is kept.
//
// Syntax:
//           VerifyZonotopePass pass(sys);
//           auto steps = pass.run(specs, grid);
//
// Inputs:
//           sys - the system, its initial set and its input set on the host
//           specs - safe and unsafe sets
//           grid - the steps: size, whether it is computed in full, reduction budget
//
// Outputs:
//           steps - per step the output set and the flags of the specifications
//
// See also: priv_verify_zonotope_pass.h, priv_verify_ra_zonotope.cpp
//
// References:
//    [1] M. Wetzlinger et al. "Fully automated verification of linear systems using inner- and
//        outer-approximations of reachable sets", IEEE TAC, 2023.

// Authors:       Claude Opus 5.5
// Written:       19-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: contDynamics/@linearSys/private/priv_verifyRA_zonotope.m
// CORALean: ContDynamics/LinearSys/Operations/VerifyZonotopePassFloat.lean
// CORALean: ContDynamics/LinearSys/Operations/VerifySpecHoldsFloat.lean
// CORALean: ContDynamics/LinearSys/Operations/VerifyGirardReduceFloat.lean
// CORALean: ContDynamics/LinearSys/Operations/VerifyZonotopeWitnessFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/linear_sys/private/priv_verify_zonotope_pass.h"
#include "cora/global/sparse_matrix.h"
#include "cora/global/threads.h"
#include "dynamics/linear_sys/private/priv_krylov.h"
#include "dynamics/linear_sys/private/priv_krylov_rounding.h"
#include "dynamics/linear_sys/private/priv_verify_correction.h"
#include "dynamics/linear_sys/private/priv_verify_exp_ball.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Vec = std::vector<double>;
using Vecs = std::vector<std::vector<double>>;

// Sums, products and norms ------------------------------------------------------------------------

/// step_verifyScaledVecFloat: max(0, max_i x_i / s_i).
double aux_scaled_vec(const Vec &s, const Vec &x) {
    return lean_maximum(0.0,
                        lean_max_over(int64_t(s.size()), [&](int64_t i) { return x[i] / s[i]; }));
}

/// step_verifyScaledNormFloat: max(0, max_j sum_k (|m_jk| s_k) / s_j), row-major (n, n).
double aux_scaled_norm(const Vec &s, const Vec &M) {
    const auto n = int64_t(s.size());
    return lean_maximum(0.0, lean_max_over(n, [&](int64_t j) {
                            return lean_sum(n, [&](int64_t k) {
                                return (lean_absolute(M[std::size_t(j * n + k)]) * s[k]) / s[j];
                            });
                        }));
}

/// L R for row-major L (a, n) and R (n, b): each entry a sum over the inner index from the last
/// down, zero entries of L skipped. Rows in parallel for large products.
Vec aux_matmul(const Vec &L, const Vec &R, int64_t a, int64_t n, int64_t b) {
    Vec out(std::size_t(a * b), 0.0);
    [[maybe_unused]] const int threads = threads_for(a, static_cast<long long>(a) * n * b / 256);
#pragma omp parallel for num_threads(threads) schedule(static) if (threads > 1)
    for (int64_t i = 0; i < a; ++i) {
        double *row = &out[std::size_t(i * b)];
        for (int64_t k = n - 1; k >= 0; --k) {
            const double x = L[std::size_t(i * n + k)];
            if (x == 0) {
                continue;
            }
            const double *r = &R[std::size_t(k * b)];
            for (int64_t j = 0; j < b; ++j) {
                row[j] = x * r[j] + row[j];
            }
        }
    }
    return out;
}

/// The midpoint of [lo, hi] and the half-width about it (step_verifyMidFloat).
std::pair<double, double> aux_mid(double lo, double hi) {
    const double mid = lo + lean_half(hi - lo);
    return {mid, lean_maximum(hi - mid, mid - lo)};
}

/// step_verifyMulVecFloat of a point product: the midpoints and half-widths of M x, M (q, n).
std::pair<Vec, Vec> aux_mul_vec(const Vec &M, const Vec &x, int64_t q, int64_t n) {
    Vec mid(q), half(q);
    for (int64_t l = 0; l < q; ++l) {
        double sum = 0;
        for (int64_t k = n - 1; k >= 0; --k) {
            sum = M[std::size_t(l * n + k)] * x[k] + sum;
        }
        std::tie(mid[l], half[l]) = aux_mid(sum, sum);
    }
    return {std::move(mid), std::move(half)};
}


// The carry ---------------------------------------------------------------------------------------

/// The state of the pass at t_k (LinearSys.VerifyZonoState): the carried zonotope <c, G> (n, m)
/// and its scaled error h, Phi ~ e^{A t_k} and its error phi, the input's generators, box and
/// error.
struct State {
    Vec c, G;
    double h = 0;
    Vec Phi;
    double phi = 0;
    Vecs P;
    Vec b;
    double rho = 0;
    double beta = 0, psi = 0;  ///< the errors of the zonotope and of Phi in the Lyapunov weight
    double loc1 = 0, loc2 = 0; ///< the step's local errors (step_verifyZonoLocalFloat), scratch
};

/// step_verifyZonoMagFloat: |c| + sum_j |g_j|.
Vec aux_mag(const State &st, int64_t n, int64_t m) {
    Vec out(n);
    for (int64_t l = 0; l < n; ++l) {
        out[l] = lean_absolute(st.c[l]) + lean_sum(m, [&](int64_t j) {
                     return lean_absolute(st.G[std::size_t(l * m + j)]);
                 });
    }
    return out;
}

/// The magnitude row sums of a point matrix X (n, p): sum_j |x_lj|, from the last.
double aux_row_mag(const Vec &X, int64_t l, int64_t p) {
    return lean_sum(p, [&](int64_t j) { return lean_absolute(X[std::size_t(l * p + j)]); });
}

/// step_verifyZonoCarryFloat: the zonotope D <c, G> + w carried to t_{k+1}, D Phi, their errors.
State aux_carry(const Vec &s, const Vec &D, double r, const Vec &w_lo, const Vec &w_hi,
                const State &st, int64_t n, int64_t m) {
    const double norm_e = aux_scaled_norm(s, D) + r; // >= ||e^{A dt}||
    State out = st;
    const Vec Dc = aux_matmul(D, st.c, n, n, 1);
    out.G = aux_matmul(D, st.G, n, n, m);
    Vec gap(n);
    out.c.assign(n, 0.0);
    for (int64_t l = 0; l < n; ++l) {
        const auto [wm, wh] = aux_mid(w_lo[l], w_hi[l]);
        out.c[l] = Dc[l] + wm;
        // the widths of the products are 0 at nearest; the half-width of w stays
        const double cw = out.c[l] - out.c[l];
        gap[l] = (cw + lean_sum(m,
                                [&](int64_t j) {
                                    const double g = out.G[std::size_t(l * m + j)];
                                    return g - g;
                                })) +
                 wh;
    }
    // the zonotope's error at t_{k+1}: the carried one, the ball's and the gap (its local error)
    const double local_z = r * aux_scaled_vec(s, aux_mag(st, n, m));
    const double gap_z = aux_scaled_vec(s, gap);
    out.h = ((norm_e * st.h) + local_z) + gap_z;
    out.loc1 = local_z + gap_z;
    // Phi and its error, the same way
    out.Phi = aux_matmul(D, st.Phi, n, n, n);
    Vec width(out.Phi.size());
    for (std::size_t e = 0; e < width.size(); ++e) {
        width[e] = out.Phi[e] - out.Phi[e];
    }
    const double local_p = r * aux_scaled_norm(s, st.Phi);
    const double width_p = aux_scaled_norm(s, width);
    out.phi = ((norm_e * st.phi) + local_p) + width_p;
    out.loc2 = local_p + width_p;
    return out;
}

/// step_verifyZonoWeightFloat: the errors carried in the weight c, beta' = e^{mu dt} beta +
/// sqrt(b) sqrt(n) max s loc, back in the scales by sqrt(1/a) max 1/s_i; h and phi the smaller of
/// these and the Gershgorin carry (Krylov.carryMinFloat).
void aux_weight(const LyapunovCertificate &c, const Vec &s, double dt, const State &st,
                State &st2) {
    const auto n = int64_t(s.size());
    const double g = std::exp(c.rate * dt);
    double count = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        count = 1.0 + count;
    }
    const double kn =
        (std::sqrt(c.upper) * std::sqrt(count)) * lean_max_over(n, [&](int64_t i) { return s[i]; });
    const double back =
        std::sqrt(1.0 / c.lower) * lean_max_over(n, [&](int64_t i) { return 1.0 / s[i]; });
    const double beta = g * st.beta + kn * st2.loc1;
    const double psi = g * st.psi + kn * st2.loc2;
    st2.h = RestartedBound::carry_min(st2.h, beta * back);
    st2.phi = RestartedBound::carry_min(st2.phi, psi * back);
    st2.beta = beta;
    st2.psi = psi;
}


// The reduction -----------------------------------------------------------------------------------

/// LinearSys.verifyBoxOutFloat: the flagged generators stay, the others join the box b.
Vecs aux_box_out(const Vecs &L, const std::vector<char> &keep, Vec &b) {
    const std::size_t n = b.size();
    Vec out(n, 0.0);
    Vecs stay;
    for (std::size_t g = 0; g < L.size(); ++g) {
        if (keep[g]) {
            stay.push_back(L[g]);
            continue;
        }
        for (std::size_t i = 0; i < n; ++i) {
            out[i] = out[i] + lean_absolute(L[g][i]);
        }
    }
    for (std::size_t i = 0; i < n; ++i) {
        b[i] = b[i] + out[i];
    }
    return stay;
}

/// step_verifyGirardFloat: sum |g_i| - max |g_i|, both folded from the first entry.
double aux_girard(const Vec &g) {
    double sum = 0, mx = 0;
    for (double x : g) {
        sum = sum + lean_absolute(x);
    }
    for (double x : g) {
        mx = lean_maximum(mx, lean_absolute(x));
    }
    return sum - mx;
}

/// step_verifyGirardHatFloat: |g| with its first largest entry set to 0.
Vec aux_girard_hat(const Vec &g) {
    std::size_t idx = 0;
    for (std::size_t i = 1; i < g.size(); ++i) {
        if (!(lean_absolute(g[i]) <= lean_absolute(g[idx]))) {
            idx = i;
        }
    }
    Vec out(g.size());
    for (std::size_t i = 0; i < g.size(); ++i) {
        out[i] = i == idx ? 0.0 : lean_absolute(g[i]);
    }
    return out;
}


// The output sets ---------------------------------------------------------------------------------

/// step_verifyZonoOfBoxesFloat: the midpoints of the box of centers and of the boxes of the
/// generators, then P; their half-widths join rad.
VerifyZono aux_of_boxes(const Vec &cen_lo, const Vec &cen_hi, const Vecs &cols_lo,
                        const Vecs &cols_hi, const Vecs &P, const Vec &rad) {
    const std::size_t n = rad.size();
    VerifyZono Z;
    Z.c.resize(n);
    Z.r.resize(n);
    Vec cm_half(n), gh_sum(n, 0.0);
    // the center, then each generator: midpoints, their half-widths summed
    for (std::size_t l = 0; l < n; ++l) {
        std::tie(Z.c[l], cm_half[l]) = aux_mid(cen_lo[l], cen_hi[l]);
    }
    for (std::size_t g = 0; g < cols_lo.size(); ++g) {
        Vec mid(n);
        for (std::size_t l = 0; l < n; ++l) {
            const auto [m, hw] = aux_mid(cols_lo[g][l], cols_hi[g][l]);
            mid[l] = m;
            gh_sum[l] = gh_sum[l] + hw;
        }
        Z.G.push_back(std::move(mid));
    }
    // the generators P stay, the half-widths join the box
    for (const Vec &g : P) {
        Z.G.push_back(g);
    }
    for (std::size_t l = 0; l < n; ++l) {
        Z.r[l] = (rad[l] + cm_half[l]) + gh_sum[l];
    }
    return Z;
}

/// step_verifyZonoMapFloat: C T, the box of T as the generators C e_i r_i.
VerifyZono aux_map(const Vec &C, const VerifyZono &T, int64_t q, int64_t n) {
    VerifyZono Y;
    Vec halves;
    auto [cm, ch] = aux_mul_vec(C, T.c, q, n);
    Y.c = std::move(cm);
    // C g for each generator, then the axes of the box as generators
    Vec hsum(q, 0.0);
    auto add = [&](const Vec &x) {
        auto [gm, gh] = aux_mul_vec(C, x, q, n);
        for (int64_t l = 0; l < q; ++l) {
            hsum[l] = hsum[l] + gh[l];
        }
        Y.G.push_back(std::move(gm));
    };
    for (const Vec &g : T.G) {
        add(g);
    }
    for (int64_t i = 0; i < n; ++i) {
        Vec e(n, 0.0);
        e[i] = T.r[i];
        add(e);
    }
    Y.r.resize(q);
    for (int64_t l = 0; l < q; ++l) {
        Y.r[l] = ch[l] + hsum[l];
    }
    return Y;
}


// The Farkas certificates -------------------------------------------------------------------------

/// LinearSys.verifyZonoSupportUpFloat: l'c + sum_j |l'g_j| + |l|'r + w'mu.
double aux_support(const VerifyZono &Z, const Vec &l, const Vec &w) {
    const auto q = int64_t(l.size());
    auto dot = [&](const Vec &a, const Vec &b) {
        return lean_sum(q, [&](int64_t i) { return a[i] * b[i]; });
    };
    double gs = 0;
    for (const Vec &g : Z.G) {
        const double d = dot(l, g);
        gs = gs + lean_maximum(lean_absolute(d), lean_absolute(d));
    }
    Vec mu(q), al(q);
    for (int64_t i = 0; i < q; ++i) {
        double sg = 0;
        for (const Vec &g : Z.G) {
            sg = sg + lean_absolute(g[i]);
        }
        mu[i] = (lean_absolute(Z.c[i]) + sg) + Z.r[i];
        al[i] = lean_absolute(l[i]);
    }
    return ((dot(l, Z.c) + gs) + dot(al, Z.r)) + dot(w, mu);
}

/// step_verifyFarkasFloat: lambda >= 0 and lambda'b < inf_Z (H'lambda)'y.
bool aux_farkas(const VerifyZono &Z, const VerifySpecSet &S, const Vec &lam) {
    if (lam.size() != S.b.size()) {
        return false;
    }
    for (double v : lam) {
        if (!(0.0 <= v)) {
            return false;
        }
    }
    const std::size_t q = Z.c.size();
    Vec hi(q, 0.0), neg(q), width(q);
    double lb = 0;
    for (std::size_t k = 0; k < lam.size(); ++k) {
        for (std::size_t i = 0; i < q; ++i) {
            hi[i] = hi[i] + lam[k] * S.a[k][i];
        }
        lb = lb + lam[k] * S.b[k];
    }
    for (std::size_t i = 0; i < q; ++i) {
        neg[i] = -hi[i];
        width[i] = hi[i] - hi[i];
    }
    return lb < -aux_support(Z, neg, width);
}

/// step_verifyCramerFloat: the multipliers of rows i and j that give the planar direction d.
std::optional<Vec> aux_cramer(const VerifySpecSet &S, double d0, double d1, std::size_t i,
                              std::size_t j) {
    auto x = [&](std::size_t k, std::size_t c) { return c < S.a[k].size() ? S.a[k][c] : 0.0; };
    const double det = x(i, 0) * x(j, 1) - x(i, 1) * x(j, 0);
    if (det <= 0 && 0 <= det) {
        return std::nullopt;
    }
    Vec lam(S.b.size(), 0.0);
    lam[i] = (d0 * x(j, 1) - d1 * x(j, 0)) / det;
    lam[j] = (x(i, 0) * d1 - x(i, 1) * d0) / det;
    return lam;
}

/// step_verifyApartFloat: a Farkas certificate from a row alone, or for q = 2 from the normal of
/// a generator as a combination of two rows.
bool aux_apart(const VerifyZono &Z, const VerifySpecSet &S) {
    const std::size_t r = S.b.size();
    for (std::size_t k = 0; k < r; ++k) {
        Vec unit(r, 0.0);
        unit[k] = 1.0;
        if (aux_farkas(Z, S, unit)) {
            return true;
        }
    }
    if (Z.c.size() != 2) {
        return false;
    }
    for (const Vec &g : Z.G) {
        for (const auto &[d0, d1] : {std::pair{-g[1], g[0]}, std::pair{g[1], -g[0]}}) {
            for (std::size_t i = 0; i < r; ++i) {
                for (std::size_t j = i + 1; j < r; ++j) {
                    const std::optional<Vec> lam = aux_cramer(S, d0, d1, i, j);
                    if (lam && aux_farkas(Z, S, *lam)) {
                        return true;
                    }
                }
            }
        }
    }
    return false;
}

// The time-interval set ---------------------------------------------------------------------------

/// step_verifyZonoIntervalFloat: the time-interval set over [t_k, t_{k+1}] from st and st' (the
/// states at its ends): the linear combination, F <c, G> and G u0 as boxes, the scaled error as a
/// box.
VerifyZono aux_interval(const Vec &s, const VerifyCorrection &F, const Vec &gu_lo, const Vec &gu_hi,
                        const State &st, const State &st2, int64_t n, int64_t m) {
    const std::size_t nn = std::size_t(n * n);
    Vec Fc(nn), Fr(nn), abs_f(nn);
    for (std::size_t e = 0; e < nn; ++e) {
        std::tie(Fc[e], Fr[e]) = aux_mid(F.inf[e], F.sup[e]);
        abs_f[e] = lean_absolute(Fc[e]) + Fr[e];
    }
    const Vec wc = aux_matmul(Fc, st.c, n, n, 1), WG = aux_matmul(Fc, st.G, n, n, m);
    const Vec mag = aux_mag(st, n, m);
    const double gamma = 1.0 + aux_scaled_norm(s, abs_f); // >= ||(1 - lambda) I + F_tau||
    const double e = (st2.h + gamma * st.h) + st2.rho;
    Vec cen_lo(n), cen_hi(n), rad(n);
    Vecs lo, hi;
    for (int64_t j = 0; j < 2 * m + 1; ++j) {
        lo.emplace_back(n);
        hi.emplace_back(n);
    }
    // per row: the box of centers, the generators of linComb, the radius
    for (int64_t l = 0; l < n; ++l) {
        const double hc = lean_half(st.c[l] + st2.c[l]);
        cen_lo[l] = (hc + wc[l]) + gu_lo[l];
        cen_hi[l] = (hc + wc[l]) + gu_hi[l];
        for (int64_t j = 0; j < m; ++j) {
            const double g = st.G[std::size_t(l * m + j)], g2 = st2.G[std::size_t(l * m + j)];
            lo[j][l] = hi[j][l] = lean_half(g + g2);
            lo[m + j][l] = hi[m + j][l] = lean_half(g - g2);
        }
        lo[2 * m][l] = hi[2 * m][l] = lean_half(st.c[l] - st2.c[l]);
        const double wr =
            lean_sum(n, [&](int64_t k) { return Fr[std::size_t(l * n + k)] * mag[k]; });
        const double wg = lean_sum(m, [&](int64_t j) {
            const double x = WG[std::size_t(l * m + j)];
            return lean_maximum(lean_absolute(x), lean_absolute(x));
        });
        rad[l] = ((st2.b[l] + wg) + wr) + s[l] * e;
    }
    return aux_of_boxes(cen_lo, cen_hi, lo, hi, st2.P, rad);
}


// The reduction -----------------------------------------------------------------------------------

/// Appends the new generators to P: the axis-aligned ones join the box b, the others are appended.
void aux_append_generators(Vecs &P, const Vecs &added, Vec &b) {
    std::vector<char> keep(added.size());
    for (std::size_t g = 0; g < added.size(); ++g) {
        keep[g] = !(aux_girard(added[g]) <= 0);
    }
    for (Vec &g : aux_box_out(added, keep, b)) {
        P.push_back(std::move(g));
    }
}

/// The generators in increasing order of the metric (stable).
std::vector<std::size_t> aux_metric_order(const Vecs &P) {
    std::vector<double> gir(P.size());
    for (std::size_t g = 0; g < P.size(); ++g) {
        gir[g] = aux_girard(P[g]);
    }
    std::vector<std::size_t> order(P.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(),
                     [&](std::size_t i, std::size_t j) { return gir[i] < gir[j]; });
    return order;
}

/// The longest prefix of the order with 4 ||sum of hats||_2^2 <= budget^2.
std::size_t aux_reducible_prefix(const Vecs &P, const std::vector<std::size_t> &order,
                                 std::size_t n, double budget) {
    Vec S(n, 0.0);
    std::size_t count = 0;
    for (const std::size_t g : order) {
        const Vec hat = aux_girard_hat(P[g]);
        for (std::size_t i = 0; i < n; ++i) {
            S[i] = S[i] + hat[i];
        }
        const double omega = 4.0 * lean_sum(int64_t(n), [&](int64_t i) {
                                 return S[std::size_t(i)] * S[std::size_t(i)];
                             });
        if (!(omega <= budget * budget)) {
            break;
        }
        ++count;
    }
    return count;
}

/// The flags of the generators that stay: all but the first `count` of the order.
std::vector<char> aux_stay(std::size_t size, const std::vector<std::size_t> &order,
                           std::size_t count) {
    std::vector<char> stay(size, 1);
    for (std::size_t i = 0; i < count; ++i) {
        stay[order[i]] = 0;
    }
    return stay;
}


// The pass ----------------------------------------------------------------------------------------

/// [B uc] and [B GU], points at nearest.
std::pair<Vec, Vec> aux_input_points(const VerifyZonoSystem &sys) {
    const int64_t n = sys.n, k = sys.k, p = sys.p;
    Vec u0(n, 0.0), MU(std::size_t(n * p), 0.0);
    for (int64_t l = 0; l < n; ++l) {
        u0[l] = lean_sum(k, [&](int64_t j) { return sys.B[std::size_t(l * k + j)] * sys.uc[j]; });
        for (int64_t c = 0; c < p; ++c) {
            MU[std::size_t(l * p + c)] = lean_sum(k, [&](int64_t j) {
                return sys.B[std::size_t(l * k + j)] * sys.GU[std::size_t(j * p + c)];
            });
        }
    }
    return {std::move(u0), std::move(MU)};
}

/// Whether some entry is not zero.
bool aux_nonzero(const Vec &v) {
    bool any = false;
    for (double x : v) {
        any = any || !(x <= 0 && 0 <= x);
    }
    return any;
}

/// Whether every scale is positive.
bool aux_all_positive(const Vec &s) {
    bool ok = true;
    for (double v : s) {
        ok = ok && 0 < v;
    }
    return ok;
}

/// The solution of no input: the sums, remainders and the box of G u0 are zero.
VerifyInputSolution aux_zero_input(int64_t n, int64_t p) {
    return VerifyInputSolution{
        Vec(n, 0.0), Vec(n, 0.0), {}, Vec(std::size_t(n * p), 0.0), Vec(n, 0.0)};
}

/// The row magnitudes of the orders of the input's solution, folded in order.
Vec aux_row_magnitudes(const std::optional<VerifyInputSolution> &input, int64_t n, int64_t p) {
    Vec vs(n, 0.0);
    for (int64_t l = 0; input && l < n; ++l) {
        for (const Vec &V : input->V) {
            vs[l] = vs[l] + aux_row_mag(V, l, p);
        }
    }
    return vs;
}

/// G u0 as a box, each entry summed from the last index; empty G leaves `ok` false.
void aux_gu_box(VerifyPowers &powers, const Vec &s, double dt, const Vec &u0, bool has_u, int64_t n,
                Vec &gu_lo, Vec &gu_hi, bool &ok) {
    gu_lo.assign(n, 0.0);
    gu_hi.assign(n, 0.0);
    if (!has_u) {
        return;
    }
    const std::optional<VerifyCorrection> G = priv_verify_correction_input(powers, s, dt);
    ok = G.has_value();
    // per row: the products of the box of G with u0, low and high
    for (int64_t l = 0; G && l < n; ++l) {
        double lo = 0, hi = 0;
        for (int64_t j = n - 1; j >= 0; --j) {
            const double u = u0[j];
            if (u == 0) {
                continue;
            }
            const double a = G->inf[std::size_t(l * n + j)] * u;
            const double b = G->sup[std::size_t(l * n + j)] * u;
            lo = lean_minimum(a, b) + lo;
            hi = lean_maximum(a, b) + hi;
        }
        gu_lo[l] = lo;
        gu_hi[l] = hi;
    }
}

/// The state at t = 0: <x0, G0>, Phi = I, no errors, no input.
State aux_initial_state(const VerifyZonoSystem &sys) {
    const int64_t n = sys.n;
    State st;
    st.c = sys.x0;
    st.G = sys.G0;
    st.Phi.assign(std::size_t(n * n), 0.0);
    for (int64_t i = 0; i < n; ++i) {
        st.Phi[std::size_t(i * n + i)] = 1.0;
    }
    st.b.assign(n, 0.0);
    return st;
}

/// What the orders of the input's solution add at a step: the generators of the first order, its
/// widths (0 at nearest), and the row magnitudes of Phi V_i of the later orders.
struct InputOrders {
    Vecs added;
    Vec first, later;
};

/// step_verifyZonoInputStepFloat: the orders carried by Phi.
InputOrders aux_input_orders(const State &st, const VerifyInputSolution &I, int64_t n, int64_t p) {
    InputOrders o{Vecs(), Vec(n, 0.0), Vec(n, 0.0)};
    Vec row(p);
    for (std::size_t i = 0; i < I.V.size(); ++i) {
        if (i > 0) {
            // a later order: only the row magnitudes of Phi V_i, each row as aux_matmul sums it
            for (int64_t l = 0; l < n; ++l) {
                std::fill(row.begin(), row.end(), 0.0);
                for (int64_t k = n - 1; k >= 0; --k) {
                    const double x = st.Phi[std::size_t(l * n + k)];
                    if (x == 0) {
                        continue;
                    }
                    const double *r = &I.V[i][std::size_t(k * p)];
                    for (int64_t j = 0; j < p; ++j) {
                        row[j] = x * r[j] + row[j];
                    }
                }
                o.later[l] =
                    o.later[l] + lean_sum(p, [&](int64_t j) { return lean_absolute(row[j]); });
            }
            continue;
        }
        const Vec X = aux_matmul(st.Phi, I.V[i], n, n, p);
        // the first order: its columns are generators, its widths (0 at nearest) the box
        for (int64_t l = 0; l < n; ++l) {
            o.first[l] = lean_sum(p, [&](int64_t j) {
                const double x = X[std::size_t(l * p + j)];
                return x - x;
            });
        }
        for (int64_t j = 0; j < p; ++j) {
            Vec col(n);
            for (int64_t l = 0; l < n; ++l) {
                col[l] = X[std::size_t(l * p + j)];
            }
            o.added.push_back(std::move(col));
        }
    }
    return o;
}

/// The box at t_{k+1} (the orders and the remainder carried by Phi) and the varying input's scaled
/// errors beta_u.
struct StepBox {
    Vec box, beta_u;
};

StepBox aux_step_box(const State &st, const VerifyInputSolution &I, const Vec &vs,
                     const InputOrders &o, int64_t n) {
    StepBox out{Vec(n, 0.0), Vec(n, 0.0)};
    for (int64_t l = 0; l < n; ++l) {
        const double ord = I.V.empty() ? 0.0 : o.first[l] + o.later[l];
        const double rem = lean_sum(
            n, [&](int64_t j) { return lean_absolute(st.Phi[std::size_t(l * n + j)]) * I.rho[j]; });
        out.box[l] = (st.b[l] + ord) + rem;
        out.beta_u[l] = vs[l] + I.rho[l];
    }
    return out;
}

/// The zonotope, Phi and their errors at t_{k+1}, from the state st and the data of the step.
State aux_next_state(const VerifyZonoSystem &sys, const Vec &s, const VerifyZonoStepCache &S,
                     const VerifyGridStep &g, const State &st) {
    const int64_t n = sys.n, m = sys.m, p = sys.p;
    const VerifyInputSolution &I = *S.input;
    // step_verifyZonoInputStepFloat: the orders carried by Phi, the remainder, the reduction
    InputOrders orders = aux_input_orders(st, I, n, p);
    StepBox boxes = aux_step_box(st, I, S.vs, orders, n);
    const double rho = st.rho + st.phi * aux_scaled_vec(s, boxes.beta_u);
    Vecs P = priv_verify_girard_reduce(st.P, orders.added, boxes.box, g.budget);
    // the zonotope, Phi and their errors at t_{k+1}
    State st2 = aux_carry(s, S.D, S.ball->r, I.w_lo, I.w_hi, st, n, m);
    st2.P = std::move(P);
    st2.b = std::move(boxes.box);
    st2.rho = rho;
    return st2;
}

/// step_verifyZonoWeightedFloat: the weight's carry, if a certificate is accepted; false if its
/// rate times the step is out of range.
bool aux_weighted_carry(const std::optional<LyapunovCertificate> &cert, const Vec &s, double dt,
                        const State &st, State &st2) {
    if (!cert || !cert->ok) {
        return true;
    }
    double range = 1.0;
    for (int i = 0; i < 29; ++i) {
        range = range + range;
    }
    if (!(cert->rate * dt <= range)) {
        return false;
    }
    aux_weight(*cert, s, dt, st, st2);
    return true;
}

/// One step of the grid: the state st moves to t_{k+1}, and a full step adds its output set and
/// the flags of the specifications; false if the pass stops there. `failed` is the step.
bool aux_advance(const VerifyZonoSystem &sys, const Vec &s,
                 const std::optional<LyapunovCertificate> &cert, const VerifyZonoStepCache *Sp,
                 const VerifyGridStep &g, const std::vector<VerifySpecSet> &specs, State &st,
                 std::vector<std::optional<VerifyZonoStep>> &out) {
    if (!Sp) {
        return false;
    }
    const VerifyZonoStepCache &S = *Sp;
    State st2 = aux_next_state(sys, s, S, g, st);
    if (!aux_weighted_carry(cert, s, g.dt, st, st2)) {
        return false;
    }
    // a full step: the time-interval set in the outputs, and its flags
    if (!g.full) {
        out.emplace_back(std::nullopt);
    } else {
        if (!S.F) {
            return false;
        }
        VerifyZonoStep z;
        z.Y = aux_map(sys.C, aux_interval(s, *S.F, S.gu_lo, S.gu_hi, st, st2, sys.n, sys.m), sys.q,
                      sys.n);
        for (const VerifySpecSet &spec : specs) {
            z.flags.push_back(priv_verify_spec_holds(z.Y, spec));
        }
        out.emplace_back(std::move(z));
    }
    st = std::move(st2);
    return true;
}


// The witness -------------------------------------------------------------------------------------

/// The point of the witness: x0 + G0 b and B (uc + GU beta), points at nearest.
struct WitnessPoint {
    Vec x0, U0;
};

WitnessPoint aux_witness_point(const VerifyZonoSystem &sys, const Vec &b, const Vec &beta) {
    const int64_t n = sys.n, m = sys.m, k = sys.k, p = sys.p;
    Vec x0(n), u(k), U0(n);
    for (int64_t i = 0; i < n; ++i) {
        x0[i] = sys.x0[i] +
                lean_sum(m, [&](int64_t j) { return sys.G0[std::size_t(i * m + j)] * b[j]; });
    }
    for (int64_t i = 0; i < k; ++i) {
        u[i] = sys.uc[i] +
               lean_sum(p, [&](int64_t j) { return sys.GU[std::size_t(i * p + j)] * beta[j]; });
    }
    for (int64_t i = 0; i < n; ++i) {
        U0[i] = lean_sum(k, [&](int64_t j) { return sys.B[std::size_t(i * k + j)] * u[j]; });
    }
    return {std::move(x0), std::move(U0)};
}

/// The box of the outputs C x(t) of the trajectory at t.
struct OutputBox {
    Vec lo, hi;
};

/// e^{A t} as a ball and the input's solution over [0, t]: x(t) within e r nu s of D x0 + w, then
/// C x(t) as a box; empty if an enclosure is not computed.
std::optional<OutputBox> aux_output_box(const VerifyZonoSystem &sys, VerifyPowers &powers,
                                        const Vec &s, double t, const WitnessPoint &pt) {
    const int64_t n = sys.n, q = sys.q;
    // the ball of e^{A t} and the solution of the input
    const std::optional<VerifyExpBall> ball = priv_verify_exp_ball(sys.A, s, t);
    if (!ball) {
        return std::nullopt;
    }
    const std::optional<VerifyInputSolution> I =
        priv_verify_input_solution(powers, s, t, pt.U0, {}, 0);
    if (!I) {
        return std::nullopt;
    }
    // x(t) within e r nu s of D x0 + w
    const Vec DX = aux_matmul(ball->D.data(), pt.x0, n, n, 1);
    const double nu = lean_maximum(0.0, lean_max_over(n, [&](int64_t i) {
                                       const double a = lean_absolute(pt.x0[i]);
                                       return lean_maximum(a, a) / s[i];
                                   }));
    const double e = ball->r * nu;
    // the box of x(t), then C x(t) as a box
    Vec lo(n), hi(n), ylo(q), yhi(q);
    for (int64_t i = 0; i < n; ++i) {
        lo[i] = (DX[i] + I->w_lo[i]) - e * s[i];
        hi[i] = (DX[i] + I->w_hi[i]) + e * s[i];
    }
    for (int64_t l = 0; l < q; ++l) {
        double a = 0, c = 0;
        for (int64_t j = n - 1; j >= 0; --j) {
            const double cl = sys.C[std::size_t(l * n + j)];
            const double x = cl * lo[j], y = cl * hi[j];
            a = lean_minimum(lean_minimum(x, y), lean_minimum(x, y)) + a;
            c = lean_maximum(lean_maximum(x, y), lean_maximum(x, y)) + c;
        }
        ylo[l] = a;
        yhi[l] = c;
    }
    return OutputBox{std::move(ylo), std::move(yhi)};
}

/// Whether the box of the outputs violates the specification: for a safe set, one row whose
/// complement holds all over the box; for an unsafe set, every row holds all over it.
bool aux_violates(const VerifySpecSet &S, const OutputBox &box) {
    const auto q = int64_t(box.lo.size());
    // a'y over the box from above
    auto up = [&](const Vec &a) {
        return lean_sum(
            q, [&](int64_t i) { return lean_maximum(a[i] * box.lo[i], a[i] * box.hi[i]); });
    };
    if (S.safe) {
        for (std::size_t r = 0; r < S.b.size(); ++r) {
            Vec na(q);
            for (int64_t i = 0; i < q; ++i) {
                na[i] = -S.a[r][i];
            }
            if (S.b[r] < -up(na)) {
                return true;
            }
        }
        return false;
    }
    for (std::size_t r = 0; r < S.b.size(); ++r) {
        if (!(up(S.a[r]) <= S.b[r])) {
            return false;
        }
    }
    return true;
}

/// Whether every entry has the magnitude at most 1.
bool aux_within_unit(const Vec &v) {
    bool ok = true;
    for (double x : v) {
        ok = ok && lean_absolute(x) <= 1.0;
    }
    return ok;
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The specifications and the reduction ------------------------------------------------------------

bool priv_verify_spec_holds(const VerifyZono &Z, const VerifySpecSet &S) {
    // 1. an unsafe set is avoided where a Farkas certificate separates it from the output set
    if (!S.safe) {
        return aux_apart(Z, S);
    }
    // 2. the multipliers of the support function are zero
    const Vec zero(Z.c.size(), 0.0);
    // 3. a safe set holds if every halfspace holds all over the output set
    for (std::size_t k = 0; k < S.b.size(); ++k) {
        if (!(aux_support(Z, S.a[k], zero) < S.b[k])) {
            return false;
        }
    }
    // 4. every halfspace holds
    return true;
}

Vecs priv_verify_girard_reduce(Vecs P, const Vecs &added, Vec &b, double budget) {
    // 1. the axis-aligned new generators into the box, the others appended
    aux_append_generators(P, added, b);
    // 2. the generators in increasing order of the metric (stable)
    const std::vector<std::size_t> order = aux_metric_order(P);
    // 3. the longest prefix with 4 ||sum of hats||_2^2 <= budget^2 joins the box
    const std::size_t count = aux_reducible_prefix(P, order, b.size(), budget);
    // 4. the others stay as generators
    return aux_box_out(P, aux_stay(P.size(), order, count), b);
}


// The pass ----------------------------------------------------------------------------------------

VerifyZonotopePass::VerifyZonotopePass(VerifyZonoSystem sys)
    : sys_(std::move(sys)), powers_(sys_.A.data(), sys_.n) {
    // 1. the scales of A, positive or the pass is empty
    s_ = priv_verify_balance_scales(powers_.A(), sys_.n);
    scales_ok_ = scales_ok_ && aux_all_positive(s_);
    // 2. [B uc] and [B GU], points at nearest
    std::tie(u0_, MU_) = aux_input_points(sys_);
    // 3. which input parts are nonzero
    has_u_ = has_u_ || aux_nonzero(u0_);
    has_m_ = has_m_ || aux_nonzero(MU_);
}

void VerifyZonotopePass::set_weight(std::vector<double> P, std::vector<double> L, double a) {
    // 1. the certificate of the weight
    cert_ = priv_lyapunov_certificate(SparseMatrix::from_dense(sys_.A), P, L, a);
    // 2. the weight is kept
    weight_ = {std::move(P), std::move(L), a};
}

VerifyZonotopePass::Step &VerifyZonotopePass::step(double dt, bool full) {
    // 1. the data of the step size, new or cached
    auto [it, fresh] = steps_.try_emplace(dt);
    Step &S = it->second;
    // 2. a new step size: the ball of e^{A dt}, the input's solution and G u0
    if (fresh) {
        build_step(S, dt);
    }
    // 3. F, for a full step only
    if (full && !S.F_done) {
        S.F = priv_verify_correction_state(powers_, s_, dt);
        S.F_done = true;
    }
    // 4. the data of the step
    return S;
}

void VerifyZonotopePass::build_step(Step &S, double dt) {
    // 1. the number of states and of generators of the input
    const int64_t n = sys_.n, p = sys_.p;
    // 2. the ball of e^{A dt}
    S.ball = priv_verify_exp_ball(sys_.A, s_, dt);
    // 3. no input, or its solution
    S.gu_ok = true;
    S.input = has_u_ || has_m_ ? priv_verify_input_solution(powers_, s_, dt, u0_, MU_, p, true)
                               : std::optional(aux_zero_input(n, p));
    // 4. the ball's center on the host
    S.D = S.ball ? S.ball->D.data() : Vec();
    // 5. the row magnitudes of the orders folded in order
    S.vs = aux_row_magnitudes(S.input, n, p);
    // 6. G u0 as a box, each entry summed from the last index
    aux_gu_box(powers_, s_, dt, u0_, has_u_, n, S.gu_lo, S.gu_hi, S.gu_ok);
}

VerifyZonotopePass::Step *VerifyZonotopePass::checked_step(const VerifyGridStep &g) {
    // 1. a step size that is not positive stops the pass
    if (!(0 < g.dt)) {
        return nullptr;
    }
    // 2. the data of the step size
    Step &S = step(g.dt, g.full);
    // 3. so does a step whose enclosures are not computed
    return !S.ball || !S.input || !S.gu_ok ? nullptr : &S;
}

// NOLINT(length): the walk along the grid, one step per statement
std::optional<std::vector<std::optional<VerifyZonoStep>>>
VerifyZonotopePass::run(const std::vector<VerifySpecSet> &specs,
                        const std::vector<VerifyGridStep> &grid, std::size_t *failed) {
    // 1. where the failed step goes, if the caller wants it
    std::size_t unused = 0;
    std::size_t &fail = failed ? *failed : unused;
    // 2. no step failed yet
    fail = grid.size();
    // 3. the pass is empty if the scales are not positive
    if (!scales_ok_) {
        return std::nullopt;
    }
    // 4. the state at t = 0
    State st = aux_initial_state(sys_);
    // 5. the output sets of the steps
    std::vector<std::optional<VerifyZonoStep>> out;
    out.reserve(grid.size());
    // 6. step by step: the cached data of the step size, the input, the carry, the output set
    for (const VerifyGridStep &g : grid) {
        fail = out.size();
        if (!aux_advance(sys_, s_, cert_, checked_step(g), g, specs, st, out)) {
            return std::nullopt;
        }
    }
    // 7. no step failed
    fail = grid.size();
    // 8. the output sets
    return out;
}


// The witness -------------------------------------------------------------------------------------

bool VerifyZonotopePass::witness(const VerifySpecSet &S, double t, const Vec &b, const Vec &beta) {
    // 1. the coefficients are within [-1, 1] and the scales are positive
    const bool ok = 0 < t && scales_ok_ && aux_within_unit(b) && aux_within_unit(beta);
    // 2. x0 + G0 b and B (uc + GU beta), points at nearest
    const WitnessPoint pt = aux_witness_point(sys_, b, beta);
    // 3. the box of C x(t) of the trajectory
    const std::optional<OutputBox> box = aux_output_box(sys_, powers_, s_, t, pt);
    // 4. no witness without an enclosure or with coefficients out of range
    if (!box || !ok) {
        return false;
    }
    // 5. the box violates the specification
    return aux_violates(S, *box);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
