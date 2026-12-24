// priv_verify_zonotope_step - one sound step of the zonotope reach of a linear system
//
// The step that every sound zonotope reach of x' = A x + B u, y = C x shares, whatever chooses its
// size: the zonotope of the initial set and the constant input carried by e^{A dt} (a ball), a
// product Phi of e^{A t_k}, the generators and the box of the varying input's solution, each with a
// bound of its error in the scales of A and, given a Lyapunov weight, in that weight. Every rounded
// operation runs at nearest, in a fixed order: a sum over an index from the last index down, a fold
// over a list from its first element. The products of point matrices are point boxes at nearest, so
// one sum serves both ends. No term is skipped, also where it is zero: NaN has to reach the errors.
//
// Syntax:
//           VerifyZonotopeStepper stepper(sys);
//           const VerifyZonoStepCache *L = stepper.level(dt, full);
//           auto step = stepper.advance(*L, budget, stepper.initial_state());
//           VerifyZonoSets sets = stepper.output_sets(*L, state, *step);
//
// Inputs:
//           sys - the system, its initial set and its input set on the host
//           dt - step size
//           full - whether the sets over the step are needed
//           budget - 2-norm budget of the reduction of the input's generators
//           state - the state at the start of the step
//
// Outputs:
//           L - the enclosures of the step size, none if one of them is not computed
//           step - the state after the step, the input's share and the set at the end
//           sets - the set over the step, its image in the outputs and that of the set at the end
//
// See also: priv_verify_zonotope_pass, priv_reach_adaptive_sound
//
// References:
//    [1] M. Wetzlinger et al. "Fully automated verification of linear systems using inner- and
//        outer-approximations of reachable sets", IEEE TAC, 2023.

// Authors:       Claude Opus 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: contDynamics/@linearSys/private/priv_verifyRA_zonotope.m
// CORALean: ContDynamics/LinearSys/Operations/VerifyZonoLevelFloat.lean
// CORALean: ContDynamics/LinearSys/Operations/VerifyZonoStepFloat.lean
// CORALean: ContDynamics/LinearSys/Operations/VerifyGirardReduceFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/linear_sys/private/priv_verify_zonotope_step.h"
#include "cora/dynamics/linear_sys/algorithms/curvature.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/sparse_matrix.h"
#include "cora/global/threads.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv_krylov.h"
#include "dynamics/linear_sys/private/priv_krylov_rounding.h"
#include "dynamics/linear_sys/private/priv_verify_correction.h"
#include "dynamics/linear_sys/private/priv_verify_exp_ball.h"
#include "dynamics/linear_sys/private/priv_verify_substeps.h"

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
/// down, every term computed (0 times inf is NaN). Four terms per pass over a row, nested so that
/// they are added one after the other in that order: the same sums with a quarter of the loads and
/// stores of the row. Rows in parallel for large products.
Vec aux_matmul(const Vec &L, const Vec &R, int64_t a, int64_t n, int64_t b) {
    Vec out(std::size_t(a * b), 0.0);
    [[maybe_unused]] const int threads = threads_for(a, static_cast<long long>(a) * n * b / 256);
#pragma omp parallel for num_threads(threads) schedule(static) if (threads > 1)
    for (int64_t i = 0; i < a; ++i) {
        double *row = &out[std::size_t(i * b)];
        const double *l = &L[std::size_t(i * n)];
        int64_t k = n - 1;
        for (; k >= 3; k -= 4) {
            const double x0 = l[k], x1 = l[k - 1], x2 = l[k - 2], x3 = l[k - 3];
            const double *r0 = &R[std::size_t(k * b)];
            const double *r1 = r0 - b, *r2 = r1 - b, *r3 = r2 - b;
            for (int64_t j = 0; j < b; ++j) {
                row[j] = x3 * r3[j] + (x2 * r2[j] + (x1 * r1[j] + (x0 * r0[j] + row[j])));
            }
        }
        for (; k >= 0; --k) {
            const double x = l[k];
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
    const double mid = lo + lean_half_rounded(hi - lo);
    return {mid, lean_maximum(hi - mid, mid - lo)};
}


// The carry ---------------------------------------------------------------------------------------

using State = VerifyZonoState;

/// The errors that a step adds to those of the zonotope and of Phi (step_verifyZonoLocalFloat).
struct LocalErrors {
    double zono = 0, phi = 0;
};

/// The number of generators of the carried zonotope.
int64_t aux_generators(const State &st) { return int64_t(st.G.size() / st.c.size()); }

/// step_verifyZonoMagFloat: |c| + sum_j |g_j|.
Vec aux_mag(const Vec &c, const Vec &G, int64_t n, int64_t m) {
    Vec out(n);
    for (int64_t l = 0; l < n; ++l) {
        out[l] = lean_absolute(c[l]) +
                 lean_sum(m, [&](int64_t j) { return lean_absolute(G[std::size_t(l * m + j)]); });
    }
    return out;
}

/// The magnitude row sums of a point matrix X (n, p): sum_j |x_lj|, from the last.
double aux_row_mag(const Vec &X, int64_t l, int64_t p) {
    return lean_sum(p, [&](int64_t j) { return lean_absolute(X[std::size_t(l * p + j)]); });
}

/// step_verifyZonoCarryFloat: the zonotope D <c, G> + w carried to t_{k+1}, D Phi, their errors.
std::pair<State, LocalErrors> aux_carry(const Vec &s, const Vec &D, double r, const Vec &w_lo,
                                        const Vec &w_hi, const State &st, int64_t n, int64_t m) {
    const double norm_e = aux_scaled_norm(s, D) + r; // >= ||e^{A dt}||
    State out;
    LocalErrors local;
    out.beta = st.beta;
    out.psi = st.psi;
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
    const double local_z = r * aux_scaled_vec(s, aux_mag(st.c, st.G, n, m));
    const double gap_z = aux_scaled_vec(s, gap);
    out.h = ((norm_e * st.h) + local_z) + gap_z;
    local.zono = local_z + gap_z;
    // Phi and its error, the same way
    out.Phi = aux_matmul(D, st.Phi, n, n, n);
    Vec width(out.Phi.size());
    for (std::size_t e = 0; e < width.size(); ++e) {
        width[e] = out.Phi[e] - out.Phi[e];
    }
    const double local_p = r * aux_scaled_norm(s, st.Phi);
    const double width_p = aux_scaled_norm(s, width);
    out.phi = ((norm_e * st.phi) + local_p) + width_p;
    local.phi = local_p + width_p;
    return {std::move(out), local};
}

/// step_verifyZonoWeightFloat: the errors carried in the weight c, beta' = e^{mu dt} beta +
/// sqrt(b) sqrt(n) max s loc, back in the scales by sqrt(1/a) max 1/s_i; h and phi the smaller of
/// these and the Gershgorin carry (Krylov.carryMinFloat).
void aux_weight(const LyapunovCertificate &c, const Vec &s, double dt, const LocalErrors &local,
                const State &st, State &st2) {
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
    const double beta = g * st.beta + kn * local.zono;
    const double psi = g * st.psi + kn * local.phi;
    st2.h = RestartedBound::carry_min(st2.h, beta * back);
    st2.phi = RestartedBound::carry_min(st2.phi, psi * back);
    st2.beta = beta;
    st2.psi = psi;
}


// The reduction -----------------------------------------------------------------------------------

/// LinearSys.verifyBoxOutFloat: the flagged generators stay, the others join the box b.
Vecs aux_box_out(Vecs L, const std::vector<char> &keep, Vec &b) {
    const std::size_t n = b.size();
    Vec out(n, 0.0);
    Vecs stay;
    stay.reserve(L.size());
    for (std::size_t g = 0; g < L.size(); ++g) {
        if (keep[g]) {
            stay.push_back(std::move(L[g]));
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
    Z.G.reserve(Z.G.size() + P.size());
    for (const Vec &g : P) {
        Z.G.push_back(g);
    }
    for (std::size_t l = 0; l < n; ++l) {
        Z.r[l] = (rad[l] + cm_half[l]) + gh_sum[l];
    }
    return Z;
}

/// step_verifyZonoMapFloat: C T, the box of T as the generators C e_i r_i. The center, the
/// generators and the axes e_i r_i are the rows of X and their images those of X C^T: entry (g, l)
/// sums x_g[k] C[l, k] from the last k down, the terms of (C x_g)_l in their order (factors
/// commute), so every value is the same, NaN, inf and -0 included, while the sums of a row run side
/// by side.
VerifyZono aux_map(const Vec &C, const VerifyZono &T, int64_t q, int64_t n) {
    const auto m = int64_t(T.G.size()), rows = 1 + m + n;
    Vec X(std::size_t(rows * n), 0.0), Ct(std::size_t(n * q));
    std::copy(T.c.begin(), T.c.end(), X.begin());
    for (int64_t g = 0; g < m; ++g) {
        std::copy(T.G[std::size_t(g)].begin(), T.G[std::size_t(g)].end(), X.begin() + (1 + g) * n);
    }
    for (int64_t i = 0; i < n; ++i) {
        X[std::size_t((1 + m + i) * n + i)] = T.r[i];
    }
    for (int64_t l = 0; l < q; ++l) {
        for (int64_t k = 0; k < n; ++k) {
            Ct[std::size_t(k * q + l)] = C[std::size_t(l * n + k)];
        }
    }
    const Vec images = aux_matmul(X, Ct, rows, n, q);
    // each entry is a point box: its midpoint, the half-widths summed (0, NaN on overflow)
    VerifyZono Y;
    Y.c.resize(std::size_t(q));
    Y.G.assign(std::size_t(rows - 1), Vec(std::size_t(q)));
    Vec ch(q), hsum(q, 0.0);
    for (int64_t l = 0; l < q; ++l) {
        std::tie(Y.c[l], ch[l]) = aux_mid(images[l], images[l]);
    }
    for (int64_t g = 1; g < rows; ++g) {
        for (int64_t l = 0; l < q; ++l) {
            const double x = images[std::size_t(g * q + l)];
            const auto [mid, half] = aux_mid(x, x);
            Y.G[std::size_t(g - 1)][l] = mid;
            hsum[l] = hsum[l] + half;
        }
    }
    Y.r.resize(q);
    for (int64_t l = 0; l < q; ++l) {
        Y.r[l] = ch[l] + hsum[l];
    }
    return Y;
}


// The generators that leave -----------------------------------------------------------------------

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

/// The metric of every generator.
Vec aux_metrics(const Vecs &P) {
    Vec gir(P.size());
    for (std::size_t g = 0; g < P.size(); ++g) {
        gir[g] = aux_girard(P[g]);
    }
    return gir;
}

/// The generators in increasing order of the metric (stable).
std::vector<std::size_t> aux_metric_order(const Vec &gir) {
    std::vector<std::size_t> order(gir.size());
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

/// Whether the prefix of the order is not empty, without the sort: its first generator is the first
/// one of least metric. True where a metric is NaN, whose place in the order only the sort tells.
bool aux_some_reducible(const Vecs &P, const Vec &gir, std::size_t n, double budget) {
    if (std::any_of(gir.begin(), gir.end(), [](double x) { return std::isnan(x); })) {
        return true;
    }
    const auto first = std::size_t(std::min_element(gir.begin(), gir.end()) - gir.begin());
    return !P.empty() && aux_reducible_prefix(P, {first}, n, budget) > 0;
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


// The time-interval set ---------------------------------------------------------------------------

/// The center of an interval matrix (n, n) and its radius about it (step_verifyMatMidFloat).
struct MatMid {
    Vec c, r;
};

MatMid aux_mat_mid(const VerifyCorrection &F) {
    MatMid M{Vec(F.inf.size()), Vec(F.inf.size())};
    for (std::size_t e = 0; e < F.inf.size(); ++e) {
        std::tie(M.c[e], M.r[e]) = aux_mid(F.inf[e], F.sup[e]);
    }
    return M;
}

/// What the flow over a step adds to the linear combination of its ends
/// (LinearSys.VerifyZonoCurvature): the center wc + gu, the generators WG and the radius wr.
struct Curvature {
    Vec wc, WG, wr;
    Vec gu_lo, gu_hi;
};

/// step_verifyCurvatureFloat: M <c, G> as the center and the generators under the center of M, the
/// radius of M times the magnitude of <c, G>.
Curvature aux_curvature(const MatMid &M, const Vec &c, const Vec &G, int64_t n, int64_t m) {
    Curvature K;
    K.wc = aux_matmul(M.c, c, n, n, 1);
    K.WG = aux_matmul(M.c, G, n, n, m);
    const Vec mag = aux_mag(c, G, n, m);
    K.wr.resize(n);
    for (int64_t l = 0; l < n; ++l) {
        K.wr[l] = lean_sum(n, [&](int64_t k) { return M.r[std::size_t(l * n + k)] * mag[k]; });
    }
    return K;
}

/// step_verifySpeedCurvatureFloat: the same curvature as [G] (A <c, G> + u0), the speed under G, so
/// that A c and u0 cancel near an equilibrium.
Curvature aux_speed_curvature(const VerifyCorrection &G, const Vec &A, const Vec &u0,
                              const State &st, int64_t n, int64_t m) {
    // the speed <v, V> and the bound of its rounding (0 at nearest, NaN on overflow)
    const Vec Ac = aux_matmul(A, st.c, n, n, 1), V = aux_matmul(A, st.G, n, n, m);
    Vec v(n), dev(n);
    for (int64_t l = 0; l < n; ++l) {
        double half = 0;
        std::tie(v[l], half) = aux_mid(Ac[l] + u0[l], Ac[l] + u0[l]);
        dev[l] = half + lean_sum(m, [&](int64_t j) {
                     const double x = V[std::size_t(l * m + j)];
                     return x - x;
                 });
    }
    // the speed under G; the center holds the input's share already
    const MatMid M = aux_mat_mid(G);
    Curvature K = aux_curvature(M, v, V, n, m);
    K.gu_lo.assign(n, 0.0);
    K.gu_hi.assign(n, 0.0);
    // the rounding of the speed under |G|
    for (int64_t l = 0; l < n; ++l) {
        K.wr[l] = K.wr[l] + lean_sum(n, [&](int64_t k) {
                      const std::size_t e = std::size_t(l * n + k);
                      return (lean_absolute(M.c[e]) + M.r[e]) * dev[k];
                  });
    }
    return K;
}

/// step_verifyZonoIntervalFloat: the time-interval set over [t_k, t_{k+1}] from st and st' (the
/// states at its ends): the linear combination, the curvature K as boxes, the scaled error as a
/// box; F is the center and the radius of the state's correction matrix.
VerifyZono aux_interval(const Vec &s, const MatMid &F, const Curvature &K, const State &st,
                        const State &st2, int64_t n, int64_t m) {
    Vec abs_f(F.c.size());
    for (std::size_t e = 0; e < abs_f.size(); ++e) {
        abs_f[e] = lean_absolute(F.c[e]) + F.r[e];
    }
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
        const double hc = lean_half_rounded(st.c[l] + st2.c[l]);
        cen_lo[l] = (hc + K.wc[l]) + K.gu_lo[l];
        cen_hi[l] = (hc + K.wc[l]) + K.gu_hi[l];
        for (int64_t j = 0; j < m; ++j) {
            const double g = st.G[std::size_t(l * m + j)], g2 = st2.G[std::size_t(l * m + j)];
            lo[j][l] = hi[j][l] = lean_half_rounded(g + g2);
            lo[m + j][l] = hi[m + j][l] = lean_half_rounded(g - g2);
        }
        lo[2 * m][l] = hi[2 * m][l] = lean_half_rounded(st.c[l] - st2.c[l]);
        const double wg = lean_sum(m, [&](int64_t j) {
            const double x = K.WG[std::size_t(l * m + j)];
            return lean_maximum(lean_absolute(x), lean_absolute(x));
        });
        rad[l] = ((st2.b[l] + wg) + K.wr[l]) + s[l] * e;
    }
    return aux_of_boxes(cen_lo, cen_hi, lo, hi, st2.P, rad);
}


// The input ---------------------------------------------------------------------------------------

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
        for (std::size_t i = 0; i < input->V.size(); ++i) {
            const Vec &V = input->V[i];
            // of an interval order the magnitudes max(|lo|, |hi|)
            vs[l] =
                vs[l] +
                (i > 0 || input->V_lo.empty() ? aux_row_mag(V, l, p) : lean_sum(p, [&](int64_t j) {
                    const std::size_t e = std::size_t(l * p + j);
                    return lean_maximum(lean_absolute(input->V_lo[e]), lean_absolute(V[e]));
                }));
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
            const double a = G->inf[std::size_t(l * n + j)] * u;
            const double b = G->sup[std::size_t(l * n + j)] * u;
            lo = lean_minimum(a, b) + lo;
            hi = lean_maximum(a, b) + hi;
        }
        gu_lo[l] = lo;
        gu_hi[l] = hi;
    }
}

/// What the orders of the input's solution add at a step: the generators of the first order, its
/// widths (0 at nearest), and the row magnitudes of Phi V_i of the later orders.
struct InputOrders {
    Vecs added;
    Vec first, later;
};

/// Phi V_0 as an interval matrix (lower, upper ends): a point unless V_0 is an interval one.
std::pair<Vec, Vec> aux_first_order(const State &st, const VerifyInputSolution &I, int64_t n,
                                    int64_t p) {
    if (I.V_lo.empty()) {
        Vec X = aux_matmul(st.Phi, I.V[0], n, n, p);
        return {X, std::move(X)};
    }
    // each entry summed from the last index, as CORALean's sumDown and sumUp
    Vec lo(std::size_t(n) * p, 0.0), hi(std::size_t(n) * p, 0.0);
    for (int64_t l = 0; l < n; ++l) {
        for (int64_t k = n - 1; k >= 0; --k) {
            const double x = st.Phi[std::size_t(l * n + k)];
            for (int64_t j = 0; j < p; ++j) {
                const std::size_t e = std::size_t(l * p + j), f = std::size_t(k * p + j);
                lo[e] = lean_mul_lo(x, x, I.V_lo[f], I.V[0][f]) + lo[e];
                hi[e] = lean_mul_hi(x, x, I.V_lo[f], I.V[0][f]) + hi[e];
            }
        }
    }
    return {std::move(lo), std::move(hi)};
}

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
        // the first order: its columns (the upper ends) are generators, its widths the box
        const auto [X_lo, X] = aux_first_order(st, I, n, p);
        for (int64_t l = 0; l < n; ++l) {
            o.first[l] = lean_sum(p, [&](int64_t j) {
                const std::size_t e = std::size_t(l * p + j);
                return X[e] - X_lo[e];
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

/// The box at t_{k+1} (the orders and the remainder carried by Phi), what of it the step adds
/// (step_verifyZonoShareFloat) and the varying input's scaled errors beta_u.
struct StepBox {
    Vec box, share, beta_u;
};

StepBox aux_step_box(const State &st, const VerifyInputSolution &I, const Vec &vs,
                     const InputOrders &o, int64_t n) {
    StepBox out{Vec(n, 0.0), Vec(n, 0.0), Vec(n, 0.0)};
    for (int64_t l = 0; l < n; ++l) {
        const double ord = I.V.empty() ? 0.0 : o.first[l] + o.later[l];
        const double rem = lean_sum(
            n, [&](int64_t j) { return lean_absolute(st.Phi[std::size_t(l * n + j)]) * I.rho[j]; });
        out.box[l] = (st.b[l] + ord) + rem;
        out.share[l] = ord + rem;
        out.beta_u[l] = vs[l] + I.rho[l];
    }
    return out;
}

/// step_verifyZonoStopFloat: the zonotope at the end of the step, the input's box and the scaled
/// errors h + rho as a box.
VerifyZono aux_stop(const Vec &s, const State &st, int64_t n, int64_t m) {
    VerifyZono Z;
    Z.c = st.c;
    Z.G.assign(std::size_t(m), Vec(n));
    for (int64_t l = 0; l < n; ++l) {
        for (int64_t j = 0; j < m; ++j) {
            Z.G[std::size_t(j)][l] = st.G[std::size_t(l * m + j)];
        }
    }
    Z.G.insert(Z.G.end(), st.P.begin(), st.P.end());
    Z.r.resize(n);
    for (int64_t l = 0; l < n; ++l) {
        Z.r[l] = st.b[l] + s[l] * (st.h + st.rho);
    }
    return Z;
}

/// step_verifyZonoWeightedFloat: the weight's carry, if a certificate is accepted; false if its
/// rate times the step is out of range.
bool aux_weighted_carry(const std::optional<LyapunovCertificate> &cert, const Vec &s, double dt,
                        const LocalErrors &local, const State &st, State &st2) {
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
    aux_weight(*cert, s, dt, local, st, st2);
    return true;
}


// The setup ---------------------------------------------------------------------------------------

/// Tuning: the growth e^x of the scaled errors over the horizon above which a weight is tried.
constexpr double kWeightGrowth = 20.0;

/// Gives the stepper the weight of A - growth I by the method if the certificate check accepts it.
bool aux_try_weight(VerifyZonotopeStepper &stepper, const SparseMatrix &A, LyapunovMethod method,
                    double growth) {
    LyapunovWeight w = priv_lyapunov_solve(A, method, growth);
    if (w.P.empty() || !priv_lyapunov_certificate(A, w.P, w.L, w.a, w.growth).ok) {
        return false;
    }
    stepper.set_weight(std::move(w));
    return true;
}

/// The identity (n, n), row-major.
Vec aux_identity(int64_t n) {
    Vec I(std::size_t(n * n), 0.0);
    for (int64_t i = 0; i < n; ++i) {
        I[std::size_t(i * n + i)] = 1.0;
    }
    return I;
}

/// The initial set and the input set in the fields of S: G0 (n, m), B (n, k), GU (k, p).
void aux_set_sets(VerifyZonoSystem &S, const LinearSys &sys, const sets::Zonotope &R0,
                  const sets::Zonotope &U) {
    S.x0 = R0.center().data();
    S.m = R0.nr_generators();
    S.G0 = R0.generators().matrix_transpose().data();
    // the input with B
    if (sys.B()) {
        S.k = sys.B()->shape()[1];
        S.B = sys.B()->data();
        S.uc = U.center().data();
        S.p = U.nr_generators();
        S.GU = U.generators().matrix_transpose().data();
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The reduction -----------------------------------------------------------------------------------

Vecs priv_verify_girard_reduce(Vecs P, const Vecs &added, Vec &b, double budget) {
    // 1. the axis-aligned new generators into the box, the others appended
    aux_append_generators(P, added, b);
    // 2. the generators in increasing order of the metric (stable), if any can leave
    const Vec gir = aux_metrics(P);
    const std::vector<std::size_t> order = aux_some_reducible(P, gir, b.size(), budget)
                                               ? aux_metric_order(gir)
                                               : std::vector<std::size_t>();
    // 3. the longest prefix with 4 ||sum of hats||_2^2 <= budget^2 joins the box
    const std::size_t count = aux_reducible_prefix(P, order, b.size(), budget);
    // 4. the others stay as generators
    const std::vector<char> stay = aux_stay(P.size(), order, count);
    return aux_box_out(std::move(P), stay, b);
}

Vecs priv_verify_order_reduce(Vecs P, Vec &b, int64_t count) {
    // 1. all but the last `count` of the increasing order of the metric (stable) leave
    const auto out = std::size_t(std::max(int64_t(P.size()) - count, int64_t(0)));
    const std::vector<char> stay = aux_stay(
        P.size(), out > 0 ? aux_metric_order(aux_metrics(P)) : std::vector<std::size_t>(), out);
    // 2. they join the box, which is summed also when none leaves
    return aux_box_out(std::move(P), stay, b);
}


// The setup ---------------------------------------------------------------------------------------

VerifyZonoSystem priv_verify_zono_system(const LinearSys &sys, const sets::Zonotope &R0,
                                         const sets::Zonotope &U) {
    // 1. the system matrix and the sets
    VerifyZonoSystem S;
    S.A = sys.A();
    S.n = S.A.shape()[0];
    // 2. the initial set and the input set
    aux_set_sets(S, sys, R0, U);
    // 3. C, the identity without one
    S.q = sys.C() ? sys.C()->shape()[0] : S.n;
    S.C = sys.C() ? sys.C()->data() : aux_identity(S.n);
    return S;
}

void priv_verify_attach_weight(VerifyZonotopeStepper &stepper, double t_final) {
    // 1. the balanced log norm times the horizon bounds the growth: small, and no weight is needed
    const VerifyZonoSystem &S = stepper.system();
    const double growth = priv_verify_log_norm_up(S.A.data(), stepper.scales(), S.n) * t_final;
    // 2. no weight is tried below the limit
    if (!(growth > kWeightGrowth)) {
        return;
    }
    // 3. the weight
    priv_verify_find_weight(stepper, t_final);
}

void priv_verify_find_weight(VerifyZonotopeStepper &stepper, double horizon) {
    // 1. the matrix of the certificate check
    const SparseMatrix A = SparseMatrix::from_dense(stepper.system().A);
    // 2. the first proposal that the certificate check accepts is kept
    priv_lyapunov_propose(A, horizon, [&](LyapunovMethod method, double sigma) {
        return aux_try_weight(stepper, A, method, sigma);
    });
}

VerifyZonotopeStepper::VerifyZonotopeStepper(VerifyZonoSystem sys, alg::Curvature curvature)
    : sys_(std::move(sys)), powers_(sys_.A.data(), sys_.n) {
    // 1. the scales of A, positive or no step is sound
    s_ = priv_verify_balance_scales(powers_.A(), sys_.n);
    scales_ok_ = scales_ok_ && aux_all_positive(s_);
    // 2. [B uc] and [B GU], points at nearest
    std::tie(u0_, MU_) = aux_input_points(sys_);
    // 3. which input parts are nonzero
    has_u_ = has_u_ || aux_nonzero(u0_);
    has_m_ = has_m_ || aux_nonzero(MU_);
    // 4. the curvature from the speed, by default where a constant input can cancel A x
    speed_ =
        curvature == alg::Curvature::speed || (curvature == alg::Curvature::automatic && has_u_);
}

void VerifyZonotopeStepper::set_weight(LyapunovWeight weight) {
    // 1. the weight is kept
    weight_ = std::move(weight);
    // 2. its certificate
    cert_ = priv_lyapunov_certificate(SparseMatrix::from_dense(sys_.A), weight_.P, weight_.L,
                                      weight_.a, weight_.growth);
}


// The step sizes ----------------------------------------------------------------------------------

const VerifyZonoStepCache *VerifyZonotopeStepper::level(double dt, bool full, bool substeps) {
    // 1. a step size that is not positive has no enclosures
    if (!(0 < dt)) {
        return nullptr;
    }
    // 2. the enclosures of the step size
    VerifyZonoStepCache &L = levels_[dt];
    // 3. computed where it is new
    if (L.dt != dt) {
        L.dt = dt;
        build_level(L);
    }
    // 4. those of the curvature, for a full step only
    if (full && !L.F_done) {
        build_curvature(L);
    }
    // 5. where one of them is not computed, from substeps, if the caller takes those
    const bool refused = !L.ball || !L.input || !L.gu_ok || (full && (!L.F || (speed_ && !L.G)));
    return !refused ? &L : (substeps ? substep_level(dt, full) : nullptr);
}

const VerifyZonoStepCache *VerifyZonotopeStepper::substep_level(double dt, bool full) {
    // 1. the enclosures of the step size from substeps, computed once
    const auto [at, fresh] = substeps_.try_emplace({dt, full});
    // 2. computed where it is new
    if (fresh) {
        at->second = build_substeps(dt, full);
    }
    // 3. none: the step size has no enclosures
    return at->second ? &*at->second : nullptr;
}

std::optional<VerifyZonoStepCache> VerifyZonotopeStepper::build_substeps(double dt, bool full) {
    // 1. the enclosures of dt composed from those of the substeps
    std::optional<VerifyZonoStepCache> L =
        priv_verify_substeps(powers_, sys_.A, s_, {u0_, MU_, sys_.p, has_u_}, dt, full);
    // 2. G only for the curvature from the speed, the row magnitudes of the input's orders
    if (L) {
        L->G = speed_ ? std::move(L->G) : std::nullopt;
        L->vs = aux_row_magnitudes(L->input, sys_.n, sys_.p);
    }
    // 3. as the enclosures of a step size
    return L;
}

void VerifyZonotopeStepper::build_curvature(VerifyZonoStepCache &L) {
    // 1. F for the states, and G for the curvature from the speed
    L.F = priv_verify_correction_state(powers_, s_, L.dt);
    L.G = speed_ && L.F ? priv_verify_correction_input(powers_, s_, L.dt) : std::nullopt;
    L.F_done = true;
}

void VerifyZonotopeStepper::build_level(VerifyZonoStepCache &L) {
    // 1. the number of states and of generators of the input
    const int64_t n = sys_.n, p = sys_.p;
    // 2. the ball of e^{A dt}
    L.ball = priv_verify_exp_ball(sys_.A, s_, L.dt);
    // 3. no input, or its solution
    L.gu_ok = true;
    L.input = has_u_ || has_m_ ? priv_verify_input_solution(powers_, s_, L.dt, u0_, MU_, p, true)
                               : std::optional(aux_zero_input(n, p));
    // 4. the ball's center on the host
    L.D = L.ball ? L.ball->D.data() : Vec();
    // 5. the row magnitudes of the orders folded in order
    L.vs = aux_row_magnitudes(L.input, n, p);
    // 6. G u0 as a box, each entry summed from the last index
    aux_gu_box(powers_, s_, L.dt, u0_, has_u_, n, L.gu_lo, L.gu_hi, L.gu_ok);
}


// The steps ---------------------------------------------------------------------------------------

VerifyZonoState VerifyZonotopeStepper::initial_state() const {
    // 1. the state of the initial set of the system
    return state_of(sys_.x0, sys_.G0);
}

VerifyZonoState VerifyZonotopeStepper::state_of(Vec c, Vec G) const {
    // 1. the zonotope, no errors
    VerifyZonoState st;
    st.c = std::move(c);
    st.G = std::move(G);
    // 2. Phi = I
    st.Phi = aux_identity(sys_.n);
    // 3. no input yet
    st.b.assign(sys_.n, 0.0);
    return st;
}

std::optional<VerifyZonoStepResult>
VerifyZonotopeStepper::advance(const VerifyZonoStepCache &L, double budget,
                               const VerifyZonoState &st) const {
    // 1. the step with a copy of the input's generators
    return advance(L, budget, st, st.P);
}

std::optional<VerifyZonoStepResult> VerifyZonotopeStepper::advance(const VerifyZonoStepCache &L,
                                                                   double budget,
                                                                   const VerifyZonoState &st,
                                                                   Vecs P) const {
    // 1. the input over the step: its orders carried by Phi, the remainder
    InputOrders orders = aux_input_orders(st, *L.input, sys_.n, sys_.p);
    StepBox boxes = aux_step_box(st, *L.input, L.vs, orders, sys_.n);
    // 2. the zonotope, Phi and their errors at t_{k+1}
    auto [next, local] =
        aux_carry(s_, L.D, L.ball->r, L.input->w_lo, L.input->w_hi, st, sys_.n, aux_generators(st));
    // 3. the input's generators reduced within the budget, its box and error
    next.P = priv_verify_girard_reduce(std::move(P), orders.added, boxes.box, budget);
    next.b = std::move(boxes.box);
    next.rho = st.rho + st.phi * aux_scaled_vec(s_, boxes.beta_u);
    // 4. the weight's carry, none if the step leaves its range
    if (!aux_weighted_carry(cert_, s_, L.dt, local, st, next)) {
        return std::nullopt;
    }
    // 5. the state, the input's share of the step and the set at its end
    VerifyZono stop = aux_stop(s_, next, sys_.n, aux_generators(st));
    return VerifyZonoStepResult{std::move(next), std::move(orders.added), std::move(boxes.share),
                                std::move(stop)};
}

VerifyZono VerifyZonotopeStepper::interval_set(const VerifyZonoStepCache &L,
                                               const VerifyZonoState &st,
                                               const VerifyZonoStepResult &r) const {
    // 1. the curvature from the speed, or by the state and the input one by one
    const int64_t m = aux_generators(st);
    const MatMid F = aux_mat_mid(*L.F);
    Curvature K = speed_ ? aux_speed_curvature(*L.G, powers_.A(), u0_, st, sys_.n, m)
                         : aux_curvature(F, st.c, st.G, sys_.n, m);
    // 2. there the input's share is a box of its own
    if (!speed_) {
        K.gu_lo = L.gu_lo;
        K.gu_hi = L.gu_hi;
    }
    // 3. with the linear combination and the errors from the states at both ends
    return aux_interval(s_, F, K, st, r.state, sys_.n, m);
}

VerifyZono VerifyZonotopeStepper::output(const VerifyZono &Z) const {
    // 1. the image, the box as the generators C e_i r_i
    return aux_map(sys_.C, Z, sys_.q, sys_.n);
}

VerifyZonoSets VerifyZonotopeStepper::output_sets(const VerifyZonoStepCache &L,
                                                  const VerifyZonoState &st,
                                                  const VerifyZonoStepResult &r) const {
    // 1. the set over the step in the state space
    VerifyZono Z = interval_set(L, st, r);
    // 2. its image in the outputs, and that of the set at the end
    VerifyZono Y = output(Z);
    return {std::move(Z), std::move(Y), output(r.stop)};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
