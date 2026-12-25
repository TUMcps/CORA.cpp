// priv_verify_ra_zonotope - reach-avoid verification of a linear system with zonotopes [1]
//
// The sound adaptive reach (priv_reach_adaptive_sound) computes the output sets within an error
// bound; the specifications are checked on these sets, whose flags remove the verified cells of the
// horizon. A violation is shown by a witness trajectory that is enclosed and checked, never by the
// inner approximation; otherwise the result is undecided. The error bound shrinks by the distances
// of the sets to the specifications until the flags settle every cell.
// Supported as in the ARCH benchmarks: x' = A x + B u, y = C x, a zonotope R0 and a constant
// zonotope U, no offsets; every specification applies over the whole horizon [0, t_final].
//
// The statistics are the refinements (iterations), the smallest step size and the number of steps
// of the last run, computation_time.
//
// Syntax:
//           res = priv_verify_ra_zonotope(sys, R0, U, t_final, specs);
//           res = priv_verify_ra_zonotope(sys, R0, U, t_final, specs, trace);
//           res = priv_verify_ra_zonotope(sys, params, specs);
//
// Inputs:
//           sys - linear system
//           params - the options with R0, U and t_final
//           specs - safe and unsafe sets
//           R0 - initial set (zonotope)
//           U - input set (zonotope)
//           t_final - final time
//           trace - optional: receives the passes, witnesses and the weight, for the oracle tests
//
// Outputs:
//           res - whether the specifications are verified, and the run's statistics
//
// See also: LinearSys::verify, priv_reach_adaptive_sound
//
// References:
//    [1] M. Wetzlinger et al. "Fully automated verification of linear systems using inner- and
//        outer-approximations of reachable sets", IEEE TAC, 2023.

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   25-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: contDynamics/@linearSys/private/priv_verifyRA_zonotope.m
// CORALean: ContDynamics/LinearSys/Operations/VerifyZonotopeRunFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "dynamics/linear_sys/private/priv_krylov.h"
#include "dynamics/linear_sys/private/priv_reach_adaptive_sound.h"
#include "dynamics/linear_sys/private/priv_suggest_expm.h"
#include "dynamics/linear_sys/private/priv_verify.h"
#include "dynamics/linear_sys/private/priv_verify_ra_geometry.h"
#include "dynamics/linear_sys/private/priv_verify_time.h"
#include "dynamics/linear_sys/private/priv_verify_zonotope_pass.h"
#include "dynamics/linear_sys/private/priv_verify_zonotope_step.h"
#include "sets/zonotope/private/priv.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

using namespace cora::sets;
using namespace cora::specification;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();


// Sets on the host --------------------------------------------------------------------------------

/// The output set as one zonotope: its generators, then its box where that has a width.
ZHost aux_zhost(const VerifyZono &Z) {
    ZHost h;
    h.n = static_cast<int>(Z.c.size());
    std::vector<std::size_t> axes;
    for (std::size_t i = 0; i < Z.r.size(); ++i) {
        if (Z.r[i] != 0) {
            axes.push_back(i);
        }
    }
    const std::size_t g = Z.G.size(), m = g + axes.size();
    h.m = static_cast<int>(m);
    h.c = Z.c;
    h.G.assign(Z.c.size() * m, 0.0);
    for (std::size_t i = 0; i < Z.c.size(); ++i) {
        for (std::size_t j = 0; j < g; ++j) {
            h.G[i * m + j] = Z.G[j][i];
        }
    }
    for (std::size_t a = 0; a < axes.size(); ++a) {
        h.G[axes[a] * m + g + a] = Z.r[axes[a]];
    }
    return h;
}


// Specifications ----------------------------------------------------------------------------------

/// The safe sets and the unsafe sets of the specifications. An unsafe set of one halfspace is
/// turned into the safe set of its complement; the others stay polytopes that must not be
/// intersected. All are to be verified over the whole horizon.
void aux_get_sets_from_spec(const std::vector<Specification> &specs, int64_t p,
                            std::vector<Poly> &safe_sets, std::vector<Poly> &unsafe_sets) {
    for (std::size_t i = 0; i < specs.size(); ++i) {
        const Specification &spec = specs[i];
        const std::vector<SpecRow> rows = priv_spec_rows(spec);
        // a safe set as it is; an unsafe one of one halfspace as the safe complement
        switch (spec.type()) {
        case SpecType::safe_set:
            safe_sets.push_back(priv_ra_polytope(rows, p, 1.0));
            safe_sets.back().spec = i;
            break;
        case SpecType::unsafe_set:
            if (rows.size() == 1) {
                safe_sets.push_back(priv_ra_polytope(rows, p, -1.0));
                safe_sets.back().spec = i;
            } else {
                unsafe_sets.push_back(priv_ra_polytope(rows, p, 1.0));
                unsafe_sets.back().spec = i;
                unsafe_sets.back().is_bounded = priv_ra_polytope_hull(unsafe_sets.back());
            }
            break;
        default:
            CORA_FAIL(Error::wrong_value, "unknown specification type");
        }
    }
    // an axis-aligned halfspace needs no inner set
    for (std::vector<Poly> *sets : {&safe_sets, &unsafe_sets}) {
        for (Poly &P : *sets) {
            int nnz = 0;
            for (double v : P.A) {
                nnz += v != 0;
            }
            P.fast_inner = P.rows == 1 && nnz == 1;
        }
    }
}


// The simulations ---------------------------------------------------------------------------------

// ode45 -------------------------------------------------------------------------------------------

/// The time points and states MATLAB's ode45 returns for x' = A x + b from x0 on [0, t_final]
/// with its default options; every accepted step adds three interpolated points and its end.
void aux_ode45(const std::vector<double> &A, int n, const std::vector<double> &b,
               std::vector<double> y, double t_final, std::vector<double> &times,
               std::vector<std::vector<double>> &states) {
    static const double c[7] = {0, 1.0 / 5, 3.0 / 10, 4.0 / 5, 8.0 / 9, 1, 1};
    // the Dormand-Prince tableau
    static const double a[7][6] = {
        {0, 0, 0, 0, 0, 0},
        {1.0 / 5, 0, 0, 0, 0, 0},
        {3.0 / 40, 9.0 / 40, 0, 0, 0, 0},
        {44.0 / 45, -56.0 / 15, 32.0 / 9, 0, 0, 0},
        {19372.0 / 6561, -25360.0 / 2187, 64448.0 / 6561, -212.0 / 729, 0, 0},
        {9017.0 / 3168, -355.0 / 33, 46732.0 / 5247, 49.0 / 176, -5103.0 / 18656, 0},
        {35.0 / 384, 0, 500.0 / 1113, 125.0 / 192, -2187.0 / 6784, 11.0 / 84}};
    static const double E[7] = {71.0 / 57600,      0,          -71.0 / 16695, 71.0 / 1920,
                                -17253.0 / 339200, 22.0 / 525, -1.0 / 40};
    const double rtol = numerics::kOdeRelTol, pow5 = 1.0 / 5;
    const double threshold = numerics::kOdeAbsTol / rtol;
    auto f = [&](const std::vector<double> &x) {
        std::vector<double> dx(b);
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                dx[i] += A[i * n + j] * x[j];
            }
        }
        // the right-hand side of x' = A x
        return dx;
    };
    // The largest step is a tenth of the horizon.
    const double hmax = 0.1 * t_final;
    double t = 0, absh = std::min(hmax, t_final);
    std::vector<std::vector<double>> k(7);
    k[0] = f(y);
    // The initial step size from the size of the derivative.
    double rh = 0;
    for (int i = 0; i < n; ++i) {
        rh = std::max(rh, std::abs(k[0][i]) / std::max(std::abs(y[i]), threshold));
    }
    rh /= 0.8 * std::pow(rtol, pow5);
    if (absh * rh > 1) {
        absh = 1 / rh;
    }

    // The coefficients of the dense output (MATLAB's ntrp45).
    static const double BI[7][4] = {{1, -183.0 / 64, 37.0 / 12, -145.0 / 128},
                                    {0, 0, 0, 0},
                                    {0, 1500.0 / 371, -1000.0 / 159, 1000.0 / 371},
                                    {0, -125.0 / 32, 125.0 / 12, -375.0 / 64},
                                    {0, 9477.0 / 3392, -729.0 / 106, 25515.0 / 6784},
                                    {0, -11.0 / 7, 11.0 / 3, -55.0 / 28},
                                    {0, 3.0 / 2, -4, 5.0 / 2}};
    times = {0.0};
    states = {y};
    bool done = false;
    while (!done) {
        const double hmin = 16 * std::nextafter(t, kInf) - 16 * t;
        absh = std::min(hmax, std::max(hmin, absh));
        double h = absh;
        // A step that gets within 10% of the end is stretched to it.
        if (1.1 * absh >= t_final - t) {
            h = t_final - t;
            absh = h;
            done = true;
        }
        bool nofailed = true, accept = false;
        double err = 0, tnew = 0;
        std::vector<double> ynew(n);
        while (true) {
            for (int s = 1; s < 7; ++s) {
                std::vector<double> ys(y);
                for (int i = 0; i < n; ++i) {
                    for (int q = 0; q < s; ++q) {
                        ys[i] += h * a[s][q] * k[q][i];
                    }
                }
                if (s == 6) {
                    ynew = ys;
                }
                k[s] = f(ys);
            }
            tnew = done ? t_final : t + h * c[5];
            h = tnew - t;
            // The error estimate: the difference of the fourth and fifth order solutions.
            err = 0;
            for (int i = 0; i < n; ++i) {
                double fe = 0;
                for (int s = 0; s < 7; ++s) {
                    fe += k[s][i] * E[s];
                }
                const double wt = std::max(std::max(std::abs(y[i]), std::abs(ynew[i])), threshold);
                err = std::max(err, absh * std::abs(fe) / wt);
            }
            accept = err <= rtol;
            if (accept) {
                break;
            }
            if (absh <= hmin) {
                break;
            }
            if (nofailed) {
                nofailed = false;
                absh = std::max(hmin, absh * std::max(0.1, 0.8 * std::pow(rtol / err, pow5)));
            } else {
                absh = std::max(hmin, 0.5 * absh);
            }
            h = absh;
            done = false;
        }
        // Output: three interpolation points and the end of the step.
        for (int r = 1; r <= 3; ++r) {
            const double s = r / 4.0;
            std::vector<double> yi(y);
            for (int i = 0; i < n; ++i) {
                for (int q = 0; q < 7; ++q) {
                    yi[i] += h * k[q][i] *
                             (BI[q][0] * s + BI[q][1] * s * s + BI[q][2] * s * s * s +
                              BI[q][3] * s * s * s * s);
                }
            }
            times.push_back(t + (tnew - t) * r / 4.0);
            states.push_back(yi);
        }
        times.push_back(tnew);
        states.push_back(ynew);
        if (nofailed) {
            const double temp = 1.25 * std::pow(err / rtol, pow5);
            absh = temp > 0.2 ? absh / temp : 5.0 * absh;
        }
        t = tnew;
        y = ynew;
        // the step is accepted: advance and reuse the last stage
        k[0] = k[6];
    }
}


// Initial error -----------------------------------------------------------------------------------

/// An estimate of the maximum allowed error from trajectories sampled from points on the facets
/// of the interval hull of R0, weighted to be strictest at the end of the horizon.
double aux_init_error(const Tensor &A, const std::optional<Tensor> &C, const Tensor &u_offset,
                      const Zonotope &R0, const std::vector<Poly> &safe_sets,
                      const std::vector<Poly> &unsafe_sets, double t_final) {
    const int n = static_cast<int>(A.shape()[0]);
    const std::vector<double> c = R0.center().data(), Gd = R0.generators().data();
    const int m0 = static_cast<int>(R0.nr_generators());
    std::vector<double> rad(n, 0.0);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < m0; ++j) {
            rad[i] += std::abs(Gd[j * n + i]);
        }
    }

    // The points: centers of the facets of the interval hull (the 10 longest edges at most).
    std::vector<int> dims;
    for (int i = 0; i < n; ++i) {
        if (rad[i] != 0) {
            dims.push_back(i);
        }
    }
    if (dims.size() > 10) {
        std::stable_sort(dims.begin(), dims.end(), [&](int p, int q) { return rad[p] > rad[q]; });
        dims.resize(10);
    }
    std::vector<std::vector<double>> points;
    if (dims.empty()) {
        points.push_back(c);
    }
    for (double s : {1.0, -1.0}) {
        for (int d : dims) {
            std::vector<double> x(c);
            x[d] += s * rad[d];
            points.push_back(x);
        }
    }

    // The augmented system [x; 1]' = [A b; 0 0] [x; 1] gives the exact solution by expm.
    const int N = n + 1;
    std::vector<double> Aaug(N * N, 0.0);
    const std::vector<double> Ad = A.data(), bd = u_offset.data();
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            Aaug[i * N + j] = Ad[i * n + j];
        }
        Aaug[i * N + n] = bd[i];
    }
    auto to_output = [&](const std::vector<double> &x) {
        if (!C) {
            return x;
        }
        const std::vector<int64_t> cs = C->shape();
        const std::vector<double> Cd = C->data();
        std::vector<double> y(cs[0], 0.0);
        for (int64_t i = 0; i < cs[0]; ++i) {
            for (int64_t j = 0; j < cs[1]; ++j) {
                y[i] += Cd[i * cs[1] + j] * x[j];
            }
        }
        return y;
    };
    // The trajectory through x0 at time t as an output, a suggestion: it chooses error bounds.
    auto output_at = [&](const std::vector<double> &x0, double t) {
        std::vector<double> Mt(Aaug);
        for (double &v : Mt) {
            v *= t;
        }
        const std::vector<double> E = priv_suggest_expm(Mt, N);
        std::vector<double> x(n);
        for (int i = 0; i < n; ++i) {
            x[i] = E[i * N + n];
            for (int j = 0; j < n; ++j) {
                x[i] += E[i * N + j] * x0[j];
            }
        }
        return to_output(x);
    };

    double err = kInf, dt = 0;
    for (std::size_t i = 0; i < points.size(); ++i) {
        std::vector<double> t;
        std::vector<std::vector<double>> x0states;
        if (i == 0) {
            aux_ode45(Ad, n, bd, points[0], t_final, t, x0states);
            // The step of the discrete-time simulation: twice the mean step of the ode solver.
            const double mean_step = (t.back() - t.front()) / double(t.size() - 1);
            dt = t_final / std::ceil(t_final / (2 * mean_step));
        } else {
            const int steps = static_cast<int>(std::round(t_final / dt));
            for (int j = 0; j <= steps; ++j) {
                t.push_back(j * dt);
            }
        }
        const double scale_min = priv_ra_scale_min(t);
        std::vector<std::vector<double>> y;
        y.reserve(t.size());
        for (std::size_t j = 0; j < t.size(); ++j) {
            y.push_back(i == 0 ? to_output(x0states[j]) : output_at(points[i], t[j]));
        }

        // The distance of the output trajectory to the unsafe sets.
        for (const Poly &P : unsafe_sets) {
            for (std::size_t j = 0; j < t.size(); ++j) {
                if (!(t[j] <= t_final)) {
                    continue;
                }
                double est;
                if (priv_ra_contains(P, y[j])) {
                    est = priv_ra_distance_to_boundary(P, y[j]);
                } else if (P.is_bounded) {
                    // The distance to the interval hull is counted negative: always smaller.
                    if (!(priv_ra_distance_interval_point(P, y[j]) < err)) {
                        continue;
                    }
                    est = priv_ra_distance_poly_point(P, y[j]);
                } else {
                    est = P.rows == 1 ? priv_ra_row_dot(P, 0, y[j]) - P.b[0]
                                      : priv_ra_distance_poly_point(P, y[j]);
                }
                if (!std::isnan(est)) {
                    err = std::min(err, est * scale_min);
                }
            }
        }

        // The distance to the safe sets.
        for (const Poly &P : safe_sets) {
            for (std::size_t j = 0; j < t.size(); ++j) {
                if (!(t[j] <= t_final)) {
                    continue;
                }
                double est;
                if (priv_ra_contains(P, y[j])) {
                    est = priv_ra_distance_to_boundary(P, y[j]);
                } else if (P.rows == 1) {
                    est = priv_ra_row_dot(P, 0, y[j]) - P.b[0];
                } else {
                    est = priv_ra_distance_poly_point(P, y[j]);
                }
                // Each point is weighted by the scale at its own time (unlike the unsafe sets).
                if (!std::isnan(est)) {
                    err = std::min(err, est * (10 - 9 / t.back() * t[j]));
                }
            }
        }
    }
    return err;
}


// The sound pass ----------------------------------------------------------------------------------

/// The finest level of the adaptive reach: the horizon has 2^kLevels cells.
constexpr int kLevels = 30;
/// The refinements by a factor after the distances found nothing to decide while the flags have not
/// verified every cell.
constexpr int kSoundRefinements = 3;
/// Tuning: no refinement by a factor starts after this many seconds (each tightens the error bound
/// tenfold, and its reach can take very long).
constexpr double kSoundRefineSeconds = 60.0;
/// The times of a step at which a witness is sought, as shares of the step.
constexpr double kWitnessShares[] = {1.0, 0.0, 0.5, 0.25, 0.75};


// The unverified cells ----------------------------------------------------------------------------

/// The cells of the horizon where a specification is not verified: sorted, disjoint stretches.
using OpenCells = std::vector<CellStretch>;

/// The number of unverified cells of all specifications: whether a run made progress.
int64_t aux_open_length(const std::vector<OpenCells> &open) {
    int64_t total = 0;
    for (const OpenCells &U : open) {
        for (const CellStretch &s : U) {
            total += s[1] - s[0];
        }
    }
    return total;
}

/// Whether the step shares a cell with the unverified ones.
bool aux_meets(const OpenCells &U, const AdaptiveSoundStep &step) {
    return std::any_of(U.begin(), U.end(), [&](const CellStretch &s) {
        return step.start < s[1] && s[0] < step.start + step.width;
    });
}

/// The stretches of the horizon where every specification is verified: no set is needed there.
std::vector<CellStretch> aux_verified_cells(const std::vector<OpenCells> &open) {
    OpenCells rest{{0, int64_t(1) << kLevels}};
    for (const OpenCells &U : open) {
        for (const CellStretch &s : U) {
            priv_verify_setdiff(rest, s[0], s[1]);
        }
    }
    return rest;
}


// The sound problem -------------------------------------------------------------------------------

/// The specifications as the sound pass checks them: their own rows a'y <= b, not normalized.
std::vector<VerifySpecSet> aux_sound_specs(const std::vector<Specification> &specs) {
    std::vector<VerifySpecSet> out;
    for (const Specification &spec : specs) {
        VerifySpecSet S;
        S.safe = spec.type() == SpecType::safe_set;
        for (const SpecRow &h : priv_spec_rows(spec)) {
            S.a.push_back(h.a);
            S.b.push_back(h.b);
        }
        out.push_back(std::move(S));
    }
    return out;
}


// The witnesses -----------------------------------------------------------------------------------

/// The point of the box [-1, 1]^m that is extreme along v: the signs of v (1 for 0).
std::vector<double> aux_signs(const std::vector<double> &v) {
    std::vector<double> s(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) {
        s[i] = v[i] < 0 ? -1.0 : 1.0;
    }
    return s;
}

/// Candidates of a violation of S at t, an initial point and a constant input: the trajectory map
/// y = y0 + Mb b + Mu beta from a suggested exponential of [A B; 0 0] t, then the extreme point
/// along each row of a safe set, or by a linear program the point deepest inside an unsafe set.
std::vector<std::pair<std::vector<double>, std::vector<double>>>
aux_witness_candidates(const VerifyZonoSystem &S, const VerifySpecSet &spec, double t) {
    const int64_t n = S.n, m = S.m, k = S.k, p = S.p, q = S.q, N = n + k;
    std::vector<double> aug(std::size_t(N * N), 0.0);
    const std::vector<double> a = S.A.data();
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j < n; ++j) {
            aug[std::size_t(i * N + j)] = a[std::size_t(i * n + j)] * t;
        }
        for (int64_t j = 0; j < k; ++j) {
            aug[std::size_t(i * N + n + j)] = S.B[std::size_t(i * k + j)] * t;
        }
    }
    const std::vector<double> E = priv_suggest_expm(aug, N);
    // y0 = C (Phi x0 + Gamma uc), Mb = C Phi G0, Mu = C Gamma GU
    std::vector<double> x(n, 0.0), Xb(std::size_t(n * m), 0.0), Xu(std::size_t(n * p), 0.0);
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j < n; ++j) {
            const double e = E[std::size_t(i * N + j)];
            x[i] += e * S.x0[j];
            for (int64_t c = 0; c < m; ++c) {
                Xb[std::size_t(i * m + c)] += e * S.G0[std::size_t(j * m + c)];
            }
        }
        for (int64_t j = 0; j < k; ++j) {
            const double g = E[std::size_t(i * N + n + j)];
            x[i] += g * S.uc[j];
            for (int64_t c = 0; c < p; ++c) {
                Xu[std::size_t(i * p + c)] += g * S.GU[std::size_t(j * p + c)];
            }
        }
    }
    // the rows of the specification on the coefficients: h'y = h'y0 + (h'Mb) b + (h'Mu) beta
    const std::size_t rows = spec.b.size();
    std::vector<double> off(rows, 0.0);
    std::vector<std::vector<double>> rb(rows, std::vector<double>(m, 0.0)),
        ru(rows, std::vector<double>(p, 0.0));
    for (std::size_t r = 0; r < rows; ++r) {
        for (int64_t l = 0; l < q; ++l) {
            for (int64_t i = 0; i < n; ++i) {
                const double hc = spec.a[r][l] * S.C[std::size_t(l * n + i)];
                off[r] += hc * x[i];
                for (int64_t c = 0; c < m; ++c) {
                    rb[r][c] += hc * Xb[std::size_t(i * m + c)];
                }
                for (int64_t c = 0; c < p; ++c) {
                    ru[r][c] += hc * Xu[std::size_t(i * p + c)];
                }
            }
        }
    }
    std::vector<std::pair<std::vector<double>, std::vector<double>>> out;
    if (spec.safe) {
        for (std::size_t r = 0; r < rows; ++r) {
            out.emplace_back(aux_signs(rb[r]), aux_signs(ru[r]));
        }
        return out;
    }
    // max s subject to the rows h_r'y + s <= b_r over the box of the coefficients
    LinProg lp;
    lp.n = int(m + p + 1);
    lp.f.assign(lp.n, 0.0);
    lp.f.back() = -1.0;
    lp.lb.assign(lp.n, -1.0);
    lp.ub.assign(lp.n, 1.0);
    lp.lb.back() = -kInf;
    lp.ub.back() = kInf;
    // one row per halfspace: the coefficients of b and beta, then s
    for (std::size_t r = 0; r < rows; ++r) {
        std::vector<double> row(rb[r]);
        row.insert(row.end(), ru[r].begin(), ru[r].end());
        row.push_back(1.0);
        lp.Aineq.insert(lp.Aineq.end(), row.begin(), row.end());
        lp.bineq.push_back(spec.b[r] - off[r]);
    }
    const LinProgResult res = linprog(lp, false);
    if (res.status != LinProgResult::Status::optimal || !(res.fval < 0)) {
        return out;
    }
    auto clamp = [](double v) { return std::min(1.0, std::max(-1.0, v)); };
    std::vector<double> b(m), beta(p);
    for (int64_t c = 0; c < m; ++c) {
        b[c] = clamp(res.x[c]);
    }
    for (int64_t c = 0; c < p; ++c) {
        beta[c] = clamp(res.x[m + c]);
    }
    out.emplace_back(std::move(b), std::move(beta));
    return out;
}


// The falsification -------------------------------------------------------------------------------

/// A witness of a violation of specification `spec` in the step [t0, t1]: the candidates at a few
/// times of the step, each checked by the sound pass; the falsifying initial state if one holds.
std::optional<Falsification> aux_falsify(VerifyZonotopePass &pass,
                                         const std::vector<VerifySpecSet> &specs, std::size_t spec,
                                         double t0, double t1, double t_final,
                                         VerifyZonotopeTrace *trace) {
    const VerifyZonoSystem &S = pass.system();
    for (const double share : kWitnessShares) {
        const double t = std::min(t_final, t0 + share * (t1 - t0));
        if (!(t > 0)) {
            continue;
        }
        for (const auto &[b, beta] : aux_witness_candidates(S, specs[spec], t)) {
            if (trace) {
                trace->witnesses.push_back({spec, t, b, beta});
            }
            if (!pass.witness(specs[spec], t, b, beta)) {
                continue;
            }
            std::vector<double> x0(S.x0);
            for (int64_t i = 0; i < S.n; ++i) {
                for (int64_t c = 0; c < S.m; ++c) {
                    x0[i] += S.G0[std::size_t(i * S.m + c)] * b[c];
                }
            }
            // the point is rounded: that of a box is moved back into it
            const sets::HostZonotope R0{S.n, S.m, S.x0, S.G0};
            if (sets::priv_is_axis_box(R0)) {
                sets::priv_into_box(R0, x0);
            }
            return Falsification{Tensor::like(S.A, x0, {S.n, 1}), t};
        }
    }
    return std::nullopt;
}


// The run -----------------------------------------------------------------------------------------

/// One run of the verification: the sound adaptive reach with an error bound, the specifications on
/// its sets, and the distances that refine the bound, until a verdict.
struct RaRun {
    double t_final;
    VerifyZonotopeTrace *trace;
    std::chrono::steady_clock::time_point start;
    VerifyResult res;
    std::vector<Poly> safe_sets, unsafe_sets;
    VerifyZonotopePass pass;
    std::vector<VerifySpecSet> sound_specs;
    std::vector<OpenCells> open; ///< per specification, the cells that are not verified
    double emax = 0;
    int sound_refinements = 0;
    bool decided = false;
    // the state of the running refinement
    std::vector<AdaptiveSoundStep> steps;
    std::vector<OpenCells> asked; ///< the unverified cells when the reach started
    double d_go = -kInf, d_gi = -kInf, d_fo = -kInf, d_fi = kInf;
    int ind_go = -1, ind_gi = -1, ind_fo = -1, ind_fi = -1;
    const Poly *poly_fi = nullptr;
    std::vector<std::optional<InnerSet>> inner;

    /// The run for the system: the specifications as polytopes and as the sound pass checks them,
    /// and the first error bound, estimated from simulations (U centered).
    RaRun(const LinearSys &sys, const Zonotope &R0, const Zonotope &U, double t_final_,
          const std::vector<Specification> &specs, VerifyZonotopeTrace *trace_)
        : t_final(t_final_), trace(trace_), start(std::chrono::steady_clock::now()),
          pass(priv_verify_zono_system(sys, R0, U)), sound_specs(aux_sound_specs(specs)),
          open(specs.size(), OpenCells{{0, int64_t(1) << kLevels}}) {
        aux_get_sets_from_spec(specs, pass.system().q, safe_sets, unsafe_sets);
        priv_verify_attach_weight(pass, t_final);
        if (trace) {
            trace->weight = pass.weight();
            trace->speed = pass.speed();
            trace->specs = sound_specs;
        }
        // the estimate alone flushes denormal numbers: the sound steps run as they are proven
        [[maybe_unused]] const VerifyFlushDenormals flush; // a no-op off x86
        const Tensor no_input = sys.A().zeros_like({pass.system().n, 1});
        emax = aux_init_error(sys.A(), sys.C(), no_input, R0, safe_sets, unsafe_sets, t_final);
    }

    /// The time of a cell of the horizon.
    double time(int64_t cell) const { return t_final * std::ldexp(double(cell), -kLevels); }

    /// The verdict is reached: the computation time is stored.
    void finish() {
        res.computation_time = priv_seconds_since(start);
        if (res.verified || res.falsification) {
            res.decided_by = VerifyLoop::certified; // by the sound pass or its witness
        }
        decided = true;
    }

    /// The witness of step j, checked by the sound pass.
    std::optional<Falsification> witness_of(const Poly &P, std::size_t j) {
        return aux_falsify(pass, sound_specs, P.spec, time(steps[j].start),
                           time(steps[j].start + steps[j].width), t_final, trace);
    }

    /// The step other than j whose outer approximation leaves the safe set P furthest.
    std::optional<std::size_t> furthest_step(const Poly &P, std::size_t j) const {
        std::optional<std::size_t> far;
        double most = 0;
        for (std::size_t k = 0; k < steps.size(); ++k) {
            if (k == j || !steps[k].sets || !aux_meets(asked[P.spec], steps[k])) {
                continue;
            }
            const double d = priv_ra_containment_check_zono(aux_zhost(steps[k].sets->first), P);
            if (d - steps[k].error > most) {
                most = d - steps[k].error, far = k;
            }
        }
        return far;
    }

    /// The specifications are violated: a witness checked by the sound pass, else undecided. The
    /// inner approximation also sees inputs that vary, which the witness does not take: a safe set
    /// without a witness in step j gets one more try where it is left furthest.
    void falsify(const Poly &P, std::size_t j, bool safe = false) {
        res.falsification = witness_of(P, j);
        const std::optional<std::size_t> far =
            safe && !res.falsification ? furthest_step(P, j) : std::nullopt;
        if (far) {
            res.falsification = witness_of(P, *far);
        }
        res.verified = false;
        finish();
    }

    /// The inner approximation of the step j: Z minus the ball of the 1-norm with radius sqrt(q)
    /// times the error of the step, formed on first use.
    const InnerSet &inner_of(std::size_t j) {
        if (!inner[j]) {
            const ZHost Z = aux_zhost(steps[j].sets->first);
            inner[j] = InnerSet{Z, std::sqrt(double(Z.n)) * steps[j].error};
        }
        return *inner[j];
    }

    /// Counts the refinement; the error bound must be a positive number.
    void count_iteration() {
        ++res.iterations;
        if (!(emax > 0) || !std::isfinite(emax)) {
            CORA_FAIL(Error::special_error, "the error bound left the valid range");
        }
    }

    /// Whether every specification is verified; the verdict is then final.
    bool verified_everywhere() {
        if (!all_verified()) {
            return false;
        }
        res.verified = true;
        finish();
        return true;
    }

    /// Forgets the distances of the outer (Go, Fo) and inner (Gi, Fi) approximations to the sets G
    /// and F.
    void reset_distances() {
        d_go = d_gi = d_fo = -kInf;
        d_fi = kInf;
        ind_go = ind_gi = ind_fo = ind_fi = -1;
        poly_fi = nullptr;
        inner.assign(steps.size(), std::nullopt);
    }

    /// Whether the distances decide by a violation to witness; the witness search then runs.
    bool witnessed() {
        if (d_fi == 0 && !(d_go <= 0 && d_fo <= 0)) {
            falsify(*poly_fi, std::size_t(ind_fi));
            return true;
        }
        return false;
    }

    /// Whether the outer approximations meet the sets everywhere, verified where the flags are not
    /// yet: the error bound is refined by a factor then.
    bool met_everywhere() {
        if (d_go <= 0 && d_fo <= 0) {
            refine_by_factor();
            return true;
        }
        return false;
    }

    /// The sound adaptive reach with the bound emax, in full where a specification is not verified;
    /// undecided if a step of the finest level exceeds the bound.
    bool outer_approximation() {
        asked = open;
        std::optional<std::vector<AdaptiveSoundStep>> reached =
            priv_reach_adaptive_sound(pass, {t_final, emax, kLevels, aux_verified_cells(open)});
        if (!reached) {
            finish();
            return false;
        }
        steps = std::move(*reached);
        // the statistics, and the grid for the oracle tests
        res.num_steps = static_cast<int>(steps.size());
        res.time_step = kInf;
        std::vector<VerifyGridStep> grid;
        for (const AdaptiveSoundStep &step : steps) {
            res.time_step = std::min(res.time_step, step.dt);
            grid.push_back({step.dt, step.sets.has_value(), step.budget});
        }
        if (trace) {
            trace->passes.push_back(std::move(grid));
        }
        return true;
    }

    /// The specifications on the sets: a flag removes the cells of the step.
    void check_flags() {
        for (const AdaptiveSoundStep &step : steps) {
            for (std::size_t s = 0; step.sets && s < sound_specs.size(); ++s) {
                if (aux_meets(open[s], step) &&
                    priv_verify_spec_holds(step.sets->first, sound_specs[s])) {
                    priv_verify_setdiff(open[s], step.start, step.start + step.width);
                }
            }
        }
        if (trace) {
            trace->open.push_back(open);
        }
    }

    /// Whether no specification has an unverified cell left.
    bool all_verified() const { return aux_open_length(open) == 0; }

    /// The outer approximation inside the safe sets, the inner one not inside: unsafe. True if a
    /// violation is witnessed (or the sound pass fails to).
    bool check_safe_sets() {
        for (const Poly &P : safe_sets) {
            for (std::size_t j = 0; j < steps.size(); ++j) {
                if (!steps[j].sets || !aux_meets(asked[P.spec], steps[j])) {
                    continue;
                }
                const ZHost Z = aux_zhost(steps[j].sets->first);
                const double err = steps[j].error;
                double d = priv_ra_containment_check_zono(Z, P);
                if (d > d_go) {
                    d_go = d, ind_go = static_cast<int>(j);
                }
                // One halfspace perpendicular to an axis: no need for the inner approximation.
                if (P.fast_inner && d > err) {
                    falsify(P, j, true);
                    return true;
                }
                if (d > err) {
                    d = priv_ra_containment_check_inner(inner_of(j), P);
                    if (d > 0) {
                        falsify(P, j, true);
                        return true;
                    }
                } else {
                    d = d - err;
                }
                if (d > d_gi) {
                    d_gi = d, ind_gi = static_cast<int>(j);
                }
            }
        }
        return false;
    }

    /// The outer approximation outside the unsafe sets, the inner one inside: unsafe. True if a
    /// violation is witnessed (or the sound pass fails to).
    bool check_unsafe_sets() {
        for (const Poly &P : unsafe_sets) {
            for (std::size_t j = 0; j < steps.size(); ++j) {
                if (!steps[j].sets || !aux_meets(asked[P.spec], steps[j])) {
                    continue;
                }
                const ZHost Z = aux_zhost(steps[j].sets->first);
                if (!priv_ra_intersection_check_fast(Z, P)) {
                    continue;
                }
                double d = priv_ra_distance_intersection_zono(Z, P);
                if (d > d_fo) {
                    d_fo = d, ind_fo = static_cast<int>(j);
                }
                if (P.fast_inner && d > steps[j].error) {
                    falsify(P, j);
                    return true;
                }
                d = priv_ra_intersection_check_inner(inner_of(j), P);
                // The program returns 0 for an intersection up to its accuracy.
                if (d <= numerics::kLpDistanceZero) {
                    d = 0;
                }
                if (d < 0) {
                    falsify(P, j);
                    return true;
                }
                if (d < d_fi) {
                    d_fi = d, ind_fi = static_cast<int>(j), poly_fi = &P;
                }
            }
        }
        return false;
    }

    /// The distances have nothing to refine by: the bound is scaled by 0.1, until these refinements
    /// are spent (tuning), gain nothing or take long.
    void refine_by_factor() {
        const bool progress = aux_open_length(open) < aux_open_length(asked);
        ++sound_refinements;
        if (sound_refinements > kSoundRefinements || (sound_refinements > 1 && !progress) ||
            priv_seconds_since(start) > kSoundRefineSeconds) {
            finish();
            return;
        }
        emax *= 0.1;
    }

    /// The error bound updated by the distance that is closest to being decided.
    void refine_by_distance() {
        double d;
        int ind;
        if (-d_gi < d_fi) {
            d = -d_gi;
            ind = ind_gi;
        } else {
            d = d_fi;
            ind = ind_fi;
        }
        // an outer distance counts only where some step met the set (else it is -Inf)
        if (ind_fo >= 0 && d_fo != 0 && d_fo < d) {
            d = d_fo, ind = ind_fo;
        }
        if (ind_go >= 0 && d_go >= 0 && d_go < d) {
            d = d_go, ind = ind_go;
        }
        if (ind < 0) {
            CORA_FAIL(Error::special_error, "no step to refine the error bound by");
        }
        emax = std::max(0.1 * emax, std::min(d * emax / steps[std::size_t(ind)].error, 0.9 * emax));
    }
};

} // namespace


// ===========================================  MAIN  =========================================== //

// NOLINT(length): one call per step of a refinement
VerifyResult priv_verify_ra_zonotope(const LinearSys &sys, const Zonotope &R0, const Zonotope &U,
                                     double t_final, const std::vector<Specification> &specs,
                                     VerifyZonotopeTrace *trace) {
    // 1. the run: the canonical system, the sets of the specifications, the sound pass, emax
    RaRun run(sys, R0, U, t_final, specs, trace);
    // 2. the error bound is refined until the sound pass decides or the refinements are spent
    while (!run.decided) {
        // a. counted; the error bound is a positive number
        run.count_iteration();
        // b. the sound adaptive reach with the bound emax, undecided if there is none
        if (!run.outer_approximation()) {
            continue;
        }
        // c. the specifications on its sets: the flags remove the verified cells
        run.check_flags();
        // d. every specification is verified
        if (run.verified_everywhere()) {
            continue;
        }
        // e. distances of the outer (Go, Fo) and inner (Gi, Fi) approximations to the sets G and F
        run.reset_distances();
        // f. a safe or an unsafe set decides
        if (run.check_safe_sets() || run.check_unsafe_sets()) {
            continue;
        }
        // g. decided by the distances: a violation to witness
        if (run.witnessed()) {
            continue;
        }
        // h. the approximations meet the sets everywhere: verified where the flags are not yet
        if (run.met_everywhere()) {
            continue;
        }
        // i. otherwise the error bound is updated by the distance closest to being decided
        run.refine_by_distance();
    }
    // 3. the verdict, with its statistics
    return run.res;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
