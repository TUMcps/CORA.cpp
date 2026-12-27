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

// Authors:       Claude Opus 5.5, Claude Opus 5.6
// Written:       02-November-2026
// Last update:   27-December-2026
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
                if (priv_ra_is_empty(unsafe_sets.back())) {
                    CORA_FAIL(Error::wrong_value, "an unsafe set is empty");
                }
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

/// The trials after which a simulation has failed.
constexpr int kOdeTrials = 1000000;

/// The fifth root of x in [0, 1] by Newton's method from 1; its steps reach it where it is above
/// 0.1, and the step control cuts off below. Not std::pow, whose last bit depends on the platform.
double aux_fifth_root(double x) {
    double r = 1;
    for (int i = 0; i < 16; ++i) {
        r = (4 * r + x / (r * r * r * r)) / 5;
    }
    return r;
}

/// The time points and states MATLAB's ode45 returns for x' = A x from y on [0, t_final] with its
/// default options; every accepted step adds three interpolated points and its end.
void aux_ode45(const std::vector<double> &A, int n, std::vector<double> y, double t_final,
               std::vector<double> &times, std::vector<std::vector<double>> &states) {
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
    // the coefficients of the dense output (MATLAB's ntrp45)
    static const double BI[7][4] = {{1, -183.0 / 64, 37.0 / 12, -145.0 / 128},
                                    {0, 0, 0, 0},
                                    {0, 1500.0 / 371, -1000.0 / 159, 1000.0 / 371},
                                    {0, -125.0 / 32, 125.0 / 12, -375.0 / 64},
                                    {0, 9477.0 / 3392, -729.0 / 106, 25515.0 / 6784},
                                    {0, -11.0 / 7, 11.0 / 3, -55.0 / 28},
                                    {0, 3.0 / 2, -4, 5.0 / 2}};
    const double rtol = numerics::kOdeRelTol;
    const double threshold = numerics::kOdeAbsTol / rtol;
    // the right-hand side
    auto f = [&](const std::vector<double> &x) {
        std::vector<double> dx(n, 0.0);
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                dx[i] += A[i * n + j] * x[j];
            }
        }
        return dx;
    };
    // the largest step is a tenth of the horizon, the first one follows the size of the derivative
    const double hmax = 0.1 * t_final;
    double t = 0, absh = hmax;
    std::vector<std::vector<double>> k(7);
    k[0] = f(y);
    double rh = 0;
    for (int i = 0; i < n; ++i) {
        rh = std::max(rh, std::abs(k[0][i]) / std::max(std::abs(y[i]), threshold));
    }
    rh /= 0.8 * aux_fifth_root(rtol);
    if (absh * rh > 1) {
        absh = 1 / rh;
    }
    times = {0.0};
    states = {y};
    bool failed = false; // whether a trial of the running step failed
    for (int trial = 0; t < t_final; ++trial) {
        if (trial == kOdeTrials) {
            CORA_FAIL(Error::special_error, "the simulation for the first error bound stopped");
        }
        // the step within its bounds; one that gets within 10% of the end is stretched to it
        const double hmin = std::ldexp(t, -48);
        absh = std::min(hmax, std::max(hmin, absh));
        const bool last = 1.1 * absh >= t_final - t;
        absh = last ? t_final - t : absh;
        std::vector<double> ynew(n);
        for (int s = 1; s < 7; ++s) {
            ynew = y;
            for (int i = 0; i < n; ++i) {
                for (int q = 0; q < s; ++q) {
                    ynew[i] += absh * a[s][q] * k[q][i];
                }
            }
            k[s] = f(ynew);
        }
        // the error estimate: the difference of the fourth and fifth order solutions
        double err = 0;
        for (int i = 0; i < n; ++i) {
            double fe = 0;
            for (int s = 0; s < 7; ++s) {
                fe += k[s][i] * E[s];
            }
            const double wt = std::max(std::max(std::abs(y[i]), std::abs(ynew[i])), threshold);
            err = std::max(err, absh * std::abs(fe) / wt);
        }
        if (!(err <= rtol) && absh > hmin) {
            const double shrink = failed ? 0.5 : std::max(0.1, 0.8 * aux_fifth_root(rtol / err));
            absh = shrink * absh;
            failed = true;
            continue;
        }
        // three interpolation points and the end of the step
        const double tnew = last ? t_final : t + absh;
        for (int r = 1; r <= 3; ++r) {
            const double s = r / 4.0;
            std::vector<double> yi(y);
            for (int i = 0; i < n; ++i) {
                for (int q = 0; q < 7; ++q) {
                    yi[i] += absh * k[q][i] *
                             (BI[q][0] * s + BI[q][1] * s * s + BI[q][2] * s * s * s +
                              BI[q][3] * s * s * s * s);
                }
            }
            times.push_back(t + (tnew - t) * s);
            states.push_back(yi);
        }
        times.push_back(tnew);
        states.push_back(ynew);
        if (!failed) {
            const double grow = 1.25 * aux_fifth_root(err / rtol);
            absh = grow > 0.2 ? absh / grow : 5.0 * absh;
        }
        // the step is accepted: advance and reuse the last stage
        failed = false;
        t = tnew;
        y = ynew;
        k[0] = k[6];
    }
}


// Initial error -----------------------------------------------------------------------------------

/// The points whose trajectories are sampled: the centers of the facets of the interval hull of R0,
/// of the 10 longest edges at most; the center for a point.
std::vector<std::vector<double>> aux_init_points(const Zonotope &R0) {
    const std::vector<double> c = R0.center().data(), Gd = R0.generators().data();
    const int n = static_cast<int>(c.size()), m0 = static_cast<int>(R0.nr_generators());
    std::vector<double> rad(n, 0.0);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < m0; ++j) {
            rad[i] += std::abs(Gd[j * n + i]);
        }
    }
    // the axes with a radius, the longest first where there are too many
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
    return points;
}

/// The error bound after the output y at the time t of a trajectory that ends at t_end: at most the
/// distance to an unsafe set times the smallest scale and the one to a safe set times the scale at
/// t.
double aux_smaller_error(double err, const std::vector<double> &y, double t, double t_end,
                         double scale_min, const std::vector<Poly> &safe_sets,
                         const std::vector<Poly> &unsafe_sets) {
    for (const Poly &P : unsafe_sets) {
        err = std::min(err, priv_ra_distance_point(P, y) * scale_min);
    }
    for (const Poly &P : safe_sets) {
        err = std::min(err, priv_ra_distance_point(P, y) * (10 - 9 / t_end * t));
    }
    return err;
}

/// An estimate of the maximum allowed error of x' = A x, y = C x (C none: the states) from sampled
/// trajectories, weighted to be strictest at the end of the horizon: a suggestion for the first
/// pass.
double aux_init_error(const Tensor &A, const std::optional<Tensor> &C, const Zonotope &R0,
                      const std::vector<Poly> &safe_sets, const std::vector<Poly> &unsafe_sets,
                      double t_final) {
    const int n = static_cast<int>(A.shape()[0]);
    const std::vector<double> Ad = A.data(), Cd = C ? C->data() : std::vector<double>();
    const int q = C ? static_cast<int>(C->shape()[0]) : n;
    auto times = [n](const std::vector<double> &M, int rows, const std::vector<double> &x) {
        std::vector<double> y(rows, 0.0);
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < n; ++j) {
                y[i] += M[i * n + j] * x[j];
            }
        }
        return y;
    };
    auto output = [&](const std::vector<double> &x) { return C ? times(Cd, q, x) : x; };
    // the first point's trajectory at the steps of ode45
    const std::vector<std::vector<double>> points = aux_init_points(R0);
    std::vector<double> t;
    std::vector<std::vector<double>> x;
    aux_ode45(Ad, n, points[0], t_final, t, x);
    double err = kInf, scale_min = priv_ra_scale_min(t);
    for (std::size_t j = 0; j < t.size(); ++j) {
        err =
            aux_smaller_error(err, output(x[j]), t[j], t.back(), scale_min, safe_sets, unsafe_sets);
    }
    // the others at steps of twice the mean one, by a suggested exponential
    const int steps = static_cast<int>(t.size() - 1) / 2;
    t.clear();
    for (int j = 0; j <= steps; ++j) {
        t.push_back(j * (t_final / steps));
    }
    scale_min = priv_ra_scale_min(t);
    for (const double tj : t) {
        std::vector<double> At(Ad);
        for (double &v : At) {
            v *= tj;
        }
        const std::vector<double> E = priv_suggest_expm(At, n);
        for (std::size_t i = 1; i < points.size(); ++i) {
            err = aux_smaller_error(err, output(times(E, n, points[i])), tj, t.back(), scale_min,
                                    safe_sets, unsafe_sets);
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
    VerifyZonotopeDistances dist;
    const Poly *poly_fi = nullptr;
    std::vector<std::optional<InnerSet>> inner;

    /// The run for the system: the specifications as polytopes and as the sound pass checks them,
    /// and the first error bound, estimated from simulations without an input.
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
        emax = aux_init_error(sys.A(), sys.C(), R0, safe_sets, unsafe_sets, t_final);
        if (trace) {
            trace->first_error = emax;
        }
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
        dist = {};
        poly_fi = nullptr;
        inner.assign(steps.size(), std::nullopt);
    }

    /// Whether the distances decide by a violation to witness; the witness search then runs.
    bool witnessed() {
        if (dist.fi == 0 && !(dist.go <= 0 && dist.fo <= 0)) {
            falsify(*poly_fi, std::size_t(dist.ind_fi));
            return true;
        }
        return false;
    }

    /// Whether the outer approximations meet the sets everywhere, verified where the flags are not
    /// yet: the error bound is refined by a factor then.
    bool met_everywhere() {
        if (dist.go <= 0 && dist.fo <= 0) {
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
                if (d > dist.go) {
                    dist.go = d, dist.ind_go = static_cast<int>(j);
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
                if (d > dist.gi) {
                    dist.gi = d, dist.ind_gi = static_cast<int>(j);
                }
            }
        }
        return false;
    }

    /// The distances of the outer and the inner approximation to the unsafe sets.
    void check_unsafe_sets() {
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
                if (d > dist.fo) {
                    dist.fo = d, dist.ind_fo = static_cast<int>(j);
                }
                d = priv_ra_intersection_check_inner(inner_of(j), P);
                // The program returns 0 for an intersection up to its accuracy.
                if (d <= numerics::kLpDistanceZero) {
                    d = 0;
                }
                if (d < dist.fi) {
                    dist.fi = d, dist.ind_fi = static_cast<int>(j), poly_fi = &P;
                }
            }
        }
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
        if (-dist.gi < dist.fi) {
            d = -dist.gi;
            ind = dist.ind_gi;
        } else {
            d = dist.fi;
            ind = dist.ind_fi;
        }
        // an outer distance counts only where some step met the set (else it is -Inf)
        if (dist.ind_fo >= 0 && dist.fo != 0 && dist.fo < d) {
            d = dist.fo, ind = dist.ind_fo;
        }
        if (dist.ind_go >= 0 && dist.go >= 0 && dist.go < d) {
            d = dist.go, ind = dist.ind_go;
        }
        if (ind < 0) {
            CORA_FAIL(Error::special_error, "no step to refine the error bound by");
        }
        emax = std::max(0.1 * emax, std::min(d * emax / steps[std::size_t(ind)].error, 0.9 * emax));
    }

    /// The distances of the outer (Go, Fo) and inner (Gi, Fi) approximations to the sets G and F,
    /// then a witness of a violation, or a smaller error bound.
    void refine() {
        const double before = emax;
        const int factors = sound_refinements;
        reset_distances();
        if (!check_safe_sets()) {
            check_unsafe_sets();
            // else by a factor where only the flags are left, or by the closest distance
            if (!witnessed() && !met_everywhere()) {
                refine_by_distance();
            }
        }
        if (trace) {
            trace->searches.push_back({before, factors, steps, asked, dist, decided ? 0 : emax});
        }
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
        // e. the distances of its sets to the specifications: a witness or a smaller error bound
        run.refine();
    }
    // 3. the verdict, with its statistics
    return run.res;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
