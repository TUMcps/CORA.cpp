// priv_verify_zonotope_pass - one sound pass of verify's zonotope algorithm on a given grid
//
// Every rounded operation runs at nearest, in a fixed order: a sum over an index from the last
// index down (the products of interval matrices nest to the right), a fold over a list from its
// first element, and the maximum, minimum and absolute value such that the signs of zeros agree.
// The steps are those of priv_verify_zonotope_step. Given a Lyapunov weight of A that the check of
// priv_krylov_lyapunov accepts (set_weight), the errors are also carried in it and the smaller of
// the two carries is kept.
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
// See also: priv_verify_zonotope_step, priv_verify_ra_zonotope
//
// References:
//    [1] M. Wetzlinger et al. "Fully automated verification of linear systems using inner- and
//        outer-approximations of reachable sets", IEEE TAC, 2023.

// Authors:       Claude Opus 5.5
// Written:       19-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: contDynamics/@linearSys/private/priv_verifyRA_zonotope.m
// CORALean: ContDynamics/LinearSys/Operations/VerifyZonotopePassFloat.lean
// CORALean: ContDynamics/LinearSys/Operations/VerifySpecHoldsFloat.lean
// CORALean: ContDynamics/LinearSys/Operations/VerifyZonotopeWitnessFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/linear_sys/private/priv_verify_zonotope_pass.h"
#include "dynamics/linear_sys/private/priv_krylov_rounding.h"
#include "dynamics/linear_sys/private/priv_verify_correction.h"
#include "dynamics/linear_sys/private/priv_verify_exp_ball.h"
#include "dynamics/linear_sys/private/priv_verify_zonotope_step.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Vec = std::vector<double>;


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


// The grid ----------------------------------------------------------------------------------------

/// A full step's output set and the flags of the specifications on it.
VerifyZonoStep aux_checked(VerifyZono Y, const std::vector<VerifySpecSet> &specs) {
    VerifyZonoStep z{std::move(Y), {}};
    for (const VerifySpecSet &spec : specs) {
        z.flags.push_back(priv_verify_spec_holds(z.Y, spec));
    }
    return z;
}

/// One step of the grid: the state st moves to t_{k+1}, and a full step adds its output set and
/// the flags of the specifications; false if the pass stops there.
bool aux_advance(VerifyZonotopeStepper &stepper, const VerifyGridStep &g,
                 const std::vector<VerifySpecSet> &specs, VerifyZonoState &st,
                 std::vector<std::optional<VerifyZonoStep>> &out) {
    const VerifyZonoStepCache *L = stepper.level(g.dt, g.full);
    if (!L) {
        return false;
    }
    std::optional<VerifyZonoStepResult> r = stepper.advance(*L, g.budget, st);
    if (!r) {
        return false;
    }
    if (g.full) {
        out.emplace_back(aux_checked(stepper.output_sets(*L, st, *r).Y, specs));
    } else {
        out.emplace_back(std::nullopt);
    }
    st = std::move(r->state);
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
    const std::vector<double> D = ball->D.data();
    Vec DX(n);
    for (int64_t i = 0; i < n; ++i) {
        DX[i] = lean_sum(n, [&](int64_t j) { return D[std::size_t(i * n + j)] * pt.x0[j]; });
    }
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

// The specifications ------------------------------------------------------------------------------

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


// The pass ----------------------------------------------------------------------------------------

std::optional<std::vector<std::optional<VerifyZonoStep>>>
VerifyZonotopePass::run(const std::vector<VerifySpecSet> &specs,
                        const std::vector<VerifyGridStep> &grid) {
    // 1. the state at t = 0, the output sets of the steps
    VerifyZonoState st = initial_state();
    std::vector<std::optional<VerifyZonoStep>> out;
    // 2. step by step: the enclosures of the step size, the carry, the output set
    for (const VerifyGridStep &g : grid) {
        if (!scales_ok() || !aux_advance(*this, g, specs, st, out)) {
            return std::nullopt;
        }
    }
    // 3. the output sets; none if the scales are not positive
    return scales_ok() ? std::optional(std::move(out)) : std::nullopt;
}


// The witness -------------------------------------------------------------------------------------

bool VerifyZonotopePass::witness(const VerifySpecSet &S, double t, const Vec &b, const Vec &beta) {
    // 1. the coefficients are within [-1, 1] and the scales are positive
    const bool ok = 0 < t && scales_ok() && aux_within_unit(b) && aux_within_unit(beta);
    // 2. x0 + G0 b and B (uc + GU beta), points at nearest
    const WitnessPoint pt = aux_witness_point(system(), b, beta);
    // 3. the box of C x(t) of the trajectory
    const std::optional<OutputBox> box = aux_output_box(system(), powers(), scales(), t, pt);
    // 4. no witness without an enclosure or with coefficients out of range
    if (!box || !ok) {
        return false;
    }
    // 5. the box violates the specification
    return aux_violates(S, *box);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
