// priv_scale_lp - the scaling of the generators of an outer template as a linear program
//
// The zonotope X with generators Gx lies in the zonotope Y with generators Gy diag(s) iff Gx = Gy T
// and every row of T has an l1-norm of at most s_i (Sadraddini and Tedrake, Theorem 3); the
// columns of Gy are the template. Scale minimizes sum_i |gy_i| s_i. Scale-Hausdorff minimizes d
// such that X is in Y and Y is in X + box(d): Gy diag(s) = Gx T2 + D with every row of T2 of
// l1-norm at most 1 and every row of D of l1-norm at most d. The absolute values are split into a
// positive and a negative part.
//
// While the programs are checked (linprog_checked: by default on the lean backend), the solver only
// suggests s and T: priv_scaled_template gives the scaled template if a check in directed rounding
// proves that it contains X. The optimal template touches X, which no check with rounding proves,
// so the scales are enlarged by the factor 1 + 2^-40 (or 2^-32, 2^-24) first. Unchecked, the result
// is the optimal template, which contains X within the solver's tolerance.
//
// Syntax:
//           std::optional<ScaleResult> r = priv_scale_lp(Gx, Gy, n, hausdorff);
//           std::optional<std::pair<Zonotope, double>> res = priv_scaled_template(Z, girard,
//             hausdorff);
//
// Inputs:
//           Gx - the generators of the zonotope, columns (n, nx), on the host
//           Gy - the generators of the template, columns (n, ny), on the host
//           hausdorff - whether the distance is minimized instead of the length
//           Z - a zonotope
//           girard - the template: a reduction of Z with the same center
//
// Outputs:
//           r - the scales s of the template generators and the distance d (hausdorff); none if
//             the program has no optimal solution
//           res - the scaled template (checked: proved to contain Z) and the distance; none without
//             a solution or a proof
//
// See also: Zonotope::reduce_scale, Zonotope::reduce_scale_hausdorff
//
// References:
//    [1] S. Sadraddini, R. Tedrake. "Linear Encodings for Polytope Containment Problems", CDC 2019.

// Authors:       Claude Sonnet 5.5
// Written:       16-December-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@zonotope/private/priv_reduceScale.m
// CORA: contSet/@zonotope/private/priv_reduceScaleHausdorff.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/linprog.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/zonotope/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Layout ------------------------------------------------------------------------------------------

/// The layout of the variables: s, then the positive and negative parts of T1, T2, D, then d.
struct Layout {
    int64_t n, nx, ny;
    bool hausdorff;
    int64_t s(int64_t i) const { return i; }
    int64_t t1p(int64_t i, int64_t j) const { return ny + i * nx + j; }
    int64_t t1n(int64_t i, int64_t j) const { return ny + ny * nx + i * nx + j; }
    int64_t t2p(int64_t j, int64_t i) const { return ny + 2 * ny * nx + j * ny + i; }
    int64_t t2n(int64_t j, int64_t i) const { return ny + 3 * ny * nx + j * ny + i; }
    int64_t dp(int64_t r, int64_t i) const { return ny + 4 * ny * nx + r * ny + i; }
    int64_t dn(int64_t r, int64_t i) const { return ny + 4 * ny * nx + n * ny + r * ny + i; }
    int64_t d() const { return ny + 4 * ny * nx + 2 * n * ny; }
    int64_t count() const { return hausdorff ? d() + 1 : ny + 2 * ny * nx; }
};

/// A dense row of the constraint matrix, with the variable count.
struct Rows {
    int64_t width;
    std::vector<double> a, b;
    std::vector<double> &add(double rhs) {
        a.resize(a.size() + std::size_t(width), 0.0);
        b.push_back(rhs);
        return a;
    }
    double &at(std::size_t row, int64_t column) {
        return a[row * std::size_t(width) + std::size_t(column)];
    }
};

/// The program of the scaling.
LinProg aux_program(const std::vector<double> &Gx, const std::vector<double> &Gy, const Layout &L) {
    // 1. the size
    LinProg lp;
    lp.n = int(L.count());
    Rows eq{L.count(), {}, {}}, ineq{L.count(), {}, {}};
    // 2. Gx = Gy T1
    for (int64_t r = 0; r < L.n; ++r) {
        for (int64_t j = 0; j < L.nx; ++j) {
            eq.add(Gx[std::size_t(r * L.nx + j)]);
            for (int64_t i = 0; i < L.ny; ++i) {
                const double g = Gy[std::size_t(r * L.ny + i)];
                eq.at(eq.b.size() - 1, L.t1p(i, j)) += g;
                eq.at(eq.b.size() - 1, L.t1n(i, j)) -= g;
            }
        }
    }
    // 3. every row of T1 has an l1-norm of at most s_i
    for (int64_t i = 0; i < L.ny; ++i) {
        ineq.add(0.0);
        ineq.at(ineq.b.size() - 1, L.s(i)) = -1.0;
        for (int64_t j = 0; j < L.nx; ++j) {
            ineq.at(ineq.b.size() - 1, L.t1p(i, j)) = 1.0;
            ineq.at(ineq.b.size() - 1, L.t1n(i, j)) = 1.0;
        }
    }
    // 4. the distance: Gy diag(s) = Gx T2 + D, rows of T2 within 1, rows of D within d
    if (L.hausdorff) {
        for (int64_t r = 0; r < L.n; ++r) {
            for (int64_t i = 0; i < L.ny; ++i) {
                eq.add(0.0);
                eq.at(eq.b.size() - 1, L.s(i)) += Gy[std::size_t(r * L.ny + i)];
                eq.at(eq.b.size() - 1, L.dp(r, i)) -= 1.0;
                eq.at(eq.b.size() - 1, L.dn(r, i)) += 1.0;
                for (int64_t j = 0; j < L.nx; ++j) {
                    eq.at(eq.b.size() - 1, L.t2p(j, i)) -= Gx[std::size_t(r * L.nx + j)];
                    eq.at(eq.b.size() - 1, L.t2n(j, i)) += Gx[std::size_t(r * L.nx + j)];
                }
            }
        }
        // the rows of T2 have an l1-norm of at most 1
        for (int64_t j = 0; j < L.nx; ++j) {
            ineq.add(1.0);
            for (int64_t i = 0; i < L.ny; ++i) {
                ineq.at(ineq.b.size() - 1, L.t2p(j, i)) = 1.0;
                ineq.at(ineq.b.size() - 1, L.t2n(j, i)) = 1.0;
            }
        }
        for (int64_t r = 0; r < L.n; ++r) {
            ineq.add(0.0);
            ineq.at(ineq.b.size() - 1, L.d()) = -1.0;
            for (int64_t i = 0; i < L.ny; ++i) {
                ineq.at(ineq.b.size() - 1, L.dp(r, i)) = 1.0;
                ineq.at(ineq.b.size() - 1, L.dn(r, i)) = 1.0;
            }
        }
    }
    // 5. the cost: the lengths of the scaled generators, or the distance
    lp.f.assign(std::size_t(L.count()), 0.0);
    if (L.hausdorff) {
        lp.f[std::size_t(L.d())] = 1.0;
    } else {
        for (int64_t i = 0; i < L.ny; ++i) {
            double sum = 0.0;
            for (int64_t r = 0; r < L.n; ++r) {
                sum += Gy[std::size_t(r * L.ny + i)] * Gy[std::size_t(r * L.ny + i)];
            }
            lp.f[std::size_t(L.s(i))] = std::sqrt(sum);
        }
    }
    lp.Aeq = eq.a;
    lp.beq = eq.b;
    lp.Aineq = ineq.a;
    lp.bineq = ineq.b;
    lp.lb.assign(std::size_t(L.count()), 0.0);
    return lp;
}


// Solution ----------------------------------------------------------------------------------------

/// The scales and the distance of the optimal solution of the program, none if there is none.
std::optional<ScaleResult> aux_solve(const std::vector<double> &Gx, const std::vector<double> &Gy,
                                     const Layout &L) {
    const LinProg lp = aux_program(Gx, Gy, L);
    const LinProgResult r = linprog(linprog_scale_rows(lp), false);
    if (r.status != LinProgResult::Status::optimal || r.x.size() != std::size_t(lp.n)) {
        return std::nullopt;
    }
    ScaleResult out;
    out.scale.assign(r.x.begin(), r.x.begin() + L.ny);
    out.distance = L.hausdorff ? r.x[std::size_t(L.d())] : 0.0;
    for (int64_t i = 0; i < L.ny; ++i) {
        for (int64_t j = 0; j < L.nx; ++j) {
            out.T.push_back(r.x[std::size_t(L.t1p(i, j))] - r.x[std::size_t(L.t1n(i, j))]);
        }
    }
    return out;
}

/// The witness [T / scale, 0] that the template with these scales contains the zonotope: a row of
/// zeros for a generator of scale zero.
std::vector<double> aux_witness(const ScaleResult &best, const std::vector<double> &scale) {
    const std::size_t ny = scale.size(), nx = best.T.size() / ny;
    std::vector<double> Gamma;
    for (std::size_t i = 0; i < ny; ++i) {
        for (std::size_t j = 0; j < nx; ++j) {
            Gamma.push_back(scale[i] > 0 ? best.T[i * nx + j] / scale[i] : 0.0);
        }
        Gamma.push_back(0.0);
    }
    return Gamma;
}

/// The exponent of the largest entry of G; 0 if G has no finite entry other than 0.
int aux_exponent(const std::vector<double> &G) {
    double largest = 0;
    for (const double g : G) {
        largest = std::max(largest, std::abs(g));
    }
    return largest > 0 && std::isfinite(largest) ? std::ilogb(largest) : 0;
}

/// The entries times 2^e.
std::vector<double> aux_times_power(std::vector<double> G, int e) {
    for (double &g : G) {
        g = std::ldexp(g, e);
    }
    return G;
}

/// The template `girard` with the scales enlarged by the factor 1 + grow, and the distance `best`
/// with what that adds, if the witness T / s proves that it contains Z; X is Z on the host.
std::optional<std::pair<Zonotope, double>>
aux_proved_template(const Zonotope &Z, const Zonotope &girard, const HostZonotope &X,
                    const ScaleResult &best, double grow, bool hausdorff) {
    std::vector<double> scale = best.scale;
    for (double &s : scale) {
        s *= 1.0 + grow;
    }
    // the enlarged template
    const Tensor factors = Tensor::like(Z.generators(), scale, {int64_t(scale.size()), 1});
    const Zonotope scaled(Z.center(), girard.generators().multiply(factors));
    if (!priv_contains_witness(priv_host_zonotope(scaled), X, aux_witness(best, scale))) {
        return std::nullopt;
    }
    const double reach = scaled.generators().detach().abs().sum(-2).max().item();
    return std::pair{scaled, best.distance + (hausdorff ? 2.0 * grow * reach : 0.0)};
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::optional<ScaleResult> priv_scale_lp(const std::vector<double> &Gx,
                                         const std::vector<double> &Gy, int64_t n, bool hausdorff) {
    // 1. the layout of the variables
    const Layout L{n, int64_t(Gx.size()) / n, int64_t(Gy.size()) / n, hausdorff};
    // 2. both sets times the power of two that brings the template to the size one
    const int e = aux_exponent(Gy);
    std::optional<ScaleResult> r = aux_solve(aux_times_power(Gx, -e), aux_times_power(Gy, -e), L);
    // 3. only the distance scales with them
    if (r) {
        r->distance = std::ldexp(r->distance, e);
    }
    // 4. the scales, with it
    return r;
}

std::optional<std::pair<Zonotope, double>>
priv_scaled_template(const Zonotope &Z, const Zonotope &girard, bool hausdorff) {
    // 1. the scales, the generators of both as columns on the host
    const HostZonotope X = priv_host_zonotope(Z), Y = priv_host_zonotope(girard);
    const std::optional<ScaleResult> best = priv_scale_lp(X.G, Y.G, X.n, hausdorff);
    // 2. no optimum
    if (!best) {
        return std::nullopt;
    }
    // 3. unchecked: the optimal template
    if (!linprog_checked()) {
        const Tensor factors =
            Tensor::like(Z.generators(), best->scale, {int64_t(best->scale.size()), 1});
        return std::pair{Zonotope(Z.center(), girard.generators().multiply(factors)),
                         best->distance};
    }
    // 4. the least enlargement of the scales that is proved to contain Z
    for (const double grow : {0x1p-40, 0x1p-32, 0x1p-24}) {
        if (const auto proved = aux_proved_template(Z, girard, X, *best, grow, hausdorff)) {
            return proved;
        }
    }
    // 5. none is
    return std::nullopt;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
