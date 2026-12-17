// priv_scale_lp - the scaling of the generators of an outer template as a linear program
//
// The zonotope X with generators Gx lies in the zonotope Y with generators Gy diag(s) iff Gx = Gy T
// and every row of T has an l1-norm of at most s_i (Sadraddini and Tedrake, Theorem 3); the
// columns of Gy are the template. Scale minimizes sum_i |gy_i| s_i. Scale-Hausdorff minimizes d
// such that X is in Y and Y is in X + box(d): Gy diag(s) = Gx T2 + D with every row of T2 of
// l1-norm at most 1 and every row of D of l1-norm at most d. The absolute values are split into a
// positive and a negative part.
//
// Syntax:
//           std::optional<ScaleResult> r = priv_scale_lp(Gx, Gy, hausdorff);
//
// Inputs:
//           Gx - the generators of the zonotope, columns (n, nx), on the host
//           Gy - the generators of the template, columns (n, ny), on the host
//           hausdorff - whether the distance is minimized instead of the length
//
// Outputs:
//           r - the scales s of the template generators and the distance d (hausdorff); none if
//             the program has no optimal solution
//
// See also: Zonotope::reduce_scale, Zonotope::reduce_scale_hausdorff
//
// References:
//    [1] S. Sadraddini, R. Tedrake. "Linear Encodings for Polytope Containment Problems", CDC 2019.

// Authors:       Claude Sonnet 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@zonotope/private/priv_reduceScale.m
// CORA: contSet/@zonotope/private/priv_reduceScaleHausdorff.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/linprog.h"
#include "sets/zonotope/private/priv.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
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
    const LinProgResult r = linprog(aux_program(Gx, Gy, L));
    if (r.status != LinProgResult::Status::optimal) {
        return std::nullopt;
    }
    ScaleResult out;
    out.scale.assign(r.x.begin(), r.x.begin() + L.ny);
    out.distance = L.hausdorff ? r.x[std::size_t(L.d())] : 0.0;
    return out;
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::optional<ScaleResult> priv_scale_lp(const std::vector<double> &Gx,
                                         const std::vector<double> &Gy, int64_t n, bool hausdorff) {
    // 1. the layout of the variables
    const Layout L{n, int64_t(Gx.size()) / n, int64_t(Gy.size()) / n, hausdorff};
    // 2. the solution of the program
    return aux_solve(Gx, Gy, L);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
