// priv_zonotope_norm - the norm of a point w.r.t. the generators of a zonotope
//
// The smallest s with p = G beta and |beta|_inf <= s: the factor by which the zonotope centered
// at the origin must be scaled to reach p. A linear program in (s, beta), in coordinates in which
// the generators and the point are of the size one: every coordinate is multiplied by a power of
// two, and so is p, by which the norm scales too, so that the absolute tolerances of the solver
// hold for sets of any size. The values are the solver's, not proved; with check s is the lower
// bound that linprog proves. The normal y it suggests proves p out of reach where y'p > |G'y|_1,
// which its user checks.
//
// Syntax:
//           double s = priv_zonotope_norm(Z, p);
//           ZonotopeNorm r = priv_zonotope_norm_minimizer(Z, p, check);
//
// Inputs:
//           Z - zonotope (its center is ignored)
//           p - a point (n values)
//           check - whether s is proved (default: false)
//
// Outputs:
//           s - the norm; infinity if p is not in the span of the generators
//           r - s, the coefficients beta and the normal y (none if s is infinite)
//
// See also: priv_containment_vertex_enumeration, zonotope_norm
//
// References:
//    [1] A. Kulmburg, M. Althoff. "On the co-NP-completeness of the zonotope containment problem",
//        European Journal of Control, 2021.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Opus 5.6
// Written:       03-November-2026
// Last update:   27-December-2026
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@zonotope/zonotopeNorm.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/linprog.h"
#include "sets/zonotope/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

/// The norm of p for a zonotope without generators: 0 for the origin, infinity else.
ZonotopeNorm aux_without_generators(const std::vector<double> &p) {
    for (const double x : p) {
        if (x != 0) {
            return {kInf, {}, {}};
        }
    }
    return {0.0, {}, {}};
}


// Scaling -----------------------------------------------------------------------------------------

/// The exponents of the powers of two that bring the sets to the size one: of each coordinate,
/// from its largest generator entry, and of the point in these coordinates.
struct Exponents {
    std::vector<int> row;
    int point = 0;
};

Exponents aux_exponents(const HostZonotope &Z, const std::vector<double> &p) {
    Exponents e;
    bool first = true;
    for (int64_t i = 0; i < Z.n; ++i) {
        double largest = 0;
        for (int64_t j = 0; j < Z.m; ++j) {
            largest = std::max(largest, std::abs(Z.G[i * Z.m + j]));
        }
        // a row of zeros or of values that are not finite stays
        e.row.push_back(largest > 0 && std::isfinite(largest) ? std::ilogb(largest) : 0);
        if (p[i] != 0 && std::isfinite(p[i])) {
            const int size = std::ilogb(p[i]) - e.row.back();
            e.point = first ? size : std::max(e.point, size);
            first = false;
        }
    }
    return e;
}

/// The zonotope and the point in the scaled coordinates. A value that is smaller than the largest
/// one of its row by a factor of 2^1022 can round; the solver ignores it anyway.
void aux_scale(HostZonotope &Z, std::vector<double> &p, const Exponents &e) {
    for (int64_t i = 0; i < Z.n; ++i) {
        const int row = e.row[std::size_t(i)];
        for (int64_t j = 0; j < Z.m; ++j) {
            Z.G[i * Z.m + j] = std::ldexp(Z.G[i * Z.m + j], -row);
        }
        p[i] = std::ldexp(p[i], -row - e.point);
    }
}

/// The solution in the given coordinates: the norm and beta scale with the point, the normal with
/// the coordinates. The equality multipliers mu of the program give the normal -mu.
ZonotopeNorm aux_unscale(const LinProgResult &r, const Exponents &e) {
    ZonotopeNorm out;
    out.value = std::ldexp(std::isfinite(r.lower) ? r.lower : r.fval, e.point);
    for (std::size_t j = 1; j < r.x.size(); ++j) {
        out.minimizer.push_back(std::ldexp(r.x[j], e.point));
    }
    // a normal of fewer entries than rows separates nothing (aux_separates)
    for (std::size_t i = 0; i < std::min(e.row.size(), r.dual_eq.size()); ++i) {
        out.normal.push_back(std::ldexp(-r.dual_eq[i], -e.row[i]));
    }
    return out;
}


// The program -------------------------------------------------------------------------------------

/// The program in the variables (s, beta): min s, G beta = p, -s <= beta_i <= s.
LinProg aux_program(const HostZonotope &Z, const std::vector<double> &p) {
    LinProg lp;
    lp.n = int(1 + Z.m);
    lp.f.assign(lp.n, 0.0);
    lp.f[0] = 1.0;
    lp.Aeq.assign(std::size_t(Z.n * lp.n), 0.0);
    for (int64_t i = 0; i < Z.n; ++i) {
        for (int64_t j = 0; j < Z.m; ++j) {
            lp.Aeq[i * lp.n + 1 + j] = Z.G[i * Z.m + j];
        }
    }
    lp.beq = p;
    lp.Aineq.assign(std::size_t(2 * Z.m * lp.n), 0.0);
    lp.bineq.assign(std::size_t(2 * Z.m), 0.0);
    for (int64_t j = 0; j < Z.m; ++j) {
        lp.Aineq[(2 * j) * lp.n] = lp.Aineq[(2 * j + 1) * lp.n] = -1.0;
        lp.Aineq[(2 * j) * lp.n + 1 + j] = 1.0;
        lp.Aineq[(2 * j + 1) * lp.n + 1 + j] = -1.0;
    }
    return lp;
}

} // namespace


// ===========================================  MAIN  =========================================== //

ZonotopeNorm priv_zonotope_norm_minimizer(const HostZonotope &Z, const std::vector<double> &p,
                                          bool check) {
    // 1. without generators only the origin is reached
    if (Z.m == 0) {
        return aux_without_generators(p);
    }
    // 2. the powers of two that bring every coordinate and the point to the size one
    const Exponents e = aux_exponents(Z, p);
    // 3. the set and the point in these coordinates
    HostZonotope scaled = Z;
    std::vector<double> point = p;
    aux_scale(scaled, point, e);
    // 4. the program min s such that G beta = p and |beta|_inf <= s, solved
    const LinProgResult r = linprog(aux_program(scaled, point), check);
    // 5. no solution (or none with its point): p is not in the span of the generators
    if (r.status != LinProgResult::Status::optimal || r.x.size() != std::size_t(Z.m) + 1) {
        return {kInf, {}, {}};
    }
    // 6. the norm s, the coefficients beta and the normal in the given coordinates
    return aux_unscale(r, e);
}

double priv_zonotope_norm(const HostZonotope &Z, const std::vector<double> &p) {
    // 1. the norm is the optimal value s, the first variable of the program
    return priv_zonotope_norm_minimizer(Z, p).value;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
