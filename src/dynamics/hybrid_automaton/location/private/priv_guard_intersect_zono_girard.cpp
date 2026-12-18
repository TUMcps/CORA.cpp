// priv_guard_intersect_zono_girard - the guard intersection by the cut of the plane images
//
// For each basis vector l, each set is mapped to the zonogon S = [n'; l'] Z (the plane image of
// Girard and Le Guernic, HSCC 2008), and the upper end of the cut of S by the line x = gamma is
// the least dual bound over the slopes of its generators: for a multiplier mu, h_S(-mu, 1) + mu
// gamma, the support function rounded up. The cuts of all sets are
// united per basis as the interval [-U(-l), U(l)], and mapped back by the basis. The guard's
// inequalities then cut the interval (a constrained zonotope, rescaled). An interval with an end
// below its other end is an empty cut, and the part is dropped. Raises Error::wrong_value if the
// guard has no equality constraint.
//
// Syntax:
//           std::optional<Set> S = priv_guard_intersect_zono_girard(R, guard, B);
//           std::optional<Set> S = priv_guard_intersect_zono_girard(R, guard, B, dense);
//
// Inputs:
//           R - the sets that cross the guard
//           guard - a hyperplane n'x = gamma with inequalities
//           B - the bases (n, n)
//           dense - true: a generator per axis in every interval; optional, default false
//
// Outputs:
//           S - the enclosure (a zonotope, or a bundle for several bases); none if empty
//
// See also: priv_guard_intersect, priv_calc_basis
//
// References:
//    [1] A. Girard, C. Le Guernic. "Zonotope/hyperplane intersection for hybrid systems
//        reachability analysis", HSCC 2008.
//    [2] M. Althoff, B. H. Krogh. "Zonotope bundles for the efficient computation of reachable
//        sets", CDC 2011.

// Authors:       Claude Opus 5.5, Claude Sonnet 5.5
// Written:       09-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA authors: Stefan Liu, Niklas Kochdumper
// CORA: hybridDynamics/@location/guardIntersect_zonoGirard.m
// CORALean: HybridDynamics/Operations/GuardIntersectZonoGirardFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/hybrid_automaton/location/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The dual bound ----------------------------------------------------------------------------------

/// The upper end of l'x over the states x of Z with n'x = gamma.
double aux_upper(const Zonotope &Z, const Tensor &normal, double gamma, const Tensor &l) {
    // the plane image [n'; l'] Z, a zonogon
    const Zonotope S =
        Z.linear_map(Tensor::concat({normal.matrix_transpose(), l.matrix_transpose()}, -2));
    // the zonogon's center and generator rows (h, 2) on the host
    const std::vector<double> c = S.center().data(), G = S.generators().data();
    const std::size_t h = G.size() / 2;
    // the dual bound h_S(-mu, 1) + mu gamma, summed as lean's support function
    const auto dual = [&](double mu) {
        double spread = 0.0;
        for (std::size_t j = h; j-- > 0;) {
            spread = std::abs(G[2 * j] * -mu + G[2 * j + 1] * 1.0) + spread;
        }
        return (c[0] * -mu + c[1] * 1.0) + spread + mu * gamma;
    };
    // the slopes of the generators are the breakpoints of the dual
    double least = dual(0.0);
    for (std::size_t j = 0; j < h; ++j) {
        const double a = G[2 * j + 1], b = G[2 * j];
        const double slope = 0.0 <= b ? (b <= 0.0 ? 0.0 : a / b) : (-a) / (-b);
        least = std::min(least, dual(slope));
    }
    return least;
}

/// The interval [-U(-l), U(l)] of the cut of Z for each column l of the basis.
std::pair<std::vector<double>, std::vector<double>> aux_cut(const Zonotope &Z, const Tensor &normal,
                                                            double gamma, const Tensor &basis) {
    const int64_t n = basis.shape()[0];
    std::vector<double> lo(static_cast<std::size_t>(n)), hi(static_cast<std::size_t>(n));
    for (int64_t k = 0; k < n; ++k) {
        const Tensor l = basis.slice(-1, k, k + 1);
        lo[std::size_t(k)] = -aux_upper(Z, normal, gamma, -l);
        hi[std::size_t(k)] = aux_upper(Z, normal, gamma, l);
    }
    return {lo, hi};
}


// The joined cuts ---------------------------------------------------------------------------------

/// The cuts of all sets along the columns of the basis, joined: the least lower and the greatest
/// upper end. A bundle is the intersection of its members: its cut lies in each member's.
Box aux_joined(const std::vector<Set> &R, const Tensor &normal, double gamma, const Tensor &basis) {
    std::vector<double> lo, hi;
    for (const Set &S : R) {
        std::vector<double> l, u;
        // the members' cuts, intersected
        for (const Zonotope &Z : priv_zonotopes(S)) {
            auto [lz, uz] = aux_cut(Z, normal, gamma, basis);
            if (l.empty()) {
                l = lz;
                u = uz;
            }
            for (std::size_t k = 0; k < l.size(); ++k) {
                l[k] = std::max(l[k], lz[k]);
                u[k] = std::min(u[k], uz[k]);
            }
        }
        // joined with the cuts of the sets before
        if (lo.empty()) {
            lo = l;
            hi = u;
        }
        for (std::size_t k = 0; k < l.size(); ++k) {
            lo[k] = std::min(lo[k], l[k]);
            hi[k] = std::max(hi[k], u[k]);
        }
    }
    return {lo, hi};
}

/// The zonotope cut by the inequalities P of the guard; none if it misses.
std::optional<Zonotope> aux_tighten(const Zonotope &Z, const Polytope &P) {
    if (!P.is_intersecting(Z, "approx", numerics::kGuardMeet)) {
        return std::nullopt;
    }
    const ConZonotope cz = ConZonotope(Z).intersect(P);
    ConZonotope tight = cz;
    try {
        tight = cz.rescale("iter");
    } catch (const Error &) { // the linear programs are the fallback
        tight = cz.rescale("exact");
    }
    return Zonotope(tight.c(), tight.generators());
}

/// Whether an interval has an end below its other end, in some entry: an empty cut.
bool aux_inverted(const Box &box) {
    for (std::size_t k = 0; k < box.first.size(); ++k) {
        if (box.first[k] > box.second[k]) {
            return true;
        }
    }
    return false;
}

} // namespace


// ===========================================  MAIN  =========================================== //

/// The enclosure of the cut of the sets R by the hyperplane guard, per basis in B, then cut by the
/// inequalities of the guard; none if every part is empty.
// NOLINT(length): the steps of one basis, one statement each
std::optional<Set> priv_guard_intersect_zono_girard(const std::vector<Set> &R,
                                                    const Polytope &guard,
                                                    const std::vector<Tensor> &B, bool dense) {
    // 1. the method cuts a hyperplane: a guard without one is refused
    if (guard.Ae().ndim() != 2 || guard.Ae().shape()[0] == 0) {
        CORA_FAIL(Error::wrong_value, "the guard intersection ZonoGirard needs a guard with a "
                                      "hyperplane (an equality constraint)");
    }
    // 2. the normal and the offset of the hyperplane n'x = gamma
    const Tensor normal = guard.Ae().slice(-2, 0, 1).matrix_transpose();
    const double gamma = guard.be().data()[0];
    // 3. whether the guard has inequalities besides the hyperplane
    const bool inequalities = guard.A().shape()[0] > 0;
    // 4. the parts of the bundle
    std::vector<Zonotope> parts;
    // 5. one part per basis
    for (const Tensor &basis : B) {
        // 5.a the cuts of all sets as one interval along the basis
        const Box box = aux_joined(R, normal, gamma, basis);
        // 5.b an interval with inverted ends is an empty cut
        if (aux_inverted(box)) {
            return std::nullopt;
        }
        // 5.c the interval back in the state space
        Zonotope Z = priv_box_zonotope(box.first, box.second, basis, dense).linear_map(basis);
        // 5.d widened by the interval of (I - B B') x, for a basis orthogonal only up to rounding
        if (const auto defect = priv_defect(basis, R, dense)) {
            Z = Z.plus(*defect);
        }
        // 5.e the part cut by the inequalities of the guard, if it has any
        const std::optional<Zonotope> part =
            inequalities ? aux_tighten(Z, Polytope(guard.A(), guard.b())) : std::optional(Z);
        // 5.f the basis is dropped where that cut is empty
        if (!part) {
            continue;
        }
        // 5.g the part
        parts.push_back(*part);
    }
    // 6. no enclosure without a part
    if (parts.empty()) {
        return std::nullopt;
    }
    // 7. one part is a zonotope, several are their bundle
    return priv_bundle(std::move(parts));
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
