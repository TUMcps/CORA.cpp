// priv_sound_cut - the part of a union of bundles in a guard, for the proven hybrid reach
//
// The part of the sets in a polytope guard is enclosed by one member per basis B (the axes, or the
// principal axes of all generators): its box in the basis, mapped back by B, plus the box of
// (I - B B') x over the states, as B is orthogonal only up to rounding. The three methods differ in
// the box: Girard's bounds of the cut of each set by the plane [1] (then cut by the other rows of
// the guard), the box of the sets cut as one constrained zonotope (for an uncertain guard), or each
// set, reduced first, cut as a constrained zonotope of its own.
//
// Syntax:
//           std::optional<FloatBundle> R = priv_sound_cut(sets, guard, plane, method);
//           std::optional<FloatBundle> R = priv_sound_cut(sets, guard, plane, method, cuts);
//
// Inputs:
//           sets - the bundles that may meet the guard
//           guard - the rows of the guard
//           plane - the plane of a guard that is a hyperplane alone
//           method - the guard intersection with its options
//           cuts - filled with the constrained zonotopes that are boxed, per basis; optional
//
// Outputs:
//           R - the enclosure, none if it is certainly empty
//
// See also: priv_sound_crossing, priv_guard_intersect
//
// References:
//    [1] A. Girard, C. Le Guernic. "Zonotope/hyperplane intersection for hybrid systems
//        reachability analysis", HSCC 2008.

// Authors:       Claude Opus 5.6
// Written:       22-December-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA's steps and guard intersections have no bound of the rounding errors
// CORA.cpp: coracpp/hybridAutomaton/reach_sound
// CORALean: HybridDynamics/Operations/GuardCutFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/algorithms/con_zonotope_guard.h"
#include "cora/dynamics/hybrid_automaton/algorithms/enclose.h"
#include "cora/dynamics/hybrid_automaton/algorithms/guard_intersect.h"
#include "cora/dynamics/hybrid_automaton/algorithms/hybrid_standard.h"
#include "cora/dynamics/hybrid_automaton/algorithms/nondet_guard.h"
#include "cora/dynamics/hybrid_automaton/algorithms/own_guard.h"
#include "cora/dynamics/hybrid_automaton/algorithms/polytope_guard.h"
#include "cora/dynamics/hybrid_automaton/algorithms/zono_girard.h"
#include "cora/global/error.h"
#include "dynamics/hybrid_automaton/location/private/priv.h"
#include "dynamics/hybrid_automaton/location/private/priv_float_con_zonotope.h"
#include "dynamics/hybrid_automaton/location/private/priv_float_zonotope.h"
#include "dynamics/hybrid_automaton/location/private/priv_sound_crossing.h"
#include "dynamics/linear_sys/private/priv_krylov_rounding.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// What every member of the enclosure needs.
struct Cut {
    const std::vector<FloatBundle> &sets;
    const HostRows &guard;
    Box hull;      ///< the box of all sets
    CutSets *cuts; ///< where the constrained zonotopes of the basis go, if asked for
};

/// The basis of the method (n, n): the identity, or the principal axes of all generators.
HostVec aux_basis(alg::Enclose method, const Cut &cut, const std::optional<HostPlane> &plane) {
    const std::size_t n = cut.hull.first.size();
    if (method == alg::Enclose::box) {
        HostVec I(n * n, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            I[i * n + i] = 1.0;
        }
        return I;
    }
    std::vector<HostVec> generators;
    for (const FloatBundle &B : cut.sets) {
        for (const FloatZono &Z : B) {
            generators.insert(generators.end(), Z.G.begin(), Z.G.end());
        }
    }
    // the generators on the guard's equality, also where it has inequality rows as well
    const HostVec normal = !cut.guard.Ae.empty() ? cut.guard.Ae.front()
                           : plane               ? plane->normal
                                                 : HostVec{};
    return priv_pca_basis(std::move(generators), normal, int64_t(n));
}

/// The box whose ends cross by no more than 2^-40 of its largest entry with these ends swapped: at
/// rounding to nearest a degenerate direction may end so, and must not make the cut empty.
Box aux_close(Box I) {
    const std::size_t n = I.first.size();
    const double tol =
        0x1p-40 * lean_max_over(int64_t(n), [&](int64_t i) {
            const auto k = std::size_t(i);
            return lean_maximum(lean_absolute(I.first[k]), lean_absolute(I.second[k]));
        });
    for (std::size_t i = 0; i < n; ++i) {
        if (I.second[i] < I.first[i] && I.first[i] - I.second[i] <= tol) {
            std::swap(I.first[i], I.second[i]);
        }
    }
    return I;
}

/// The boxes of the sets joined, those that are certainly empty left out; none if all are.
std::optional<Box> aux_joined(const std::vector<FloatBundle> &sets,
                              const std::function<Box(const FloatBundle &)> &box) {
    std::optional<Box> out;
    for (const FloatBundle &B : sets) {
        const Box I = aux_close(box(B));
        if (priv_float_empty(I)) {
            continue;
        }
        if (out) {
            priv_float_join(*out, I);
        } else {
            out = I;
        }
    }
    return out;
}


// The cuts ----------------------------------------------------------------------------------------

/// K, recorded as a set of the current basis where the caller asks for them.
FloatConZono aux_recorded(const Cut &cut, FloatConZono K) {
    if (cut.cuts) {
        cut.cuts->back().push_back(K);
    }
    return K;
}


// The member of a basis ---------------------------------------------------------------------------

/// The radius of the box of (I - B B') x over the box X; none where B B' = I.
std::optional<HostVec> aux_defect(const HostVec &B, const Box &X) {
    const std::size_t n = X.first.size();
    std::vector<HostVec> rows;
    rows.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        rows.emplace_back(B.begin() + std::ptrdiff_t(i * n), B.begin() + std::ptrdiff_t(i * n + n));
    }
    HostVec r(n, 0.0);
    bool zero = true;
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = n; j-- > 0;) {
            const double e = (i == j ? 1.0 : 0.0) - priv_float_dot(rows[i], rows[j]);
            zero = zero && e <= 0.0 && 0.0 <= e;
            const double term = lean_absolute(e) *
                                lean_maximum(lean_absolute(X.first[j]), lean_absolute(X.second[j]));
            r[i] = term + r[i];
        }
    }
    return zero ? std::nullopt : std::optional(r);
}

/// The box in the basis B mapped back, plus the defect of the basis over the sets.
FloatZono aux_member(const HostVec &B, const Cut &cut, const Box &box) {
    FloatZono Z = priv_float_map(B, priv_float_of_box(box));
    if (const std::optional<HostVec> r = aux_defect(B, cut.hull)) {
        Z = priv_float_plus(Z, priv_float_of_box({priv_float_negated(*r), *r}));
    }
    return Z;
}


// The support of a set in the plane ---------------------------------------------------------------

/// A set of two rows with the rows of each generator side by side: Girard's cut asks for its
/// support once per generator, so the generators are read from one block.
struct PlaneZono {
    const FloatZono &S;
    std::vector<std::array<double, 2>> G;

    explicit PlaneZono(const FloatZono &Z) : S(Z) {
        G.reserve(S.G.size());
        for (const HostVec &g : S.G) {
            G.push_back({g[0], g[1]});
        }
    }

    /// priv_float_support(S, {m, 1}), the same operations in the same order.
    double support(double m) const {
        double spread = 0.0;
        for (std::size_t j = G.size(); j-- > 0;) {
            const double x = m * G[j][0] + (1.0 * G[j][1] + 0.0);
            spread = lean_maximum(x, -x) + spread;
        }
        const double center = m * S.c[0] + (1.0 * S.c[1] + 0.0);
        double error = lean_maximum(1.0 * S.e.second[1], 1.0 * S.e.first[1]) + 0.0;
        error = lean_maximum(m * S.e.second[0], m * S.e.first[0]) + error;
        return center + spread + error;
    }
};


// Girard's cut ------------------------------------------------------------------------------------

/// An upper bound of l'x over the states x of Z on the plane (Location.zonoGirardUpperFloat): the
/// least dual bound at the slopes of the generators in the plane of n'x and l'x.
double aux_upper(const FloatZono &Z, const HostPlane &plane, const HostVec &l) {
    HostVec M = plane.normal;
    M.insert(M.end(), l.begin(), l.end());
    const FloatZono S = priv_float_map(M, Z);
    const PlaneZono P(S);
    const auto dual = [&](double mu) { return P.support(-mu) + mu * plane.offset; };
    double least = dual(0.0);
    for (const HostVec &g : S.G) {
        const double a = g[1], b = g[0];
        const double slope = 0.0 <= b ? (b <= 0.0 ? 0.0 : a / b) : -a / -b;
        least = lean_minimum(least, dual(slope));
    }
    return least;
}

/// The box in the basis of the cut of Z by the plane, Bt the rows of B'.
Box aux_girard_box(const FloatZono &Z, const HostPlane &plane, const HostVec &Bt) {
    const std::size_t n = plane.normal.size();
    Box I{HostVec(n), HostVec(n)};
    for (std::size_t k = 0; k < n; ++k) {
        const HostVec l(Bt.begin() + std::ptrdiff_t(k * n), Bt.begin() + std::ptrdiff_t(k * n + n));
        I.first[k] = -aux_upper(Z, plane, priv_float_negated(l));
        I.second[k] = aux_upper(Z, plane, l);
    }
    return I;
}


// The member of a method --------------------------------------------------------------------------

/// Girard's method: the cuts by the plane of the first equality, then by the other rows.
std::optional<FloatZono> aux_part(const alg::ZonoGirard & /*method*/, const Cut &cut,
                                  const HostVec &B) {
    const HostRows &guard = cut.guard;
    if (guard.Ae.empty()) {
        CORA_FAIL(Error::wrong_value, "the guard intersection ZonoGirard needs a guard with a "
                                      "hyperplane (an equality constraint)");
    }
    const HostPlane plane{guard.Ae.front(), guard.be.front()};
    const HostVec Bt = priv_float_transposed(B, plane.normal.size());
    const std::optional<Box> box = aux_joined(cut.sets, [&](const FloatBundle &R) {
        return priv_float_meet(R, [&](const FloatZono &Z) { return aux_girard_box(Z, plane, Bt); });
    });
    if (!box) {
        return std::nullopt;
    }
    const FloatZono Z = aux_member(B, cut, *box);
    return guard.A.empty() && guard.Ae.size() == 1 ? std::optional(Z)
                                                   : priv_float_tighten(Z, guard);
}

/// The uncertain guard: the box of the sets in the basis, cut as one constrained zonotope.
std::optional<FloatZono> aux_part(const alg::NondetGuard &method, const Cut &cut,
                                  const HostVec &B) {
    const HostVec Bt = priv_float_transposed(B, cut.hull.first.size());
    const std::optional<Box> box = aux_joined(cut.sets, [&](const FloatBundle &R) {
        return priv_float_meet(
            R, [&](const FloatZono &Z) { return priv_float_box(priv_float_map(Bt, Z)); });
    });
    if (!box) {
        return std::nullopt;
    }
    const FloatConZono K = priv_float_cut(priv_float_all({aux_member(B, cut, *box)}), cut.guard);
    const FloatConZono mapped = aux_recorded(cut, priv_float_map(Bt, K));
    const Box I = aux_close(priv_float_box(mapped, method.box, method.fm_passes));
    return priv_float_empty(I) ? std::nullopt : std::optional(aux_member(B, cut, I));
}

/// The constrained zonotopes: each set reduced and cut on its own.
std::optional<FloatZono> aux_part(const alg::ConZonotopeGuard &method, const Cut &cut,
                                  const HostVec &B) {
    const HostVec Bt = priv_float_transposed(B, cut.hull.first.size());
    const std::optional<Box> box = aux_joined(cut.sets, [&](const FloatBundle &R) {
        FloatBundle reduced;
        for (const FloatZono &Z : R) {
            reduced.push_back(priv_float_reduce(Z, method.guard_order));
        }
        const FloatConZono K = priv_float_cut(priv_float_all(reduced), cut.guard);
        const FloatConZono mapped = aux_recorded(cut, priv_float_map(Bt, K));
        return priv_float_box(mapped, method.box, method.fm_passes);
    });
    return box ? std::optional(aux_member(B, cut, *box)) : std::nullopt;
}

/// The polytopes: each set cut as it is.
std::optional<FloatZono> aux_part(const alg::PolytopeGuard &method, const Cut &cut,
                                  const HostVec &B) {
    return aux_part(method.cut(), cut, B);
}

/// The methods that map the start set have no cut (priv_sound_method_refusal).
template <class Method>
std::optional<FloatZono> aux_part(const Method & /*method*/, const Cut & /*cut*/,
                                  const HostVec & /*B*/) {
    CORA_FAIL(Error::not_supported,
              std::string("the proven cut has no guard intersection ") + Method::name);
}

/// The box of all sets.
Box aux_hull(const std::vector<FloatBundle> &sets) {
    Box hull = priv_float_bundle_box(sets.front());
    for (std::size_t i = 1; i < sets.size(); ++i) {
        priv_float_join(hull, priv_float_bundle_box(sets[i]));
    }
    return hull;
}

} // namespace


// ===========================================  MAIN  =========================================== //

const std::vector<alg::Enclose> &priv_enclose_of(const alg::GuardIntersect &method) {
    // 1. the option of the method; the methods that map the start set have none
    static const std::vector<alg::Enclose> none;
    return std::visit(
        [](const auto &m) -> const std::vector<alg::Enclose> & {
            if constexpr (requires { m.enclose; }) {
                return m.enclose;
            } else {
                return none;
            }
        },
        method);
}

std::string priv_sound_method_refusal(const alg::HybridStandard &a) {
    // 1. the methods and the option that the theorems do not cover
    if (priv_maps_start(a.guard_intersect)) {
        return "guard_intersect maps the start set (hyperplane_map or pancake)";
    }
    // 2. a method of the user
    if (std::holds_alternative<alg::OwnGuard>(a.guard_intersect)) {
        return "guard_intersect is an own method";
    }
    // 3. the option that cuts the sets
    return a.intersect_invariant ? "intersect_invariant is on" : "";
}

std::optional<FloatBundle> priv_sound_cut(const std::vector<FloatBundle> &sets,
                                          const HostRows &guard,
                                          const std::optional<HostPlane> &plane,
                                          const alg::GuardIntersect &method, CutSets *cuts) {
    // 1. the sets with their box, for the defect of the bases
    const Cut cut{sets, guard, aux_hull(sets), cuts};
    FloatBundle out;
    // 2. one member per basis; one that is certainly empty: no state of the sets is in the guard
    for (const alg::Enclose enclose : priv_enclose_of(method)) {
        const HostVec B = aux_basis(enclose, cut, plane);
        if (cuts) {
            cuts->emplace_back();
        }
        std::optional<FloatZono> part =
            std::visit([&](const auto &m) { return aux_part(m, cut, B); }, method);
        if (!part) {
            return std::nullopt;
        }
        out.push_back(std::move(*part));
    }
    // 3. the bundle of the members
    return out;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
