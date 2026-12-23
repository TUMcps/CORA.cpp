// priv_pin_crossing - a hyperplane that is crossed at a step, read at the time point there
//
// A timer that reaches its guard n'x = gamma exactly at a step t_k meets it with the sets over the
// steps around it; the time-point set R(t_k) encloses the crossing much closer, but may stand for
// it only with a proof that every run crosses there. With m <= |n'f| of the flow f across the guard
// (one sign) and |f_i| <= F_i over the sets of these steps, and |n'x - gamma| <= e over R(t_k), a
// crossing at the time t has m |t - t_k| <= e, so
//
//           |t - t_k| <= rho = e / m,     x(t) in R(t_k) + [-rho F, rho F].
//
// For a clock (n'f = 1) rho is its rounding. No crossing is returned, and all sets that meet the
// guard are kept, if the hits are not one or two neighbouring sets of one hyperplane, if R(t_k) is
// not on it or the sets around are, if n'f has no sign, or if rho exceeds the step. The input set
// and an uncertain matrix belong to f; the bounds hold with their rounding. A linear flow takes the
// proven pin (priv_sound_pin) instead, at the nearer end of the first step of the hits.
//
// Syntax:
//           std::optional<PinnedCrossing> p = priv_pin_crossing(loc, R, hits, U_state);
//           std::optional<PinnedCrossing> p = priv_pin_crossing(loc, R, hits, U_state, check_flow);
//
// Inputs:
//           loc - the location
//           R - its reachable sets
//           hits - the hits of its guards (priv_pot_int)
//           U_state - the input set of the flow (priv_state_input)
//           check_flow - a linear flow that is inward over all sets has no crossing; optional,
//             default: true
//
// Outputs:
//           p - the crossing as a time-point set with its time, and its hit; none if not certified
//
// See also: priv_pot_int, priv_guard_intersect, priv_location_reach

// Authors:       Claude Opus 5.6
// Written:       22-December-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA.cpp only: the proof; CORA's potInt takes the time-point set without one
// CORALean: HybridDynamics/Operations/PinCrossingFloat.lean
// CORA.cpp: coracpp/location/pin_crossing

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/hybrid_automaton/location/private/priv.h"
#include "dynamics/hybrid_automaton/location/private/priv_float_zonotope.h"
#include "dynamics/hybrid_automaton/location/private/priv_sound_crossing.h"
#include "dynamics/hybrid_automaton/location/private/priv_sound_flow.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>
#include <variant>
#include <vector>

using namespace cora::sets;
using cora::tensor::Range;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
using Vec = std::vector<double>;

constexpr double kInf = std::numeric_limits<double>::infinity();


// The candidate -----------------------------------------------------------------------------------

/// Whether the guard holds the set exactly, up to the tolerance numerics::kGuardTimePoint.
bool aux_on_guard(const Polytope &guard, const Set &S) {
    return guard.contains(*S, "exact", numerics::kGuardTimePoint);
}

/// The hyperplane guard of the hits if they are one set or two neighbouring sets of one guard, the
/// time-point set at the end of the first lies on it and they do not; else null.
const Polytope *aux_candidate(const Location &loc, const ReachSet<Set> &R, const GuardHits &hits) {
    const std::size_t count = hits.transitions.size();
    const bool one = count == 1;
    const bool two = count == 2 && hits.transitions[0] == hits.transitions[1] &&
                     hits.sets[1] == hits.sets[0] + 1;
    if (hits.time_point || !(one || two)) {
        return nullptr;
    }
    // only a polytope can be a hyperplane
    const auto *guard =
        std::get_if<Polytope>(&loc.transitions()[std::size_t(hits.transitions[0])].guard());
    if (guard == nullptr || !priv_is_hyperplane(*guard)) {
        return nullptr;
    }
    // the time point at the end of the first set, against the time-interval sets
    if (!aux_on_guard(*guard, R.time_point[std::size_t(hits.sets[0] + 1)])) {
        return nullptr;
    }
    const bool on = std::any_of(hits.sets.begin(), hits.sets.end(), [&](int64_t j) {
        return aux_on_guard(*guard, R.time_interval[std::size_t(j)]);
    });
    return on ? nullptr : guard;
}


// The bounds --------------------------------------------------------------------------------------

/// The hyperplane normal'x = offset of the guard, as numbers.
struct Hyperplane {
    Vec normal;
    double offset;
};

/// Bounds of the flow over a set: lo_i <= f_i <= hi_i, and across_lo <= n'f <= across_hi.
struct FlowBounds {
    Vec lo, hi;
    double across_lo = -kInf, across_hi = kInf;
};

/// The bounds that hold if both do.
FlowBounds aux_both(const FlowBounds &a, const FlowBounds &b) {
    FlowBounds out = a;
    for (std::size_t i = 0; i < out.lo.size(); ++i) {
        out.lo[i] = std::max(a.lo[i], b.lo[i]);
        out.hi[i] = std::min(a.hi[i], b.hi[i]);
    }
    out.across_lo = std::max(a.across_lo, b.across_lo);
    out.across_hi = std::min(a.across_hi, b.across_hi);
    return out;
}

/// A bound of the relative rounding of a sum of `terms` products of at most three factors.
double aux_rounding(std::size_t terms) { return double(terms + 8) * machine_eps(); }

/// The row i of M (rows, n) times x.
double aux_row_times(const Vec &M, std::size_t i, const double *x, std::size_t n) {
    double sum = 0;
    for (std::size_t j = 0; j < n; ++j) {
        sum += M[i * n + j] * x[j];
    }
    return sum;
}

/// The affine flow x' = A x + v with |A - A0| <= spread entrywise and v in V.
struct AffineFlow {
    Vec A0, spread; ///< (n, n), row by row
    Vec v, V;       ///< the center (n) and the generators (m, n) of the input
};

/// The affine flow of a LinParamSys with the input set in the state space.
AffineFlow aux_affine(const Location &loc, const Zonotope &U_state) {
    AffineFlow f{{}, {}, U_state.center().data(), {}};
    if (U_state.nr_generators() > 0) {
        f.V = U_state.generators().data();
    }
    // the matrix zonotope of a LinParamSys, enclosed by its center and the sum of |generators|
    const Zonotope &A = std::get<LinParamSys>(loc.flow()).A();
    f.A0 = A.center().data();
    f.spread = A.nr_generators() > 0 ? A.generators().abs().sum(0).data() : Vec(f.A0.size(), 0.0);
    return f;
}

/// The bounds of the affine flow over the zonotope Z, enlarged by their rounding.
FlowBounds aux_affine_bounds(const AffineFlow &f, const Zonotope &Z, const Hyperplane &plane) {
    const Vec c = Z.center().data(), G = Z.nr_generators() > 0 ? Z.generators().data() : Vec{};
    const std::size_t n = c.size(), m = G.size() / n, p = f.V.size() / n;
    // the largest |x_j| over the set
    Vec reach(n);
    for (std::size_t j = 0; j < n; ++j) {
        reach[j] = std::abs(c[j]);
        for (std::size_t g = 0; g < m; ++g) {
            reach[j] += std::abs(G[g * n + j]);
        }
    }
    // per row the center, the radius and the sum of the magnitudes, which bounds the rounding
    const double gamma = aux_rounding(3 * n + m + p);
    FlowBounds out{Vec(n), Vec(n)};
    double across = 0, across_radius = 0, across_size = 0;
    Vec along(m + p, 0.0); // n' times each generator of A0 Z + V
    for (std::size_t i = 0; i < n; ++i) {
        // the row i of the flow at the center of the set
        const double center = aux_row_times(f.A0, i, c.data(), n) + f.v[i];
        double radius = aux_row_times(f.spread, i, reach.data(), n), size = std::abs(f.v[i]);
        across_radius += std::abs(plane.normal[i]) * radius;
        for (std::size_t j = 0; j < n; ++j) {
            size += (std::abs(f.A0[i * n + j]) + f.spread[i * n + j]) * reach[j];
        }
        // the generators of the set, mapped by the flow, then those of the input
        for (std::size_t g = 0; g < m + p; ++g) {
            const double entry =
                g < m ? aux_row_times(f.A0, i, G.data() + g * n, n) : f.V[(g - m) * n + i];
            radius += std::abs(entry);
            size += g < m ? 0.0 : std::abs(entry);
            along[g] += plane.normal[i] * entry;
        }
        out.lo[i] = center - radius - gamma * size;
        out.hi[i] = center + radius + gamma * size;
        across += plane.normal[i] * center;
        across_size += std::abs(plane.normal[i]) * size;
    }
    for (const double a : along) {
        across_radius += std::abs(a);
    }
    out.across_lo = across - across_radius - gamma * across_size;
    out.across_hi = across + across_radius + gamma * across_size;
    return out;
}

/// The bounds of a nonlinear flow f(x, u) over the box of the zonotope Z and of the input set.
FlowBounds aux_nonlinear_bounds(const NonlinearSys &sys, const Zonotope &Z, const Zonotope &U,
                                const Hyperplane &plane) {
    const auto range = [](const Zonotope &S) {
        const Interval box = S.interval();
        return Range(box.inf().expand_dims(-1), box.sup().expand_dims(-1));
    };
    const Range f = sys.enclosure(range(Z), sys.input_dim() > 0 ? std::optional<Range>(range(U))
                                                                : std::nullopt);
    FlowBounds out{f.lo.data(), f.hi.data(), 0.0, 0.0};
    double size = 0;
    for (std::size_t i = 0; i < out.lo.size(); ++i) {
        const double a = plane.normal[i];
        out.across_lo += a >= 0 ? a * out.lo[i] : a * out.hi[i];
        out.across_hi += a >= 0 ? a * out.hi[i] : a * out.lo[i];
        size += std::abs(a) * std::max(std::abs(out.lo[i]), std::abs(out.hi[i]));
    }
    // the rounding of the sums
    const double slack = aux_rounding(2 * out.lo.size()) * size;
    out.across_lo -= slack;
    out.across_hi += slack;
    return out;
}

/// The bounds of the flow over the set: a bundle lies in each of its zonotopes.
FlowBounds aux_flow_bounds(const Location &loc, const Set &S, const Zonotope &U_state,
                           const Hyperplane &plane) {
    std::optional<FlowBounds> out;
    for (const Zonotope &Z : priv_zonotopes(S)) {
        const auto *sys = std::get_if<NonlinearSys>(&loc.flow());
        const FlowBounds next = sys != nullptr
                                    ? aux_nonlinear_bounds(*sys, Z, U_state, plane)
                                    : aux_affine_bounds(aux_affine(loc, U_state), Z, plane);
        out = out ? aux_both(*out, next) : next;
    }
    return *out;
}

/// An upper bound of |n'x - gamma| over the set.
double aux_distance(const Set &S, const Hyperplane &plane) {
    double out = kInf;
    for (const Zonotope &Z : priv_zonotopes(S)) {
        const Vec c = Z.center().data(), G = Z.nr_generators() > 0 ? Z.generators().data() : Vec{};
        const std::size_t n = c.size(), m = G.size() / n;
        double size = std::abs(plane.offset), radius = 0;
        for (std::size_t j = 0; j < n; ++j) {
            size += std::abs(plane.normal[j] * c[j]);
        }
        for (std::size_t g = 0; g < m; ++g) {
            radius += std::abs(aux_row_times(G, g, plane.normal.data(), n));
            for (std::size_t j = 0; j < n; ++j) {
                size += std::abs(plane.normal[j] * G[g * n + j]);
            }
        }
        const double center = aux_row_times(plane.normal, 0, c.data(), n) - plane.offset;
        out = std::min(out, std::abs(center) + radius + aux_rounding(2 * n + m) * size);
    }
    return out;
}


// The certificate ---------------------------------------------------------------------------------

/// The next larger number.
double aux_up(double x) { return std::nextafter(x, kInf); }

/// What the sets around the time point t_k prove: |t - t_k| <= rho for the time t of a crossing,
/// and |x(t) - x(t_k)| <= radius.
struct Pin {
    double rho;
    Vec radius;
};

/// The certificate over the sets of the steps j and j + 1 (if there is one) around the time point
/// at the end of step j; none if the flow has no sign across the guard or rho exceeds the step.
std::optional<Pin> aux_certify(const Location &loc, const ReachSet<Set> &R, std::size_t j,
                               const Zonotope &U_state, const Hyperplane &plane) {
    // the bounds over both steps
    double lo = kInf, hi = -kInf;
    Vec speed(plane.normal.size(), 0.0);
    for (std::size_t k = j; k < std::min(j + 2, R.time_interval.size()); ++k) {
        const FlowBounds f = aux_flow_bounds(loc, R.time_interval[k], U_state, plane);
        if (!(std::isfinite(f.across_lo) && std::isfinite(f.across_hi))) {
            return std::nullopt;
        }
        lo = std::min(lo, f.across_lo);
        hi = std::max(hi, f.across_hi);
        for (std::size_t i = 0; i < speed.size(); ++i) {
            speed[i] = std::max({speed[i], std::abs(f.lo[i]), std::abs(f.hi[i])});
        }
    }
    // the least speed across the guard; false for a NaN
    const double least = std::max(lo, -hi);
    if (!(least > 0)) {
        return std::nullopt;
    }
    const double rho = aux_up(aux_distance(R.time_point[j + 1], plane) / least);
    const TimeRange &step = R.time_interval_times[j];
    if (!(rho <= step[1] - step[0])) {
        return std::nullopt;
    }
    for (double &v : speed) {
        v = aux_up(rho * v);
    }
    return Pin{rho, std::move(speed)};
}

/// The members of a set on the host.
FloatBundle aux_host(const Set &S) {
    FloatBundle out;
    for (const Zonotope &Z : priv_zonotopes(S)) {
        out.push_back(priv_float_from(Z));
    }
    return out;
}

/// The set enlarged by the box [-radius, radius], as a zonotope or a bundle.
Set aux_enlarge(const Set &S, const Vec &radius) {
    std::vector<Zonotope> parts;
    for (const Zonotope &Z : priv_zonotopes(S)) {
        const Tensor r = Tensor::like(Z.center(), radius, {int64_t(radius.size())});
        parts.push_back(Z.plus(Interval(-r, r).zonotope()));
    }
    return priv_bundle(std::move(parts));
}

/// The crossing at the time point j: its set enlarged by the way of the flow in rho, at the times
/// that are off by rho, and one hit of the transition.
PinnedCrossing aux_pinned(const ReachSet<Set> &R, std::size_t j, const Pin &pin,
                          int64_t transition) {
    const double t = R.time_point_times[j][0];
    PinnedCrossing out;
    out.R.time_point.push_back(aux_enlarge(R.time_point[j], pin.radius));
    out.R.time_point_times.push_back({std::nextafter(t - pin.rho, -kInf), aux_up(t + pin.rho)});
    out.hits = {{transition}, {0}, true};
    return out;
}


// A linear flow -----------------------------------------------------------------------------------

/// The crossing of neighbouring sets of one hyperplane by the linear flow x' = A x + v, v in
/// U_state (priv_sound_pin), at the time point at the start or the end of the first; none for other
/// hits, for an inward flow (with check_flow) or without the proof.
std::optional<PinnedCrossing> aux_linear(const Location &loc, const Tensor &A,
                                         const ReachSet<Set> &R, const GuardHits &hits,
                                         const Zonotope &U_state, bool check_flow) {
    const std::vector<GuardGroup> groups = priv_guard_groups(hits);
    if (hits.time_point || groups.size() != 1) {
        return std::nullopt;
    }
    const auto *guard =
        std::get_if<Polytope>(&loc.transitions()[std::size_t(groups[0].transition)].guard());
    if (guard == nullptr || guard->A().shape()[0] != 0 || guard->Ae().shape()[0] != 1) {
        return std::nullopt;
    }
    // no crossing where the flow is inward over all sets
    std::vector<Set> sets;
    for (const int64_t set : groups[0].sets) {
        sets.push_back(R.time_interval[std::size_t(set)]);
    }
    if (check_flow && priv_check_flow(loc, *guard, sets, U_state).empty()) {
        return std::nullopt;
    }
    // the sets of the crossing on the host
    const auto first = std::size_t(groups[0].sets.front());
    std::vector<FloatWindow> windows;
    for (const int64_t set : groups[0].sets) {
        const auto j = std::size_t(set);
        const TimeRange &t = R.time_interval_times[j];
        windows.push_back(
            {aux_host(R.time_interval[j]), aux_host(R.time_point[j + 1]), t[0], t[1]});
    }
    const HostPlane plane{guard->Ae().data(), guard->be().data()[0]};
    const double dt = windows.front().stop_time - windows.front().start_time;
    const std::optional<SoundPin> pin =
        priv_sound_pin(A.data(), priv_float_from(U_state), plane, dt, aux_host(R.time_point[first]),
                       &windows.front(), &windows.back());
    if (!pin) {
        return std::nullopt;
    }
    PinnedCrossing out;
    out.R.time_point.push_back(
        aux_enlarge(R.time_point[first + (pin->at_end ? 1 : 0)], pin->radius));
    out.R.time_point_times.push_back({pin->start_time, pin->stop_time});
    out.hits = {{groups[0].transition}, {0}, true};
    return out;
}

} // namespace


// ===========================================  MAIN  =========================================== //

/// The crossing of the hits read at a time point, with the proof that every run crosses there;
/// none without it.
std::optional<PinnedCrossing> priv_pin_crossing(const Location &loc, const ReachSet<Set> &R,
                                                const GuardHits &hits, const Zonotope &U_state,
                                                bool check_flow) {
    // 1. a linear flow by the proven pin
    if (const auto *sys = std::get_if<LinearSys>(&loc.flow())) {
        return aux_linear(loc, sys->A(), R, hits, U_state, check_flow);
    }
    // 2. the hits are those of one hyperplane that the time-point set between them lies on
    const Polytope *guard = aux_candidate(loc, R, hits);
    // 3. none for other hits
    if (guard == nullptr) {
        return std::nullopt;
    }
    // 4. the plane, and the step that ends at the time point
    const Hyperplane plane{guard->Ae().slice(-2, 0, 1).data(), guard->be().data()[0]};
    const auto j = std::size_t(hits.sets[0]);
    // 5. the certificate from the flow over the steps around it, and the crossing there
    const std::optional<Pin> pin = aux_certify(loc, R, j, U_state, plane);
    return pin ? std::optional(aux_pinned(R, j + 1, *pin, hits.transitions[0])) : std::nullopt;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
