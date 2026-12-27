// priv_guard_intersect_hyperplane_map - the start set of a crossing mapped onto the guard
//
// For a start x0 let f(x0) = A x0 + b be a constant flow and e = x(t) - x0 - f(x0) t its error. A
// run that meets n'x = d at a time t of the crossing meets it at
//       x(t) = h(x0) + e - f(x0) (n'e) / (n'f(x0)), h(x0) = x0 + f(x0) (d - n'x0) / (n'f(x0)).
// h is enclosed by its value and Jacobian at the center and its Hessian over the start set, a
// matrix zonotope [1, Prop. 1-3]. b is the flow of the higher terms at half the time of the
// crossing, and e what is left of the Taylor series of e^(A t), of the inputs and, for a nonlinear
// flow, of its linearization over all sets of the crossing.
//
// Syntax:
//           Set S = priv_guard_intersect_hyperplane_map(loc, K, guard, U_state, method);
//
// Inputs:
//           loc - the location
//           K - the crossing: the set before it and the box of the sets over it
//           guard - the guard, a hyperplane
//           U_state - the input set of the flow (priv_state_input)
//           method - the options of alg::HyperplaneMap
//
// Outputs:
//           S - the enclosure on the guard, a zonotope
//
// See also: priv_guard_intersect
//
// References:
//    [1] M. Althoff, B. Krogh. "Avoiding geometric intersection operations in reachability
//        analysis of hybrid systems", HSCC 2012.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: hybridDynamics/@location/guardIntersect_hyperplaneMap.m
// CORALean: HybridDynamics/Operations/GuardIntersectHyperplaneMapFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/hybrid_automaton/algorithms/hyperplane_map.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/hybrid_automaton/location/private/priv.h"
#include "dynamics/nonlinear_sys/private/priv.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The flow ----------------------------------------------------------------------------------------

/// An affine flow x' = A x + u.
struct AffineFlow {
    Tensor A;
    Zonotope U;
};

/// The affine flow of the location; a nonlinear one linearized at the center of the box X, with the
/// remainder over the box as input.
AffineFlow aux_affine(const Location &loc, const Interval &X, const Zonotope &U_state) {
    if (const auto *linear = std::get_if<LinearSys>(&loc.flow())) {
        return {linear->A(), U_state};
    }
    const auto *sys = std::get_if<NonlinearSys>(&loc.flow());
    if (sys == nullptr) {
        CORA_FAIL(Error::not_supported,
                  std::string("the guard intersection hyperplane_map is only for the flows "
                              "LinearSys and NonlinearSys"));
    }
    const Zonotope box(X);
    const Tensor &c = box.center();
    const std::optional<Zonotope> U = sys->input_dim() > 0 ? std::optional(U_state) : std::nullopt;
    const std::optional<Tensor> u = U ? std::optional(U->center()) : std::nullopt;
    // f(x, u) = f(c, u*) + Jx (x - c) + Ju (u - u*) + a remainder over the box
    const Jacobians J = sys->jacobian(c, u);
    const Zonotope rest = priv_second_order_error(*sys, box, U) +
                          (sys->dynamics(c, u) - J.x.matmul(c.expand_dims(-1)).squeeze(-1));
    return {J.x, U ? (*U - *u).linear_map(J.u) + rest : rest};
}


// The error ---------------------------------------------------------------------------------------

/// [lo, hi] Z for numbers lo <= hi.
Zonotope aux_times(double lo, double hi, const Zonotope &Z) {
    const Tensor one = Z.center().eye_like(Z.dim());
    return Interval(one * lo, one * hi) * Z;
}

/// The matrix M [lo, hi] times Z.
Zonotope aux_times(const Tensor &M, double lo, double hi, const Zonotope &Z) {
    const Tensor a = M * lo, b = M * hi;
    return Interval(a.minimum(b), a.maximum(b)) * Z;
}

/// The point x as a zonotope.
Zonotope aux_point(const Tensor &x) { return Zonotope(x, x.zeros_like({0, x.size(0)})); }

/// b = sum_{i=2}^k A^i th^(i-1) / i! c + sum_{i=0}^k A^i th^i / (i+1)! u [1, Prop. 1].
Tensor aux_constant_flow(const Tensor &A, const Tensor &c, const Tensor &u, double th, int terms) {
    const Tensor x = c.expand_dims(-1), v = u.expand_dims(-1);
    Tensor states = x.zeros_like(), inputs = v, P = A.eye_like(A.size(0));
    for (int i = 1; i <= terms; ++i) {
        // P = A^i th^(i-1) / i!
        P = P.matmul(A) * ((i == 1 ? 1.0 : th) / i);
        if (i >= 2) {
            states = states + P.matmul(x);
        }
        inputs = inputs + P.matmul(v) * (th / (i + 1));
    }
    return (states + inputs).squeeze(-1);
}

/// The error of the constant flow for all times in [0, T]: t times the changes of the Taylor terms
/// from their values at T / 2 and of the inputs, and the remainder of e^(A t).
Zonotope aux_abstraction_error(const Tensor &A, const Zonotope &U, const Zonotope &R, double T,
                               int terms) {
    const Zonotope inputs = U - U.center(), u = aux_point(U.center());
    Zonotope rate = inputs;
    Tensor P = A.eye_like(A.size(0)), abs = P, sum = P;
    double tau = 1, half = 1;
    for (int i = 1; i <= terms; ++i) {
        // P = A^i / i!, tau = T^(i-1), half = (T/2)^(i-1)
        P = P.matmul(A) * (1.0 / i);
        if (i >= 2) {
            rate = rate + (aux_times(0, tau, R) - R.center() * half).linear_map(P);
        }
        tau *= T;
        half *= T / 2;
        const Tensor Q = P * (1.0 / (i + 1));
        rate = rate + aux_times(Q, -half, tau - half, u) + aux_times(Q, 0, tau, inputs);
        abs = abs.matmul(A.abs()) * (T / i);
        sum = sum + abs;
    }
    // the remainder of e^(A t) on the states and the inputs
    const Tensor W = ((A.abs() * T).expm() - sum).abs();
    return aux_times(0, T, rate) + aux_times(W, -1, 1, R) + aux_times(W, -T, T, U);
}


// The map -----------------------------------------------------------------------------------------

/// The constant flow f(x) = A x + b and the hyperplane n'x = d; b and n are columns.
struct ConstantFlow {
    Tensor A, b, n;
    double d;
};

/// The least and the largest entry of n'x + shift over the zonotope.
std::pair<double, double> aux_range(const Tensor &n, const Zonotope &Z, double shift) {
    const Interval I = Z.linear_map(n.matrix_transpose()).interval();
    return {I.inf().item() + shift, I.sup().item() + shift};
}

/// The range of n'f(x) over the set, which must not hold 0.
std::pair<double, double> aux_speed(const ConstantFlow &f, const Zonotope &X) {
    const auto speed = aux_range(f.n, X.linear_map(f.A) + f.b.squeeze(-1), 0);
    if (!(speed.first > 0 || speed.second < 0)) {
        CORA_FAIL(Error::not_supported,
                  std::string("the guard intersection hyperplane_map needs a flow that crosses the "
                              "guard from all points before it; here it may be parallel to it"));
    }
    return speed;
}

/// The hull of the quotients of the numbers of two intervals, the second one without 0.
std::pair<double, double> aux_quotient(std::pair<double, double> a, std::pair<double, double> b) {
    const auto [low, high] = std::minmax(
        {a.first / b.first, a.first / b.second, a.second / b.first, a.second / b.second});
    return {low, high};
}

/// a b' of two columns.
Tensor aux_outer(const Tensor &a, const Tensor &b) { return a.matmul(b.matrix_transpose()); }

/// The Hessians of h over the start set, times (n'f)^2: the center and the generators, one matrix
/// per state [1, Prop. 3]; psi, with its radius, is the range of -n - tau A'n.
struct HitHessians {
    std::vector<Tensor> center;
    std::vector<std::vector<Tensor>> generators;
};

HitHessians aux_hessians(const ConstantFlow &f, const Zonotope &R, double tau, double radius) {
    const Tensor y = f.A.matmul(R.center().expand_dims(-1)) + f.b;
    const Tensor G = R.generators().matrix_transpose(), Y = f.A.matmul(G);
    const Tensor v = f.A.matrix_transpose().matmul(f.n);
    const auto dot = [](const Tensor &a, const Tensor &b) { return (a.multiply(b)).sum().item(); };
    // the matrices that the flow scales: Omega - 2 psi v' at the center of psi, and its radius
    const Tensor fixed = aux_outer(v, f.n) - aux_outer(f.n, v) + aux_outer(f.n + v * tau, v) * 2.0;
    const Tensor spread = aux_outer(v * radius, v) * 2.0;
    // -(n'y) n - (d - n'x) v at the center and for every generator
    const Tensor at = f.n * -dot(f.n, y) - v * (f.d - dot(f.n, R.center().expand_dims(-1)));
    const auto column = [](const Tensor &M, int64_t j) { return M.slice(1, j, j + 1); };
    const auto matrices = [&](const Tensor &theta, const Tensor &flow) {
        std::vector<Tensor> Q;
        Q.reserve(std::size_t(f.A.size(0)));
        for (int64_t i = 0; i < f.A.size(0); ++i) {
            const Tensor a = f.A.slice(0, i, i + 1).matrix_transpose();
            Q.push_back(aux_outer(a, theta) + aux_outer(theta, a) +
                        fixed * flow.slice(0, i, i + 1).item());
        }
        return Q;
    };
    // what the radius of psi adds, for the flow at the center or of a generator
    const auto spreads = [&](const Tensor &flow) {
        std::vector<Tensor> Q;
        Q.reserve(std::size_t(f.A.size(0)));
        for (int64_t i = 0; i < f.A.size(0); ++i) {
            Q.push_back(spread * flow.slice(0, i, i + 1).item());
        }
        return Q;
    };
    // at the center, then for every generator
    HitHessians H{matrices(at, y), {spreads(y)}};
    for (int64_t j = 0; j < G.size(1); ++j) {
        const Tensor g = column(G, j), Ag = column(Y, j);
        H.generators.push_back(matrices(v * dot(f.n, g) - f.n * dot(f.n, Ag), Ag));
        H.generators.push_back(spreads(Ag));
    }
    return H;
}

/// {(z'Q_i z)_i} over the zonotope and all matrices of the matrix zonotope.
Zonotope aux_quad_map(const Zonotope &Z, const HitHessians &H) {
    const Zonotope center = Z.quad_map(H.center);
    std::vector<Tensor> G{center.generators()};
    for (const std::vector<Tensor> &K : H.generators) {
        const Zonotope part = Z.quad_map(K);
        G.push_back(part.center().expand_dims(0));
        G.push_back(part.generators());
    }
    return Zonotope(center.center(), Tensor::concat(G, 0));
}

/// The image of the start set under h: the value and the Jacobian at the center, and the Hessians
/// over the reduced start set.
Zonotope aux_mapped(const ConstantFlow &f, const Zonotope &X, const Zonotope &reduced) {
    const Tensor x0 = X.center().expand_dims(-1), y = f.A.matmul(x0) + f.b;
    const auto dot = [](const Tensor &a, const Tensor &b) { return (a.multiply(b)).sum().item(); };
    const double speed = dot(f.n, y), distance = f.d - dot(f.n, x0);
    // the value and the Jacobian
    const Tensor k = x0 + y * (distance / speed);
    const Tensor theta = f.n * -speed - f.A.matrix_transpose().matmul(f.n) * distance;
    const Tensor L = f.A.eye_like(f.A.size(0)) + f.A * (distance / speed) +
                     aux_outer(y, theta) * (1 / (speed * speed));
    // the ranges of the speed and of the time to the hyperplane over the start set
    const auto range = aux_speed(f, reduced);
    const auto before = aux_range(f.n, reduced, -f.d);
    const auto time = aux_quotient({-before.second, -before.first}, range);
    const Zonotope quadratic = aux_quad_map(
        reduced - reduced.center(),
        aux_hessians(f, reduced, (time.first + time.second) / 2, (time.second - time.first) / 2));
    // half of it over the squared speed
    const double a = range.first * range.first, b = range.second * range.second;
    return (X - X.center()).linear_map(L) + k.squeeze(-1) +
           aux_times(0.5 / std::max(a, b), 0.5 / std::min(a, b), quadratic);
}

/// e - f(x0) (n'e) / (n'f(x0)) for all errors e and all start points x0.
Zonotope aux_mapped_error(const ConstantFlow &f, const Zonotope &X, const Zonotope &error) {
    const auto along = aux_range(f.n * -1.0, error, 0);
    const auto factor = aux_quotient(along, aux_speed(f, X));
    return aux_times(factor.first, factor.second, X.linear_map(f.A) + f.b.squeeze(-1)) + error;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Set priv_guard_intersect_hyperplane_map(const Location &loc, const HyperplaneCrossing &K,
                                        const Polytope &guard, const Zonotope &U_state,
                                        const alg::HyperplaneMap &method) {
    // 1. the affine flow x' = A x + u of the crossing, and the reduced start set
    const auto [A, U] = aux_affine(loc, K.over, U_state);
    const Zonotope reduced = K.start.reduce(method.guard_order);
    const double time = K.time_step * K.steps;
    // 2. the constant flow A x0 + b of a start point x0, and its error
    const Tensor b =
        aux_constant_flow(A, K.start.center(), U.center(), time / 2, method.taylor_terms);
    const Zonotope error = aux_abstraction_error(A, U, reduced, time, method.taylor_terms);
    // 3. the map of the start points along the constant flow, and the effect of the error
    const auto [n, d] = priv_hyperplane(guard);
    const ConstantFlow f{A, b.expand_dims(-1), n, d};
    const Zonotope mapped = aux_mapped(f, K.start, reduced) + aux_mapped_error(f, K.start, error);
    // 4. reduced, on the hyperplane
    return priv_onto_guard(mapped.reduce(method.zonotope_order), guard);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
