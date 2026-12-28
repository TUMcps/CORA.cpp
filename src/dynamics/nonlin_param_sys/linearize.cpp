// linearize - the linearization of a step over all parameters
//
//           f(x, u, p) = f0(p) + A(p) (x - x*) + B(p) (u - u*) + remainder, p in P
//
// The point x* is the center of the set moved by half a step of the flow at the centers of the
// inputs and the parameters, u* the center of the inputs. f0, A and B are the value and the
// Jacobians of f at (x*, u*) over all p in P: their value at the center p* of P and one generator
// per parameter, the derivative by it times its radius. If the derivative depends on the
// parameters, the generator takes the middle of its range over P, and the rest of the range is one
// more generator per entry, so that f0, A and B hold the exact values for every f; if f is affine
// in p, there is no rest.
//
// Syntax:
//           ParamLinearized L = sys.linearize(R, U, P, time_step);
//
// Inputs:
//           sys - a nonlinear system with n states, m inputs and q parameters
//           R - the set at the start of the step, a zonotope (n)
//           U - the input set, a zonotope (m), or none for a system without inputs
//           P - the parameters, a bounded interval (q)
//           time_step - the step size, positive
//
// Outputs:
//           L.x_star - the point of the states (n)
//           L.u_star - the point of the inputs (m)
//           L.f0 - the set of the constant term (n)
//           L.A - the set of the Jacobians by x (n, n)
//           L.B - the set of the Jacobians by u (n, m)
//
// Guarantee: outer
//
// See also: reach, NonlinearSys::linearize
//
// References:
//    [1] M. Althoff, O. Stursberg, M. Buss. "Reachability analysis of nonlinear systems with
//        uncertain parameters using conservative linearization", CDC 2008, pp. 4042-4048.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Mark Wetzlinger
// CORA: contDynamics/@nonlinParamSys/linearize.m
// CORALean: ContDynamics/NonlinParamSys/Operations/LinearizeFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlin_param_sys/nonlin_param_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/nonlin_param_sys/private/priv.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora::sets;
using namespace cora::tensor;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The point and the derivatives there -------------------------------------------------------------

/// The expansion point: the states x (n), the inputs and parameters v = (u, p), and p alone.
struct Point {
    Tensor x, v, p;
};

/// The point of a step: the center of R moved by half a step of the flow.
Point aux_point(const NonlinearSys &joint, const Zonotope &R, const std::optional<Zonotope> &U,
                const Interval &P, double time_step) {
    const Tensor p = P.center();
    const int64_t m = joint.input_dim() - p.size(0);
    const Tensor u = U ? U->center() : p.zeros_like({m}), v = Tensor::concat({u, p}, 0);
    const Tensor &c = R.center();
    return {c + joint.dynamics(c, v) * (0.5 * time_step), v, p};
}

/// The largest distance of P from the point p per parameter.
std::vector<double> aux_radii(const Interval &P, const Tensor &p) {
    return (P.sup() - p).maximum(p - P.inf()).data();
}

/// The middle and the radius of the range of an entry; both 0 without one.
using Middle = std::pair<double, double>;

/// The ranges over P of the derivatives by the parameters, per parameter k: of f (n), of the
/// entries of A (n, n) and of B (n, m), row-major.
struct ParameterDerivatives {
    std::vector<std::vector<Middle>> f, A, B;
};

/// The middle and the radius of a range (1, 1).
Middle aux_middle(const std::optional<Range> &r) {
    if (!r) {
        return {0.0, 0.0};
    }
    const double lo = r->lo.data()[0], hi = r->hi.data()[0], mid = 0.5 * (lo + hi);
    return {mid, std::max(hi - mid, mid - lo)};
}

/// The derivatives by the parameters at the point over P.
ParameterDerivatives aux_derivatives(const NonlinearSys &joint, const Point &z, const Interval &P,
                                     int64_t m) {
    const int64_t n = joint.dim(), q = P.inf().size(0), d = n + m + q;
    // the box {(x*, u*)} x P
    const Tensor x = z.x.expand_dims(-1), u = z.v.slice(0, 0, m);
    const Range box(x, x), inputs(Tensor::concat({u, P.inf()}, 0).expand_dims(-1),
                                  Tensor::concat({u, P.sup()}, 0).expand_dims(-1));
    const Hessians H = joint.hessian_enclosure(box, inputs);
    // the variables of the expressions, for the first derivatives
    std::vector<Range> vars;
    for (int64_t i = 0; i < d; ++i) {
        const Range &from = i < n ? box : inputs;
        const int64_t row = i < n ? i : i - n;
        vars.emplace_back(from.lo.slice(0, row, row + 1), from.hi.slice(0, row, row + 1));
    }
    ParameterDerivatives out;
    for (int64_t k = n + m; k < d; ++k) {
        std::vector<Expr> df;
        for (const Expr &f : joint.expressions()) {
            df.push_back(f.diff(int(k)));
        }
        const auto ranges = Expr::enclose_nonzero(df, vars);
        std::vector<Middle> f, A, B;
        for (int64_t i = 0; i < n; ++i) {
            f.push_back(aux_middle(ranges[std::size_t(i)]));
            for (int64_t j = 0; j < n + m; ++j) {
                (j < n ? A : B).push_back(aux_middle(H[std::size_t((i * d + j) * d + k)]));
            }
        }
        out.f.push_back(std::move(f));
        out.A.push_back(std::move(A));
        out.B.push_back(std::move(B));
    }
    return out;
}


// The sets ----------------------------------------------------------------------------------------

/// The generators of the entries: per parameter the middles times its radius, then one generator
/// per entry whose rest, the sum of the radii of its ranges, is not 0.
std::vector<double> aux_generators(const std::vector<std::vector<Middle>> &d,
                                   const std::vector<double> &radii, std::size_t entries,
                                   int64_t &count) {
    std::vector<double> G, rest(entries, 0.0);
    count = int64_t(d.size());
    for (std::size_t k = 0; k < d.size(); ++k) {
        for (std::size_t e = 0; e < entries; ++e) {
            G.push_back(d[k][e].first * radii[k]);
            rest[e] += d[k][e].second * radii[k];
        }
    }
    // the rest of an entry varies on its own
    for (std::size_t e = 0; e < entries; ++e) {
        if (rest[e] != 0.0) {
            G.resize(G.size() + entries, 0.0);
            G[G.size() - entries + e] = rest[e];
            ++count;
        }
    }
    return G;
}

/// The matrix zonotope of a Jacobian around its value C (rows, cols).
Zonotope aux_matrix_set(const Tensor &C, const std::vector<std::vector<Middle>> &d,
                        const std::vector<double> &radii) {
    int64_t count = 0;
    const std::vector<double> G = aux_generators(d, radii, std::size_t(C.numel()), count);
    return Zonotope::matrix(C, Tensor::like(C, G, {count, C.size(0), C.size(1)}));
}

/// The sets of f0 (n) and A (n, n): generator i of both is the same parameter or rest.
std::pair<Zonotope, Zonotope> aux_coupled_sets(const Tensor &f0, const Tensor &A,
                                               const ParameterDerivatives &d, const Interval &P,
                                               const Tensor &p) {
    // the entries of [A f0], row-major
    const std::size_t n = std::size_t(f0.numel());
    std::vector<std::vector<Middle>> joined(d.A.size());
    for (std::size_t k = 0; k < d.A.size(); ++k) {
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < n; ++j) {
                joined[k].push_back(d.A[k][i * n + j]);
            }
            joined[k].push_back(d.f[k][i]);
        }
    }
    const Zonotope both =
        aux_matrix_set(Tensor::concat({A, f0.expand_dims(-1)}, 1), joined, aux_radii(P, p));
    const Tensor &G = both.generators();
    const auto cols = int64_t(n);
    return {Zonotope(f0, G.slice(2, cols, cols + 1).squeeze(2)),
            Zonotope::matrix(A, G.slice(2, 0, cols))};
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NonlinParamSys::linearize are wrong.
void aux_check_inputs(const NonlinParamSys &self, const Zonotope &R,
                      const std::optional<Zonotope> &U, const Interval &P, double time_step) {
    priv_check_parameter_set(P, self.param_dim(), false);
    const int64_t m = self.input_dim();
    if (!(R.dim() == self.dim() && (U ? U->dim() : 0) == m)) {
        CORA_FAIL(Error::dimension_mismatch, "R and U must be sets of the " +
                                                 std::to_string(self.dim()) + " states and the " +
                                                 std::to_string(m) + " inputs");
    }
    if (!(time_step > 0)) {
        CORA_FAIL(Error::wrong_value,
                  "time_step must be positive, got " + std::to_string(time_step));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

ParamLinearized NonlinParamSys::linearize(const Zonotope &R, const std::optional<Zonotope> &U,
                                          const Interval &P, double time_step) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, R, U, P, time_step);
    }

    // 1. the expansion point
    const Point z = aux_point(joint_, R, U, P, time_step);
    // 2. f and its Jacobians there, at the center of the parameters
    const Tensor f0 = joint_.dynamics(z.x, z.v);
    const Jacobians J = joint_.jacobian(z.x, z.v);
    // 3. the ranges of their derivatives by the parameters over P
    const ParameterDerivatives d = aux_derivatives(joint_, z, P, m_);
    // 4. the sets of the constant term and of the Jacobians, with the parameters in common
    const auto [constant, A] = aux_coupled_sets(f0, J.x, d, P, z.p);
    const Zonotope B = aux_matrix_set(J.u.slice(1, 0, m_), d.B, aux_radii(P, z.p));
    // 5. the linearization
    return {z.x, z.v.slice(0, 0, m_), constant, A, B};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
