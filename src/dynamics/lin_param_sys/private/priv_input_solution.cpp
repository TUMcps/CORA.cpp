// priv_input_solution - the input solution of one step of a linear parametric system
//
// V = B U is mapped by the series r V + sum (A r)^i r / (i+1)! V (matrix zonotopes, then
// interval matrices) plus the remainder E r times the box of V; the constant input
// B u_trans + c by the interval matrix of the same series. If B (U + u_trans) + c misses the
// origin, the curvature of the constant input (Liou's remainder) is added.
//
// Syntax:
//           LinParamInput in = priv_input_solution(sys, series, U, u_trans, r, eta, order);
//           Zonotope R = priv_error_solution(series, V, r);
//
// Inputs:
//           sys - the system
//           series - priv_mapping_matrix of the step
//           U - the centered input set (m)
//           u_trans - the constant input (m)
//           r - the step size
//           eta - the Taylor order
//           order - the zonotope order of the input solution
//
// Outputs:
//           in - Rinput, Rtrans and inputCorr
//
// See also: priv_mapping_matrix, init_reach

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       09-November-2026
// Last update:   25-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linParamSys/private/priv_inputSolution.m
// CORA: contDynamics/@linParamSys/private/priv_inputTie.m
// CORA: contDynamics/@linParamSys/errorSolution.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/lin_param_sys/private/priv.h"
#include "dynamics/linear_sys/mat_exp/private/priv_factorial.h"
#include "dynamics/linear_sys/private/priv_float_scalars.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The origin test ---------------------------------------------------------------------------------

/// Whether the inputs V + v_trans = B (U + u_trans) + c hold the origin (the test ignores c
/// unless B = 0, as c is not in v_trans there).
bool aux_origin_contained(const Zonotope &V, const Tensor &v_trans) {
    const Zonotope full = V + v_trans.squeeze(-1);
    const Tensor origin = full.center().zeros_like();
    // a proof: a false only adds the curvature of the constant input, which is sound either way
    return full.contains(origin, "exact", Tol(0.0)).all();
}

/// The interval matrix whose every entry is [-v, v].
Interval aux_all(const Tensor &like, int64_t n, double v) {
    const Tensor ones = like.ones_like({n, n});
    return Interval::matrix(ones * (-1.0), ones).times(like.full_like({1, 1}, v));
}


// The curvature of the constant input -------------------------------------------------------------

/// The curvature of the constant input: the boxes [(i^(-i/(i-1)) - i^(-1/(i-1))) r, 0] (A r)^(i-1)
/// / i! summed for i = 2..eta, plus Liou's remainder (reach_set_explosion if the series diverges).
Interval aux_input_tie(const LinParamSys &sys, const LinParamSeries &series, double r,
                       int taylor_terms) {
    const auto times_box = [](double lower, const Interval &M) {
        const Tensor lo = M.center().full_like({1, 1}, lower);
        return M.times(Interval::matrix(lo, lo.zeros_like()));
    };
    // CORALean's lower bound of i^(-i/(i-1)) - i^(-1/(i-1)), so that the box holds the coefficient
    const auto term = [&](int i) {
        const double lower = priv_float_corr_coeff_low_tight(i) * r;
        return times_box(lower, priv_power(series, i - 1)) * (1 / priv_factorial(i));
    };
    Interval sum = term(2);
    for (int i = 3; i <= taylor_terms; ++i) {
        sum = sum + term(i);
    }
    // the remainder of M. L. Liou (1966), with one power less for the constant input
    const double norm_A = priv_float_norm_upper_bound(sys.A().interval());
    const double epsilon = norm_A * r / (taylor_terms + 2);
    const int64_t n = sys.dim();
    if (epsilon >= 1) {
        // the remainder has no bound (cora-differences.md)
        CORA_FAIL(Error::reach_set_explosion,
                  "Taylor order not high enough (norm(A) r / (taylor_terms + 2) = " +
                      std::to_string(epsilon) +
                      " >= 1); the curvature of the constant input is "
                      "unbounded");
    }
    const double phi = priv_float_power(taylor_terms + 1, norm_A) *
                       priv_float_power(taylor_terms + 1, r) /
                       (priv_factorial(taylor_terms + 1) * (1 - epsilon));
    // without dynamics the remainder is 0, not 0 / 0
    return sum + aux_all(sum.center(), n, norm_A == 0 ? 0.0 : phi / norm_A);
}

/// The input set and the integral of the series.
struct SeriesSets {
    Zonotope input_set;
    Interval integral;
};

/// The sets of the series: V r plus the matrix-zonotope powers, then the interval powers, mapped
/// over V, and `integral` is their sum without V.
SeriesSets aux_series(const LinParamSeries &series, const Zonotope &V, const Tensor &like,
                      int64_t n, double r) {
    Zonotope input_set = V * r;
    const Tensor start = like.eye_like(n) * r;
    Interval integral = Interval::matrix(start, start);
    // the matrix-zonotope powers
    const auto z = static_cast<int>(series.zono_powers.size());
    for (int i = 1; i <= z; ++i) {
        const Zonotope term = series.zono_powers[std::size_t(i - 1)] * (r / priv_factorial(i + 1));
        input_set = input_set + term * V;
        integral = integral + term.interval();
    }
    // the interval powers
    for (int i = z + 1; i <= z + static_cast<int>(series.int_powers.size()); ++i) {
        const Interval term =
            series.int_powers[std::size_t(i - z - 1)] * (r / priv_factorial(i + 1));
        input_set = input_set + term * V;
        integral = integral + term;
    }
    return {std::move(input_set), std::move(integral)};
}

/// The remainder times the box of V joins the input set and the integral.
void aux_remainder(const LinParamSeries &series, const Zonotope &V, double r, SeriesSets &sets) {
    const Tensor bound = V.interval().abs().sup();
    const Zonotope V_abs = Interval(bound * (-1.0), bound).zonotope();
    sets.input_set = sets.input_set + (series.remainder * r) * V_abs;
    sets.integral = sets.integral + series.remainder * r;
}

/// The curvature of the constant input: none if the inputs hold the origin, else the tie.
Zonotope aux_curvature(const LinParamSys &sys, const LinParamSeries &series, const Zonotope &V,
                       const Tensor &v_trans, double r, int taylor_terms) {
    const int64_t n = sys.dim();
    const Tensor c = sys.c().expand_dims(-1);
    if (aux_origin_contained(V, v_trans)) {
        return Zonotope(c.zeros_like().squeeze(-1), c.zeros_like({0, n}));
    }
    const Zonotope point = Zonotope(v_trans.squeeze(-1), v_trans.zeros_like({0, n}));
    return aux_input_tie(sys, series, r, taylor_terms) * point;
}

/// The integral applied to the constant input, without zero generators.
Zonotope aux_constant_part(const Interval &integral, const Tensor &v_trans) {
    const Tensor v = v_trans.squeeze(-1);
    return (integral * Interval(v, v).zonotope()).compact("zeros", 0.0);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zonotope priv_error_solution(const LinParamSeries &series, const Zonotope &V, double r) {
    // 1. the series: the matrix-zonotope powers, then the interval powers
    SeriesSets sets = aux_series(series, V, V.center(), V.dim(), r);
    // 2. the remainder times the box of V
    aux_remainder(series, V, r, sets);
    // 3. the input solution without zero generators
    return sets.input_set.compact("zeros", 0.0);
}

LinParamInput priv_input_solution(const LinParamSys &sys, const LinParamSeries &series,
                                  const Zonotope &U, const Tensor &u_trans, double r,
                                  int taylor_terms, int zonotope_order) {
    // 1. the dimension, and the offset c as a column
    const int64_t n = sys.dim();
    const Tensor c = sys.c().expand_dims(-1);
    // 2. the centered inputs V = B U
    const Zonotope V = sys.B() ? U.linear_map(*sys.B())
                               : Zonotope(c.zeros_like().squeeze(-1), c.zeros_like({0, n}));
    // 3. the constant input B u_trans + c
    const Tensor v_trans =
        (sys.B() ? sys.B()->matmul(u_trans.expand_dims(-1)) : c.zeros_like()) + c;
    // 4. the series: the matrix-zonotope powers, then the interval powers
    SeriesSets sets = aux_series(series, V, c, n, r);
    // 5. the remainder times the box of V
    aux_remainder(series, V, r, sets);
    // 6. the constant part of the input solution, and the input set without zero generators
    const Zonotope trans = aux_constant_part(sets.integral, v_trans);
    const Zonotope input_set = sets.input_set.compact("zeros", 0.0);
    // 7. the input solution, its constant part and the curvature if the inputs miss the origin
    return {(input_set + trans).reduce(zonotope_order), trans,
            aux_curvature(sys, series, V, v_trans, r, taylor_terms)};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
