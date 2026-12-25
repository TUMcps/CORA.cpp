// priv_mapping_matrix - the series of e^{A r} of a linear parametric system and its curvature
//
// A constant set with one generator takes expmOneParam (all terms as matrix zonotopes, no
// interval powers); otherwise A r goes to expmMixed (constant) or expmIndMixed (varying). F sums
// the boxes [i^(-i/(i-1)) - i^(-1/(i-1)), 0] (A r)^i / i! for i = 2..taylor_terms, plus the
// remainder E.
//
// Syntax:
//           LinParamSeries s = priv_mapping_matrix(sys, r, taylor_terms, intermediate_terms);
//           Interval F = priv_tie(s, taylor_terms);
//
// Inputs:
//           sys - the system
//           r - the step size
//           taylor_terms - the order of the series
//           intermediate_terms - the order of its matrix-zonotope part
//
// Outputs:
//           s - the series
//           F - the correction matrix
//
// See also: priv_input_solution, init_reach

// Authors:       Claude Opus 5.5
// Written:       09-November-2026
// Last update:   25-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linParamSys/private/priv_mappingMatrix.m
// CORA: contDynamics/@linParamSys/private/priv_tie.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/dynamics/linear_sys/mat_exp/mat_exp.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/lin_param_sys/private/priv.h"
#include "dynamics/linear_sys/mat_exp/private/priv_factorial.h"
#include "dynamics/linear_sys/private/priv_float_scalars.h"

#include <cstddef>
#include <utility>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The box [lower, 0] times the interval matrix M.
Interval aux_times_box(double lower, const Interval &M) {
    const Tensor lo = M.center().full_like({1, 1}, lower), hi = lo.zeros_like();
    return M.times(Interval::matrix(lo, hi));
}

} // namespace


// ===========================================  MAIN  =========================================== //

LinParamSeries priv_mapping_matrix(const LinParamSys &sys, double r, int taylor_terms,
                                   int intermediate_terms) {
    // 1. the matrix of the system
    const Zonotope &A = sys.A();
    // 2. one generator and constant parameters: the series of C + b G in b (Althoff, ACC 2012)
    if (A.nr_generators() == 1 && sys.type() == ParamType::constant) {
        mat_exp::ExpmOneParamResult e = mat_exp::expm_one_param(A, r, taylor_terms);
        return {std::move(e.enclosure), e.remainder, std::move(e.powers), {}, e.remainder};
    }
    // 3. otherwise the mixed series of A r, with dependent terms for constant parameters only
    mat_exp::ZonotopeExpmMixedResult e =
        sys.type() == ParamType::constant
            ? mat_exp::expm_mixed(A * r, r, intermediate_terms, taylor_terms)
            : mat_exp::expm_independent_mixed(A * r, intermediate_terms, taylor_terms);
    // 4. varying: no interval power past the Taylor order (CORA's expmIndMixed returns one)
    if (sys.type() == ParamType::varying && intermediate_terms >= taylor_terms) {
        e.powers2.clear();
    }
    // 5. the series
    return {std::move(e.enclosure), e.enclosure_rest, std::move(e.powers), std::move(e.powers2),
            e.remainder};
}

Interval priv_power(const LinParamSeries &series, int i) {
    // 1. the number of matrix-zonotope powers
    const auto z = static_cast<int>(series.zono_powers.size());
    // 2. a matrix-zonotope power as its interval
    if (i <= z) {
        return series.zono_powers[std::size_t(i - 1)].interval();
    }
    // 3. an interval power
    return series.int_powers[std::size_t(i - z - 1)];
}

Interval priv_tie(const LinParamSeries &series, int taylor_terms) {
    // 1. the second order with the box [-1/4, 0]
    const auto term = [&](int i) {
        const double lower = priv_float_corr_coeff_low_tight(i);
        return aux_times_box(lower, priv_power(series, i)) * (1 / priv_factorial(i));
    };
    Interval sum = term(2);
    // 2. the orders 3..taylor_terms
    for (int i = 3; i <= taylor_terms; ++i) {
        sum = sum + term(i);
    }
    // 3. the remainder is added
    return sum + series.remainder;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
