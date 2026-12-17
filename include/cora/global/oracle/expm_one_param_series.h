// expm_one_param_series - lean::expm_one_param_series, CORALean's series of one parameter
//
// Syntax:
//           lean::ExpmOneParamSeries r = lean::expm_one_param_series(problem);
//
// Inputs:
//           problem - the matrices C and G of M(b) = C + b G, the step, the order, the powers r^k
//             and the weights r^k / k! (libm's), and the input c + b g (none: no input)
//
// Outputs:
//           r - the enclosure, the remainder, the powers and the input terms
//
// See also: lean/request.h, dynamics/linear_sys/mat_exp/zonotope/expm_one_param.cpp

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the client of the CORALean oracle; CORA has no counterpart.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/tensor/tensor.h"

#include <optional>
#include <utility>
#include <vector>

namespace cora::lean {

/// The matrix zonotope of a center and generators, as matrices.
struct SeriesSet {
    /// The center.
    Tensor c;
    /// The generators.
    std::vector<Tensor> G;
};

/// What the series is computed from.
struct ExpmOneParamProblem {
    /// The center and the generator of the matrix zonotope.
    cora::Tensor C, G;
    /// The step.
    double r;
    /// The order of the series.
    int order;
    /// The powers r^k and the weights r^k / k!, k = 1 to the order.
    std::vector<double> rp, fk;
    /// The input c + b g (columns), none for no input.
    std::optional<std::pair<cora::Tensor, cora::Tensor>> input;
};

/// The series of the oracle.
struct ExpmOneParamSeries {
    /// The enclosure.
    SeriesSet enclosure;
    /// The remainder box, none if the exponential has no halving count.
    std::optional<Interval> remainder;
    /// The powers of the matrix zonotope.
    std::vector<SeriesSet> powers;
    /// The input terms.
    std::optional<SeriesSet> input;
};

/// The series of M(b) = C + b G of CORALean.
ExpmOneParamSeries expm_one_param_series(const ExpmOneParamProblem &problem);

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
