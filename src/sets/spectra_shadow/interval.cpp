// interval - the interval around a spectrahedral shadow
//
// The support function in the directions of the axes, both ways: the tightest box up to the
// accuracy of the solver, never smaller than the set. The empty set gives the empty interval.
//
// Syntax:
//           Interval I = S.interval();
//
// Inputs:
//           S - a spectrahedral shadow of dimension n
//
// Outputs:
//           I - the interval
//
// Guarantee: outer
//
// See also: spectra_shadow

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@spectraShadow/interval.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/interval/interval.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "sets/spectra_shadow/private/priv_program.h"

#include <cstddef>
#include <limits>
#include <tuple>
#include <utility>
#include <vector>

namespace cora::sets {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The least and the largest value of the coordinate i.
std::pair<double, double> aux_range(const SpectraShadow &S, std::size_t i) {
    std::vector<double> e(std::size_t(S.dim()), 0.0);
    e[i] = 1.0;
    const double upper = priv_support(S, e).value;
    e[i] = -1.0;
    return {0.0 - priv_support(S, e).value, upper};
}

} // namespace


// ===========================================  MAIN  =========================================== //

Interval SpectraShadow::interval_impl() const {
    // 1. the axes, both ways
    const std::size_t n = std::size_t(dim());
    std::vector<double> lower(n), upper(n);
    // 2. the range of every coordinate
    for (std::size_t i = 0; i < n; ++i) {
        std::tie(lower[i], upper[i]) = aux_range(*this, i);
    }
    // 3. no largest value at all: the set is empty
    if (n > 0 && upper[0] == -std::numeric_limits<double>::infinity()) {
        return Interval::empty(dim());
    }
    // 4. the interval
    return Interval(Tensor::like(c_, lower, {dim()}), Tensor::like(c_, upper, {dim()}));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
