// reexpand - a Taylor model restricted to a box of its variables
//
// The model on the box I = [m - r, m + r] of its variables, written in new variables b on
// [-1, 1]: each a_i is replaced by m_i + r_i b_i, and every monomial expands binomially,
// (m_i + r_i b_i)^e = sum_j C(e, j) m_i^(e-j) r_i^j b_i^j. The degree does not grow, so nothing is
// truncated, and the remainder stays. Coefficients that are exactly 0 are dropped, as in CORA. The
// bounds of the new model are those of the old one over I, which branch and bound uses.
//
// Syntax:
//           S = T.reexpand(I);
//
// Inputs:
//           T - a Taylor model of k variables
//           I - a bounded interval of dimension k inside [-1, 1]^k, not a batch
//             (Error::dimension_mismatch for another dimension, Error::wrong_value otherwise)
//
// Outputs:
//           S - the model of T on I, over k new variables on [-1, 1]
//
// Guarantee: outer
//
// See also: interval

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@taylm/reexpand.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/taylm/taylm.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Terms = std::map<Taylm::Monomial, double>;

/// The powers x^0, ..., x^e, each the one before times x.
std::vector<double> aux_powers(double x, int e) {
    std::vector<double> out(std::size_t(e) + 1, 1.0);
    for (std::size_t j = 1; j < out.size(); ++j) {
        out[j] = out[j - 1] * x;
    }
    return out;
}

/// The terms of (m + r b_i)^e times the terms `in`: the binomial expansion in the variable i,
/// each coefficient times (C(e, j) m^(e-j)) r^j.
Terms aux_expand(const Terms &in, std::size_t i, int e, double m, double r) {
    const std::vector<double> pm = aux_powers(m, e), pr = aux_powers(r, e);
    Terms out;
    for (const auto &[mono, c] : in) {
        double binom = 1.0;
        for (int j = 0; j <= e; ++j) {
            Taylm::Monomial next = mono;
            next[i] += j;
            out[next] += c * (binom * pm[std::size_t(e - j)] * pr[std::size_t(j)]);
            binom = binom * double(e - j) / double(j + 1);
        }
    }
    return out;
}

/// The terms of c a^mono with every a_i = mid_i + rad_i b_i, expanded.
Terms aux_substitute(const Taylm::Monomial &mono, double c, const std::vector<double> &mid,
                     const std::vector<double> &rad) {
    Terms out = {{Taylm::Monomial(mono.size(), 0), c}};
    for (std::size_t i = 0; i < mono.size(); ++i) {
        if (mono[i] > 0) {
            out = aux_expand(out, i, mono[i], mid[i], rad[i]);
        }
    }
    return out;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Taylm::reexpand are wrong.
void aux_check_inputs(int64_t vars, const Interval &I) {
    if (!(I.elem_rank() == 1 && I.inf().ndim() == 1 && I.dim() == vars)) {
        CORA_FAIL(Error::dimension_mismatch, "the interval must be one of dimension " +
                                                 std::to_string(vars) +
                                                 ", the number of variables");
    }
    const std::vector<double> lo = I.inf().data(), hi = I.sup().data();
    const bool inside = std::all_of(lo.begin(), lo.end(), [](double x) { return x >= -1.0; }) &&
                        std::all_of(hi.begin(), hi.end(), [](double x) { return x <= 1.0; });
    if (!(!I.is_empty() && inside)) {
        CORA_FAIL(Error::wrong_value, std::string("the interval must lie in [-1, 1]"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Taylm Taylm::reexpand(const Interval &I) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(vars_, I);
    }

    // 1. the centers and the radii of the box
    const std::vector<double> mid = I.center().data(), rad = I.half_width().data();
    // 2. the model over the new variables, with the remainder of T
    Taylm out = *this;
    out.terms_.clear();
    // 3. every term substituted and expanded
    for (const auto &[m, c] : terms_) {
        for (const auto &[e, v] : aux_substitute(m, c, mid, rad)) {
            out.terms_[e] += v;
        }
    }
    // 4. the exact zeros dropped
    std::erase_if(out.terms_, [](const auto &t) { return t.second == 0.0; });
    // 5. the model on the box
    return out;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
