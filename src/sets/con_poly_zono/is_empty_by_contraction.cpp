// is_empty_by_contraction - whether the constraints are shown to leave no point
//
// The points of the set are the images of the factors in [-1, 1]^p that solve A x^EC = b. The
// domain is contracted again and again by a method of rescale; it is halved along its longest side
// first, as often as asked, which makes the contraction stronger. If nothing is left of any part,
// the set is empty. The opposite says nothing: a contractor need not find that no factor is left. A
// set without constraints is not empty.
//
// Syntax:
//           bool none = cPZ.is_empty_by_contraction();
//           bool none = cPZ.is_empty_by_contraction(method);
//           bool none = cPZ.is_empty_by_contraction(method, iterations);
//           bool none = cPZ.is_empty_by_contraction(method, iterations, splits);
//
// Inputs:
//           cPZ - a constrained polynomial zonotope of dimension n
//           method - the contractor (optional):
//             "linearize" (default)   the mean-value form as parallel planes, a program per bound
//             "forwardBackward"       the forward-backward contractor
//             "interval"              the same planes, solved for one factor at a time
//             "polynomial"            box consistency with the extremal functions of each factor
//             "all"                   the four in turn
//           iterations - how often a part is contracted, until it stops shrinking; >= 1, optional,
//             default 1
//           splits - how often every part is halved; >= 0, optional, default 0
//
// Outputs:
//           none - true if no point is left, so the set is empty; false if this is not shown
//
// See also: representsa, rescale
//
// References: none (the contractors are in private/priv_contract_poly.cpp)

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Niklas Kochdumper
// CORA: contSet/@conPolyZono/representsa_.m
// CORA: global/functions/helper/sets/contSet/interval/contractors/contractPoly.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/con_poly_zono/methods.h"
#include "cora/sets/interval/interval.h"

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <optional>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether two boxes have the same bounds.
bool aux_same(const Interval &I, const Interval &J) {
    return I.inf().data() == J.inf().data() && I.sup().data() == J.sup().data();
}

/// Whether nothing is left of the part of the domain after the contractions.
bool aux_nothing_left(const ConPolyZono &S, Interval part, const std::string &method,
                      int iterations) {
    for (int i = 0; i < iterations; ++i) {
        const std::optional<Interval> cut = methods::con_poly_zono_contraction().call(
            method, S.A(), S.b(), S.constraint_exponents(), part);
        if (!cut) {
            return true;
        }
        if (aux_same(*cut, part)) {
            return false;
        }
        part = *cut;
    }
    return false;
}

/// Every part halved along its longest side.
std::vector<Interval> aux_halved(const std::vector<Interval> &parts) {
    std::vector<Interval> halves;
    for (const Interval &I : parts) {
        const auto [lower, upper] = I.split(int64_t(I.half_width().argmax(-1).item()));
        halves.push_back(lower);
        halves.push_back(upper);
    }
    return halves;
}

/// The parts of the domain [-1, 1]^p after the splits.
std::vector<Interval> aux_parts(const Tensor &like, int64_t p, int splits) {
    const Tensor one = like.full_like({p}, 1.0);
    std::vector<Interval> parts = {Interval(-one, one)};
    for (int s = 0; s < splits; ++s) {
        parts = aux_halved(parts);
    }
    return parts;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the numbers of iterations or splits are out of range; the contractor checks the
/// method.
void aux_check_inputs(int iterations, int splits) {
    if (iterations < 1) {
        CORA_FAIL(Error::wrong_value,
                  "the number of iterations must be at least 1, got " + std::to_string(iterations));
    }
    if (splits < 0 || splits > 20) {
        CORA_FAIL(Error::wrong_value,
                  "the number of splits must be in [0, 20], got " + std::to_string(splits));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool ConPolyZono::is_empty_by_contraction(const std::string &method, int iterations,
                                          int splits) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(iterations, splits);
    }

    // 1. the number of factors
    const int64_t p = std::ssize(ids());
    // 2. no constraint, or rows without a monomial: the set of all factors, or none
    if (A().size(0) == 0 || p == 0) {
        return representsa("emptySet");
    }
    // 3. the domain of the factors, halved
    const std::vector<Interval> parts = aux_parts(c(), p, splits);
    // 4. empty if nothing is left of any part
    return std::all_of(parts.begin(), parts.end(), [&](const Interval &part) {
        return aux_nothing_left(*this, part, method, iterations);
    });
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
