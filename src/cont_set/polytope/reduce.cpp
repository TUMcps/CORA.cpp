// reduce - an enclosure of a polytope by few random halfspaces
//
// The set is compacted; the empty set stays empty. Method "rand" draws 2 * order * n Gaussian
// directions and takes the support function of the set along each as the offset, so the result
// contains the set (a direction without bound drops its row). Not a batch.
//
// Syntax:
//           Pres = P.reduce(order, method);
//           Pres = P.reduce(order, method, rng);
//
// Inputs:
//           P - polytope of dimension n, not a batch
//           order - a positive integer: the number of rows is 2 * order * n
//           method - how the rows are chosen:
//             "rand"   random directions
//           rng - pointer to the generator that draws the directions; optional, default: a
//             generator of seed 0
//
// Outputs:
//           Pres - a polytope with at most 2 * order * n rows that contains P
//
// See also: Polytope::compact, Polytope::support_function

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@polytope/reduce.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/polytope/private/priv.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/cont_set/set.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// The directions (rows x n) drawn from the standard normal distribution, row-major.
std::vector<double> aux_directions(Rng &rng, int64_t rows, int64_t n) {
    std::vector<double> directions(std::size_t(rows * n));
    rng.normal(directions.data(), directions.size(), 1.0);
    return directions;
}

/// The support function of P along each of the directions (rows x n).
std::vector<double> aux_offsets(const Polytope &P, const Tensor &like,
                                const std::vector<double> &directions, int64_t rows, int64_t n) {
    std::vector<double> offsets;
    for (int64_t i = 0; i < rows; ++i) {
        const Row direction(directions.begin() + i * n, directions.begin() + (i + 1) * n);
        offsets.push_back(P.support_function(priv_vector_tensor(like, direction)).item());
    }
    return offsets;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Polytope::reduce are wrong.
void aux_check_inputs(const std::string &method, int order) {
    if (!(method == "rand")) {
        CORA_FAIL(Error::wrong_value, "reduce: the method must be rand, got '" + method + "'");
    }
    if (!(order >= 1)) {
        CORA_FAIL(Error::wrong_value,
                  "reduce: the order must be a positive integer, got " + std::to_string(order));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Polytope Polytope::reduce(int order, const std::string &method, Rng *rng_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(method, order);
    }

    // 1. without a generator, a fixed seed gives the same directions every time
    Rng fallback(0);
    // 2. the generator
    Rng &rng = rng_arg ? *rng_arg : fallback;
    // 3. the compact set
    const Polytope P = compact();
    // 4. the empty set stays
    if (P.representsa("emptySet")) {
        return empty(dim());
    }
    // 5. the backend and the number of directions
    const Tensor &like = P.is_h_rep() ? P.A() : P.V();
    // 6. dimension and number of directions
    const int64_t n = dim(), rows = 2 * int64_t(order) * n;
    // 7. random directions
    const std::vector<double> directions = aux_directions(rng, rows, n);
    // 8. the support function along each
    const std::vector<double> offsets = aux_offsets(P, like, directions, rows, n);
    // 9. the halfspaces
    return {Tensor::like(like, directions, {rows, n}), Tensor::like(like, offsets, {rows})};
}

Set Polytope::reduce_impl(int order) const { return reduce(order, "rand"); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
