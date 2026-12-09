// display - the text that describes an interval
//
// An interval gives its dimension and one line [inf, sup] per coordinate. An interval matrix, and a
// batch of intervals, give the matrices infimum and supremum. An empty interval gives its dimension
// and no bounds.
//
// Syntax:
//           text = I.display();
//           std::cout << I;
//
// Inputs:
//           I - an interval: an interval (batch..., n) or an interval matrix (batch..., r, c)
//
// Outputs:
//           text - the description: "interval", the dimension, and the bounds; "intervalMatrix" and
//             the two matrices for an interval matrix
//
// See also: Zonotope::display, src/global/format.h

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/display.m
// CORA: matrixSet/@intervalMatrix/display.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/global/tensor/tensor.h"
#include "global/format.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The bounds of an interval as the lines [inf, sup] per coordinate.
std::string aux_bound_lines(const Tensor &inf, const Tensor &sup) {
    const std::vector<double> lo = inf.data(), hi = sup.data();
    std::string text = "- bounds:\n";
    for (std::size_t i = 0; i < lo.size(); ++i) {
        text += "    [" + format_number(lo[i]) + ", " + format_number(hi[i]) + "]\n";
    }
    return text;
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::string Interval::display_impl() const {
    // 1. shape
    const std::vector<int64_t> shape = inf_.shape();
    // 2. an interval matrix shows both bound matrices
    if (elem_rank_ == 2 && shape.size() == 2) {
        return "intervalMatrix\n- dimension: " + std::to_string(shape[0]) + "  " +
               std::to_string(shape[1]) + "\n- infimum:\n" + format_matrix(inf_, "    ") +
               "- supremum:\n" + format_matrix(sup_, "    ");
    }
    // 3. the header
    const std::string text = "interval\n- dimension: " + std::to_string(dim()) + "\n";
    // 4. empty
    if (is_empty()) {
        return text + "- bounds:\n"; // no bounds to list
    }
    // 5. a batch lists both bound tensors
    if (shape.size() != 1) {
        return text + "- infimum:\n" + format_matrix(inf_, "    ") + "- supremum:\n" +
               format_matrix(sup_, "    ");
    }
    // 6. an interval lists its bounds as [inf, sup] per dimension
    return text + aux_bound_lines(inf_, sup_);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
