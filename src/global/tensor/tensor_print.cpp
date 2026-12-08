// tensor_print - the text of a tensor: its shape, then its values row by row
//
// The first line is "Tensor(shape (n0, n1, ...))". Then every entry follows in row-major order as a
// double (the default format of the stream), a new line with two spaces of indent starting at each
// row of the last axis; the text ends with a new line. A scalar (no axes) is one row.
//
// Syntax:
//           tensor_print(out, t);
//
// Inputs:
//           out - the output stream
//           t - a tensor (..., n, m) of any shape, on any backend; the values are read to the host
//
// Outputs:
//           out - the stream, after the text of t
//
// See also: operators

// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: the printing of operator<<

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "global/tensor/private/priv_text.h"

#include <cstddef>
#include <cstdint>
#include <ostream>
#include <vector>

namespace cora {


// ===========================================  MAIN  =========================================== //

// The shape, then the values row by row.
std::ostream &tensor_print(std::ostream &out, const Tensor &t) {
    // 1. the shape
    const Shape shape = t.shape();
    // 2. the entries
    const std::vector<double> data = t.data();
    // 3. the length of a row
    const int64_t cols = shape.empty() ? 1 : shape.back();
    // 4. the header
    out << "Tensor(shape " << priv_text(shape) << ")";
    // 5. the entries, row by row
    for (std::size_t i = 0; i < data.size(); ++i) {
        out << (i % cols == 0 ? "\n  " : " ") << data[i];
    }
    // 6. result
    return out << "\n";
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
