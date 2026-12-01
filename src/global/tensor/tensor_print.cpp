// tensor_print - the text of a Tensor: its shape, then its values row by row
//
// Syntax:
//           tensor_print(out, t);
//
// Inputs:
//           out - the stream
//           t - a Tensor
//
// Outputs:
//           out - the stream
//
// See also: tensor, operators

// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   23-November-2026
// Reviewed:      ---

// CORA.cpp only: the printing of operator<<

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "global/tensor/private/priv_text.h"

#include <ostream>

namespace cora {


// ===========================================  MAIN  =========================================== //

// The shape, then the values row by row.
std::ostream &tensor_print(std::ostream &out, const Tensor &t) {
    const Shape shape = t.shape();
    const std::vector<double> data = t.data();
    const int64_t cols = shape.empty() ? 1 : shape.back();
    out << "Tensor(shape " << priv_text(shape) << ")";
    for (std::size_t i = 0; i < data.size(); ++i) out << (i % cols == 0 ? "\n  " : " ") << data[i];
    return out << "\n";
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
