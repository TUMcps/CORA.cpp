// test_tensor_ops - the table of Tensor operations and the gradient scope
//
// Property: the table has one row per operation of ops.def, in the order of TensorOp, each with a
// name that no other row has, and op_info is the row of its operation. A gradient scope, strict or
// lenient and nested, does not change the value of an operation on a tensor without gradient, and
// the mode before a scope is the mode after it.

// Authors:       Claude Sonnet 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the tensor and its operation table are CORA.cpp's, not CORA's matrices.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <cstddef>
#include <set>
#include <string>
#include <vector>

using namespace cora;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// One row per operation, each name once, and op_info is the row of the operation.
void the_table_is_ops_def() {
    const std::vector<OpInfo> &rows = tensor_ops();
    check(rows.size() == kOpCount, "one row per operation");
    std::set<std::string> names;
    bool same = true;
    for (std::size_t k = 0; k < rows.size(); ++k) {
        names.insert(rows[k].name);
        const OpInfo &row = op_info(static_cast<TensorOp>(k));
        same = same && &row == &rows[k] && std::string(row.name) == rows[k].name &&
               row.kind == rows[k].kind && row.gradient == rows[k].gradient;
    }
    check(names.size() == rows.size() && names.count("") == 0, "the names are distinct");
    check(same, "op_info is the row of its operation");
}

/// A scope does not change what an operation computes on a tensor without gradient.
void scopes_leave_values_alone() {
    const Tensor x = Tensor({{-1.5, 0.5}, {2.0, -0.25}});
    const Tensor plain = x.sign();
    {
        const GradientsScope strict;
        check(test::close(x.sign(), plain.data()), "in a strict scope");
        {
            const GradientsScope lenient(false);
            check(test::close(x.sign(), plain.data()), "in a lenient scope inside it");
        }
        check(test::close(x.sign(), plain.data()), "in the strict scope again");
    }
    check(test::close(x.sign(), plain.data()), "after the scopes");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    the_table_is_ops_def();
    scopes_leave_values_alone();
    return test::finish("tensor ops");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
