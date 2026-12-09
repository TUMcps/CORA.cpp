// test_tensor_errors - the host backends refuse what a tensor cannot do, and convert to Eigen
//
// Each case is a call that no operation of the library makes on purpose: a reshape to another
// number of entries, an index outside the axis, a matrix that is not positive definite.

// Authors:       Claude Sonnet 5.5
// Written:       08-December-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA computes with MATLAB's matrices; the tensor and its backends are CORA.cpp's.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/backend/eigen.h"
#include "cora/global/backend/host.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <Eigen/Dense>

#include <memory>
#include <string>
#include <vector>

using namespace cora;
using test::check;
using test::raises;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// What the shapes, the axes and the indices of an operation must satisfy.
void refused_operations(const std::string &b) {
    const Tensor A({{1.0, 2.0}, {3.0, 4.0}});
    const Tensor v = test::vec({1.0, 2.0, 3.0});
    check(raises([&] { (void)A.reshape({3}); }, Error::dimension_mismatch), b + ": reshape");
    check(raises([&] { (void)v.broadcast_to({2}); }, Error::dimension_mismatch),
          b + ": broadcast_to");
    check(raises([&] { (void)A.take({0, 2}, 0); }, Error::wrong_value), b + ": take");
    check(raises([&] { (void)A.max(2); }, Error::wrong_value), b + ": an axis the tensor lacks");
    check(raises([&] { (void)Tensor::zeros({0, 2}).max(0); }, Error::empty_set),
          b + ": the maximum of an empty axis");
    check(raises([&] { (void)A.matmul(v); }, Error::dimension_mismatch), b + ": matmul");
    check(raises([&] { (void)A.solve(v); }, Error::dimension_mismatch), b + ": solve");
    check(raises([&] { (void)Tensor({{1.0, 2.0}, {2.0, 1.0}}).cholesky(); }, Error::wrong_value),
          b + ": cholesky of an indefinite matrix");
    check(raises([&] { (void)v.solve(v); }, Error::dimension_mismatch), b + ": solve of a vector");
    check(raises([&] { (void)v.tril(); }, Error::dimension_mismatch), b + ": tril of a vector");
    check(raises([&] { (void)v.triu(1); }, Error::dimension_mismatch), b + ": triu of a vector");
    check(A.tril().shape() == Shape({2, 2}) && A.triu().shape() == Shape({2, 2}),
          b + ": tril and triu of a matrix");
}

/// The Eigen matrix of a tensor and back, and the memory of a host tensor.
void eigen_bridge_and_host_memory() {
    const BackendScope scope("eigen");
    Eigen::MatrixXd m(2, 3);
    m << 1, 2, 3, 4, 5, 6;
    const Tensor t = from_eigen(m);
    check(is_eigen(t) && t.shape() == Shape({2, 3}), "from_eigen: an Eigen tensor of the shape");
    check(to_eigen(t) == m, "to_eigen: the same matrix");
    check(raises([&] { (void)to_eigen(test::vec({1.0, 2.0})); }, Error::wrong_value),
          "to_eigen: a vector");
    // a view of the memory of a host tensor, and a tensor borrowed from memory
    const HostView view = host_view(t);
    check(view.dtype == DType::float64 && view.shape == Shape({2, 3}),
          "host_view: dtype and shape");
    const auto owner = std::make_shared<std::vector<float>>(std::vector<float>{1.0f, 2.0f});
    const Tensor single = host_borrow(owner->data(), DType::float32, {2}, owner, backend_id::eigen);
    check(host_view(single).dtype == DType::float32, "host_borrow: single precision");
    check(
        raises(
            [&] { (void)host_borrow(owner->data(), DType::float32, {2}, owner, backend_id::lean); },
            Error::not_supported),
        "host_borrow: the lean backend is float64 only");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    for (const std::string b : {"eigen", "lean"}) {
        const BackendScope scope(b);
        refused_operations(b);
    }
    eigen_bridge_and_host_memory();
    return test::finish("tensor errors");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
