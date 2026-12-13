// test_tensor_errors - the host backends refuse what a tensor cannot do, and convert to Eigen
//
// Each case is a call that no operation of the library makes on purpose: a reshape to another
// number of entries, an index outside the axis, a matrix that is not positive definite.

// Authors:       Claude Sonnet 5.5
// Written:       08-December-2026
// Last update:   13-December-2026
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

/// The operations refuse shapes, axes and arguments they cannot take; each message names the
/// operation the user called.
void operations_refuse() {
    const BackendScope scope("eigen");
    const Tensor A({{1.0, 2.0}, {3.0, 4.0}}), W({{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}});
    const Tensor v = test::vec({1.0, 2.0, 3.0}), two = test::vec({1.0, 2.0});
    const Tensor x = Tensor::ones({1, 1, 2, 2}), k = Tensor::ones({1, 1, 3, 3});
    const Error::Id size = Error::dimension_mismatch, value = Error::wrong_value;
    test::refuses_all({
        {"a reshape to nine axes", [&] { A.reshape(Shape{1, 1, 1, 1, 1, 1, 1, 1, 4}); },
         Error::not_supported, "Shape"},
        {"a convolution without a pixel", [&] { x.conv2d(k); }, size, "Tensor.conv2d"},
        {"a channel count that does not fit", [&] { x.conv2d(Tensor::ones({1, 2, 1, 1})); }, size,
         "Tensor.conv2d"},
        {"a transposed convolution of another size", [&] { x.conv_transpose2d(k, {5, 5}); }, size,
         "Tensor.conv_transpose2d"},
        // an undefined bound, and the cases below it
        {"an undefined bound", [&] { Tensor::interval_matmul(Tensor(), A, A); }, value,
         "Tensor.interval_matmul"},
        {"bounds as vectors", [&] { Tensor::interval_matmul(two, two, A); }, size,
         "Tensor.interval_matmul"},
        {"bounds of two shapes", [&] { Tensor::interval_matmul(A, W, A); }, size,
         "Tensor.interval_matmul"},
        {"inner sizes of I M", [&] { Tensor::interval_matmul(W, W, W); }, size,
         "Tensor.interval_matmul"},
        {"inner sizes of M I", [&] { Tensor::matmul_interval(W, A, A); }, size,
         "Tensor.matmul_interval"},
        {"generators of two sizes",
         [&] { Tensor::zonotope_linear_combination(two, A, two, Tensor::ones({1, 2})); }, size,
         "Tensor.zonotope_linear_combination"},
        // batches 2 and 3, and the cases below it
        {"batches 2 and 3",
         [&] {
             Tensor::zonotope_linear_combination(Tensor::zeros({2, 2}), Tensor::ones({3, 1, 2}),
                                                 two, Tensor::ones({1, 2}));
         },
         size, "Tensor.zonotope_linear_combination"},
        {"keep 5 of 2", [&] { A.girard_split(5); }, value, "Tensor.girard_split"},
        {"abs_sum of a scalar", [] { Tensor::from_data({1.0}, Shape{}).abs_sum(); }, size,
         "Tensor.abs_sum"},
        {"abs_sum_rows of a vector", [&] { v.abs_sum_rows(); }, size, "Tensor.abs_sum_rows"},
        {"item of three entries", [&] { v.item(); }, value, "Tensor.item"},
        {"matrix_rank of a batch", [] { Tensor::ones({2, 2, 2}).matrix_rank(); }, value,
         "Tensor.matrix_rank"},
        // an axis named twice, and the cases below it
        {"an axis named twice", [&] { A.permute_dims({0, 0}); }, value, "Tensor.permute_dims"},
        {"an axis left out", [&] { A.permute_dims({0}); }, value, "Tensor.permute_dims"},
        {"a negative start", [&] { v.slice(0, -1, 2); }, value, "Tensor.slice"},
        {"squeeze of an axis of 2", [&] { A.squeeze(0); }, value, "Tensor.squeeze"},
        {"indices as a matrix", [&] { v.take(A, 0); }, value, "Tensor.take"},
        {"indices of another rank", [&] { A.take_along_axis(Tensor({0.0}), 0); }, value,
         "Tensor.take_along_axis"},
        {"data that does not fill", [] { Tensor::from_data({1.0, 2.0, 3.0}, {2, 2}); }, value,
         "Tensor.from_data"},
        {"stack of none", [] { Tensor::stack({}); }, value, "Tensor.stack"},
        {"stack of two shapes", [&] { Tensor::stack({v, two}); }, size, "Tensor.stack"},
        {"block_diag of none", [] { Tensor::block_diag({}); }, value, "Tensor.block_diag"},
        // one repetition for two axes, and the cases below it
        {"one repetition for two axes", [&] { A.tile({2}); }, value, "Tensor.tile"},
        {"a tile of five axes", [] { Tensor::ones({1, 1, 1, 1, 1}).tile({1, 1, 1, 1, 1}); },
         Error::not_supported, "Tensor.tile"},
        {"top 5 of 3", [&] { v.topk(5); }, value, "Tensor.topk"},
        {"an eigen tensor on a GPU", [] { Tensor::from_data({1.0}, {1}, "cuda"); }, value,
         "Tensor.from_data"},
        {"an eigen tensor to a GPU", [&] { v.to("cuda"); }, value, "Tensor.to"},
    });
    const BackendScope lean("lean");
    test::refuses_all({
        {"a lean tensor in float32", [] { Tensor::from_data({1.0}, {1}, "", DType::float32); },
         Error::not_supported, "Tensor.from_data"},
        // a lean tensor on a GPU, and the cases below it
        {"a lean tensor on a GPU", [] { Tensor::from_data({1.0}, {1}, "cuda"); }, value,
         "Tensor.from_data"},
    });
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    for (const std::string b : {"eigen", "lean"}) {
        const BackendScope scope(b);
        refused_operations(b);
    }
    eigen_bridge_and_host_memory();
    operations_refuse();
    return test::finish("tensor errors");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
