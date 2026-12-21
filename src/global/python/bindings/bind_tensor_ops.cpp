// bind_tensor_ops - one call of any Tensor operation by name, for testing a backend from Python
//
// _tensor_op("matmul", [A, B], []) runs Tensor::matmul on the arrays of the current backend and
// returns its results as a list of arrays. Every row of ops.def has an entry; the arrays are the
// operands in the order of the C++ signature, the numbers its other arguments (an axis, a shape,
// flags as 0 or 1). A backend written in Python is tested with it against lean, operation by
// operation (tests/python/test_python_backend.py); the C++ tests of the tensor do the same for the
// backends of C++ (test_tensor_equivalence.cpp).
//
// See also: bindings/bind_backend.cpp, cora.tensor.tensor_ops

// Authors:       Claude Sonnet 5.5
// Written:       08-December-2026
// Last update:   09-December-2026
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "global/python/bindings/bindings.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::python;

// NOLINTBEGIN(backend,clones): the arrays of any backend are converted to Tensor; rows repeat

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Operands = std::vector<Tensor>;
using Numbers = std::vector<double>;
using Results = std::vector<Tensor>;
using Operation = std::function<Results(const Operands &, const Numbers &)>;
using Binary = Tensor::Binary;

/// The numbers n[from], n[from + 1], ... as the sizes of a shape.
std::vector<int64_t> aux_ints(const Numbers &n, std::size_t from = 0) {
    std::vector<int64_t> sizes;
    for (std::size_t k = from; k < n.size(); ++k) {
        sizes.push_back(static_cast<int64_t>(n[k]));
    }
    return sizes;
}

/// The numbers n[from], ... as axes.
std::vector<int> aux_axes(const Numbers &n) {
    std::vector<int> axes;
    for (const double x : n) {
        axes.push_back(static_cast<int>(x));
    }
    return axes;
}

/// A number as a tensor like x.
Tensor aux_number(const Tensor &x, double v) { return Tensor::like(x, {v}, Shape{}); }

/// The convolution of n[from..from+8]: strides, dilations, pads, groups.
Tensor::ConvSpec aux_spec(const Numbers &n, std::size_t from) {
    Tensor::ConvSpec spec;
    spec.stride = {int64_t(n[from]), int64_t(n[from + 1])};
    spec.dilation = {int64_t(n[from + 2]), int64_t(n[from + 3])};
    spec.pads = {int64_t(n[from + 4]), int64_t(n[from + 5]), int64_t(n[from + 6]),
                 int64_t(n[from + 7])};
    spec.groups = int64_t(n[from + 8]);
    return spec;
}

/// The table of operations, by the names of ops.def.
std::map<std::string, Operation> aux_table() {
    std::map<std::string, Operation> t;
    using O = const Operands &;
    using N = const Numbers &;
    // construction
    t["like"] = [](O x, N n) { return Results{Tensor::like(x[0], n, Shape{int64_t(n.size())})}; };
    t["full"] = [](O x, N n) {
        return Results{x[0].full_like(Shape{int64_t(n[0]), int64_t(n[1])}, n[2])};
    };
    t["arange"] = [](O x, N n) { return Results{x[0].arange_like(int64_t(n[0]))}; };
    t["eye"] = [](O x, N n) { return Results{x[0].eye_like(int64_t(n[0]))}; };
    t["to"] = [](O x, N) { return Results{x[0].to("cpu"), x[0].to(DType::float64)}; };
    t["data"] = [](O x, N) { return Results{Tensor::like(x[0], x[0].data(), x[0].shape())}; };
    // elementwise with a second operand, and with a number on either side if one is given
#define CORA_BINARY(name)                                                                          \
    t[#name] = [](O x, N n) {                                                                      \
        Results r{x[0].name(x[1])};                                                                \
        if (!n.empty()) {                                                                          \
            r.push_back(x[0].scalar_op(Binary::name, n[0]));                                       \
            r.push_back(x[0].scalar_op(Binary::name, n[0], true));                                 \
        }                                                                                          \
        return r;                                                                                  \
    }
    CORA_BINARY(add);
    CORA_BINARY(subtract);
    CORA_BINARY(multiply);
    CORA_BINARY(divide);
    CORA_BINARY(pow);
    CORA_BINARY(maximum);
    CORA_BINARY(minimum);
    CORA_BINARY(remainder);
    CORA_BINARY(atan2);
    CORA_BINARY(equal);
    CORA_BINARY(not_equal);
    CORA_BINARY(less);
    CORA_BINARY(less_equal);
    CORA_BINARY(greater);
    CORA_BINARY(greater_equal);
#undef CORA_BINARY
    // elementwise functions of one operand
#define CORA_UNARY(name) t[#name] = [](O x, N) { return Results{x[0].name()}; }
    CORA_UNARY(negative);
    CORA_UNARY(abs);
    CORA_UNARY(sign);
    CORA_UNARY(floor);
    CORA_UNARY(ceil);
    CORA_UNARY(round);
    // roots, exponentials and logarithms
    CORA_UNARY(sqrt);
    CORA_UNARY(exp);
    CORA_UNARY(log);
    // trigonometric functions
    CORA_UNARY(sin);
    CORA_UNARY(cos);
    CORA_UNARY(tan);
    CORA_UNARY(asin);
    CORA_UNARY(acos);
    CORA_UNARY(atan);
    // hyperbolic functions
    CORA_UNARY(sinh);
    CORA_UNARY(cosh);
    CORA_UNARY(tanh);
    CORA_UNARY(asinh);
    CORA_UNARY(acosh);
    CORA_UNARY(atanh);
    // masks
    CORA_UNARY(isnan);
    CORA_UNARY(isinf);
    CORA_UNARY(isfinite);
    CORA_UNARY(square);
    CORA_UNARY(sigmoid);
#undef CORA_UNARY
    t["clip"] = [](O x, N n) { return Results{x[0].clip(n[0], n[1])}; };
    t["where"] = [](O x, N) { return Results{Tensor::where(x[0], x[1], x[2])}; };
    // reductions along the axis n[0], with the flag n[1] for keepdims
#define CORA_REDUCE(name)                                                                          \
    t[#name] = [](O x, N n) { return Results{x[0].name(int(n[0]), n.size() > 1 && n[1] != 0)}; }
    CORA_REDUCE(sum);
    CORA_REDUCE(prod);
    CORA_REDUCE(max);
    CORA_REDUCE(min);
    CORA_REDUCE(argmax);
    CORA_REDUCE(argmin);
    CORA_REDUCE(mean);
    CORA_REDUCE(any);
    CORA_REDUCE(all);
    CORA_REDUCE(count_nonzero);
#undef CORA_REDUCE
    t["cumsum"] = [](O x, N n) { return Results{x[0].cumsum(int(n[0]))}; };
    t["softmax"] = [](O x, N n) { return Results{x[0].softmax(int(n[0]))}; };
    // shape and selection
    t["reshape"] = [](O x, N n) { return Results{x[0].reshape(Shape(aux_ints(n)))}; };
    t["permute_dims"] = [](O x, N n) { return Results{x[0].permute_dims(aux_axes(n))}; };
    t["broadcast_to"] = [](O x, N n) { return Results{x[0].broadcast_to(Shape(aux_ints(n)))}; };
    t["slice"] = [](O x, N n) {
        return Results{x[0].slice(int(n[0]), int64_t(n[1]), int64_t(n[2]), int64_t(n[3]))};
    };
    t["take"] = [](O x, N n) { return Results{x[0].take(x[1], int(n[0]))}; };
    t["take_along_axis"] = [](O x, N n) { return Results{x[0].take_along_axis(x[1], int(n[0]))}; };
    t["concat"] = [](O x, N n) { return Results{Tensor::concat(x, int(n[0]))}; };
    t["stack"] = [](O x, N n) { return Results{Tensor::stack(x, int(n[0]))}; };
    t["matrix_transpose"] = [](O x, N) { return Results{x[0].matrix_transpose()}; };
    t["expand_dims"] = [](O x, N n) { return Results{x[0].expand_dims(int(n[0]))}; };
    t["squeeze"] = [](O x, N n) { return Results{x[0].squeeze(int(n[0]))}; };
    t["flip"] = [](O x, N n) { return Results{x[0].flip(int(n[0]))}; };
    t["tile"] = [](O x, N n) { return Results{x[0].tile(aux_ints(n))}; };
    t["diag"] = [](O x, N) { return Results{x[0].diag()}; };
    t["diagonal"] = [](O x, N) { return Results{x[0].diagonal()}; };
    // triangles and blocks
    t["tril"] = [](O x, N n) { return Results{x[0].tril(int64_t(n[0]))}; };
    t["triu"] = [](O x, N n) { return Results{x[0].triu(int64_t(n[0]))}; };
    t["block_diag"] = [](O x, N) { return Results{Tensor::block_diag(x)}; };
    // sorting
    t["argsort"] = [](O x, N n) { return Results{x[0].argsort(int(n[0]), n[1] != 0)}; };
    t["sort"] = [](O x, N n) { return Results{x[0].sort(int(n[0]), n[1] != 0)}; };
    t["topk"] = [](O x, N n) {
        const auto [v, i] = x[0].topk(int64_t(n[0]), int(n[1]), n[2] != 0);
        return Results{v, i};
    };
    t["nonzero"] = [](O x, N) {
        const std::vector<int64_t> idx = x[0].nonzero();
        Numbers values;
        values.reserve(idx.size());
        for (const int64_t k : idx) {
            values.push_back(double(k));
        }
        return Results{Tensor::like(x[0], values, Shape{int64_t(values.size())})};
    };
    // linear algebra
    t["matmul"] = [](O x, N) { return Results{x[0].matmul(x[1])}; };
    t["solve"] = [](O x, N) { return Results{x[0].solve(x[1])}; };
    t["inv"] = [](O x, N) { return Results{x[0].inv()}; };
    t["lstsq"] = [](O x, N) { return Results{x[0].lstsq(x[1])}; };
    t["pinv"] = [](O x, N) { return Results{x[0].pinv()}; };
    t["matrix_rank"] = [](O x, N n) {
        return Results{aux_number(x[0], double(x[0].matrix_rank(n.empty() ? -1.0 : n[0])))};
    };
    t["cholesky"] = [](O x, N) { return Results{x[0].cholesky()}; };
    // factorizations
    t["qr"] = [](O x, N) {
        const auto [q, r] = x[0].qr();
        return Results{q, r};
    };
    t["svd"] = [](O x, N) {
        const auto [u, s, v] = x[0].svd();
        return Results{u, s, v};
    };
    t["eigh"] = [](O x, N) {
        const auto [w, v] = x[0].eigh();
        return Results{w, v};
    };
    // matrix functions
    t["trace"] = [](O x, N) { return Results{x[0].trace()}; };
    t["kron"] = [](O x, N) { return Results{x[0].kron(x[1])}; };
    t["expm"] = [](O x, N) { return Results{x[0].expm()}; };
    t["conv2d"] = [](O x, N n) { return Results{x[0].conv2d(x[1], aux_spec(n, 0))}; };
    t["conv_transpose2d"] = [](O x, N n) {
        return Results{
            x[0].conv_transpose2d(x[1], {int64_t(n[9]), int64_t(n[10])}, aux_spec(n, 0))};
    };
    t["matrix_norm"] = [](O x, N n) {
        return Results{x[0].matrix_norm(static_cast<Tensor::Norm>(int(n[0])))};
    };
    t["vector_norm"] = [](O x, N n) {
        return Results{
            x[0].vector_norm(static_cast<Tensor::Norm>(int(n[0])), int(n[1]), n[2] != 0)};
    };
    // the fused primitives of the zonotope
    t["zonotope_linear_map"] = [](O x, N) {
        const auto [c, G] = Tensor::zonotope_linear_map(x[0], x[1], x[2]);
        return Results{c, G};
    };
    t["zonotope_interval_map"] = [](O x, N) {
        const auto [c, G] = Tensor::zonotope_interval_map(x[0], x[1], x[2], x[3]);
        return Results{c, G};
    };
    // sums of zonotopes
    t["zonotope_linear_combination"] = [](O x, N) {
        const auto [c, G] = Tensor::zonotope_linear_combination(x[0], x[1], x[2], x[3]);
        return Results{c, G};
    };
    t["interval_matmul"] = [](O x, N) {
        const auto [a, b] = Tensor::interval_matmul(x[0], x[1], x[2]);
        return Results{a, b};
    };
    t["matmul_interval"] = [](O x, N) {
        const auto [a, b] = Tensor::matmul_interval(x[0], x[1], x[2]);
        return Results{a, b};
    };
    // generator reduction
    t["girard_split"] = [](O x, N n) {
        const auto [kept, rest] = x[0].girard_split(int64_t(n[0]));
        return Results{kept, rest};
    };
    t["abs_sum"] = [](O x, N) { return Results{x[0].abs_sum()}; };
    t["abs_sum_rows"] = [](O x, N) { return Results{x[0].abs_sum_rows()}; };
    return t;
}

/// The Python function `_tensor_op`.
auto aux_tensor_op(const std::string &name, const std::vector<py::object> &arrays,
                   const std::vector<double> &numbers) {
    static const std::map<std::string, Operation> table = aux_table();
    const auto found = table.find(name);
    if (found == table.end()) {
        CORA_FAIL(Error::wrong_value, "no operation '" + name + "'");
    }
    Operands operands;
    for (const py::object &a : arrays) {
        operands.push_back(tensor_of(a, "operand"));
    }
    py::list out;
    for (const Tensor &r : found->second(operands, numbers)) {
        out.append(values(r));
    }
    return out;
}

} // namespace


// ===========================================  MAIN  =========================================== //

void bind_tensor_ops(py::module_ &m) {
    // Tensor operations ---------------------------------------------------------------------------

    m.def("_tensor_op", &aux_tensor_op, py::arg("name"), py::arg("arrays"),
          py::arg("numbers") = std::vector<double>{},
          "Runs the Tensor operation `name` of ops.def on the arrays of the current backend and "
          "returns its results as a list of arrays (for testing a backend)");
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
