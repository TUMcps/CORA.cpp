// test_lean_nn_line_jacobians - the derivatives of the activations' lines against CORALean
//
// Bit for bit on lean against nnLayer.lineJacobian: the square's line, the sigmoid's and tanh's by
// Singh and by the secant ("bounds"), over intervals of every width, on one side of zero and
// across it, and symmetric ones. CORALean's brackets hold the real derivatives (the theorems
// ..LineJacobianFloat_outer, ..LineJacobian_isDerivativeOf); at nearest both ends are one number.
// Another backend compares up to rounding on intervals that are wide enough for it.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: tests the derivatives of verify's lines (CORA has no reverse pass of these)
// ORACLE: coracpp/neuralNetwork/zono_line_jacobians

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "nn/neural_network/private/priv_zono_batch.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cmath>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::nn;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The intervals -----------------------------------------------------------------------------------

/// Intervals with l < u: centers up to 8, widths from `least` to 16, symmetric ones, one that ends
/// at zero and one that starts there.
std::pair<Tensor, Tensor> aux_boxes(oracle::Random &rnd, int64_t n, double least) {
    std::vector<double> l, u;
    for (int64_t i = 0; i < n; ++i) {
        const double a = rnd.uniform(-8.0, 8.0);
        l.push_back(a);
        u.push_back(a + std::pow(10.0, rnd.uniform(std::log10(least), 1.2)));
    }
    l.insert(l.end(), {-1.5, -0.25, -2.0, 0.0});
    u.insert(u.end(), {1.5, 0.25, 0.0, 3.0});
    const auto m = int64_t(l.size());
    return {Tensor::from_data(l, {m, 1}), Tensor::from_data(u, {m, 1})};
}


// The comparison ----------------------------------------------------------------------------------

/// The six derivatives of the line of `kind` against the brackets of the oracle, points at nearest.
void aux_kind(const std::string &kind, Activation a, const std::string &method, const Tensor &l,
              const Tensor &u) {
    const lean::Reply reply =
        kind == "square"
            ? lean::ask("nnLayer.lineJacobian",
                        {{"kind", kind}, {"l", lean::Tensor(l)}, {"u", lean::Tensor(u)}})
            : lean::ask("nnLayer.lineJacobian", {{"kind", kind},
                                                 {"method", method},
                                                 {"l", lean::Tensor(l)},
                                                 {"u", lean::Tensor(u)},
                                                 {"k", 60}});
    const LineJacobian J = priv_other_jacobian(a, l, u, method);

    const std::vector<std::pair<std::string, Tensor>> parts = {
        {"slope_l", J.m_l},  {"slope_u", J.m_u}, {"offset_l", J.o_l},
        {"offset_u", J.o_u}, {"error_l", J.r_l}, {"error_u", J.r_u}};
    for (const auto &[name, value] : parts) {
        // + 0.0: the wire prints -0 as 0
        const auto [lo, hi] = reply.get<lean::Interval>(name.c_str()).gather();
        const std::string what = kind + " " + method + ", " + name;
        oracle::check(what + ": the bracket is a point", lo + 0.0, hi + 0.0);
        oracle::check(what, value + 0.0, lo + 0.0);
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("nnLayer.lineJacobian")) {
        return 0;
    }
    oracle::run("nnLayer.lineJacobian", [&](oracle::Random &rnd) {
        // the difference quotients of a narrow interval have no digits left on another backend
        const double least = oracle::pass() == "lean" ? 1e-12 : 1e-1;
        for (const int64_t n : {1, 6, 60}) {
            const auto [l, u] = aux_boxes(rnd, n, least);
            aux_kind("square", Activation::square, "bounds", l, u);
            for (const std::string method : {"bounds", "singh"}) {
                aux_kind("sigmoid", Activation::sigmoid, method, l, u);
                aux_kind("tanh", Activation::tanh, method, l, u);
            }
        }
    });
    return test::finish("the derivatives of the activations' lines against CORALean");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
