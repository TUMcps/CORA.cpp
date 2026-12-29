// test_lean_linear_sys_sampled - the sampled system of a linear system against CORALean
//
// LinearSys::linear_sys_dt reads the discrete-time terms off the first rows of the exponential of
// [A B c E; 0 0] dt. The test computes those rows with the same backend call and compares
// CORA.cpp's A, B, c and E with the oracle's split of them (linearSys.splitStateMatrix:
// LinearSys.splitStateMatrix), bit for bit at nearest; with every set of terms.

// Authors:       Claude Sonnet 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contDynamics/@linearSys/linearSysDT.m [reals]

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/global/json.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/tensor/tensor.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether the columns [first, first + count) of the reply's matrix are the numbers of mine, row by
/// row.
bool aux_columns(const cora::Json &matrix, int64_t first, int64_t count, const Tensor &mine) {
    const int64_t rows = matrix.at("rows").integer(), cols = matrix.at("cols").integer();
    const std::vector<double> data = mine.data();
    bool same = int64_t(data.size()) == rows * count && first + count <= cols;
    for (int64_t i = 0; same && i < rows; ++i) {
        for (int64_t j = 0; same && j < count; ++j) {
            same = matrix.at("data")[std::size_t(i * cols + first + j)].text ==
                   cora::lean::Tensor::encode(data[std::size_t(i * count + j)]);
        }
    }
    return same;
}

/// One system with the terms that are asked for.
void aux_case(oracle::Random &rnd, int64_t n, int64_t m, bool offset, int64_t r) {
    // 1. the system
    const Tensor A = rnd.matrix(n, n) * 0.5 - Tensor::eye(n);
    const double dt = 0.125;
    std::optional<Tensor> B, c, E;
    std::vector<Tensor> columns{A};
    if (m > 0) {
        B = rnd.matrix(n, m);
        columns.push_back(*B);
    }
    if (offset) {
        c = rnd.point(n);
        columns.push_back(c->expand_dims(-1));
    }
    if (r > 0) {
        E = rnd.matrix(n, r);
        columns.push_back(*E);
    }
    const LinearSys sys(A, B, c, std::nullopt, std::nullopt, std::nullopt, E);
    // 2. the first rows of the exponential, by the same call
    const Tensor top = Tensor::concat(columns, 1);
    const int64_t size = top.shape()[1];
    const Tensor S = size == n
                         ? (top * dt).expm()
                         : (Tensor::concat({top, top.zeros_like(Shape{size - n, size})}, 0) * dt)
                               .expm()
                               .slice(0, 0, n);
    // 3. CORA.cpp's sampled system and the oracle's split
    const LinearSysDT dsys = sys.linear_sys_dt(dt);
    const lean::Reply reply = lean::ask("linearSys.splitStateMatrix", {{"S", lean::Tensor(S)}});
    const std::string name =
        "n = " + std::to_string(n) + ", m = " + std::to_string(m) + ", r = " + std::to_string(r);
    test::check(aux_columns(reply.get<cora::Json>("A"), 0, n, dsys.A()), "A, " + name);
    const cora::Json M = reply.get<cora::Json>("M");
    int64_t at = 0;
    if (m > 0) {
        test::check(dsys.B().has_value() && aux_columns(M, at, m, *dsys.B()), "B, " + name);
        at += m;
    }
    if (offset) {
        test::check(dsys.c().has_value() && aux_columns(M, at, 1, dsys.c()->expand_dims(-1)),
                    "c, " + name);
        at += 1;
    }
    if (r > 0) {
        test::check(dsys.E().has_value() && aux_columns(M, at, r, *dsys.E()), "E, " + name);
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (oracle::available()) {
        oracle::run("linearSys.splitStateMatrix", [](oracle::Random &rnd) {
            for (const int64_t n : {1, 2, 4}) {
                aux_case(rnd, n, 0, false, 0);
                aux_case(rnd, n, 2, false, 0);
                aux_case(rnd, n, 1, true, 0);
                aux_case(rnd, n, 2, true, 3);
                aux_case(rnd, n, 0, true, 2);
            }
        });
    }
    return test::finish("test_lean_linear_sys_sampled");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
