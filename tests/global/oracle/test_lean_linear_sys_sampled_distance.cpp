// test_lean_linear_sys_sampled_distance - the matrices of a step against the exact ones
//
// LinearSys::linear_sys_dt takes A, B, c and E of the sampled system from its matrix exponential,
// and LinearSysDT::linear_sys takes the continuous system back from a matrix logarithm. CORALean
// proves how far such matrices lie from the exact ones (linearSys.sampledDistance:
// LinearSys.sampledDistanceFloat): the sampled matrices are within a distance of rounding size of
// e^{A dt} and of the integral of e^{As} [B c E]; and the exact ones of the returned system are
// within that distance of the given sampled ones. With every set of terms.

// Authors:       Claude Sonnet 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contDynamics/@linearSys/linearSysDT.m
// ORACLE: contDynamics/@linearSysDT/linearSys.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/global/linprog.h"
#include "cora/global/tensor/tensor.h"
#include "oracle_testing.h"
#include "sampled_oracle_testing.h"
#include "testing.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The terms of a system, B, c and E side by side; none without any.
std::optional<Tensor> aux_terms(const std::optional<Tensor> &B, const std::optional<Tensor> &c,
                                const std::optional<Tensor> &E) {
    std::vector<Tensor> columns;
    if (B) {
        columns.push_back(*B);
    }
    if (c) {
        columns.push_back(c->expand_dims(-1));
    }
    if (E) {
        columns.push_back(*E);
    }
    return columns.empty() ? std::nullopt : std::optional(Tensor::concat(columns, 1));
}

/// One system with the terms that are asked for, sampled and taken back.
void aux_case(oracle::Random &rnd, int64_t n, int64_t m, bool offset, int64_t r) {
    // 1. the system and its sampled one
    const Tensor A = rnd.matrix(n, n) * 0.5 - Tensor::eye(n);
    const double dt = 0.125;
    const std::optional<Tensor> B = m > 0 ? std::optional(rnd.matrix(n, m)) : std::nullopt;
    const std::optional<Tensor> c = offset ? std::optional(rnd.point(n)) : std::nullopt;
    const std::optional<Tensor> E = r > 0 ? std::optional(rnd.matrix(n, r)) : std::nullopt;
    const LinearSys sys(A, B, c, std::nullopt, std::nullopt, std::nullopt, E);
    const std::string name =
        "n = " + std::to_string(n) + ", m = " + std::to_string(m) + ", r = " + std::to_string(r);
    const LinearSysDT dsys = sys.linear_sys_dt(dt);
    const std::optional<Tensor> Md = aux_terms(dsys.B(), dsys.c(), dsys.E());
    const Tensor Sd = Md ? Tensor::concat({dsys.A(), *Md}, 1) : dsys.A();
    // 2. the sampled system is within rounding errors of the exact one
    oracle::check_sampled_distance(A, aux_terms(B, c, E), dt, Sd, "linear_sys_dt, " + name);
    // 3. the way back: the exact matrices of the returned system are those of the given one
    const LinearSys back = dsys.linear_sys();
    oracle::check_sampled_distance(back.A(), aux_terms(back.B(), back.c(), back.E()), dt, Sd,
                                   "linear_sys, " + name);
}

/// A triangular matrix whose entries range over seven decades.
void aux_triangular(oracle::Random &rnd) {
    const Tensor D = Tensor::from_data({1.0, 1e3, 1e4, 0, 1e-2, 1e3, 0, 0, 1.0}, {3, 3});
    const Tensor A = rnd.matrix(3, 3).multiply(D) - Tensor::eye(3);
    const double dt = 0.125;
    oracle::check_sampled_distance(A, std::nullopt, dt, LinearSys(A).linear_sys_dt(dt).A(),
                                   "linear_sys_dt, triangular");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    // while answers are checked
    {
        const cora::LinProgCheckScope on("on");
        // the scales of a triangular matrix with a large entry
        const LinearSys skew(Tensor::from_data({-1.0, 1e6, 0.0, -2.0}, {2, 2}));
        test::check(skew.linear_sys_dt(1.0).A().data()[1] > 2e5,
                    "linear_sys_dt: a large entry beside the diagonal is proven");
        // a result whose bound is too wide is refused: a fast rotation
        const LinearSys fast(Tensor::from_data({0.0, 1e7, -1e7, 0.0}, {2, 2}));
        test::check(test::throws([&] { (void)fast.linear_sys_dt(1.0); }),
                    "linear_sys_dt: refused without a proof of rounding size");
    }
    if (oracle::available()) {
        oracle::run("linearSys.sampledDistance", [](oracle::Random &rnd) {
            aux_triangular(rnd);
            for (const int64_t n : {1, 2, 4}) {
                aux_case(rnd, n, 0, false, 0);
                aux_case(rnd, n, 2, false, 0);
                aux_case(rnd, n, 1, true, 0);
                aux_case(rnd, n, 2, true, 3);
                aux_case(rnd, n, 0, true, 2);
            }
        });
    }
    return test::finish("test_lean_linear_sys_sampled_distance");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
