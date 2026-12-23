// test_lean_block_step - one step on one block of the state against CORALean, bit for bit
//
// priv_one_step (CORA's priv_reach_standard) assembles the solutions of a step: the time-varying
// input solution with the terms of the series kept apart and the remainder, the constant input's
// solution in closed form where that is accurate and as the series otherwise, its hull with the
// origin and the curvature, the homogeneous solution and the sums of the step. CORALean's
// blockStepFloat runs the same operations of its zonotope float layer in the same order. The
// matrix exponential e^{A dt} (the exponential of the tensor backends), the inverse of A, the
// powers of A with their weights dt^(i+1)/(i+1)! (libm's) and the remainder and correction
// matrices (the rows of their own) are inputs of both sides; every other operation is compared bit
// for bit at nearest, with all eight sets of the step, for an invertible, a singular and a nearly
// singular A and for an input set and a constant input that are the origin. Whether a set
// represents the origin is decided with the default tolerance of representsa in CORA.cpp and
// exactly in CORALean; the sets here are far from it, or exactly the origin.

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   23-December-2026
// Reviewed:      ---

// ORACLE: contDynamics/@linearSys/private/priv_reach_standard.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/oracle/standard_steps.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv_block.h"
#include "dynamics/linear_sys/private/priv_steps.h"
#include "dynamics/linear_sys/private/priv_taylor_lin_sys.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::oracle::check;
using test::oracle::Random;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// e^{A dt} on the current backend, taken on eigen (the lean backend has no matrix exponential).
Tensor aux_expm(const Tensor &A, double dt) {
    const std::vector<double> data = A.data();
    const Shape shape = A.shape();
    std::vector<double> e;
    {
        const BackendScope eigen("eigen");
        e = (Tensor::from_data(data, shape) * dt).expm().data();
    }
    return Tensor::from_data(e, shape);
}

/// The step of CORA.cpp and of the oracle for the system A, the sets X, U and u.
void aux_agree(const std::string &name, const Tensor &A, const Zonotope &X, const Zonotope &U,
               const Zonotope &u, double dt, int eta) {
    // 1. the system and its cache, with the exponential of eigen
    const LinearSys sys(A);
    TaylorLinSys taylor(A);
    const Tensor e_adt = aux_expm(A, dt);
    taylor.set_expm([&](double) { return e_adt; });
    // 2. the inputs of the oracle: the inverse, the terms, the remainder, the correction matrices
    const std::optional<Tensor> A_inv =
        taylor.closed_integral(dt) ? taylor.Ainv() : std::optional<Tensor>();
    std::vector<std::pair<Tensor, double>> terms;
    for (int i = 1; i <= eta; ++i) {
        terms.emplace_back(taylor.Apower(i), taylor.dtoverfac(dt, i + 1));
    }
    const Interval rem = sys.expm_remainder(dt, eta), F = sys.correction_matrix_state(dt, eta),
                   G = sys.correction_matrix_input(dt, eta);
    // 3. the step of CORA.cpp and the sets of the oracle
    const BlockStep mine = priv_one_step(sys, taylor, priv_one_block(A.size(-1)), X, U, u, dt, eta);
    const std::vector<lean::Zonotope> theirs =
        lean::block_step({X, U, u, dt, e_adt, A_inv, terms, rem, F, G});
    test::check(theirs.size() == 8, name + ": the eight sets");
    if (theirs.size() != 8) {
        return;
    }
    // 4. every set of the step
    const std::vector<const BlockSets *> sets{&mine.time_point,
                                              &mine.time_interval,
                                              &mine.homogeneous_time_point,
                                              &mine.homogeneous_time_interval,
                                              &mine.time_varying,
                                              &mine.constant,
                                              &mine.state_curvature,
                                              &mine.input_curvature};
    for (std::size_t i = 0; i < sets.size(); ++i) {
        check(name + " set " + std::to_string(i), sets[i]->front(), theirs[i]);
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    test::oracle::run("linearSys.blockStep", [](Random &rnd) {
        for (const int64_t n : {2, 3, 4}) {
            const std::string size = ", n=" + std::to_string(n);
            const Zonotope X = rnd.zonotope(n, 4), U = rnd.zonotope(n, 3);
            const Zonotope u(rnd.point(n), Tensor::zeros({0, n}));
            // an invertible A: the closed form of the constant input
            const Tensor A = rnd.matrix(n, n) * 0.5;
            aux_agree("invertible" + size, A, X, U, u, 0.05, 4);
            // a singular A (a zero column): the series of the constant input
            std::vector<double> d = A.data();
            for (int64_t i = 0; i < n; ++i) {
                d[std::size_t(i * n + n - 1)] = 0.0;
            }
            const Tensor singular = Tensor::from_data(d, {n, n});
            aux_agree("singular" + size, singular, X, U, u, 0.1, 3);
            // a nearly singular A (that column times 1e-14): an inverse that is not used
            for (int64_t i = 0; i < n; ++i) {
                const auto k = std::size_t(i * n + n - 1);
                d[k] = 1e-14 * A.data()[k];
            }
            const Tensor nearly = Tensor::from_data(d, {n, n});
            TaylorLinSys taylor(nearly);
            taylor.insert_e_adt(0.1, aux_expm(nearly, 0.1));
            test::check(taylor.Ainv().has_value() && !taylor.closed_integral(0.1).has_value(),
                        "nearly singular" + size + ": the inverse is not used");
            aux_agree("nearly singular" + size, nearly, X, U, u, 0.1, 3);
            // an input set and a constant input that are the origin
            const Zonotope origin = Zonotope::origin(n);
            aux_agree("origin" + size, A, X, origin, origin, 0.05, 4);
        }
    });
    return test::finish("lean block step");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
