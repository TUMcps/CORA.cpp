// test_linear_sys_correction_matrix_batch - F, G and the remainder of a batch of systems
//
// A batch of state matrices (..., n, n) has no scaling and squaring on the host: its matrices come
// from the series, as CORA computes them. Each system of the batch is the one it would be alone, up
// to the rounding of the two ways to the series.

// Authors:       Claude Sonnet 5.5
// Written:       08-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA has no batches of systems.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/linear_sys/linear_sys.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <cstdint>
#include <string>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The batch of two systems: the oscillator and half of it.
Tensor batch_of_two() {
    const Tensor A({{-1.0, 0.5}, {-0.5, -1.0}});
    return Tensor::concat({A.expand_dims(0), (A * 0.5).expand_dims(0)}, 0);
}

/// Whether the system b of the batch interval is the interval of the system alone.
bool member_is(const Interval &batch, int64_t b, const Interval &alone) {
    return test::close(batch.sup().slice(0, b, b + 1).squeeze(0), alone.sup(), 1e-6) &&
           test::close(batch.inf().slice(0, b, b + 1).squeeze(0), alone.inf(), 1e-6);
}

/// The three matrices of a batch, and of each system alone.
void a_batch_is_its_systems(const std::string &b) {
    const Tensor A({{-1.0, 0.5}, {-0.5, -1.0}});
    const LinearSys batch(batch_of_two());
    const double dt = 0.1;
    const int terms = 6;
    // the correction matrix of the state
    const Interval F = batch.correction_matrix_state(dt, terms);
    check(F.inf().shape() == Shape({2, 2, 2}), b + ": F of a batch has a matrix per system");
    check(member_is(F, 0, LinearSys(A).correction_matrix_state(dt, terms)) &&
              member_is(F, 1, LinearSys(A * 0.5).correction_matrix_state(dt, terms)),
          b + ": F of each system");
    // the correction matrix of the input
    const Interval G = batch.correction_matrix_input(dt, terms);
    check(G.inf().shape() == Shape({2, 2, 2}), b + ": G of a batch has a matrix per system");
    check(member_is(G, 0, LinearSys(A).correction_matrix_input(dt, terms)) &&
              member_is(G, 1, LinearSys(A * 0.5).correction_matrix_input(dt, terms)),
          b + ": G of each system");
    // the remainder of the series of the exponential
    const Interval E = batch.expm_remainder(dt, terms);
    check(E.inf().shape() == Shape({2, 2, 2}),
          b + ": the remainder of a batch has an interval per system");
    check(member_is(E, 0, LinearSys(A).expm_remainder(dt, terms)) &&
              member_is(E, 1, LinearSys(A * 0.5).expm_remainder(dt, terms)),
          b + ": the remainder of each system");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { a_batch_is_its_systems(b); });
    return test::finish("linear_sys correction_matrix batch");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
