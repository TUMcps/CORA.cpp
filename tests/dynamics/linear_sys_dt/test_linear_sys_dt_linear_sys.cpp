// test_linear_sys_dt_linear_sys - linearSysDT linear_sys: the continuous-time system it samples
//
// CORA's test_linearSysDT_linearSys: sampling the result again gives the system back. Random
// continuous-time systems (fixed seed) sampled and converted back give their A and B; without
// inputs too. A system with an offset, or whose A has no real logarithm, is refused.

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contDynamics/@linearSysDT/linearSys.m
// PROPERTY: contDynamics/@linearSysDT/linearSys.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

using namespace cora;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// CORA's system: converted and sampled again, it is itself.
void cora_round_trip() {
    const LinearSysDT sys(Tensor::from_data({0.1, 0.1, 0.3, 0.4}, {2, 2}),
                          Tensor::from_data({0.1, 1.0}, {2, 1}), Tensor::from_data({0.0, 0.0}, {2}),
                          Tensor::from_data({1.0, 0.0}, {1, 2}), std::nullopt, std::nullopt,
                          std::nullopt, std::nullopt, 0.4);
    const LinearSys ct = sys.linear_sys();
    const LinearSysDT back = ct.linear_sys_dt(0.4);
    check(test::close(back.A(), sys.A(), 1e-10), "CORA: A sampled again");
    check(test::close(*back.B(), *sys.B(), 1e-10), "CORA: B sampled again");
    check(test::close(*back.C(), *sys.C(), 0.0), "CORA: the same C");
    // the same result with the checks off
    ChecksScope off(false);
    check(test::close(sys.linear_sys().A(), ct.A(), 0.0), "the checks off");
}

/// Random continuous-time systems sampled and converted back are themselves.
void random_round_trips() {
    Rng rng(5);
    for (int trial = 0; trial < 10; ++trial) {
        const int64_t n = 1 + trial % 4, m = trial % 3;
        const Tensor A = Tensor::from_data(rng.normal(std::size_t(n * n), 1.0), {n, n});
        const Tensor B = Tensor::from_data(rng.normal(std::size_t(n * m), 1.0), {n, m});
        const LinearSys ct = LinearSys(A, B).linear_sys_dt(0.1).linear_sys();
        check(test::close(ct.A(), A, 1e-9), "random: A of " + std::to_string(trial));
        check(m == 0 || test::close(*ct.B(), B, 1e-9), "random: B of " + std::to_string(trial));
    }
    // without inputs: B (n, 0)
    const LinearSys ct =
        LinearSysDT(Tensor::from_data({0.9, 0.1, 0.0, 0.8}, {2, 2}), 0.5).linear_sys();
    check(ct.B()->shape()[1] == 0, "no inputs: B has no columns");
}

/// A matrix without a real logarithm is refused; an offset converts: x+ = 0.5 x + 1 rests at 2.
void refusals() {
    const Tensor one = Tensor::from_data({1.0}, {1, 1}), half = one * 0.5;
    const LinearSysDT offset(half, one, Tensor::from_data({1.0}, {1}), std::nullopt, std::nullopt,
                             std::nullopt, std::nullopt, std::nullopt, 0.1);
    check(test::close(offset.linear_sys().dynamics(Tensor({{2.0}}), test::vec({0.0})),
                      Tensor({{0.0}}), 1e-12),
          "offset c");
    const LinearSysDT negative(Tensor::from_data({-1.0}, {1, 1}), 0.1);
    check(test::raises([&] { (void)negative.linear_sys(); }, Error::not_supported),
          "a negative eigenvalue");
    const LinearSysDT singular(Tensor::from_data({0.0}, {1, 1}), 0.1);
    check(test::raises([&] { (void)singular.linear_sys(); }, Error::not_supported),
          "a zero eigenvalue");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    cora_round_trip();
    random_round_trips();
    refusals();
    return test::finish("linearSysDT linear_sys");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
