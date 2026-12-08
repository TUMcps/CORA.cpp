// test_linear_sys_dt_simulate - linearSysDT: the constructor and simulate, by hand
//
// A system with every matrix, one step written out; a batch of random runs (fixed seed) equals
// the runs one by one; the refusals of the constructor and of simulate; the checks off.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Mark Wetzlinger
// CORA: contDynamics/@linearSysDT/linearSysDT.m
// CORA: contDynamics/@linearSysDT/simulate.m
// PROPERTY: contDynamics/@linearSysDT/simulate.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/cont_dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <cstdint>
#include <optional>
#include <string>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// x+ = A x + B u + c + E w, y = C x + D u + k + F v with every matrix.
LinearSysDT aux_system() {
    return LinearSysDT(Tensor({{0.5, 0.0}, {0.1, 1.0}}), Tensor({{1.0}, {0.0}}),
                       test::vec({0.1, 0.0}), Tensor({{1.0, 1.0}}), Tensor({{2.0}}),
                       test::vec({0.5}), Tensor({{1.0}, {1.0}}), Tensor({{1.0}}), 0.1);
}

/// One step by hand.
void one_step_by_hand(const std::string &b) {
    const LinearSysDT sys = aux_system();
    check(sys.dim() == 2 && sys.input_dim() == 1 && sys.output_dim() == 1 &&
              sys.disturbance_dim() == 1 && sys.noise_dim() == 1,
          b + ": the dimensions");
    const Trajectory T = sys.simulate(Tensor({{1.0, 2.0}}), 0.2, Tensor({{1.0}, {2.0}, {3.0}}),
                                      test::vec({0.1}), test::vec({0.01}));
    // x1 = (0.5 + 1 + 0.1 + 0.1, 0.1 + 2 + 0.1), y0 = 3 + 2 + 0.5 + 0.01, y1 = 3.9 + 4 + 0.51
    check(T.num_steps() == 3, b + ": three time points");
    check(test::close(T.x()->slice(2, 1, 2), {1.7, 2.2}), b + ": the first step");
    check(test::close(T.y()->slice(2, 0, 2), {5.51, 8.41}), b + ": the outputs");
}

/// Runs are rows.
void runs_are_rows(const std::string &b) {
    // two runs at once equal the two runs alone; inputs per run (M, K, m)
    const LinearSysDT sys = aux_system();
    Rng rng(21);
    const Tensor x0 = Zonotope(test::vec({0.0, 0.0}), Tensor::eye(2)).rand_point(2, rng);
    const Tensor u =
        Zonotope(test::vec({0.0}), Tensor({{1.0}})).rand_point(6, rng).reshape(Shape{2, 3, 1});
    const Trajectory both = sys.simulate(x0, 0.2, u);
    for (int64_t i = 0; i < 2; ++i) {
        const Trajectory one = sys.simulate(x0.slice(0, i, i + 1), 0.2, u.slice(0, i, i + 1));
        check(test::close(both.y()->slice(0, i, i + 1), *one.y(), 1e-13),
              b + ": run " + std::to_string(i));
    }
    // without D, one input per step is enough: the last output reads u = 0
    const LinearSysDT plain(Tensor({{0.5}}), Tensor({{1.0}}), std::nullopt, std::nullopt,
                            std::nullopt, std::nullopt, std::nullopt, std::nullopt, 1.0);
    const Trajectory P = plain.simulate(Tensor({{2.0}}), 2.0, Tensor({{1.0}, {1.0}}));
    check(test::close(*P.x(), {2.0, 2.0, 2.0}), b + ": the fixed point x = 2");
}

/// Wrong arguments are refused.
void wrong_arguments_are_refused(const std::string &b) {
    const auto bad = [](auto make) {
        return test::raises(make, Error::wrong_input_in_constructor);
    };
    check(bad([] { LinearSysDT(Tensor({{1.0, 2.0}}), 0.1); }), b + ": A not square");
    check(bad([] { LinearSysDT(Tensor({{1.0}}), -0.1); }), b + ": a negative sampling time");
    check(bad([] {
              LinearSysDT(Tensor({{1.0}}), Tensor({{1.0}, {1.0}}), std::nullopt, std::nullopt,
                          std::nullopt, std::nullopt, std::nullopt, std::nullopt, 0.1);
          }),
          b + ": B of the wrong rows");
    const LinearSysDT sys = aux_system();
    check(test::raises([&] { sys.simulate(Tensor({{1.0, 2.0}}), 0.25); }, Error::wrong_value),
          b + ": a final time that is no multiple");
    check(test::raises([&] { sys.simulate(Tensor({{1.0}}), 0.2); }, Error::dimension_mismatch),
          b + ": a start of the wrong dimension");
    check(test::raises([&] { sys.simulate(Tensor({{1.0, 2.0}}), 0.2, Tensor({{1.0}, {2.0}})); },
                       Error::dimension_mismatch),
          b + ": one input per step with D");
    // the same run with the checks off
    const Tensor on = *sys.simulate(Tensor({{1.0, 2.0}}), 0.2).y();
    ChecksScope off(false);
    check(test::close(*sys.simulate(Tensor({{1.0, 2.0}}), 0.2).y(), on, 0), b + ": checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        one_step_by_hand(b);
        runs_are_rows(b);
        wrong_arguments_are_refused(b);
    });
    return test::finish("linearSysDT simulate");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
