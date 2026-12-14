// test_dynamics_reach_set_record - the block and the JSON of a reachable set

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB's reachSet has no display of its own

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/display.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/terminal.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <sstream>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// No colour, Unicode borders.
const terminal::Style kPlain{0, true, false};

/// The reachable set of a linear system: the algorithm, the steps, the time span, the class of the
/// sets and the computing time; JSON adds the sets; code does not build it.
void a_computed_reachable_set(const std::string &b) {
    const LinearSys sys(Tensor({{-1.0, 0.0}, {0.0, -2.0}}), Tensor({{1.0}, {0.0}}));
    const ReachSet<Zonotope> R =
        sys.reach({.initial_set = Zonotope(Tensor({1.0, 1.0}), Tensor::eye(2) * 0.1),
                   .input_set = Zonotope(Tensor({0.0}), Tensor({{0.05}})),
                   .t_final = 1.0},
                  alg::Standard{.time_step = 0.1});
    const std::string text = display(R.record(), kPlain);
    check(text.starts_with("ReachSet (dimension 2, 10 steps):\n│ algorithm       standard\n"
                           "│ steps           10\n│ time_span       [ 0.0   1.0 ]\n"
                           "│ set_class       Zonotope\n╰ computing_time  "),
          b + ": the block: " + text);
    check(R.algorithm == "standard" && R.computing_time > 0.0, b + ": what run records");
    // the sets in JSON, one object each; no code
    const std::string json = to_json(R.record());
    check(json.find("\"time_interval\":[{\"kind\":\"object\",\"type\":\"Zonotope\"") !=
              std::string::npos,
          b + ": the sets in JSON");
    check(test::raises([&] { (void)print(R.record(), Format::python); }, Error::not_supported),
          b + ": no code");
    std::ostringstream out;
    out << R;
    check(out.str() == text, b + ": the stream");
}

/// Sets without a run: no algorithm and no time shown; the times of an adaptive step size or of
/// the steps after a jump give the time span; no sets at all.
void records_without_a_run(const std::string &b) {
    const Record Z = Zonotope(Tensor({0.0}), Tensor({{1.0}})).record();
    const Record adaptive = cora::dynamics::detail::reach_set_record({Z, Z}, {Z, Z, Z}, 0.0,
                                                                     {0.5, 0.75, 1.5}, {}, "", 0.0);
    check(display(adaptive, kPlain) == "ReachSet (dimension 1, 2 steps):\n"
                                       "│ steps      2\n"
                                       "│ time_span  [ 0.5   1.5 ]\n"
                                       "╰ set_class  Zonotope",
          b + ": adaptive: " + display(adaptive, kPlain));
    const Record jumped =
        cora::dynamics::detail::reach_set_record({Z}, {}, 0.0, {}, {{{2.0, 2.5}}}, "", 0.0);
    check(display(jumped, kPlain).find("time_span  [ 2.0   2.5 ]") != std::string::npos,
          b + ": after a jump");
    // no sets at all, with the checks off
    ChecksScope off(false);
    const Record none = cora::dynamics::detail::reach_set_record({}, {}, 0.1, {}, {}, "", 0.0);
    check(header(none) == "ReachSet (no sets, 0 steps)", b + ": no sets: " + header(none));
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        a_computed_reachable_set(b);
        records_without_a_run(b);
    });
    return test::finish("dynamics reach_set_record");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
