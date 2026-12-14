// test_trajectory_display - the block and the JSON of trajectories

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner, Laura Luetzow
// CORA: global/classes/@trajectory/printTrajectory.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/display.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/terminal.h"
#include "testing.h"

#include <cmath>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// No colour, Unicode borders.
const terminal::Style kPlain{0, true, false};

/// The block and the JSON object; no code builds the object.
void the_block_the_json_and_the_code(const std::string &b) {
    const Trajectory S(std::nullopt, Tensor({{0.0, 1.0}, {0.5, 0.8}, {0.9, 0.3}}), std::nullopt,
                       {0.0, 0.1, 0.2}, std::nullopt, "run");
    check(display(S.record(), kPlain) == "Trajectory (1 trajectory, 3 time points):\n"
                                         "│ x          [ 0.0   1.0 ]  (1 × 1 × 3 × 2)\n"
                                         "│            [ 0.5   0.8 ]\n"
                                         "│            [ 0.9   0.3 ]\n"
                                         "│ t          [ 0.0   0.1   0.2 ]\n"
                                         "│ time_step  0.1\n"
                                         "╰ name       run\n",
          b + ": the block: " + display(S.record(), kPlain));
    // the JSON object, then the code in the three languages
    check(to_json(S) ==
              "{\"kind\":\"object\",\"type\":\"Trajectory\",\"summary\":\"1 trajectory, 3 time "
              "points\",\"fields\":{\"u\":null,\"x\":[[[[0,1],[0.5,0.8],[0.9,0.3]]]],\"y\":null,"
              "\"t\":[0,0.1,0.2],\"time_step\":0.1,\"name\":\"run\",\"locations\":null}}",
          b + ": the JSON: " + to_json(S));
    check(test::raises([&] { (void)print(S, Format::python); }, Error::not_supported),
          b + ": no code builds it");
    // the stream prints the block; the same with the checks off
    std::ostringstream out;
    out << S;
    check(out.str() == display(S.record(), kPlain), b + ": the stream");
    const std::string on = S.display();
    ChecksScope off(false);
    check(S.display() == on, b + ": the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { the_block_the_json_and_the_code(b); });
    return test::finish("trajectory display");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
