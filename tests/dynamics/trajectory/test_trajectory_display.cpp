// test_trajectory_display - the block and the JSON of trajectories

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   14-December-2026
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
#include <cstddef>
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

/// 24-bit colours on a dark background.
const terminal::Style kColour{16777216, true, false};

/// The block of four runs, plain.
const char *const kRunsPlain =
    "Trajectory (4 trajectories, 1001 time points):\n"
    "│ x          run 1  [    0.0      0.5 ]  (4 runs × 1001 time points × 2 states)\n"
    "│                   [    1.0      1.5 ]\n"
    "│                   [    2.0      2.5 ]\n"
    "│                   [      ⋮        ⋮ ]\n"
    "│                   [  998.0    998.5 ]\n"
    "│                   [  999.0    999.5 ]\n"
    "│                   [ 1000.0   1000.5 ]\n"
    "│            ⋮\n"
    "│            run 4  [ 3003.0   3003.5 ]\n"
    "│                   [ 3004.0   3004.5 ]\n"
    "│                   [ 3005.0   3005.5 ]\n"
    "│                   [      ⋮        ⋮ ]\n"
    "│                   [ 4001.0   4001.5 ]\n"
    "│                   [ 4002.0   4002.5 ]\n"
    "│                   [ 4003.0   4003.5 ]\n"
    "│ t          [  0.0     0.01    0.02       …    9.98    9.99   10.0  ]  (1001)\n"
    "╰ time_step  0.01";

/// The block of four runs in colour.
const char *const kRunsColour =
    "\x1b[1m\x1b[38;2;69;150;255mTrajectory\x1b[0m\x1b[0m\x1b[1m (4 trajectories, 1001 time "
    "points):\x1b[0m\n"
    "\x1b[38;2;107;114;128m│\x1b[0m \x1b[38;2;107;114;128mx        \x1b[0m  run 1  [    0.0      "
    "0.5 ]  "
    "\x1b[38;2;107;114;128m(4 runs × 1001 time points × 2 states)\x1b[0m\n"
    "\x1b[38;2;107;114;128m│\x1b[0m \x1b[38;2;107;114;128m         \x1b[0m         [    1.0      "
    "1.5 ]\n"
    "\x1b[38;2;107;114;128m│\x1b[0m \x1b[38;2;107;114;128m         \x1b[0m         [    2.0      "
    "2.5 ]\n"
    "\x1b[38;2;107;114;128m│\x1b[0m \x1b[38;2;107;114;128m         \x1b[0m         [      ⋮        "
    "⋮ ]\n"
    "\x1b[38;2;107;114;128m│\x1b[0m \x1b[38;2;107;114;128m         \x1b[0m         [  998.0    "
    "998.5 ]\n"
    "\x1b[38;2;107;114;128m│\x1b[0m \x1b[38;2;107;114;128m         \x1b[0m         [  999.0    "
    "999.5 ]\n"
    "\x1b[38;2;107;114;128m│\x1b[0m \x1b[38;2;107;114;128m         \x1b[0m         [ 1000.0   "
    "1000.5 ]\n"
    "\x1b[38;2;107;114;128m│\x1b[0m \x1b[38;2;107;114;128m         \x1b[0m  ⋮\n"
    // the last run
    "\x1b[38;2;107;114;128m│\x1b[0m \x1b[38;2;107;114;128m         \x1b[0m  run 4  [ 3003.0   "
    "3003.5 ]\n"
    "\x1b[38;2;107;114;128m│\x1b[0m \x1b[38;2;107;114;128m         \x1b[0m         [ 3004.0   "
    "3004.5 ]\n"
    "\x1b[38;2;107;114;128m│\x1b[0m \x1b[38;2;107;114;128m         \x1b[0m         [ 3005.0   "
    "3005.5 ]\n"
    "\x1b[38;2;107;114;128m│\x1b[0m \x1b[38;2;107;114;128m         \x1b[0m         [      ⋮        "
    "⋮ ]\n"
    "\x1b[38;2;107;114;128m│\x1b[0m \x1b[38;2;107;114;128m         \x1b[0m         [ 4001.0   "
    "4001.5 ]\n"
    "\x1b[38;2;107;114;128m│\x1b[0m \x1b[38;2;107;114;128m         \x1b[0m         [ 4002.0   "
    "4002.5 ]\n"
    "\x1b[38;2;107;114;128m│\x1b[0m \x1b[38;2;107;114;128m         \x1b[0m         [ 4003.0   "
    "4003.5 ]\n"
    "\x1b[38;2;107;114;128m│\x1b[0m \x1b[38;2;107;114;128mt        \x1b[0m  [  0.0     0.01    "
    "0.02       …    "
    "9.98    9.99   10.0  ]  \x1b[38;2;107;114;128m(1001)\x1b[0m\n"
    "\x1b[38;2;107;114;128m╰\x1b[0m \x1b[38;2;107;114;128mtime_step\x1b[0m  0.01";

/// The block and the JSON object; no code builds the object.
void the_block_the_json_and_the_code(const std::string &b) {
    const Trajectory S(std::nullopt, Tensor({{0.0, 1.0}, {0.5, 0.8}, {0.9, 0.3}}), std::nullopt,
                       {0.0, 0.1, 0.2}, std::nullopt, "run");
    check(display(S.record(), kPlain) == "Trajectory (1 trajectory, 3 time points):\n"
                                         "│ x          [ 0.0   1.0 ]  (3 time points × 2 states)\n"
                                         "│            [ 0.5   0.8 ]\n"
                                         "│            [ 0.9   0.3 ]\n"
                                         "│ t          [ 0.0   0.1   0.2 ]\n"
                                         "│ time_step  0.1\n"
                                         "╰ name       run",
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

/// Four runs of 1001 time points: the first and the last run, each cut to its first and last 3
/// time points, and the shape with the names of the axes; plain and in colour.
void many_runs(const std::string &b) {
    std::vector<double> v(8008), t(1001);
    for (std::size_t k = 0; k < v.size(); ++k) {
        v[k] = 0.5 * double(k);
    }
    for (std::size_t k = 0; k < t.size(); ++k) {
        t[k] = 0.01 * double(k);
    }
    const Trajectory S(std::nullopt, Tensor::from_data(v, {4, 1, 1001, 2}), std::nullopt, t);
    check(display(S.record(), kPlain) == kRunsPlain, b + ": plain: " + display(S.record(), kPlain));
    check(display(S.record(), kColour) == kRunsColour,
          b + ": in colour: " + display(S.record(), kColour));
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        the_block_the_json_and_the_code(b);
        many_runs(b);
    });
    return test::finish("trajectory display");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
