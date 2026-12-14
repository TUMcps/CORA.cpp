// test_polytope_display - the block, the JSON and the code of a polytope

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA authors: Viktor Kotsev, Mark Wetzlinger, Tobias Ladner
// CORA: contSet/@polytope/display.m
// CORA: contSet/@polytope/getPrintSetInfo.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/terminal.h"
#include "cora/sets/polytope/polytope.h"
#include "testing.h"

#include <cmath>
#include <sstream>
#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// No colour, Unicode borders.
const terminal::Style kPlain{0, true, false};

/// 24-bit colours on a dark background.
const terminal::Style kColour{16777216, true, false};

/// The block of the polytope in colour.
const char *const kColourBlock =
    "\x1b[1m\x1b[38;2;69;150;255mPolytope\x1b[0m\x1b[0m\x1b[1m (dimension 2, 2 inequalities, 1 "
    "equality):\x1b[0m\n"
    "\x1b[38;2;107;114;128m│\x1b[0m \x1b[38;2;107;114;128mA \x1b[0m  [  1.0    0.0 ]   "
    "\x1b[38;2;107;114;128mb\x1b[0m  [ 1.0 ]\n"
    "\x1b[38;2;107;114;128m│\x1b[0m \x1b[38;2;107;114;128m  \x1b[0m  [ -1.0    0.0 ]   "
    "\x1b[38;2;107;114;128m \x1b[0m  [ 1.0 ]\n"
    "\x1b[38;2;107;114;128m╰\x1b[0m \x1b[38;2;107;114;128mAe\x1b[0m  [  0.0    1.0 ]   "
    "\x1b[38;2;107;114;128mbe\x1b[0m  [ 0.5 ]";

/// The block, the JSON object and the code; the printed C++ statement builds the same object.
void the_block_the_json_and_the_code(const std::string &b) {
    const Polytope S(Tensor({{1.0, 0.0}, {-1.0, 0.0}}), Tensor({1.0, 1.0}), Tensor({{0.0, 1.0}}),
                     Tensor({0.5}));
    check(display(S.record(), kPlain) == "Polytope (dimension 2, 2 inequalities, 1 equality):\n"
                                         "│ A   [  1.0    0.0 ]   b  [ 1.0 ]\n"
                                         "│     [ -1.0    0.0 ]      [ 1.0 ]\n"
                                         "╰ Ae  [  0.0    1.0 ]   be  [ 0.5 ]",
          b + ": the block, b beside A: " + display(S.record(), kPlain));
    check(display(S.record(), kColour) == kColourBlock,
          b + ": the block in colour: " + display(S.record(), kColour));
    // the JSON object, then the code in the three languages
    check(
        to_json(S) ==
            "{\"kind\":\"object\",\"type\":\"Polytope\",\"summary\":\"dimension 2, 2 inequalities, "
            "1 "
            "equality\",\"fields\":{\"A\":[[1,0],[-1,0]],\"b\":[1,1],\"Ae\":[[0,1]],\"be\":[0.5]}}",
        b + ": the JSON: " + to_json(S));
    check(print(S, Format::python) ==
              "Polytope(A=[[1.0, 0.0], [-1.0, 0.0]], b=[1.0, 1.0], Ae=[[0.0, 1.0]], be=[0.5])",
          b + ": Python: " + print(S, Format::python));
    check(print(S, Format::cpp) == "Polytope P(Tensor({{1.0, 0.0}, {-1.0, 0.0}}), Tensor({1.0, "
                                   "1.0}), Tensor({{0.0, 1.0}}), Tensor({0.5}));",
          b + ": C++: " + print(S, Format::cpp));
    // MATLAB, and a language that print does not know
    check(print(S, Format::matlab) == "P = polytope([1 0; -1 0], [1; 1], [0 1], 0.5);",
          b + ": MATLAB: " + print(S, Format::matlab));
    check(test::raises([&] { (void)print(S.record(), code_format("java")); }, Error::wrong_value),
          b + ": a language print does not know");
    {
        // the statement that print writes, compiled: the same object, bit for bit
        Polytope P(Tensor({{1.0, 0.0}, {-1.0, 0.0}}), Tensor({1.0, 1.0}), Tensor({{0.0, 1.0}}),
                   Tensor({0.5}));
        check(to_json(P) == to_json(S), b + ": the C++ code builds it again");
    }
    // the stream prints the block; the same with the checks off
    std::ostringstream out;
    out << S;
    check(out.str() == display(S.record(), kPlain), b + ": the stream");
    const std::string on = S.display();
    ChecksScope off(false);
    check(S.display() == on, b + ": the same with the checks off");
}

/// A polytope of vertices has them as rows, as columns in MATLAB.
void vertices(const std::string &b) {
    const Polytope P(Tensor({{0.0, 0.0}, {1.0, 0.0}, {0.0, 1.0}}));
    check(header(P.record()) == "Polytope (dimension 2, 3 vertices)", b + ": the header");
    check(print(P, Format::python) == "Polytope([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])",
          b + ": Python, by position");
    check(print(P, Format::cpp) == "Polytope P(Tensor({{0.0, 0.0}, {1.0, 0.0}, {0.0, 1.0}}));",
          b + ": C++");
    check(print(P, Format::matlab) == "P = polytope([0 1 0; 0 0 1]);", b + ": MATLAB");
    const Polytope H(Tensor({{1.0, 0.0}}), Tensor({1.0}));
    check(header(H.record()) == "Polytope (dimension 2, 1 inequality)", b + ": no equality");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        the_block_the_json_and_the_code(b);
        vertices(b);
    });
    return test::finish("polytope display");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
