// test_vnnlib_parse_vnnlib - the reader of VNN-LIB 1.0 and 2.0
//
//   HAND       small queries of both versions
//   PROPERTY   random and/or formulas: the polytopes hold the points at which the formula holds
//   ERROR      what the standard forbids and what is not supported

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Tobias Ladner
// CORA: converter/neuralnetwork2cora/vnnlib2cora.m
// CORA: converter/neuralnetwork2cora/private/priv_vnnlib2cora_v1.m
// CORA: converter/neuralnetwork2cora/private/priv_vnnlib2cora_v2.m
// PROPERTY: converter/neuralnetwork2cora/vnnlib2cora.m
// PROPERTY: converter/neuralnetwork2cora/private/priv_vnnlib2cora_v1.m
// PROPERTY: converter/neuralnetwork2cora/private/priv_vnnlib2cora_v2.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/vnnlib/vnnlib.h"
#include "testing.h"

#include <array>
#include <cstddef>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::nn;
using test::check;
using test::close;
using test::raises;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A comparison a Y_i - Y_j <= b, or a conjunction or disjunction of formulas.
struct Formula {
    int kind = 0; // 0: comparison, 1: and, 2: or
    int i = 0, j = 0, a = 1, b = 0;
    std::vector<Formula> parts;
};

/// A random formula over Y_0, Y_1, Y_2.
Formula aux_formula(Rng &rng, int depth) {
    const auto draw = [&](int n) { return int(rng.uniform(0.0, double(n))); };
    if (depth == 0 || draw(3) == 0) {
        return {0, draw(3), draw(3), 1 + draw(3), draw(9) - 4, {}};
    }
    Formula f{1 + draw(2), 0, 0, 1, 0, {}};
    for (int k = 2 + draw(2); k > 0; --k) {
        f.parts.push_back(aux_formula(rng, depth - 1));
    }
    return f;
}

/// Its text.
std::string aux_text(const Formula &f) {
    if (f.kind == 0) {
        return "(<= (- (* " + std::to_string(f.a) + " Y_" + std::to_string(f.i) + ") Y_" +
               std::to_string(f.j) + ") " + std::to_string(f.b) + ")";
    }
    std::string out = f.kind == 1 ? "(and" : "(or";
    for (const Formula &part : f.parts) {
        out += " " + aux_text(part);
    }
    return out + ")";
}

/// Whether it holds at y.
bool aux_holds(const Formula &f, const std::array<double, 3> &y) {
    if (f.kind == 0) {
        return f.a * y[std::size_t(f.i)] - y[std::size_t(f.j)] <= f.b;
    }
    for (const Formula &part : f.parts) {
        if (aux_holds(part, y) != (f.kind == 1)) {
            return f.kind != 1;
        }
    }
    return f.kind == 1;
}

/// Whether y is in one of the polytopes.
bool aux_unsafe(const VnnLibCase &c, const std::array<double, 3> &y) {
    for (const VnnLibPolytope &P : c.polytopes) {
        const std::vector<double> A = P.A.data(), b = P.b.data();
        bool inside = true;
        for (std::size_t r = 0; r < b.size(); ++r) {
            inside = inside && A[3 * r] * y[0] + A[3 * r + 1] * y[1] + A[3 * r + 2] * y[2] <= b[r];
        }
        if (inside) {
            return true;
        }
    }
    return false;
}

/// Random formulas: the union of the polytopes is where all assertions hold.
void aux_random() {
    Rng rng(7);
    const std::string head = "(declare-const X_0 Real)(declare-const Y_0 Real)"
                             "(declare-const Y_1 Real)(declare-const Y_2 Real)"
                             "(assert (<= X_0 1))(assert (>= X_0 -1))";
    for (int run = 0; run < 60; ++run) {
        const Formula first = aux_formula(rng, 2), second = aux_formula(rng, 2);
        const VnnLibProperty P = parse_vnnlib(head + "(assert " + aux_text(first) + ")(assert " +
                                              aux_text(second) + ")");
        check(P.cases.size() == 1, "one interval, one case");
        for (int k = 0; k < 40; ++k) {
            std::array<double, 3> y{};
            for (double &v : y) {
                v = double(int(rng.uniform(0.0, 7.0)) - 3) + 0.25;
            }
            check(aux_unsafe(P.cases[0], y) == (aux_holds(first, y) && aux_holds(second, y)),
                  "random formula");
        }
    }
}

/// The two versions on small queries.
void aux_versions() {
    const VnnLibProperty one = parse_vnnlib(
        "; comment\n(declare-const X_0 Real)\n(declare-const Y_0 Real)\n(declare-const Y_1 Real)\n"
        "(assert (or (and (>= X_0 0) (<= X_0 1)) (and (>= X_0 2) (<= X_0 3))))\n"
        "(assert (<= Y_0 Y_1))\n");
    check(one.version == 1 && one.num_inputs == 1 && one.num_outputs == 2 && one.cases.size() == 2,
          "1.0: two intervals");
    check(close(one.cases[1].lo, {2.0}) && close(one.cases[1].hi, {3.0}) &&
              close(one.cases[1].polytopes.at(0).A, {1.0, -1.0}),
          "1.0: the second case");
    // 2.0: two networks, relations of inputs and a constraint of outputs
    const VnnLibProperty two = parse_vnnlib(
        "(vnnlib-version <2.0>)\n(declare-network f (declare-input X float32 [1,2])\n"
        " (declare-output Y float32 [2]))\n(declare-network g (equal-to f)\n"
        " (declare-input Z float32 [1,2]) (declare-output W float32 [1]))\n"
        "(assert (>= X[0,0] 0.0))(assert (<= X[0,0] 1.0))(assert (>= X[0,1] 0.0))\n"
        "(assert (<= X[0,1] 1.0))(assert (<= Z[0,0] X[0,0]))(assert (>= Z[0,0] X[0,0]))\n"
        "(assert (<= Z[0,1] (+ 0.5 (* 2 X[0,1]))))(assert (>= Z[0,1] 0))\n"
        "(assert (>= W[0] (- Y[1] 0.5)))\n",
        4, 3);
    check(two.version == 2 && two.networks.size() == 2 && two.networks[1].equal_to == "f" &&
              two.networks[1].inputs.at(0).offset == 2,
          "2.0: two networks");
    check(two.cases.size() == 1 && two.cases[0].relations.size() == 3 &&
              close(two.cases[0].polytopes.at(0).A, {0.0, 1.0, -1.0}) &&
              close(two.cases[0].polytopes.at(0).b, {0.5}),
          "2.0: relations and outputs");
}

/// What is refused.
void aux_refused() {
    const std::string head = "(declare-const X_0 Real)(declare-const Y_0 Real)";
    const std::string box = "(assert (<= X_0 1))(assert (>= X_0 0))";
    const auto wrong = [&](const std::string &text, const std::string &part) {
        return raises([&] { parse_vnnlib(text); }, Error::wrong_value, part);
    };
    const auto not_taken = [&](const std::string &text, const std::string &part) {
        return raises([&] { parse_vnnlib(text); }, Error::not_supported, part);
    };
    check(wrong(head + "(assert (<= X_0 1))", "unbounded"), "unbounded");
    check(wrong(head + "(assert (<= X_0 0))(assert (>= X_0 1))", "empty"), "empty range");
    check(wrong(head + box + "(assert (<= Y_0 1)", "parentheses"), "parentheses");
    check(wrong(head + box + "(assert (<= Z_0 1))", "variable"), "undeclared");
    check(not_taken(head + box + "(assert (<= (* Y_0 Y_0) 1))", "nonlinear"), "product");
    check(not_taken(head + box + "(assert (<= Y_0 X_0))", "mixes"), "mixed");
    check(not_taken(head + box + "(assert (!= Y_0 1))", "comparison"), "comparison");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    aux_versions();
    aux_random();
    aux_refused();
    // without the checks
    ChecksScope off(false);
    check(parse_vnnlib("(declare-const X_0 Real)(assert (<= X_0 1))(assert (>= X_0 0))"
                       "(declare-const Y_0 Real)(assert (>= Y_0 2))")
                  .cases.size() == 1,
          "valid with checks off");
    return test::finish("vnnlib parse_vnnlib");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
