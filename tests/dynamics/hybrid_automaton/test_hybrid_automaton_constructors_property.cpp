// test_hybrid_automaton_constructors_property - the parts of a hybrid automaton on random data
//
// A linear reset maps A x + B u + c, a location flows by A x + B u + c with the offset given in the
// flow or beside it and has the outputs C x + D u + k, a transition has the guard it was given (an
// interval as the polytope of the same points) and an automaton the locations it was given. Sizes
// that do not fit together are refused.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Mark Wetzlinger
// CORA: hybridDynamics/@hybridAutomaton/hybridAutomaton.m
// CORA: hybridDynamics/@linearReset/linearReset.m
// CORA: hybridDynamics/@location/location.m
// CORA: hybridDynamics/@transition/transition.m
// PROPERTY: hybridDynamics/@hybridAutomaton/hybridAutomaton.m
// PROPERTY: hybridDynamics/@linearReset/linearReset.m
// PROPERTY: hybridDynamics/@location/location.m
// PROPERTY: hybridDynamics/@transition/transition.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/sparse_matrix.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::tensor;
using test::check;
using test::close;
using test::raises;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Vector = std::vector<double>;

/// M x + N u + c with the matrices row by row.
Vector affine(const Vector &M, const Vector &x, const Vector &N, const Vector &u, const Vector &c) {
    Vector out = c;
    for (std::size_t i = 0; i < c.size(); ++i) {
        for (std::size_t j = 0; j < x.size(); ++j) {
            out[i] += M[i * x.size() + j] * x[j];
        }
        for (std::size_t j = 0; j < u.size(); ++j) {
            out[i] += N[i * u.size() + j] * u[j];
        }
    }
    return out;
}

/// A region that holds everything in n dimensions.
Polytope all(int64_t n) { return Polytope::inf(n); }

/// x+ = A x + B u + c, from n to q states; rows of B and c that differ from those of A are refused.
void resets_map_their_data() {
    Rng rng(301);
    for (int t = 0; t < 8; ++t) {
        const int64_t n = 1 + t % 3, q = 1 + (t / 2) % 3, m = 2;
        const Vector A = rng.uniform(std::size_t(q * n), -1, 1),
                     B = rng.uniform(std::size_t(q * m), -1, 1),
                     c = rng.uniform(std::size_t(q), -1, 1), x = rng.uniform(std::size_t(n), -1, 1),
                     u = rng.uniform(std::size_t(m), -1, 1);
        // with inputs and an offset, then A alone
        const LinearReset r(Tensor::from_data(A, {q, n}), Tensor::from_data(B, {q, m}), vec(c));
        check(r.pre_state_dim() == n && r.post_state_dim() == q && r.input_dim() == m,
              "linearReset: its dimensions");
        check(close(r.evaluate(vec(x), vec(u)), affine(A, x, B, u, c)),
              "linearReset: A x + B u + c");
        const LinearReset plain(Tensor::from_data(A, {q, n}));
        check(plain.input_dim() == 0 &&
                  close(plain.evaluate(vec(x)), affine(A, x, {}, {}, Vector(c.size(), 0.0))),
              "linearReset: A x");
    }
    // sizes that do not fit
    const Error::Id wrong = Error::wrong_input_in_constructor;
    check(raises([] { LinearReset(vec({1, 2})); }, wrong), "linearReset: A no matrix");
    check(raises([] { LinearReset(Tensor::eye(2), Tensor::zeros({3, 1})); }, wrong),
          "linearReset: B with other rows");
    check(raises([] { LinearReset(Tensor::eye(2), std::nullopt, vec({1})); }, wrong),
          "linearReset: c of another size");
}

/// The flow of a location is A x + B u + c, its outputs C x + D u + k.
void locations_flow_and_output_their_data() {
    Rng rng(302);
    for (int t = 0; t < 8; ++t) {
        const int64_t n = 1 + t % 3, m = 1;
        const Vector A = rng.uniform(std::size_t(n * n), -1, 1),
                     B = rng.uniform(std::size_t(n), -1, 1), c = rng.uniform(std::size_t(n), -1, 1),
                     C = rng.uniform(std::size_t(n), -1, 1), D = rng.uniform(1, -1, 1),
                     k = rng.uniform(1, -1, 1), x = rng.uniform(std::size_t(n), -1, 1),
                     u = rng.uniform(1, -1, 1);
        // the offset beside the flow, in it, none, and with a sparse A
        const Tensor At = Tensor::from_data(A, {n, n}), Bt = Tensor::from_data(B, {n, m});
        const Location loc("on", all(n), {}, LinearSys(At, Bt), vec(c));
        check(loc.name() == "on" && loc.dim() == n && loc.input_dim() == m &&
                  loc.transitions().empty() && loc.output().empty() && close(loc.c(), c),
              "location: its parts");
        const Vector f = affine(A, x, B, u, c);
        check(close(loc.system().dynamics(vec(x), vec(u)), f), "location: c beside the flow");
        const Location in_flow("on", all(n), {}, LinearSys(At, Bt, vec(c), std::nullopt));
        check(close(in_flow.system().dynamics(vec(x), vec(u)), f) && close(in_flow.c(), c),
              "location: c in the flow");
        const Location without("on", all(n), {}, LinearSys(At, Bt));
        check(close(without.c(), Vector(c.size(), 0.0)), "location: without an offset c is 0");
        const Location sparse("on", all(n), {}, LinearSys(SparseMatrix::from_dense(At), Bt),
                              vec(c));
        check(close(sparse.system().dynamics(vec(x), vec(u)), f), "location: a sparse flow");
        // the outputs y = C x + D u + k of a flow without an input matrix: D alone gives the input
        const Location out("out", all(n), {},
                           LinearSys(At, std::nullopt, std::nullopt, Tensor::from_data(C, {1, n}),
                                     Tensor::from_data(D, {1, 1}), vec(k)));
        check(out.input_dim() == 1 && out.output().size() == 1, "location: D gives an input");
        Vector z = x;
        z.push_back(u[0]);
        check(close(out.output()[0].eval(z), affine(C, x, D, u, k)[0]),
              "location: the outputs C x + D u + k");
    }
    // sizes that do not fit
    const Error::Id wrong = Error::wrong_input_in_constructor;
    check(raises(
              [] {
                  Location("a", all(2), {},
                           LinearSys(Tensor::eye(2), std::nullopt, vec({1, 1}), std::nullopt),
                           vec({1, 1}));
              },
              wrong),
          "location: c twice");
    check(raises([] { Location("a", all(2), {}, LinearSys(Tensor::eye(2)), vec({1})); }, wrong),
          "location: c of another size");
    check(raises([] { Location("a", all(3), {}, LinearSys(Tensor::eye(2))); }, wrong),
          "location: an invariant of another dimension");
    check(raises(
              [] {
                  Location("a", all(2), {Transition(all(1), LinearReset(Tensor::eye(1)), 0)},
                           LinearSys(Tensor::eye(2)));
              },
              wrong),
          "location: a guard of another dimension");
}

/// A transition keeps its guard, reset, target and label; an interval guard is the polytope of its
/// points; it is instant exactly when the guard is R^n.
void transitions_keep_their_parts() {
    Rng rng(303);
    for (int t = 0; t < 8; ++t) {
        const int64_t n = 1 + t % 3, target = t;
        const Vector lo = rng.uniform(std::size_t(n), -1, 0),
                     hi = rng.uniform(std::size_t(n), 0.5, 1);
        const Transition box(Interval(vec(lo), vec(hi)), LinearReset(Tensor::eye(n)), target, "go");
        const Polytope &guard = std::get<Polytope>(box.guard());
        check(box.target() == target && box.label() == "go" && !box.is_instant(),
              "transition: target and label");
        // the guard on random points
        for (int k = 0; k < 6; ++k) {
            const Vector x = rng.uniform(std::size_t(n), -1.5, 1.5);
            bool inside = true;
            for (std::size_t i = 0; i < x.size(); ++i) {
                inside = inside && x[i] >= lo[i] && x[i] <= hi[i];
            }
            check(guard.contains(vec(x), "exact").all() == inside,
                  "transition: the guard's points");
        }
        const Transition now(all(n), LinearReset(Tensor::eye(n)), 0);
        check(now.is_instant() && now.label().empty(), "transition: an instant one");
    }
    // sizes that do not fit
    const Error::Id wrong = Error::wrong_input_in_constructor;
    check(raises([] { Transition(all(2), LinearReset(Tensor::eye(1)), 0); }, wrong),
          "transition: a reset of another dimension");
    check(raises([] { Transition(all(1), LinearReset(Tensor::eye(1)), -1); }, wrong),
          "transition: a negative target");
}

/// An automaton has its locations; none, unlike dimensions and targets beyond them are refused.
void automata_hold_their_locations() {
    for (int t = 0; t < 6; ++t) {
        const int64_t n = 1 + t % 3, count = 1 + t % 4;
        std::vector<Location> locations;
        locations.reserve(std::size_t(count));
        for (int64_t i = 0; i < count; ++i) {
            locations.emplace_back("l" + std::to_string(i), all(n),
                                   std::vector<Transition>{Transition(
                                       all(n), LinearReset(Tensor::eye(n)), (i + 1) % count)},
                                   LinearSys(Tensor::eye(n) * double(i)));
        }
        const HybridAutomaton H("H" + std::to_string(t), locations);
        check(H.name() == "H" + std::to_string(t) && H.dim() == n &&
                  H.locations().size() == std::size_t(count),
              "hybridAutomaton: its name, dimension and locations");
        for (int64_t i = 0; i < count; ++i) {
            const Location &loc = H.locations()[std::size_t(i)];
            check(loc.isequal(locations[std::size_t(i)]) &&
                      loc.transitions()[0].target() == (i + 1) % count,
                  "hybridAutomaton: location i is the i-th given");
        }
    }
    // wrong lists of locations
    const Error::Id wrong = Error::wrong_input_in_constructor;
    check(raises([] { HybridAutomaton("H", {}); }, wrong), "hybridAutomaton: no location");
    check(raises(
              [] {
                  HybridAutomaton("H", {Location("a", all(1), {}, LinearSys(Tensor::eye(1))),
                                        Location("b", all(2), {}, LinearSys(Tensor::eye(2)))});
              },
              wrong),
          "hybridAutomaton: locations of two dimensions");
    check(raises(
              [] {
                  HybridAutomaton(
                      "H",
                      {Location("a", all(1), {Transition(all(1), LinearReset(Tensor::eye(1)), 1)},
                                LinearSys(Tensor::eye(1)))});
              },
              wrong),
          "hybridAutomaton: a target beyond the locations");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    resets_map_their_data();
    locations_flow_and_output_their_data();
    transitions_keep_their_parts();
    automata_hold_their_locations();
    return test::finish("hybrid automaton constructors");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
