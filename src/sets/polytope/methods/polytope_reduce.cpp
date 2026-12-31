// polytope_reduce - the methods of Polytope::reduce by name
//
// The random enclosure of the library and the methods a program adds. A method is given the
// compact, non-empty polytope, the order and the generator of random numbers.
//
// Syntax:
//           table = methods::polytope_reduce();
//
// Outputs:
//           table - the methods of the operation, the default first
//
// See also: Polytope::reduce, cora/global/methods.h

// Authors:       Claude Sonnet 5.6
// Written:       30-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@polytope/reduce.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/polytope/methods.h"

#include "cora/global/methods.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "sets/polytope/private/priv.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets::methods {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// The directions (rows x n) drawn from the standard normal distribution, row-major.
std::vector<double> aux_directions(Rng &rng, int64_t rows, int64_t n) {
    std::vector<double> directions(std::size_t(rows * n));
    rng.normal(directions.data(), directions.size(), 1.0);
    return directions;
}

/// The support function of P along each of the directions (rows x n).
std::vector<double> aux_offsets(const Polytope &P, const Tensor &like,
                                const std::vector<double> &directions, int64_t rows, int64_t n) {
    std::vector<double> offsets;
    for (int64_t i = 0; i < rows; ++i) {
        const Row direction(directions.begin() + i * n, directions.begin() + (i + 1) * n);
        offsets.push_back(P.support_function(priv_vector_tensor(like, direction)).item());
    }
    return offsets;
}


/// The enclosure by the halfspaces of 2 * order * n random directions.
Polytope aux_rand(const Polytope &P, int order, Rng *rng) {
    // the backend and the number of directions
    const Tensor &like = P.is_h_rep() ? P.A() : P.V();
    const int64_t n = P.dim(), rows = 2 * int64_t(order) * n;
    // random directions, and the support function along each
    const std::vector<double> directions = aux_directions(*rng, rows, n);
    const std::vector<double> offsets = aux_offsets(P, like, directions, rows, n);
    // the halfspaces
    return {Tensor::like(like, directions, {rows, n}), Tensor::like(like, offsets, {rows})};
}


// The table ---------------------------------------------------------------------------------------

using Reduce = Methods<Polytope(const Polytope &, int, Rng *)>;

/// Raises if the result of the own method `name` has another dimension or NaN.
void aux_check_reduced(const std::string &name, const Polytope &R, const Polytope &P,
                       const int & /*order*/, Rng *const & /*rng*/) {
    priv_require_result(R.dim() == P.dim(), name,
                        "a polytope of dimension " + std::to_string(R.dim()) +
                            " for one of dimension " + std::to_string(P.dim()));
    const bool h = R.is_h_rep();
    const Tensor &like = h ? R.A() : R.V();
    const bool nan = (like.numel() > 0 && like.isnan().max().item() != 0) ||
                     (h && R.b().numel() > 0 && R.b().isnan().max().item() != 0);
    priv_require_result(!nan, name, "a polytope with NaN entries");
}

/// The table with the methods of the library.
Reduce &aux_table() {
    // NOLINTNEXTLINE(cppcoreguidelines-owning-memory): never destroyed, see global/registry.h
    return *new Reduce(
        {typeid(Polytope), "Polytope", "reduce"},
        {"an order reduction of a polytope",
         "  @cora.register(Polytope.reduce, \"same\", guarantee=\"outer\")\n"
         "  def same(P, order): return P",
         "  cora::sets::methods::polytope_reduce().add(\"name\", f);"},
        {{"rand", "supporting halfspaces in random directions; loose, one program per direction",
          aux_rand}},
        aux_check_reduced);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Reduce &polytope_reduce() {
    // 1. made with the methods of the library on the first call
    static Reduce &table = aux_table();
    // 2. result
    return table;
}

} // namespace cora::sets::methods

// ---------------------------------------  END OF CODE  ---------------------------------------- //
