// split - a zonotope cut into zonotopes that together cover it, as CORA's zonotope.split
//
// One pair per coordinate of the box (no argument); the pair of halves (c - g/2 and c + g/2, g
// halved) of the box or the generator; the pair of the direction split, whose generators lose
// their part along dir, which becomes the generator of the pieces; for a plane both pieces, or Z
// alone if it misses Z.
//
// CORA indexes the nonzero generators of the box by N, so a flat coordinate shifts it or breaks
// it; CORA.cpp indexes the coordinates. The split with 'bundle' needs zonoBundle and is not
// supported.
//
// Syntax:
//           pieces = Z.split();   [Z1, Z2] = Z.split(N);   [Z1, Z2] = Z.split(N, max_order);
//           [Z1, Z2] = Z.split(dir);   [Z1, Z2] = Z.split(orig_dir, aux_dir);
//           pieces = Z.split(a, d);
//
// Inputs:
//           N - a coordinate of the box around Z (0-based), or with max_order a generator
//           dir - the normal of the cutting plane through the center
//           orig_dir, aux_dir - the plane is normal to aux_dir minus its part along orig_dir
//           a, d - the plane a'x = d
//
// Outputs:
//           pieces - the pieces that cover Z (or the box); not a batch, except for N
//
// See also: split_first_gen, split_longest_gen, reduce

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Tobias Ladner
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/split.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/zonotope/private/priv.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "global/format.h"

#include <cmath>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

// Boxes and cuts ----------------------------------------------------------------------------------

/// The box around Z as a zonotope with a generator for every coordinate, even a flat one.
Zonotope aux_box(const Zonotope &Z) {
    const Interval I = Z.interval();
    return {I.center(), I.half_width().expand_dims(-1).diag()};
}

/// The unit vector of dir (n, 1).
Tensor aux_unit(const Tensor &dir) {
    return dir.divide(dir.vector_norm(Tensor::Norm::two, -2, true));
}

/// The generator rows without their part along the unit vector u (n, 1), and the generator (n)
/// with the sum of the absolute parts, alignedVal * u (CORA's loop over the generators).
std::pair<Tensor, Tensor> aux_decompose(const Tensor &G, const Tensor &u) {
    const Tensor aligned = G.matmul(u); // (m, 1): the part of each along u
    return {G - aligned.matmul(u.matrix_transpose()),
            u.multiply(aligned.abs().sum(-2, true)).squeeze(-1)};
}

/// The pieces of the cut at the fraction beta in (-1, 1) of the new generator: the center (n),
/// the generator rows G (m, n) and the new generator (n).
std::pair<Zonotope, Zonotope> aux_cut(const Tensor &c, const Tensor &G, const Tensor &new_gen,
                                      double beta) {
    const Tensor g1 = new_gen * (0.5 * (beta + 1)), g2 = new_gen * (0.5 * (beta - 1));
    const Tensor shifted = c + new_gen * beta;
    return {Zonotope(shifted - g1, Tensor::concat({g1.expand_dims(-2), G}, -2)),
            Zonotope(shifted - g2, Tensor::concat({g2.expand_dims(-2), G}, -2))};
}

} // namespace


// ===========================================  MAIN  =========================================== //

// By coordinate or generator ----------------------------------------------------------------------

std::pair<Zonotope, Zonotope> Zonotope::split(int64_t N) const {
    detail::InputChecks checks; // ---
    CORA_CHECK(N >= 0 && N < dim(), Error::wrong_value, [&] {
        return "split: the coordinate " + std::to_string(N) + " is not in [0, " +
               std::to_string(dim()) + ")";
    });
    // end of input checks ---

    // the halves of the box, which has a generator for every coordinate
    return priv_split_generator(aux_box(*this), N);
}

std::vector<std::pair<Zonotope, Zonotope>> Zonotope::split() const {
    detail::InputChecks checks; // ---
    // end of input checks ---

    const Zonotope box = aux_box(*this);
    std::vector<std::pair<Zonotope, Zonotope>> pieces;
    pieces.reserve(dim());
    for (int64_t N = 0; N < dim(); ++N) pieces.push_back(priv_split_generator(box, N));
    return pieces;
}

std::pair<Zonotope, Zonotope> Zonotope::split(int64_t N, int max_order) const {
    detail::InputChecks checks; // ---
    CORA_CHECK(max_order >= 1, Error::wrong_value, [&] {
        return "split: max_order must be at least 1, got " + std::to_string(max_order);
    });
    // the generators of the reduced zonotope are the ones that can be cut
    const Zonotope reduced = reduce(max_order);
    CORA_CHECK(N >= 0 && N < reduced.nr_generators(), Error::wrong_value, [&] {
        return "split: the generator " + std::to_string(N) + " is not in [0, " +
               std::to_string(reduced.nr_generators()) + ") of the reduced zonotope";
    });
    // end of input checks ---

    return priv_split_generator(reduced, N);
}

// By a plane --------------------------------------------------------------------------------------

std::pair<Zonotope, Zonotope> Zonotope::split(const Tensor &dir) const {
    detail::InputChecks checks; // ---
    CORA_CHECK(c_.ndim() == 1, Error::not_supported, [] {
        return std::string("split: a split by a direction supports a single zonotope");
    });
    CORA_CHECK(is_vector(dir, dim()) && dir.ndim() == 1, Error::dimension_mismatch, [&] {
        return "split: dir must be a vector of " + std::to_string(dim()) +
               " entries, got the "
               "shape " +
               shape_text(dir.shape());
    });
    CORA_CHECK(dir.abs().sum().item() > 0, Error::wrong_value,
               [] { return std::string("split: dir must not be zero"); });
    // end of input checks ---

    // CORA's column of the direction
    const auto [rest, new_gen] = aux_decompose(G_, aux_unit(dir.expand_dims(-1)));
    return aux_cut(c_, rest, new_gen, 0.0);
}

std::pair<Zonotope, Zonotope> Zonotope::split(const Tensor &orig_dir, const Tensor &aux_dir) const {
    detail::InputChecks checks; // ---
    CORA_CHECK(orig_dir.ndim() == 1 && is_vector(orig_dir, dim()) && aux_dir.ndim() == 1 &&
                   is_vector(aux_dir, dim()),
               Error::dimension_mismatch, [&] {
                   // both directions must be (dim) vectors, or the split is undefined
                   return "split: the directions must be vectors of " + std::to_string(dim()) +
                          " entries";
               });
    // CORA's columns of the directions
    const Tensor orig = orig_dir.expand_dims(-1), aux = aux_dir.expand_dims(-1);
    // the split direction is not zero
    CORA_CHECK(orig.abs().sum().item() > 0, Error::wrong_value,
               [] { return std::string("split: orig_dir must not be zero"); });
    // aux_dir minus its part along orig_dir, as CORA computes it
    const Tensor length = orig.vector_norm(Tensor::Norm::two, -2, true);
    const Tensor part = aux.matrix_transpose().matmul(orig).divide(length);
    const Tensor perpendicular = aux - orig.multiply(part).divide(length);
    CORA_CHECK(perpendicular.abs().sum().item() > 0, Error::wrong_value,
               [] { return std::string("split: aux_dir must not be parallel to orig_dir"); });
    // end of input checks ---

    return split(perpendicular.squeeze(-1));
}

std::vector<Zonotope> Zonotope::split(const Tensor &a, double d) const {
    detail::InputChecks checks; // ---
    CORA_CHECK(c_.ndim() == 1, Error::not_supported, [] {
        return std::string("split: a split by a halfspace supports a single zonotope");
    });
    CORA_CHECK(is_vector(a, dim()) && a.ndim() == 1, Error::dimension_mismatch, [&] {
        return "split: a must be a vector of " + std::to_string(dim()) +
               " entries, got the "
               "shape " +
               shape_text(a.shape());
    });
    CORA_CHECK(a.abs().sum().item() > 0, Error::wrong_value,
               [] { return std::string("split: a must not be zero"); });
    // end of input checks ---

    // the plane's position along the new generator, in its units
    const Tensor column = a.expand_dims(-1);
    const auto [rest, new_gen] = aux_decompose(G_, aux_unit(column));
    const Tensor at = column.matrix_transpose();
    const double beta =
        (d - at.matmul(c_.expand_dims(-1)).item()) / at.matmul(new_gen.expand_dims(-1)).item();
    if (!(std::abs(beta) < 1)) return {*this};
    const auto [lower, upper] = aux_cut(c_, rest, new_gen, beta);
    return {lower, upper};
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
