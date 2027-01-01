// split - a zonotope cut into zonotopes that together cover it
//
// One pair per coordinate of the box (no argument); the pair of halves (c - g/2 and c + g/2, g
// halved) of the box or of the generator N of the reduced zonotope; the pair of the direction
// split, whose generators lose their part along dir, which becomes the generator of the pieces; for
// a plane both pieces, or Z alone if it misses Z. The bundles cut the box around Z in an
// orthonormal basis with dir / |dir| first and keep Z as a member, so they lose nothing beside the
// cut. The generators of the box are indexed by coordinate, so a flat coordinate does not shift the
// index.
//
// Syntax:
//           pieces = Z.split();
//           [Z1, Z2] = Z.split(N);
//           [Z1, Z2] = Z.split(N, max_order);
//           [Z1, Z2] = Z.split(dir);
//           [Z1, Z2] = Z.split(orig_dir, aux_dir);
//           [B1, B2] = Z.split_bundle(dir);
//           pieces = Z.split(a, d);
//
// Inputs:
//           Z - a zonotope of dimension n, not a batch except for N
//           N - a coordinate of the box around Z, 0-based; with max_order a generator of Z
//             reduced to that order
//           max_order - the order Z is reduced to first, at least 1
//           dir - the normal of the cutting plane through the center (n)
//           orig_dir - the direction that the plane is cut along (n)
//           aux_dir - the plane is normal to aux_dir minus its part along orig_dir (n)
//           a - the normal of the plane a'x = d (n)
//           d - the offset of the plane a'x = d
//
// Outputs:
//           pieces - the pieces that cover Z, or the box
//           Z1 - the first piece
//           Z2 - the second piece
//           B1 - the bundle of the first piece, on the side of -dir
//           B2 - the bundle of the second piece
//
// See also: split_first_gen, split_longest_gen, reduce

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       03-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/split.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/format.h"
#include "global/gram_schmidt.h"
#include "sets/cont_set/private/priv_check_data.h"
#include "sets/zonotope/private/priv.h"

#include <cmath>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Boxes and cuts ----------------------------------------------------------------------------------

/// The box around Z as a zonotope with a generator for every coordinate, even a flat one.
Zonotope aux_box(const Zonotope &Z) {
    const Interval I = Z.interval();
    return priv_untied({I.center(), I.half_width().expand_dims(-1).diag()}, Z.has_ids());
}

/// An orthonormal basis (n, n) as rows, the first one dir / |dir|.
Tensor aux_basis(const Tensor &dir) {
    std::vector<double> flat;
    for (const std::vector<double> &row : gram_schmidt(dir.data())) {
        flat.insert(flat.end(), row.begin(), row.end());
    }
    return Tensor::like(dir, flat, {dir.numel(), dir.numel()});
}

/// The unit vector of dir (n, 1).
Tensor aux_unit(const Tensor &dir) {
    return dir.divide(dir.vector_norm(Tensor::Norm::two, -2, true));
}

/// The generator rows without their part along the unit vector u (n, 1), and the generator (n) with
/// the sum of the absolute parts, alignedVal * u.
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


// Steps -------------------------------------------------------------------------------------------

/// The part of aux_dir perpendicular to orig_dir: aux_dir minus its part along
/// orig_dir, as a column.
Tensor aux_perpendicular(const Tensor &orig_dir, const Tensor &aux_dir) {
    const Tensor orig = orig_dir.expand_dims(-1), aux = aux_dir.expand_dims(-1);
    const Tensor length = orig.vector_norm(Tensor::Norm::two, -2, true);
    const Tensor part = aux.matrix_transpose().matmul(orig).divide(length);
    return aux - orig.multiply(part).divide(length);
}

/// The reduced zonotope, whose generators are the ones that can be cut; N must be one of them.
Zonotope aux_reduced(const Zonotope &self, int64_t N, int max_order) {
    const Zonotope reduced = self.reduce(max_order);
    if (!(N >= 0 && N < reduced.nr_generators())) {
        CORA_FAIL(Error::wrong_value, "the generator " + std::to_string(N) + " is not in [0, " +
                                          std::to_string(reduced.nr_generators()) +
                                          ") of the reduced zonotope");
    }
    return reduced;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::split are wrong.
void aux_check_inputs(const Zonotope &self, int64_t N) {
    if (!(N >= 0 && N < self.dim())) {
        CORA_FAIL(Error::wrong_value, "the coordinate " + std::to_string(N) + " is not in [0, " +
                                          std::to_string(self.dim()) + ")");
    }
}

/// Raises if the inputs of Zonotope::split are wrong.
void aux_check_inputs(int max_order) {
    if (!(max_order >= 1)) {
        CORA_FAIL(Error::wrong_value,
                  "max_order must be at least 1, got " + std::to_string(max_order));
    }
}

/// Raises if the inputs of Zonotope::split are wrong.
void aux_check_inputs(const Zonotope &self, const Tensor &c, const Tensor &dir) {
    if (!(c.ndim() == 1)) {
        CORA_FAIL(Error::not_supported,
                  std::string("a split by a direction supports a single zonotope"));
    }
    if (!(is_vector(dir, self.dim()) && dir.ndim() == 1)) {
        CORA_FAIL(Error::dimension_mismatch, "dir must be a vector of " +
                                                 std::to_string(self.dim()) +
                                                 " entries, got the "
                                                 "shape " +
                                                 shape_text(dir.shape()));
    }
    if (!(dir.abs().sum().item() > 0)) {
        CORA_FAIL(Error::wrong_value, std::string("dir must not be zero"));
    }
}

/// Raises if the inputs of Zonotope::split are wrong.
void aux_check_split_directions(const Zonotope &self, const Tensor &orig_dir,
                                const Tensor &aux_dir) {
    if (!(orig_dir.ndim() == 1 && is_vector(orig_dir, self.dim()) && aux_dir.ndim() == 1 &&
          is_vector(aux_dir, self.dim()))) {
        CORA_FAIL(Error::dimension_mismatch, ([&] {
                      // both directions must be (dim) vectors, or the split is undefined
                      return "the directions must be vectors of " + std::to_string(self.dim()) +
                             " entries";
                  })());
    }
    // the split direction is not zero
    if (!(orig_dir.expand_dims(-1).abs().sum().item() > 0)) {
        CORA_FAIL(Error::wrong_value, std::string("orig_dir must not be zero"));
    }
    if (!(aux_perpendicular(orig_dir, aux_dir).abs().sum().item() > 0)) {
        CORA_FAIL(Error::wrong_value, std::string("aux_dir must not be parallel to orig_dir"));
    }
}

/// Raises if the inputs of Zonotope::split are wrong.
void aux_check_split_plane(const Zonotope &self, const Tensor &c, const Tensor &a) {
    if (!(c.ndim() == 1)) {
        CORA_FAIL(Error::not_supported,
                  std::string("a split by a halfspace supports a single zonotope"));
    }
    if (!(is_vector(a, self.dim()) && a.ndim() == 1)) {
        CORA_FAIL(Error::dimension_mismatch, "a must be a vector of " + std::to_string(self.dim()) +
                                                 " entries, got the "
                                                 "shape " +
                                                 shape_text(a.shape()));
    }
    if (!(a.abs().sum().item() > 0)) {
        CORA_FAIL(Error::wrong_value, std::string("a must not be zero"));
    }
}


// Checks ------------------------------------------------------------------------------------------

/// Raises for a matrix zonotope.
void aux_check_vectors(const Zonotope &self) {
    if (self.elem_rank() == 2) {
        CORA_FAIL(Error::not_supported, std::string("not for a matrix zonotope"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

// By coordinate or generator ----------------------------------------------------------------------

std::pair<Zonotope, Zonotope> Zonotope::split(int64_t N) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_vectors(*this);
        aux_check_inputs(*this, N);
        priv_check_range({c_, G_});
    }

    // 1. the halves of the box, which has a generator for every coordinate
    return priv_split_generator(aux_box(*this), N);
}

std::vector<std::pair<Zonotope, Zonotope>> Zonotope::split() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_vectors(*this);
    }

    // 1. the box, which has a generator for every coordinate
    const Zonotope box = aux_box(*this);
    // 2. the halves of the box along each coordinate
    std::vector<std::pair<Zonotope, Zonotope>> pieces;
    // 3. room for one pair per coordinate
    pieces.reserve(dim());
    // 4. split along each coordinate
    for (int64_t N = 0; N < dim(); ++N) {
        pieces.push_back(priv_split_generator(box, N));
    }
    // 5. pieces
    return pieces;
}

std::pair<Zonotope, Zonotope> Zonotope::split(int64_t N, int max_order) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_vectors(*this);
        aux_check_inputs(max_order);
    }

    // 1. the generators of the reduced zonotope are the ones that can be cut
    const Zonotope reduced = aux_reduced(*this, N, max_order);
    // 2. halves
    return priv_split_generator(reduced, N);
}


// By a plane --------------------------------------------------------------------------------------

std::pair<Zonotope, Zonotope> Zonotope::split(const Tensor &dir) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_vectors(*this);
        aux_check_inputs(*this, c_, dir);
    }

    // 1. generators without the part along the direction, and the new generator along it
    const auto [rest, new_gen] = aux_decompose(G_, aux_unit(dir.expand_dims(-1)));
    // 2. halves, all their generators new factors
    const auto [lower, upper] = aux_cut(c_, rest, new_gen, 0.0);
    return {priv_untied(lower, has_ids()), priv_untied(upper, has_ids())};
}

std::pair<ZonoBundle, ZonoBundle> Zonotope::split_bundle(const Tensor &d) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_vectors(*this);
        aux_check_inputs(*this, c_, broadcast_operand(d));
    }

    // 1. a direction with the axes of the elements
    const Tensor dir = broadcast_operand(d);

    // 2. an orthonormal basis as rows, the unit vector of the direction first
    const Tensor basis = aux_basis(dir);
    // 3. the halves of the box around the zonotope in this basis
    const auto [lower, upper] =
        priv_split_generator(aux_box(with_tensor_shape(*this, {}).linear_map(basis)), 0);
    // 4. each turned back, with the zonotope as the other member
    const Tensor back = basis.matrix_transpose();
    return {ZonoBundle({*this, lower.linear_map(back)}),
            ZonoBundle({*this, upper.linear_map(back)})};
}

std::pair<Zonotope, Zonotope> Zonotope::split(const Tensor &orig_dir, const Tensor &aux_dir) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_vectors(*this);
        aux_check_split_directions(*this, orig_dir, aux_dir);
    }

    // 1. aux_dir minus its part along orig_dir
    const Tensor perpendicular = aux_perpendicular(orig_dir, aux_dir);
    // 2. halves: split by the perpendicular direction
    return split(perpendicular.squeeze(-1));
}

std::vector<Zonotope> Zonotope::split(const Tensor &a, double d) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_vectors(*this);
        aux_check_split_plane(*this, c_, a);
    }

    // 1. the normal as a column
    const Tensor column = a.expand_dims(-1);
    // 2. generators without the part along the normal, and the new generator along it
    const auto [rest, new_gen] = aux_decompose(G_, aux_unit(column));
    // 3. the normal as a row
    const Tensor at = column.matrix_transpose();
    // 4. the plane's position along the new generator, in its units
    const double beta =
        (d - at.matmul(c_.expand_dims(-1)).item()) / at.matmul(new_gen.expand_dims(-1)).item();
    // 5. the plane misses the zonotope: nothing to split
    if (!(std::abs(beta) < 1)) {
        return {*this};
    }
    // 6. the two halves
    const auto [lower, upper] = aux_cut(c_, rest, new_gen, beta);
    // 7. pieces, all their generators new factors
    return {priv_untied(lower, has_ids()), priv_untied(upper, has_ids())};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
