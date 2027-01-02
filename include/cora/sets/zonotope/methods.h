// methods - the methods of the operations of a zonotope that are chosen by name
//
// One table per operation (cora/global/methods.h): the operation calls the method of the given name
// from it, and an own method is added to it.
//
// Syntax:
//           methods::zonotope_reduce().add(name, f);
//           methods::zonotope_reduce().add(name, f, doc, replace);
//
// Inputs:
//           name - the name of the method: letters, digits, '_', '-' and '.'
//           f - the method, f(Z, order) for a reduction
//           doc - its description for help and choices; optional, default: none
//           replace - whether an own method of this name is replaced; optional, default: false
//
// See also: Zonotope::reduce, cora/global/methods.h, cora::help("register")

// Authors:       Claude Opus 5.6
// Written:       30-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA chooses its methods by fixed strings.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/methods.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/mask.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include <variant>
#include <vector>

#include <optional>
#include <string>

namespace cora::sets::methods {

/// The further arguments of Zonotope::reduce, for the methods that take them.
struct ReductionArguments {
    /// The order as given; a fraction for the methods of reduce_takes_fraction.
    double order = 1;
    /// The length of the first filter.
    std::optional<int> filter_length1;
    /// The length of the second filter.
    std::optional<int> filter_length2;
    /// The method of clustering.
    int option = 1;
};

/// The methods of Zonotope::reduce: a zonotope that contains Z with at most `order` generators per
/// dimension. Of an own one the dimension and the number of generators are checked.
Methods<Zonotope(const Zonotope &Z, int order, const ReductionArguments &options)> &
zonotope_reduce();

/// Whether the order of this method of Zonotope::reduce may be a fraction.
bool reduce_takes_fraction(const std::string &name);

/// The methods of Zonotope::reduce_under_approx: a zonotope inside Z with at most order * n
/// generators. Of an own one the dimension, the number of generators and that it stays in the box
/// of Z are checked.
Methods<Zonotope(const Zonotope &Z, double order)> &zonotope_reduce_under_approx();

/// What Zonotope::contains is asked about.
using ContainsOperand =
    std::variant<const Tensor *, const Zonotope *, const Interval *, const Ellipsoid *>;

/// The methods of Zonotope::contains. Of an own one the number of flags and, where it says yes, the
/// box are checked, not the answer itself.
Methods<Mask(const Zonotope &Z, const ContainsOperand &S, double tol)> &zonotope_contains();

/// A method of Zonotope::mink_diff.
using Difference = Methods<Zonotope(const Zonotope &Z, const Zonotope &S)>;

/// The methods of Zonotope::mink_diff. Of an own one the dimension and NaN are checked; it is not
/// proved to lie inside or around the difference.
Difference &zonotope_mink_diff();

/// The methods of Zonotope::unite. Of an own one the dimension, NaN and that its box holds the
/// boxes of the sets are checked.
Methods<Zonotope(const std::vector<Zonotope> &all, std::optional<int> order)> &zonotope_unite();

/// The methods of Zonotope::intersect. Of an own one the dimension and NaN are checked, not that it
/// contains the intersection.
Methods<Zonotope(const Zonotope &Z1, const Zonotope &Z2)> &zonotope_intersect();

/// The methods of Zonotope::ellipsoid. Of an own one the dimension and NaN are checked, not that it
/// lies around or inside Z.
Methods<Ellipsoid(const Zonotope &Z)> &zonotope_ellipsoid();

/// The methods of Zonotope::enclose_points. Of an own one the dimension, NaN and that its box holds
/// the points are checked.
Methods<Zonotope(const Tensor &points)> &zonotope_enclose_points();

/// The methods of Zonotope::polytope. Of an own one the dimension and NaN are checked, not that it
/// holds Z.
Methods<Polytope(const Zonotope &Z)> &zonotope_polytope();

/// The methods of Zonotope::intersect_strip by name. Of an own one the dimension and NaN are
/// checked, not that it holds the intersection.
Methods<Zonotope(const Zonotope &Z, const Tensor &C, const Tensor &phi, const Tensor &y)> &
zonotope_intersect_strip();

} // namespace cora::sets::methods

// ---------------------------------------  END OF CODE  ---------------------------------------- //
