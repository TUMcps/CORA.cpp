// priv_inverse - the operand of an operation from its value, in CORALean's order at nearest
//
// Each inverse narrows the range `prev` of the operand to the values that can give a value in `t`;
// none where the function takes no value of `t`. The result may be empty (lo > hi).
//
// Syntax:
//           std::optional<Iv> a = priv_inverse_power(k, t, prev);
//           Iv a = priv_inverse_periodic(op, t, prev);
//
// See also: priv_tighten_float.h, priv_tighten_tree.h

// Authors:       Claude Sonnet 5.6, Claude Opus 5.6
// Written:       22-December-2026
// Last update:   28-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper
// CORA.cpp only: a helper of the C++ class, shared by its files
// CORALean: Specification/SyntaxTree/Operations/PeriodicFloat.lean

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/expr/private/priv_dyn_expr.h"
#include "global/nearest_interval.h"

#include <optional>

namespace cora::sets {

/// pi at nearest, both ends 2 acos(0) (piFloat).
double priv_pi();

/// The roots +-r with r in [a, b] or [b, a] that the sign of prev allows.
Iv priv_signed_roots(double a, double b, const Iv &prev);

/// The roots of a power k >= 1 of prev that reach t; none where t is below the even range.
std::optional<Iv> priv_inverse_power(int k, const Iv &t, const Iv &prev);

/// The squares of t >= 0 within prev; none for a negative t.
std::optional<Iv> priv_inverse_sqrt(const Iv &t, const Iv &prev);

/// log(t) within prev, the bound of prev where the logarithm is not certified.
std::optional<Iv> priv_inverse_exp(const Iv &t, const Iv &prev);

/// The inverse of atan: tan of t where t is inside (-pi/2, pi/2), within prev.
std::optional<Iv> priv_inverse_atan(const Iv &t, const Iv &prev);

/// The operand of sin, cos or tan: the two branches of the inverse, shifted by periods.
Iv priv_inverse_periodic(tensor::DynNode::Op op, const Iv &t, const Iv &prev);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
