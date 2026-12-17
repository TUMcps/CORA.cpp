// priv_vecalign - an orthogonal matrix that turns one vector in the direction of another
//
// The product T = H_x H_y of the Householder reflectors (LAPACK's dlarfg) of the unit vectors, the
// factors of their singular value decompositions U1 U2'. Where the first columns of the two
// reflectors differ in sign, T would turn y against x; the first coordinate of the middle is then
// reflected (T = H_x diag(-1, 1, ..., 1) H_y), so that T y / |y| = x / |x| always.
//
// Syntax:
//           Tensor T = priv_vecalign(x, y);
//
// Inputs:
//           x - the direction to turn to, a column (n, 1)
//           y - the vector to turn, a column (n, 1)
//
// Outputs:
//           T - orthogonal matrix (n, n) with T y / |y| = x / |x|
//
// See also: Ellipsoid::lplus, Ellipsoid::lmink_diff

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: global/functions/helper/sets/contSet/ellipsoid/vecalign.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "sets/ellipsoid/private/priv.h"

#include <cmath>
#include <cstdint>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Reflectors --------------------------------------------------------------------------------------

/// The length of the column u.
double aux_length(const Tensor &u) { return u.vector_norm(Tensor::Norm::two, -2).item(); }

/// The Householder reflector of LAPACK's dlarfg for the unit vector u (n, 1): I - tau v v' with
/// H u = beta e1, the identity if u has no entries below the first.
Tensor aux_reflector(const Tensor &u) {
    const int64_t n = u.shape()[0];
    const double alpha = u.slice(0, 0, 1).item();
    const double below = n > 1 ? aux_length(u.slice(0, 1, n)) : 0.0;
    if (below == 0.0) {
        return u.eye_like(n);
    }
    const double beta = -std::copysign(std::hypot(alpha, below), alpha);
    const Tensor tail = u.slice(0, 1, n) / (alpha - beta);
    const Tensor v = Tensor::concat({u.slice(0, 0, 1) * 0.0 + 1.0, tail}, 0);
    return u.eye_like(n) - v.matmul(v.matrix_transpose()) * ((beta - alpha) / beta);
}

/// The orthogonal matrix that turns the unit vector uy into the unit vector ux.
Tensor aux_turn(const Tensor &ux, const Tensor &uy) {
    const Tensor Hx = aux_reflector(ux), Hy = aux_reflector(uy);
    const Tensor T = Hx.matmul(Hy);
    if (T.matmul(uy).matrix_transpose().matmul(ux).item() >= 0.0) {
        return T;
    }
    const Tensor I = ux.eye_like(ux.shape()[0]);
    const Tensor flip = I - I.slice(1, 0, 1).matmul(I.slice(0, 0, 1)) * 2.0;
    return Hx.matmul(flip).matmul(Hy);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor priv_vecalign(const Tensor &x, const Tensor &y) {
    // 1. the identity if a vector is zero
    if (!(aux_length(x) > 0.0 && aux_length(y) > 0.0)) {
        return x.eye_like(x.shape()[0]);
    }
    // 2. the reflectors of the unit vectors, the right way round
    return aux_turn(x / aux_length(x), y / aux_length(y));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
