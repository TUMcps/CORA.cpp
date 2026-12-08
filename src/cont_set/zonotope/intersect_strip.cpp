// intersect_strip - a zonotope that contains the intersection with the strips |C x - y| <= phi
//
// The result contains the intersection for every gain lambda; the method chooses it. "normGen"
// weighs the generators against the strip widths; "alamo-FRad" and "bravo" use the first strip
// only. The gain of "wang-FRad" is built from G G' of the zonotope itself, so it is not the optimal
// gain of [4], but every gain gives an enclosure.
//
// Syntax:
//           Zres = Z.intersect_strip(C, phi, y);
//           Zres = Z.intersect_strip(C, phi, y, method);
//           Zres = Z.intersect_strip(C, phi, y, lambda);
//           Zres = Z.intersect_strip(C, phi, y, aux);
//
// Inputs:
//           Z - a zonotope of dimension n
//           C - the strip normals (k, n)
//           phi - the strip half-widths (k)
//           y - the strip offsets (k)
//           method - how the gain lambda is chosen (optional):
//             "normGen" (default)   from the lengths of the generators and the strip widths [1]
//             "alamo-FRad"          [3], first strip only
//             "bravo"               [5], first strip only
//             "wang-FRad"           [4], with the observer aux
//             "svd"                 Error::not_supported
//             "radius"              Error::not_supported
//             "alamo-volume"        Error::not_supported
//           lambda - a given gain (n, k), used as it is
//           aux - the matrices E, F, A, C of an observer, for "wang-FRad"
//
// Outputs:
//           Zres - the zonotope with center c + lambda (y - C c) and generators
//             [(I - lambda C) G, lambda diag(phi)]
//
// See also: intersect, enclose
//
// References:
//    [1] V. T. H. Le, C. Stoica, T. Alamo, E. F. Camacho, D. Dumur. "Zonotope-based set-membership
//        estimation for multi-output uncertain systems", ISIC 2013, pp. 212-217.
//    [2] A. Alanwar, J. J. Rath, H. Said, M. Althoff. "Distributed set-based observers using
//        diffusion strategies", Journal of the Franklin Institute, 2023.
//    [3] T. Alamo, J. M. Bravo, E. F. Camacho. "Guaranteed state estimation by zonotopes",
//        Automatica 41(6), 2005, pp. 1035-1043.
//    [4] Y. Wang, V. Puig, G. Cembrano. "Set-membership approach and Kalman observer based on
//        zonotopes for discrete-time descriptor systems", Automatica 93, 2018, pp. 435-443.
//    [5] J. M. Bravo, T. Alamo, E. F. Camacho. "Bounded error identification of systems with
//        time-varying parameters", IEEE TAC 51(7), 2006, pp. 1144-1150.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/intersectStrip.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/zonotope/private/priv.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Gains -------------------------------------------------------------------------------------------

/// The zonotope for the gain lambda (n, k).
Zonotope aux_from_lambda(const Zonotope &Z, const Tensor &phi, const Tensor &C, const Tensor &y,
                         const Tensor &lambda) {
    const Tensor &c = Z.center().expand_dims(-1);
    const Tensor c_new = c + lambda.matmul(y - C.matmul(c));
    const Tensor I = c.eye_like(Z.dim());
    const Tensor G_new =
        Tensor::concat({(I - lambda.matmul(C)).matmul(Z.generators().matrix_transpose()),
                        lambda.matmul(phi.diag())},
                       -1);
    return Zonotope(c_new.squeeze(-1), G_new.matrix_transpose());
}

/// The gain "normGen": G G' C' (C G G' C' + diag(phi^2))^-1.
Tensor aux_gain_norm_gen(const Zonotope &Z, const Tensor &C, const Tensor &phi) {
    const Tensor &G = Z.generators().matrix_transpose();
    const Tensor GG = G.matmul(G.matrix_transpose());
    const Tensor numerator = GG.matmul(C.matrix_transpose());
    const Tensor den = C.matmul(numerator) + phi.square().diag();
    return numerator.matmul(den.inv());
}

/// The gain "alamo-FRad" for one strip: G G' c1' / (c1 G G' c1' + phi1^2).
Tensor aux_gain_alamo_frad(const Zonotope &Z, const Tensor &C, const Tensor &phi) {
    const Tensor &G = Z.generators().matrix_transpose();
    const Tensor GG = G.matmul(G.matrix_transpose());
    const Tensor c1 = C.slice(-2, 0, 1);
    const Tensor numerator = GG.matmul(c1.matrix_transpose());
    return numerator.divide(c1.matmul(numerator) + phi.slice(-2, 0, 1).square());
}

/// The gain "wang-FRad": R C' (C R C' + F F')^-1 with R = A G G' A' + E E'.
Tensor aux_gain_wang_frad(const Zonotope &Z, const Tensor &C, const Zonotope::StripObserver &aux) {
    const Tensor &G = Z.generators().matrix_transpose();
    const Tensor P = G.matmul(G.matrix_transpose());
    const Tensor Rbar =
        aux.A.matmul(P).matmul(aux.A.matrix_transpose()) + aux.E.matmul(aux.E.matrix_transpose());
    const Tensor S = aux.C.matmul(Rbar).matmul(aux.C.matrix_transpose()) +
                     aux.F.matmul(aux.F.matrix_transpose());
    const Tensor gain = Rbar.matmul(aux.C.matrix_transpose()).matmul(S.inv());
    // the observer's output matrix must fit the strips for the gain to
    priv_check_gain(Z.dim(), C, gain, "intersect_strip");
    return gain;
}


// Bravo -------------------------------------------------------------------------------------------

/// The zonotope of "bravo" for the first strip: of the zonotope itself and one candidate per
/// generator that crosses the strip, the one of least det(G G'), the first on a tie.
Zonotope aux_bravo(const Zonotope &Z, const Tensor &C, const Tensor &phi, const Tensor &y) {
    const Tensor &G = Z.generators().matrix_transpose(), &p = Z.center().expand_dims(-1);
    const int64_t n = Z.dim(), m = G.shape().back();
    const Tensor c1 = C.slice(-2, 0, 1), phi1 = phi.slice(-2, 0, 1), y1 = y.slice(-2, 0, 1);
    const Tensor along = c1.matmul(G); // (1, m): the strip's row against each generator
    const double limit = 1e10 * machine_eps(G.dtype());
    const std::vector<double> a = along.data();
    // det(G G') is the product of the squared singular values, and 0 for fewer generators than rows
    const auto volume = [&](const Tensor &Gk) {
        return m < n ? 0.0 : Gk.svd()[1].square().prod(-2).item();
    };
    Zonotope best = Z;
    double least = volume(G);
    for (int64_t j = 0; j < m; ++j) {
        if (!(std::abs(a[j]) > limit)) {
            continue; // the candidate is Z itself, no better than it
        }
        const Tensor gj = G.slice(-1, j, j + 1), aj = along.slice(-1, j, j + 1);
        // every generator minus its share along g_j, and g_j scaled to the width of the strip
        const Tensor shifted = G - gj.matmul(along.divide(aj));
        const Tensor at_j = G.arange_like(m).equal(G.full_like({1}, double(j))).reshape({1, m});
        const Tensor T =
            Tensor::where(at_j, gj.multiply(phi1.divide(aj)).broadcast_to(G.shape()), shifted);
        const Tensor v = p + gj.multiply((y1 - c1.matmul(p)).divide(aj));
        const double vol = volume(T);
        if (vol < least) {
            least = vol;
            best = Zonotope(v.squeeze(-1), T.matrix_transpose());
        }
    }
    return best;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::intersect_strip are wrong.
void aux_check_inputs(const Zonotope &self, const Tensor &C, const Tensor &phi, const Tensor &y,
                      const std::string &method) {
    priv_check_strip(self.dim(), C, phi, y, "intersect_strip");
    // the methods, and which of them are supported
    const bool known = method == "normGen" || method == "svd" || method == "radius" ||
                       method == "alamo-FRad" || method == "alamo-volume" ||
                       method == "wang-FRad" || method == "bravo";
    if (!(known)) {
        CORA_FAIL(Error::wrong_value, "intersect_strip: unknown method '" + method + "'");
    }
    if (!(method != "svd" && method != "radius" && method != "alamo-volume")) {
        CORA_FAIL(Error::not_supported,
                  "intersect_strip: the method '" + method + "' needs an " +
                      (method == "alamo-volume" ? "enumeration of the generator subsets"
                                                : "unconstrained optimizer"));
    }
    if (!(method != "wang-FRad")) {
        CORA_FAIL(Error::wrong_value,
                  std::string("intersect_strip: the method 'wang-FRad' needs the matrices E, F, A, "
                              "C of the observer: pass a StripObserver"));
    }
    if (!(method == "normGen" || method == "bravo" || C.shape()[0] == 1)) {
        CORA_FAIL(Error::special_error, "intersect_strip: '" + method + "' is for a single strip");
    }
    if (!(method != "bravo" || self.center().ndim() == 1)) {
        CORA_FAIL(Error::not_supported, ([] {
                      // a single strip: the other methods differ in the gain only
                      return std::string(
                          "intersect_strip: 'bravo' chooses among candidates per zonotope; it "
                          "supports a single zonotope, not a batch");
                  })());
    }
}

/// Raises if the inputs of Zonotope::intersect_strip are wrong.
void aux_check_inputs(const Zonotope &self, const Tensor &C, const Tensor &phi, const Tensor &y,
                      const Tensor &lambda) {
    // a given gain: any matrix of the right size gives an enclosure
    priv_check_strip(self.dim(), C, phi, y, "intersect_strip");
    priv_check_gain(self.dim(), C, lambda, "intersect_strip");
}

/// Raises if the inputs of Zonotope::intersect_strip are wrong.
void aux_check_inputs(const Zonotope &self, const Tensor &C, const Tensor &phi, const Tensor &y,
                      const Zonotope::StripObserver &aux) {
    // the gain of "wang-FRad" from the observer's matrices
    priv_check_strip(self.dim(), C, phi, y, "intersect_strip");
    priv_check_observer(self.dim(), aux, "intersect_strip");
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zonotope Zonotope::intersect_strip(const Tensor &C, const Tensor &phi, const Tensor &y,
                                   const std::string &method) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, C, phi, y, method);
    }

    // 1. "bravo" builds the zonotope itself; the others differ in the gain only
    if (method == "bravo") {
        if (C.shape()[0] > 1) {
            warn("CORA:contSet", "intersect_strip: 'bravo' only uses the first strip");
        }
        return aux_bravo(*this, C, phi.expand_dims(-1), y.expand_dims(-1));
    }
    // 2. the gains run on columns (k, 1)
    const Tensor phi_c = phi.expand_dims(-1);
    // 3. zonotope: intersected with the strip by the gain of the method
    return aux_from_lambda(*this, phi_c, C, y.expand_dims(-1),
                           method == "normGen" ? aux_gain_norm_gen(*this, C, phi_c)
                                               : aux_gain_alamo_frad(*this, C, phi_c));
}

Zonotope Zonotope::intersect_strip(const Tensor &C, const Tensor &phi, const Tensor &y,
                                   const Tensor &lambda) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, C, phi, y, lambda);
    }

    // 1. zonotope: intersected with the strip by the given gain
    return aux_from_lambda(*this, phi.expand_dims(-1), C, y.expand_dims(-1), lambda);
}

Zonotope Zonotope::intersect_strip(const Tensor &C, const Tensor &phi, const Tensor &y,
                                   const StripObserver &aux) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, C, phi, y, aux);
    }

    // 1. gain: from the observer's matrices
    const Tensor lambda = aux_gain_wang_frad(*this, C, aux);
    // 2. zonotope: intersected with the strip by that gain
    return aux_from_lambda(*this, phi.expand_dims(-1), C, y.expand_dims(-1), lambda);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
