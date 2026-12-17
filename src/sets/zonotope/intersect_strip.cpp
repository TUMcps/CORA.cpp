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
//             "alamo-volume"        [3], the gain of least volume bound (a linear program over
//                                   the n- and (n-1)-subsets of the generators), first strip only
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
// Last update:   17-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/intersectStrip.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/zonotope/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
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
    priv_check_gain(Z.dim(), C, gain);
    return gain;
}


// Alamo's volume ----------------------------------------------------------------------------------

/// The gain "alamo-volume" for the first strip: the lambda of least bound a |1 - c1 lambda| +
/// sum_i b_i |v_i' lambda| on the volume, a from the n-subsets of the generators, v_i and b_i the
/// normal and the bound of each (n-1)-subset [3]; a linear program in (lambda, r, z).
Tensor aux_gain_alamo_volume(const Zonotope &Z, const Tensor &C, const Tensor &phi) {
    const HostZonotope H = priv_host_zonotope(Z);
    const int64_t n = H.n;
    const std::vector<double> c1 = C.slice(-2, 0, 1).data();
    const double phi1 = phi.slice(-2, 0, 1).item(), scale = std::pow(2.0, double(n));
    // the generators of a subset as an n x k row-major matrix
    const auto columns = [&](const std::vector<int64_t> &S, std::size_t at, int64_t k) {
        std::vector<double> Q(std::size_t(n * k));
        for (int64_t r = 0; r < n; ++r) {
            for (int64_t j = 0; j < k; ++j) {
                Q[std::size_t(r * k + j)] = H.G[std::size_t(r * H.m + S[at + std::size_t(j)])];
            }
        }
        return Q;
    };
    double a = 0.0;
    const std::vector<int64_t> full = priv_zonotope_subsets(H.m, n);
    for (std::size_t at = 0; at < full.size(); at += std::size_t(n)) {
        a += scale * std::abs(priv_zonotope_determinant(columns(full, at, n), n));
    }
    // the (n-1)-subsets: one for n = 1, whose cross product is 1
    std::vector<double> b, normals;
    const std::vector<int64_t> faces = priv_zonotope_subsets(H.m, n - 1);
    const std::size_t count = n == 1 ? 1 : faces.size() / std::size_t(n - 1);
    for (std::size_t s = 0; s < count; ++s) {
        const std::vector<double> v =
            priv_zonotope_cross(columns(faces, s * std::size_t(n - 1), n - 1), n);
        double length = 0.0;
        for (const double x : v) {
            length += x * x;
        }
        length = std::sqrt(length);
        if (length == 0.0) {
            continue; // dependent generators bound no volume
        }
        b.push_back(scale * phi1 * length);
        for (const double x : v) {
            normals.push_back(x / length);
        }
    }
    // the program min a r + b'z s.t. |1 - c1 lambda| <= r, |v_i' lambda| <= z_i, row by row
    const int64_t nz = int64_t(b.size()), vars = n + 1 + nz;
    LinProg lp;
    lp.n = int(vars);
    lp.f.assign(std::size_t(vars), 0.0);
    lp.f[std::size_t(n)] = a;
    std::copy(b.begin(), b.end(), lp.f.begin() + n + 1);
    const auto row = [&](double sign, const double *v, int64_t slack, double rhs) {
        std::vector<double> r(std::size_t(vars), 0.0);
        for (int64_t j = 0; j < n; ++j) {
            r[std::size_t(j)] = sign * v[j];
        }
        r[std::size_t(slack)] = -1.0;
        lp.Aineq.insert(lp.Aineq.end(), r.begin(), r.end());
        lp.bineq.push_back(rhs);
    };
    // the rows of r, then those of each z_i
    row(-1.0, c1.data(), n, -1.0);
    row(1.0, c1.data(), n, 1.0);
    for (int64_t i = 0; i < nz; ++i) {
        row(1.0, normals.data() + i * n, n + 1 + i, 0.0);
        row(-1.0, normals.data() + i * n, n + 1 + i, 0.0);
    }
    const LinProgResult res = linprog(lp);
    if (res.status != LinProgResult::Status::optimal) {
        CORA_FAIL(Error::not_converged, std::string("'alamo-volume': the linear program of the "
                                                    "gain has no solution"));
    }
    return Tensor::like(C, std::vector<double>(res.x.begin(), res.x.begin() + n), {n, 1});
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
    priv_check_strip(self.dim(), C, phi, y);
    // the methods, and which of them are supported
    const bool known = method == "normGen" || method == "svd" || method == "radius" ||
                       method == "alamo-FRad" || method == "alamo-volume" ||
                       method == "wang-FRad" || method == "bravo";
    if (!(known)) {
        CORA_FAIL(Error::wrong_value, "unknown method '" + method + "'");
    }
    if (!(method != "svd" && method != "radius")) {
        CORA_FAIL(Error::not_supported,
                  "the method '" + method + "' needs an unconstrained optimizer");
    }
    if (!(method != "wang-FRad")) {
        CORA_FAIL(Error::wrong_value,
                  std::string("the method 'wang-FRad' needs the matrices E, F, A, "
                              "C of the observer: pass a StripObserver"));
    }
    if (!(method == "normGen" || method == "bravo" || C.shape()[0] == 1)) {
        CORA_FAIL(Error::special_error, "'" + method + "' is for a single strip");
    }
    if (!((method != "bravo" && method != "alamo-volume") || self.center().ndim() == 1)) {
        CORA_FAIL(Error::not_supported, ([] {
                      // a single strip: the other methods differ in the gain only
                      return std::string(
                          "intersect_strip: 'bravo' and 'alamo-volume' choose per zonotope; they "
                          "support a single zonotope, not a batch");
                  })());
    }
}

/// Raises if the inputs of Zonotope::intersect_strip are wrong.
void aux_check_inputs(const Zonotope &self, const Tensor &C, const Tensor &phi, const Tensor &y,
                      const Tensor &lambda) {
    // a given gain: any matrix of the right size gives an enclosure
    priv_check_strip(self.dim(), C, phi, y);
    priv_check_gain(self.dim(), C, lambda);
}

/// Raises if the inputs of Zonotope::intersect_strip are wrong.
void aux_check_inputs(const Zonotope &self, const Tensor &C, const Tensor &phi, const Tensor &y,
                      const Zonotope::StripObserver &aux) {
    // the gain of "wang-FRad" from the observer's matrices
    priv_check_strip(self.dim(), C, phi, y);
    priv_check_observer(self.dim(), aux);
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
            warn(Warning::ignored_input, "'bravo' only uses the first strip");
        }
        return aux_bravo(*this, C, phi.expand_dims(-1), y.expand_dims(-1));
    }
    // 2. the gains run on columns (k, 1)
    const Tensor phi_c = phi.expand_dims(-1);
    // 3. zonotope: intersected with the strip by the gain of the method
    const Tensor lambda = method == "normGen"        ? aux_gain_norm_gen(*this, C, phi_c)
                          : method == "alamo-volume" ? aux_gain_alamo_volume(*this, C, phi_c)
                                                     : aux_gain_alamo_frad(*this, C, phi_c);
    return aux_from_lambda(*this, phi_c, C, y.expand_dims(-1), lambda);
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
