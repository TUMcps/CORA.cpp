// testing - what the tests share: a check, a tolerance, a loop over the backends, the errors
//
// A test written against `Tensor` runs once per backend with `for_each_backend`, so a
// property is checked on Eigen, on libtorch, and on the GPU when there is one — the same
// source, which is what "written once" promises. `raises(f, Error::dimension_mismatch)` checks
// that a wrong input is refused with the right identifier, `refuses_all` a table of such calls
// with the function each message names; a `cora::ChecksScope off(false)`
// block runs a valid call without the checks. `test::long_tier()` guards the slow extra cases of a
// test, which only the nightly runs (label `long`).

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   13-December-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <functional>
#include <initializer_list>
#include <iostream>
#include <stdlib.h>
#include <string>
#include <vector>

#ifdef CORACPP_TORCH
#include <torch/torch.h>
#endif

namespace test {

inline int failures = 0;

/// True in the long tier (ctest label `long`, the nightly; CORACPP_TEST_LONG set): a test runs its
/// extra sizes, horizons and cases inside `if (test::long_tier()) { ... }`, and its main path
/// always.
inline bool long_tier() {
    const char *value = std::getenv("CORACPP_TEST_LONG");
    return value != nullptr && *value != '\0' && std::string(value) != "0";
}

inline void check(bool ok, const std::string &what) {
    if (!ok) {
        std::cerr << "FAIL: " << what << "\n";
        ++failures;
    }
}

inline bool close(double a, double b, double tol = 1e-9) {
    return std::abs(a - b) <= tol * (1.0 + std::max(std::abs(a), std::abs(b)));
}

/// Whether two tensors have the same shape and values up to `tol`.
inline bool close(const cora::Tensor &a, const cora::Tensor &b, double tol = 1e-9) {
    if (a.shape() != b.shape()) {
        return false;
    }
    const std::vector<double> x = a.data(), y = b.data();
    for (std::size_t i = 0; i < x.size(); ++i) {
        if (!close(x[i], y[i], tol)) {
            return false;
        }
    }
    return true;
}

inline bool close(const cora::Tensor &a, const std::vector<double> &values, double tol = 1e-9) {
    const std::vector<double> x = a.data();
    if (x.size() != values.size()) {
        return false;
    }
    for (std::size_t i = 0; i < x.size(); ++i) {
        if (!close(x[i], values[i], tol)) {
            return false;
        }
    }
    return true;
}

inline bool close(const cora::Tensor &a, std::initializer_list<double> values, double tol = 1e-9) {
    return close(a, std::vector<double>(values), tol);
}

/// Every backend this build and this machine offer, as `BackendScope` names them.
inline std::vector<std::string> backends() {
    std::vector<std::string> all{"eigen"};
#ifdef CORACPP_TORCH
    all.emplace_back("torch");
    if (torch::cuda::is_available()) {
        all.emplace_back("torch:cuda");
    }
#endif
    return all;
}

/// Runs `body(name)` with each backend set in turn; `check` messages carry the name.
template <class F>
void for_each_backend(F body) {
    for (const std::string &name : backends()) {
        const cora::BackendScope scope(name);
        body(name);
    }
}

/// The column (n, 1) of the given numbers, on the current backend.
inline cora::Tensor column(const std::vector<double> &v) {
    return cora::Tensor::from_data(v, {int64_t(v.size()), 1});
}

/// The vector (n) of the given numbers, on the current backend: a point as a set stores it, as the
/// center of a zonotope (#163).
inline cora::Tensor vec(const std::vector<double> &v) {
    return cora::Tensor::from_data(v, {int64_t(v.size())});
}

/// A random direction in n dimensions: standard normal entries.
inline std::vector<double> random_direction(cora::Rng &rng, int n) {
    std::vector<double> d(n);
    rng.normal(d.data(), d.size(), 1.0);
    return d;
}

/// The rows of member b of the vertices V (batch..., p, n), each a point of n numbers.
inline std::vector<std::vector<double>> vertex_rows(const cora::Tensor &V, std::size_t b = 0) {
    const auto n = static_cast<std::size_t>(V.size(-1)), p = static_cast<std::size_t>(V.size(-2));
    const std::vector<double> v = V.data();
    std::vector<std::vector<double>> rows;
    for (std::size_t k = 0; k < p; ++k) {
        const auto at = v.begin() + static_cast<std::ptrdiff_t>((b * p + k) * n);
        rows.emplace_back(at, at + static_cast<std::ptrdiff_t>(n));
    }
    return rows;
}

/// The largest value of d . x over the rows x of member b of the vertices V.
inline double vertex_support(const cora::Tensor &V, const std::vector<double> &d,
                             std::size_t b = 0) {
    double best = -HUGE_VAL;
    for (const std::vector<double> &x : vertex_rows(V, b)) {
        double s = 0;
        for (std::size_t i = 0; i < x.size(); ++i) {
            s += d[i] * x[i];
        }
        best = std::max(best, s);
    }
    return best;
}

/// The support function of any set along the host direction d, as a number.
inline double support(const cora::sets::ContSet &S, const std::vector<double> &d) {
    return S.support_function(vec(d)).data()[0];
}

/// Whether the convex hull of the vertices V (a single member) contains the set S: in 20 random
/// directions the vertices reach at least its support function, up to tol.
inline bool vertices_enclose(const cora::sets::ContSet &S, const cora::Tensor &V, cora::Rng &rng,
                             double tol = 1e-9) {
    bool ok = true;
    for (int k = 0; k < 20; ++k) {
        const std::vector<double> d = random_direction(rng, int(S.dim()));
        ok = ok && vertex_support(V, d) >= support(S, d) - tol;
    }
    return ok;
}

/// Whether calling f throws.
template <class F>
bool throws(F f) {
    try {
        f();
    } catch (const std::exception &) {
        return true;
    }
    return false;
}

/// Runs a test case, which must end without an error: one that leaves it is a failed check with the
/// case's name and the error on one line.
template <class F>
void run_case(const std::string &what, const F &f) {
    try {
        f();
    } catch (const std::exception &e) {
        std::string error = e.what();
        std::replace(error.begin(), error.end(), '\n', ' ');
        check(false, what + ": ends without an error, but there is " + error);
    }
}

/// Whether calling f raises a cora::Error with the identifier `id`.
template <class F>
bool raises(const F &f, cora::Error::Id id) {
    try {
        f();
    } catch (const cora::Error &e) {
        if (e.id() != id) {
            std::cerr << "  raised " << e.identifier() << " instead of "
                      << cora::Error::identifier(id) << ": " << e.what() << "\n";
        }
        return e.id() == id;
    } catch (const std::exception &e) {
        std::cerr << "  raised a non-CORA error: " << e.what() << "\n";
        return false;
    }
    return false;
}

/// Whether calling f raises a cora::Error with the identifier `id` and a message with `text`.
template <class F>
bool raises(const F &f, cora::Error::Id id, const std::string &text) {
    try {
        f();
    } catch (const cora::Error &e) {
        const bool named = std::string(e.what()).find(text) != std::string::npos;
        if (e.id() != id || !named) {
            std::cerr << "  raised " << e.identifier() << ": " << e.what() << ", not " << text
                      << "\n";
        }
        return e.id() == id && named;
    } catch (const std::exception &e) {
        std::cerr << "  raised a non-CORA error: " << e.what() << "\n";
        return false;
    }
    return false;
}

/// Whether calling f raises a cora::Error `id` whose message starts with the function the user
/// called, `name` ("ConZonotope.split: ..." or "ConZonotope.split (in ...): ...").
template <class F>
bool refuses(const F &f, cora::Error::Id id, const std::string &name) {
    try {
        f();
    } catch (const cora::Error &e) {
        const std::string message = e.message();
        const bool named =
            message.rfind(name + ": ", 0) == 0 || message.rfind(name + " (in ", 0) == 0;
        if (e.id() != id || !named) {
            std::cerr << "  raised " << e.what() << ", not " << cora::Error::identifier(id)
                      << " of " << name << "\n";
        }
        return e.id() == id && named;
    } catch (const std::exception &e) {
        std::cerr << "  raised a non-CORA error: " << e.what() << "\n";
        return false;
    }
    std::cerr << "  raised nothing, not " << cora::Error::identifier(id) << " of " << name << "\n";
    return false;
}

/// A call that is refused: what it tests, the call, the error and the function the message names.
struct Refusal {
    std::string what;
    std::function<void()> call;
    cora::Error::Id id;
    std::string name;
};

/// Checks every refusal of the table.
inline void refuses_all(const std::vector<Refusal> &calls) {
    for (const Refusal &r : calls) {
        check(refuses(r.call, r.id, r.name), r.what);
    }
}

#ifdef CORACPP_TORCH
/// Runs `body(options, name)` on libtorch on the CPU and, when there is one, on the GPU;
/// `name` is "cpu" or "gpu" for the messages.
template <class F>
void for_each_device(F body) {
    std::vector<torch::TensorOptions> options{torch::TensorOptions().dtype(torch::kDouble)};
    std::vector<std::string> names{"cpu"};
    if (torch::cuda::is_available()) {
        options.push_back(torch::TensorOptions().dtype(torch::kDouble).device(torch::kCUDA, 0));
        names.emplace_back("gpu");
    }
    const cora::BackendScope scope("torch");
    torch::manual_seed(7);
    for (std::size_t i = 0; i < options.size(); ++i) {
        body(options[i], names[i]);
    }
}
#endif

/// Sets the environment variable `name` to `value` (POSIX setenv; MSVC has _putenv_s instead, where
/// an empty value removes the variable).
inline void set_env(const char *name, const char *value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

/// Removes the environment variable `name`.
inline void unset_env(const char *name) {
#ifdef _WIN32
    _putenv_s(name, "");
#else
    unsetenv(name);
#endif
}

inline int finish(const std::string &what) {
    if (failures == 0) {
        std::cout << "all " << what << " tests passed\n";
    }
    return failures == 0 ? 0 : 1;
}

} // namespace test

// ---------------------------------------  END OF CODE  ---------------------------------------- //
