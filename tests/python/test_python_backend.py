"""test_python_backend - a backend written in Python (on NumPy) next to the built-in ones

Every operation of ops.def runs on the Python backend "npy" and on lean, and the results agree as the
table says (the same bits, a few ulps, the rounding of a sum or of a norm). Registering names what is
missing and refuses a taken name; an exception inside an operation, a result of the wrong shape or
dtype, and calls from threads of the library are reported as cora errors; NumPy arrays and a set
operation and a reach on the Python backend work like those on eigen.
"""

# Authors:       Claude Sonnet 5.5
# Written:       09-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA.cpp only: the Python package has no CORA counterpart.

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import threading
import unittest

import array_backend_numpy
import cora
import numpy as np
from array_backend_numpy import Arr
from cora._cora import _add_in_threads, _tensor_op


U = np.finfo(np.float64).eps / 2


class Equivalence(unittest.TestCase):
    # every operation of ops def has a case
    def test_every_operation_of_ops_def_has_a_case(self):
        names = {op["name"] for op in cora.tensor.tensor_ops()}
        self.assertEqual(names - set(cases()), set())

    # every operation agrees with lean
    def test_every_operation_agrees_with_lean(self):
        for info in cora.tensor.tensor_ops():
            for number, (arrays, numbers) in enumerate(cases()[info["name"]]):
                with self.subTest(info["name"], case=number):
                    self.agree(info, arrays, numbers)

    # one operation on the python backend against lean
    def agree(self, info, arrays, numbers):
        name = info["name"]
        reference, scale = self.reference(name, arrays, numbers, info["agreement"] == "sum")
        with cora.backend("npy"):
            got = _tensor_op(name, [a.view(Arr) for a in arrays], numbers)
        self.assertEqual(len(got), len(reference), name)
        for i, (r, g) in enumerate(zip(reference, got, strict=True)):
            if np.ndim(g) > 0:
                self.assertIsInstance(g, Arr, f"{name}: result {i} is an array of the backend")
            self.assertEqual(np.shape(g), np.shape(r), f"{name}: result {i}")
            self.close(
                info,
                np.asarray(r),
                np.asarray(g),
                None if scale is None else np.asarray(scale[i]),
                f"{name}, result {i}",
            )

    # the reference results, from lean or, where lean has none, from eigen
    def reference(self, name, arrays, numbers, with_scale):
        """The results on lean (on eigen where lean has none, as in the C++ test), and their scales."""
        for spec in ("lean", "eigen"):
            try:
                with cora.backend(spec):
                    reference = _tensor_op(name, arrays, numbers)
                    scale = _tensor_op(name, [np.abs(a) for a in arrays], numbers) if with_scale else None
                return reference, scale
            except (cora.errors.NotSupported, cora.errors.SpecialError):
                continue
        self.fail(f"{name}: neither lean nor eigen has it")

    # the agreement of the table
    def close(self, info, ref, got, scale, what):
        n = 12
        # the bound of the agreement
        kind, k = info["agreement"], info["k"]
        if kind == "exact":
            same = (ref.view(np.int64) == got.view(np.int64)) | (np.isnan(ref) & np.isnan(got))
            self.assertTrue(same.all(), f"{what}: the same bits as lean\n{ref}\n{got}")
            return
        # the bound of an entry, by kind of agreement
        ulp = np.spacing(np.abs(ref))
        bound = {
            "ulp": k * ulp,
            "sum": k * n * U * np.abs(scale if scale is not None else ref),
            "norm": k * n * U * np.max(np.abs(ref), initial=0.0),
        }[kind]
        ok = (np.abs(ref - got) <= bound) | (np.isnan(ref) & np.isnan(got))
        self.assertTrue(ok.all(), f"{what}: within the {kind} {k} bound\n{ref}\n{got}")


class Registering(unittest.TestCase):
    # the backend is listed by the core
    def test_the_backend_is_listed_by_the_core(self):
        self.assertIn("matmul", cora.BACKEND_CORE)
        self.assertEqual(len(set(cora.BACKEND_CORE)), len(cora.BACKEND_CORE))

    # a missing function is named
    def test_a_missing_function_is_named(self):
        class Lacking:
            array_type = Arr

            def add(self, a, b):
                return a + b

        with self.assertRaises(cora.errors.NotSupported) as raised:
            cora.register_backend("lacking")(Lacking)
        text = str(raised.exception)
        for name in ("matmul", "sin", "qr", "describe"):
            self.assertIn(name, text)
        self.assertNotIn(" add,", text)

    # every missing function is named
    def test_every_missing_function_is_named(self):
        class Nothing:
            array_type = Arr

        with self.assertRaises(cora.errors.NotSupported) as raised:
            cora.register_backend("nothing")(Nothing)
        for name in cora.BACKEND_CORE:
            self.assertIn(name, str(raised.exception))

    # a taken name is an error unless replaced
    def test_a_taken_name_is_an_error_unless_replaced(self):
        with self.assertRaises(ValueError):
            cora.register_backend("npy")(array_backend_numpy.NumpyBackend)
        with self.assertRaises(cora.errors.WrongValue) as raised:
            cora.register_backend("eigen", replace=True)(array_backend_numpy.NumpyBackend)
        self.assertIn("built in", str(raised.exception))
        cora.register_backend("npy", replace=True)(array_backend_numpy.NumpyBackend)
        with cora.backend("npy"):
            self.assertEqual(cora.current_backend(), "npy")

    # the array type must not be numpy or torch
    def test_the_array_type_must_not_be_numpy_or_torch(self):
        class Plain(cora.ArrayApiBackend):
            xp = np

        with self.assertRaises(cora.errors.WrongValue) as raised:
            cora.register_backend("plain")(Plain)
        self.assertIn("numpy", str(raised.exception))
        with self.assertRaises(cora.errors.WrongValue):
            cora.register_backend("notype")(type("NoType", (cora.ArrayApiBackend,), {}))

    # bad names and unknown backends
    def test_bad_names_and_unknown_backends(self):
        with self.assertRaises(cora.errors.WrongValue):
            cora.register_backend("")(array_backend_numpy.NumpyBackend)
        with self.assertRaises(cora.errors.WrongValue):
            cora.register_backend("a:b")(array_backend_numpy.NumpyBackend)
        with self.assertRaises(cora.errors.WrongValue) as raised:
            cora.backend("nonesuch").__enter__()
        self.assertIn("npy", str(raised.exception))

    # the device and options of the spec reach the class
    def test_the_device_and_options_of_the_spec_reach_the_class(self):
        @cora.register_backend("npy_spec", replace=True)
        class Spec(array_backend_numpy.NumpyBackend):
            """A backend that takes an option."""

            devices = ("cpu",)
            options = ("fast",)

        with cora.backend("npy_spec,fast"):
            self.assertEqual(cora.current_backend(), "npy_spec")
        with self.assertRaises(cora.errors.WrongValue) as raised:
            cora.backend("npy_spec,slow").__enter__()
        self.assertIn("slow", str(raised.exception))
        with self.assertRaises(cora.errors.WrongValue):
            cora.backend("npy_spec:gpu").__enter__()


class Errors(unittest.TestCase):
    # every test runs inside the backend
    def setUp(self):
        self.enterContext(cora.backend("npy"))

    # an exception in an operation is a cora error with its message
    def test_an_exception_in_an_operation_is_a_cora_error_with_its_message(self):
        @cora.register_backend("npy_fail", replace=True)
        class Failing(array_backend_numpy.NumpyBackend):
            def sin(self, x):
                raise ArithmeticError("the library broke")

            def cos(self, x):
                raise NotImplementedError("no cosine here")

            def tan(self, x):
                raise ValueError("a bad value")

        a = np.ones((2, 2)).view(Arr)
        with cora.backend("npy_fail"):
            with self.assertRaises(cora.CORAError) as raised:
                _tensor_op("sin", [a])
            self.assertIn("the library broke", str(raised.exception))
            self.assertIn("ArithmeticError", str(raised.exception))
            self.assertIn("npy_fail", str(raised.exception))
            # a NotImplementedError is NotSupported, a ValueError is WrongValue
            with self.assertRaises(cora.errors.NotSupported) as raised:
                _tensor_op("cos", [a])
            self.assertIn("no cosine here", str(raised.exception))
            with self.assertRaises(cora.errors.WrongValue):
                _tensor_op("tan", [a])
        # the other operations of the same backend still work
        with cora.backend("npy_fail"):
            self.assertEqual(_tensor_op("exp", [a])[0].shape, (2, 2))

    # a result of the wrong shape dtype or device is refused
    def test_a_result_of_the_wrong_shape_dtype_or_device_is_refused(self):
        @cora.register_backend("npy_wrong", replace=True)
        class Wrong(array_backend_numpy.NumpyBackend):
            def add(self, a, b):
                return a[:1]

            def subtract(self, a, b):
                return self.xp.astype(a - b, self.xp.float32)

            def multiply(self, a, b):
                result = a * b
                result.elsewhere = True
                return result

            def device_of(self, x):
                return "cuda:0" if getattr(x, "elsewhere", False) else "cpu"

            def sqrt(self, x):
                return x[0]

        a = np.ones((2, 2)).view(Arr)
        with cora.backend("npy_wrong"):
            with self.assertRaisesRegex(cora.errors.WrongValue, r"add returned an array of shape \(1, 2\)"):
                _tensor_op("add", [a, a])
            # the dtype, the shape of a reduction and the device are checked as well
            with self.assertRaisesRegex(cora.errors.WrongValue, "dtype float32, expected float64"):
                _tensor_op("subtract", [a, a])
            with self.assertRaisesRegex(cora.errors.WrongValue, "shape"):
                _tensor_op("sqrt", [a])
            with self.assertRaisesRegex(cora.errors.WrongValue, "device"):
                _tensor_op("multiply", [a, a])
            self.assertEqual(_tensor_op("exp", [a])[0].shape, (2, 2))

    # operands of two backends do not mix
    def test_operands_of_two_backends_do_not_mix(self):
        a = np.ones((2, 2))
        with self.assertRaises(cora.errors.WrongValue) as raised:
            _tensor_op("add", [a.view(Arr), a])
        self.assertIn("backend", str(raised.exception))


class Threads(unittest.TestCase):
    # threads of the library without the gil
    def test_threads_of_the_library_without_the_gil(self):
        a, b = np.arange(6.0).reshape(2, 3).view(Arr), np.ones((2, 3)).view(Arr)
        with cora.backend("npy"):
            results = _add_in_threads(a, b, 8)
        self.assertEqual(len(results), 8)
        for r in results:
            self.assertIsInstance(r, Arr)
            np.testing.assert_array_equal(r, np.arange(6.0).reshape(2, 3) + 1)

    # python threads call it at once
    def test_python_threads_call_it_at_once(self):
        a = np.arange(12.0).reshape(3, 4).view(Arr)
        outcomes = []

        def work():
            with cora.backend("npy"):
                z = cora.sets.Zonotope(a[0], a[1:])
                outcomes.append(np.asarray(z.linear_map(np.eye(4).view(Arr)).center))

        threads = [threading.Thread(target=work) for _ in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(len(outcomes), 6)
        for center in outcomes:
            np.testing.assert_array_equal(center, np.arange(4.0))


class Sets(unittest.TestCase):
    # every test runs inside the backend
    def setUp(self):
        self.enterContext(cora.backend("npy"))

    # a set operation returns arrays of the backend
    def test_a_set_operation_returns_arrays_of_the_backend(self):
        c, G = np.array([1.0, 2.0]).view(Arr), np.array([[0.5, 0.0], [0.0, 0.25]]).view(Arr)
        Z = cora.sets.Zonotope(c, G)
        self.assertIsInstance(Z.center, Arr)
        W = Z + cora.sets.Zonotope(c, G)
        self.assertIsInstance(W.generators, Arr)
        np.testing.assert_allclose(W.center, [2.0, 4.0])
        swap = np.array([[0.0, 1.0], [1.0, 0.0]]).view(Arr)
        np.testing.assert_allclose(Z.linear_map(swap).center, [2.0, 1.0])
        np.testing.assert_array_equal(Z.generators, G)

    # a reach on the python backend agrees with eigen
    def test_a_reach_on_the_python_backend_agrees_with_eigen(self):
        A = np.array([[-0.1, 1.0], [-1.0, -0.1]])
        X0 = (np.array([1.0, 0.0]), 0.1 * np.eye(2))
        with cora.backend("eigen"):
            reference = cora.dynamics.LinearSys(A).reach(
                cora.sets.Zonotope(*X0), time_step=0.1, t_final=0.5, taylor_terms=6
            )
            expected = [np.asarray(s.center) for s in reference.time_interval]
        R = cora.dynamics.LinearSys(A.view(Arr)).reach(
            cora.sets.Zonotope(X0[0].view(Arr), X0[1].view(Arr)), time_step=0.1, t_final=0.5, taylor_terms=6
        )
        self.assertEqual(len(R.time_interval), len(expected))
        for s, e in zip(R.time_interval, expected, strict=True):
            self.assertIsInstance(s.center, Arr)
            np.testing.assert_allclose(s.center, e, rtol=1e-9, atol=1e-12)

    # numpy arrays stay on eigen with a python backend registered
    def test_numpy_arrays_stay_on_eigen_with_a_python_backend_registered(self):
        with cora.backend("eigen"):
            Z = cora.sets.Zonotope(np.array([1.0, 2.0]), np.eye(2))
            self.assertNotIsInstance(Z.center, Arr)
            self.assertIs(type(Z.center), np.ndarray)

    # the constructors make arrays of the backend
    def test_the_constructors_make_arrays_of_the_backend(self):
        self.assertIsInstance(cora.Tensor([[1, 2], [3, 4]]), Arr)
        self.assertIsInstance(cora.Tensor.zeros(2, 3), Arr)
        self.assertIsInstance(cora.Tensor.eye(3), Arr)
        self.assertEqual(cora.Tensor.ones(2, 2).dtype, np.float64)

    # an integer array is taken as float64
    def test_an_integer_array_is_taken_as_float64(self):
        Z = cora.sets.Zonotope(np.array([1, 2]).view(Arr), np.eye(2, dtype=np.int64).view(Arr))
        self.assertEqual(Z.center.dtype, np.float64)


def cases():
    """The operands and numbers of every operation of ops.def, for each case that is run."""
    global _CASES
    if _CASES is None:
        _CASES = _make_cases()
    return _CASES


_CASES = None


# -----------------------------------------  AUXILIARY  ------------------------------------------ #


def _make_cases():
    """The cases: seeded operands, and for the comparisons operands that are equal in places."""
    # seeded operands, so that a failure repeats
    rng = np.random.default_rng(17)

    def m(*shape, lo=-1.0, hi=1.0):
        return rng.uniform(lo, hi, shape)

    def spd(n, batch=()):
        a = m(*batch, n, n)
        return a @ np.swapaxes(a, -1, -2) + n * np.eye(n)

    def well(n, batch=()):
        return m(*batch, n, n) + n * np.eye(n)

    c = {}
    a, b, z = m(3, 4), m(3, 1), m(2, 3, 4)
    # construction
    c["like"] = [([m(2, 2)], [1, 2, 3])]
    c["full"] = [([m(1, 1)], [2, 3, 0.1])]
    c["arange"] = [([m(1, 1)], [5])]
    c["eye"] = [([m(1, 1)], [4])]
    c["to"] = [([m(3, 2)], [])]
    c["data"] = [([m(3, 4)], [])]
    # the binary functions: with a number, broadcasting and a batch
    for name in ("add", "subtract", "multiply", "divide", "maximum", "minimum", "atan2", "less", "greater"):
        c[name] = [([a, m(3, 4)], [1.5]), ([a, b], []), ([z, a], []), ([b, z], [])]
    # comparisons need equal entries to say something
    for name in ("equal", "not_equal", "less_equal", "greater_equal"):
        tied = np.where(m(3, 4) > 0, a, a + 1.0)
        c[name] = [([a, tied], [0.0]), ([a, b], [])]
    c["divide"] = [([a, m(3, 4, lo=0.5, hi=2.0)], [1.5]), ([a, m(3, 1, lo=0.5, hi=2.0)], [])]
    # the functions with a domain
    c["pow"] = [([m(3, 4, lo=0.1, hi=3.0), m(3, 4)], [2.5])]
    c["remainder"] = [([m(3, 4, lo=-5, hi=5), m(3, 4, lo=0.5, hi=2.0) * np.where(m(3, 4) > 0, 1, -1)], [1.5])]
    # the range of each function that has a domain
    ranges = {
        "negative": (-3, 3),
        "abs": (-3, 3),
        "sign": (-3, 3),
        "floor": (-3, 3),
        "ceil": (-3, 3),
        "round": (-3, 3),
        "sqrt": (0, 9),
        "exp": (-5, 5),
        "log": (0.01, 50),
        "sin": (-6, 6),
        "cos": (-6, 6),
        "tan": (-1.2, 1.2),
        # the inverse functions stay inside their domain
        "asin": (-0.9, 0.9),
        "acos": (-0.9, 0.9),
        "atan": (-6, 6),
        "sinh": (-4, 4),
        "cosh": (-4, 4),
        "tanh": (-4, 4),
        "asinh": (-5, 5),
        "acosh": (1.1, 6),
        "atanh": (-0.9, 0.9),
        "square": (-3, 3),
        "sigmoid": (-6, 6),
    }
    # the rounding of halves, and the special values of the masks
    for name, (lo, hi) in ranges.items():
        c[name] = [([m(4, 5, lo=lo, hi=hi)], [])]
    halves = np.array([[0.5, -0.5, 1.5, -1.5, 2.5, 0.49999999999999994], [-0.0, 0.0, 2.0, -2.0, 0.3, -0.7]])
    c["round"].append(([halves], []))
    # zeros of both signs and the special values
    special = np.array([[0.0, -0.0, np.nan, np.inf, -np.inf, 1.0]])
    for name in ("isnan", "isinf", "isfinite"):
        c[name] = [([special], [])]
    c["sign"].append(([special[:, [0, 1, 3, 4, 5]]], []))
    # clipping and selection
    c["clip"] = [([m(3, 4, lo=-3, hi=3)], [-1.0, 1.5])]
    c["where"] = [([(m(3, 4) > 0).astype(float), a, m(3, 4)], []), ([(m(3, 1) > 0).astype(float), a, b], [])]
    for name in ("sum", "prod", "max", "min", "argmax", "argmin", "mean", "any", "all", "count_nonzero"):
        c[name] = [([z], [1, 0]), ([z], [-1, 1]), ([a], [0, 0])]
    c["any"].append(([(z > 0.5).astype(float)], [2, 0]))
    c["all"].append(([(z > -0.9).astype(float)], [2, 0]))
    ties = np.array([[1.0, 3.0, 3.0], [2.0, 2.0, 0.0]])
    c["argmax"].append(([ties], [1, 0]))
    c["argmin"].append(([ties], [1, 0]))
    c["cumsum"] = [([z], [1]), ([a], [0])]
    c["softmax"] = [([z], [-1]), ([a], [0])]
    # shape and selection
    c["reshape"] = [([z], [6, 4])]
    c["permute_dims"] = [([z], [2, 0, 1])]
    c["broadcast_to"] = [([b], [2, 3, 5])]
    c["slice"] = [([z], [2, 1, 4, 1]), ([a], [1, 0, 4, 2])]
    # indices are floats that hold integers
    c["take"] = [([a, np.array([2.0, 0.0, 2.0])], [0])]
    c["take_along_axis"] = [([a, np.array([[0.0, 3.0], [1.0, 1.0], [2.0, 0.0]])], [1])]
    c["concat"] = [([a, m(3, 4), m(3, 4)], [0]), ([a, m(3, 2)], [1])]
    # stacking and views
    c["stack"] = [([a, m(3, 4)], [0]), ([a, m(3, 4)], [2])]
    c["matrix_transpose"] = [([z], [])]
    c["expand_dims"] = [([a], [1])]
    c["squeeze"] = [([b], [1])]
    c["flip"] = [([z], [1])]
    c["tile"] = [([a], [2, 3])]
    c["diag"] = [([m(2, 4, 1)], [])]
    c["diagonal"] = [([m(2, 4, 4)], [])]
    c["tril"] = [([m(4, 4)], [0]), ([m(4, 4)], [-1])]
    c["triu"] = [([m(4, 4)], [0]), ([m(4, 4)], [1])]
    c["block_diag"] = [([m(2, 2), m(3, 3)], [])]
    keyed = np.array([[3.0, 1.0, 2.0, 1.0], [0.0, 5.0, 5.0, -1.0]])
    c["argsort"] = [([keyed], [1, 0]), ([keyed], [1, 1]), ([z], [2, 0])]
    # sorting with ties
    c["sort"] = [([keyed], [1, 0]), ([keyed], [1, 1])]
    c["topk"] = [([keyed], [2, 1, 1]), ([keyed], [2, 1, 0])]
    c["nonzero"] = [([np.array([0.0, 1.0, 0.0, 2.0, 3.0])], [])]
    # linear algebra
    c["matmul"] = [([m(3, 4), m(4, 5)], []), ([z, m(4, 2)], []), ([m(2, 1, 3, 4), m(5, 4, 2)], [])]
    c["solve"] = [([well(4), m(4, 2)], []), ([well(3, (2,)), m(3, 1)], [])]
    c["inv"] = [([well(4)], [])]
    c["lstsq"] = [([m(5, 3), m(5, 2)], [])]
    c["pinv"] = [([m(5, 3)], []), ([m(3, 5)], [])]
    c["matrix_rank"] = [([m(4, 4)], [])]
    # factorizations
    c["cholesky"] = [([spd(4)], []), ([spd(3, (2,))], [])]
    c["qr"] = [([m(5, 3)], []), ([m(3, 4)], [])]
    c["svd"] = [([m(5, 3)], []), ([m(3, 4)], [])]
    c["eigh"] = [([spd(4)], [])]
    # matrix functions
    c["trace"] = [([m(4, 4)], [])]
    c["kron"] = [([m(2, 3), m(3, 2)], [])]
    c["expm"] = [([0.4 * m(4, 4)], [])]
    image, kernel = m(3, 4, 5, 6), m(6, 2, 3, 3)
    # convolutions: strides, dilations, pads and groups
    c["conv2d"] = [([image, kernel], [2, 1, 1, 2, 1, 0, 2, 1, 2])]
    maps = np.asarray(_tensor_op_host("conv2d", [image, kernel], [2, 1, 1, 2, 1, 0, 2, 1, 2]))
    c["conv_transpose2d"] = [([maps, kernel], [2, 1, 1, 2, 1, 0, 2, 1, 2, 5, 6])]
    # norms, one per kind
    c["matrix_norm"] = [([z], [k]) for k in range(4)]
    c["vector_norm"] = [([z], [k, 1, 0]) for k in (0, 1, 2)]
    # the fused primitives of the zonotope: a center (n) and generator rows (m, n)
    M, ctr, G = m(4, 4), m(4), m(6, 4)
    lo = m(4, 4)
    hi = lo + np.abs(m(4, 4))
    c["zonotope_linear_map"] = [([M, ctr, G], [])]
    c["zonotope_interval_map"] = [([lo, hi, ctr, G], [])]
    c["zonotope_linear_combination"] = [([ctr, G, m(4), m(6, 4)], [])]
    c["interval_matmul"] = [([lo, hi, M], [])]
    c["matmul_interval"] = [([M, lo, hi], [])]
    # generator reduction
    c["girard_split"] = [([m(2, 11, 4)], [5])]
    c["abs_sum"] = [([m(2, 4, 9)], [])]
    c["abs_sum_rows"] = [([m(2, 9, 4)], [])]
    return c


def _tensor_op_host(name, arrays, numbers):
    """The result of an operation on lean, a single array."""
    with cora.backend("lean"):
        return _tensor_op(name, arrays, numbers)[0]


# ----------------------------------------  END OF CODE  ----------------------------------------- #
