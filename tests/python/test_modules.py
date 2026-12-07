"""test_modules - the modules of the package: every name has one home, which says so in its repr and pickle
"""

# Authors:       Claude Sonnet 5.5
# Written:       07-December-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import importlib
import inspect
import pickle
import types
import unittest

import cora


class Homes(unittest.TestCase):
    def test_every_name_has_exactly_one_home(self):
        homes = {}
        for module in HOMES:
            for name in importlib.import_module(module).__all__:
                homes.setdefault(name, []).append(module)
        twice = {name: where for name, where in homes.items() if len(where) > 1 and name != "Tensor"}
        self.assertEqual(twice, {})
        # Tensor is the one exception: the package's and the module's
        self.assertEqual(homes["Tensor"], ["cora", "cora.tensor"])

    def test_the_base_module_holds_no_sets_dynamics_or_networks(self):
        for module in HOMES[1:]:
            home = importlib.import_module(module)
            for name in home.__all__:
                if name != "Tensor" and not isinstance(getattr(home, name), types.ModuleType):
                    self.assertNotIn(name, cora.__all__, f"{name} belongs to {module}, not to cora")
                    self.assertFalse(hasattr(cora, name), f"cora.{name}: the name lives in {module}")

    # a name that a module exports says that module, never the compiled one
    def test_every_exported_name_resolves_and_says_where_it_lives(self):
        for module in HOMES:
            home = importlib.import_module(module)
            for name in home.__all__:
                thing = getattr(home, name)
                if isinstance(thing, types.ModuleType) or not hasattr(thing, "__module__"):
                    continue
                # the home module, or a file inside its package for Python code; never the compiled module
                where = thing.__module__
                if module == "cora":
                    self.assertIn(where, ("cora", "cora.tensor"), f"cora.{name}")
                else:
                    self.assertTrue(
                        where == module or where.startswith(module + "."), f"{module}.{name}: {where}"
                    )
                self.assertFalse(where.startswith("cora._cora"), f"{module}.{name} says {where}")

    def test_the_compiled_classes_print_their_home(self):
        self.assertIn("cora.sets.Zonotope", repr(cora.sets.Zonotope))
        self.assertIn("cora.dynamics.LinearSys", repr(cora.dynamics.LinearSys))
        self.assertIn("cora.nn.NeuralNetwork", repr(cora.nn.NeuralNetwork))
        self.assertIn("cora.specification.Specification", repr(cora.specification.Specification))
        self.assertEqual(cora.sets.Zonotope.__qualname__, "Zonotope")

    def test_classes_and_functions_pickle_by_their_home(self):
        # compiled functions are not picklable with every pybind11, so only classes and Python functions
        for thing in (cora.sets.Zonotope, cora.dynamics.LinearSys, cora.plotting.plot, cora.tensor.sin,
                      cora.Rng, cora.errors.DimensionMismatch):
            self.assertIs(pickle.loads(pickle.dumps(thing)), thing)

    def test_the_old_flat_names_are_gone(self):
        # the sets, the systems, the network, the functions and Expr are not in the base module
        flat = ["Zonotope", "LinearSys", "NeuralNetwork", "plot", "plus", "eye", "zeros", "ones", "randn",
                "sin", "Specification", "mat_exp", "register_algorithm", "tensor_ops", "Expr"]
        for name in flat:
            self.assertFalse(hasattr(cora, name), f"cora.{name} is still there")
        # the factories stand on the class only
        for name in ("eye", "zeros", "ones", "randn"):
            self.assertFalse(hasattr(cora.tensor, name), f"cora.tensor.{name} is still there")
            self.assertTrue(callable(getattr(cora.Tensor, name)))

    def test_tensor_is_both_in_cora_and_in_cora_tensor(self):
        self.assertIs(cora.Tensor, cora.tensor.Tensor)

    def test_the_submodules_come_with_the_package(self):
        # importing cora imports them all, nn.rl included
        for name in ("sets", "dynamics", "nn", "plotting", "specification", "tensor", "errors"):
            self.assertIsInstance(getattr(cora, name), types.ModuleType)
        self.assertIsInstance(cora.nn.rl, types.ModuleType)

    def test_the_compiled_module_adds_nothing_public(self):
        public = {name for module in HOMES for name in importlib.import_module(module).__all__}
        for name, thing in vars(importlib.import_module("cora._cora")).items():
            if inspect.isclass(thing) and not name.startswith("_") and thing.__module__ != "cora._cora":
                self.assertTrue(name in public or thing.__module__.startswith("cora._cora"), name)


class WithoutTorch(unittest.TestCase):
    def test_a_torch_only_name_says_it_needs_libtorch(self):
        if cora.has_torch:
            self.skipTest("this build has libtorch")
        for module, name in ((cora.nn, "Loss"), (cora.nn.rl, "Td3Agent")):
            with self.assertRaisesRegex(cora.errors.Install, "libtorch"):
                getattr(module, name)

    def test_the_torch_names_are_exported_with_libtorch_only(self):
        self.assertEqual("Loss" in cora.nn.__all__, cora.has_torch)
        self.assertEqual("Td3Agent" in cora.nn.rl.__all__, cora.has_torch)


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

HOMES = ["cora", "cora.sets", "cora.dynamics", "cora.nn", "cora.nn.rl", "cora.tensor", "cora.specification",
         "cora.plotting"]


# run the tests
if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
