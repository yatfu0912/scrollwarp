"""Opt-in native loop. Default builds install a pure-Python package."""
import os

from setuptools import setup

extensions = []
if os.getenv("SCROLLWARP_NATIVE") == "1":
    from pybind11.setup_helpers import Pybind11Extension
    extensions.append(Pybind11Extension(
        "scrollwarp._grid", ["scrollwarp/grid.cpp"], cxx_std=17,
        extra_compile_args=["/fp:precise"] if os.name == "nt"
                           else ["-O3", "-ffp-contract=off", "-fno-math-errno"],
    ))
setup(ext_modules=extensions)
