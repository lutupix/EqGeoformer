from setuptools import setup
from Cython.Build import cythonize
import numpy

setup(
    ext_modules = cythonize("EqGeoformer/data/algos.pyx", force=True),
    include_dirs=[numpy.get_include()]
)
