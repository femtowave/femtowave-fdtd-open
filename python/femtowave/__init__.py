"""femtowave from Python: build a structure, run the open-space scene, get numpy arrays.

The package drives the solver executable (tools/build_v1.sh builds it); see python/README.md.
"""
from .structure import Structure, StructureError, VACUUM
from .openspace import OpenSpace, Result, FemtowaveError, find_binary, read_spectra

__all__ = ["Structure", "StructureError", "VACUUM", "OpenSpace", "Result", "FemtowaveError", "find_binary", "read_spectra"]
