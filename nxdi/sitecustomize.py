import importlib.abc
import importlib.util
import sys

from nxdi import patches


class PatchAfterLoad(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name not in patches.PATCHES:
            return None
        # the real spec, found without this finder
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(name)
        finally:
            sys.meta_path.insert(0, self)
        exec_module = spec.loader.exec_module

        # load the module, then patch it
        def exec_and_patch(module):
            exec_module(module)
            patches.apply(name, module)

        spec.loader.exec_module = exec_and_patch
        return spec


sys.meta_path.insert(0, PatchAfterLoad())
