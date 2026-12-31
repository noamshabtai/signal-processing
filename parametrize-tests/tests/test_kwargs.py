import types

import parametrize_tests.kwargs


def test_setattr_kwargs(config_dir):
    module = types.ModuleType("module")
    parametrize_tests.kwargs.setattr_kwargs("kwargs", config_dir, module)
    assert hasattr(module, "kwargs_kwargs")
