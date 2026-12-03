"""A pytest plugin that runs Makani's own tests with the HD networks in place of the dense ones.

With ``-p makani_swap``, Makani's registry answers ``SFNO``, ``FCN3`` and ``FCN3.1`` with the HD
network, so Makani's unmodified trainer, checkpoint and serial-versus-distributed tests exercise
HD. The run fails if no HD network was built, so a swap that silently does nothing cannot pass.
"""

from collections import Counter

from makani.models import model_registry

built = Counter()


def _builder(name, network):
    def build(*args, **kwargs):
        built[name] += 1
        return network(*args, **{"hd_basis": 3, **kwargs})
    return build


_registry = model_registry._model_registry
for _name in ("SFNO", "FCN3", "FCN3.1"):
    if _name in _registry:
        _registry[_name] = _registry["HD-" + _name] = _builder(_name, _registry["HD-" + _name].load())
    else:
        _registry.pop("HD-" + _name, None)


def pytest_sessionfinish(session, exitstatus):
    if exitstatus == 0 and not built:
        session.exitstatus = 1


def pytest_terminal_summary(terminalreporter):
    terminalreporter.write_line(f"HD networks built in place of the dense ones: {dict(built)}")
