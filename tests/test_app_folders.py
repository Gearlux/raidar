"""The files a host app reads from this package lie in the module named after that app.

rederai, curaitor and annotaide each find a package's files through an entry point that names one module, and read the
folder that module lies in (rederai its workspace types and ``sources/``, curaitor its types and ``sources/``,
annotaide its graph templates). Naming that module after the app (``<package>.rederai``, ``<package>.curaitor``,
``<package>.annotaide``) lets a reader of the tree see which app reads a folder without opening ``pyproject.toml``.

The entry points are read from the INSTALLED distribution, where the apps read them: an editable install made before
a folder was renamed still names the old module, and fails here until the project is installed again
(``aisland setup``).
"""

from importlib import import_module
from importlib.metadata import distribution
from pathlib import Path
from typing import List, Tuple

import pytest

#: The distribution whose entry points are checked.
DISTRIBUTION = "raidar"
#: Each entry-point group a host app reads a package's files through, and the app's name.
APP_GROUPS = {"rederai.workspaces": "rederai", "curaitor.workspaces": "curaitor", "annotaide.templates": "annotaide"}


def _app_points() -> List[Tuple[str, str]]:
    """``(group, module)`` of each entry point of this distribution in a host app's group."""
    points = distribution(DISTRIBUTION).entry_points
    return sorted((point.group, point.value) for point in points if point.group in APP_GROUPS)


def test_the_distribution_ships_files_to_a_host_app() -> None:
    assert _app_points(), f"{DISTRIBUTION} declares no entry point in {sorted(APP_GROUPS)}"


@pytest.mark.parametrize(("group", "module"), _app_points())
def test_the_module_a_host_app_reads_is_named_after_the_app(group: str, module: str) -> None:
    app = APP_GROUPS[group]
    assert module.rsplit(".", 1)[-1] == app, (
        f"{DISTRIBUTION}'s {group} entry point names {module}; the module {app} reads is named {app} "
        "(install the project again with `aisland setup` if the source tree already says so)"
    )
    file = import_module(module).__file__
    assert file is not None and Path(file).parent.name == app
