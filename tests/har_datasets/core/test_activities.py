from __future__ import annotations

import json
import subprocess
import sys

import pytest

from har_datasets.core import vocabulary
from har_datasets.core.activities import ACTIVITIES, ACTIVITY_GROUPS, activity_group


def test_every_activity_has_a_known_group():
    assert set(ACTIVITIES.values()) <= set(ACTIVITY_GROUPS)
    assert activity_group("jogging") == "running" and activity_group("running") == "running"
    with pytest.raises(KeyError, match=r"add it to har_datasets\.core\.activities\.ACTIVITIES"):
        activity_group("moonwalking")


def test_the_table_lives_in_its_own_module():
    """The activity table moved out of the vocabulary module, which keeps the modality and site registries."""
    assert not hasattr(vocabulary, "ACTIVITIES") and not hasattr(vocabulary, "activity_group")
    code = "import json, sys; import har_datasets.core.activities; print(json.dumps(sorted(sys.modules)))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    loaded = {m for m in json.loads(out.stdout) if m.startswith("har_datasets")}
    assert loaded == {"har_datasets", "har_datasets.core", "har_datasets.core.activities", "har_datasets.core.lazy"}
