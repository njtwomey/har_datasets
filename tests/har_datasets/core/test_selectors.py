from __future__ import annotations

import pytest

from har_datasets.core.selectors import (
    check_names,
    is_activity,
    is_channel,
    is_modality,
    is_placement,
    is_site,
)


def test_vocabulary_checks():
    assert is_modality("acc") and is_modality("acc_lp") and not is_modality("gyroo")
    assert is_site("wrist") and not is_site("wirst")
    assert is_placement("wrist_left") and not is_placement("wrist_up")
    assert is_channel("wrist.acc.q") and not is_channel("wrist.acc") and not is_channel("wirst.acc.x")
    assert is_activity("walking") and is_activity("stairs") and not is_activity("walkng")


def test_typos_raise_and_absent_names_warn():
    present = {"acc", "gyro"}
    assert check_names("modalities", None, present, known=is_modality, where="X") == []
    assert check_names("modalities", ["acc"], present, known=is_modality, where="X") == []
    with pytest.raises(ValueError, match=r"X: unknown modalities \['gyroo'\]"):
        check_names("modalities", ["acc", "gyroo", "mag"], present, known=is_modality, where="X")
    with pytest.warns(UserWarning, match=r"X: modalities \['mag'\] not in this dataset"):
        assert check_names("modalities", ["acc", "mag"], present, known=is_modality, where="X") == ["mag"]
    with pytest.warns(UserWarning, match="axes"):  # no vocabulary: an absent name can only warn
        assert check_names("axes", "q", {"x"}, known=None, where="X") == ["q"]
