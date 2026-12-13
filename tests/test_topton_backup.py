import pytest

from deploy.topton.nas_relay import manifest


SID = "a" * 64
BASE = f"{SID}  config\n{SID}  snapshots/{SID}\n"


def test_only_publish_selected_snapshot():
    pack = "data/aa/" + SID
    result = manifest(BASE + f"{SID}  snapshots/{'b'*64}\n{SID}  {pack}", SID)
    assert set(result) == {"config", "snapshots/" + SID, pack}


@pytest.mark.parametrize("extra", [
    f"{SID}  config", f"{SID}  ../secret", f"{SID}  keys/other",
    f"{SID}  data/aa/{SID} --help", "invalid  index/" + SID,
])
def test_refuse_unsafe_objects(extra):
    with pytest.raises(ValueError):
        manifest(BASE + extra, SID)


def test_refuse_missing_snapshot():
    with pytest.raises(ValueError):
        manifest(BASE, "b" * 64)
