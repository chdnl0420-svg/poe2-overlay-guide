import pytest

@pytest.mark.parametrize("persistent", [False,True])
def test_lock_overlay_publication(tmp_path,monkeypatch,persistent):
    from play_runtime import poe2_local_reflex_bot as bot
    dest=tmp_path/"overlay.json"
    monkeypatch.setattr(bot,"DEBUG_BOXES_FILE",dest)
    replace=bot.os.replace
    calls=[]
    def busy(src,dst):
        calls.append(dst)
        if persistent or len(calls)==1:
            raise PermissionError()
        replace(src,dst)
    monkeypatch.setattr(bot.os,"replace",busy)
    assert bot.write_json_safe(dest,{"iceLocked":True}) is not persistent
    assert calls==[dest,dest]
    assert dest.exists() is not persistent
