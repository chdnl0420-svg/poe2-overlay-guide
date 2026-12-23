from play_runtime.story_travel import route, choose, label


def test_exact_map_titles_without_panel_detection(monkeypatch):
    import numpy as np
    from types import SimpleNamespace
    from play_runtime import story_travel as story
    frame = np.zeros((576,960,3),np.uint8)
    visible = set()
    calls = []
    def title(v, expected):
        calls.append(expected)
        return expected == ("세계","순간이동","세계 탐험")[v[30,480,0]]
    monkeypatch.setattr(story.panels,"_map_title",title)
    monkeypatch.setattr(story.panels,"close_point",lambda v,x,y: x==612)
    monkeypatch.setattr(story,"detect_ui_headers",lambda v: SimpleNamespace(visible_panels=visible))
    assert story.world_map(frame)
    count = len(calls)
    frame[250,400] = 255
    assert not story.waypoint_menu(frame) and len(calls)==count
    frame[30,480] = 1
    assert story.waypoint_menu(frame) and not story.world_map(frame)
    visible.add("inventory")
    assert not story.waypoint_menu(frame)
    visible.clear()
    frame[30,480] = 2
    assert not story.world_map(frame) and not story.waypoint_menu(frame)


def test_current_objective_extends_only_matching_hop():
    from play_runtime.story_travel import story_goal
    agent = dict(currentZone="지구라트 야영지", goalText="밀림 유적",
                 questObjective="아자크 습지대로 이동")
    assert story_goal(agent) == "아자크 습지대"
    assert story_goal(dict(agent, questObjective="")) == "밀림 유적"
    assert story_goal(dict(agent, goalText="마틀란 수로")) != "아자크 습지대"


def test_guarded_open_world_scans_then_approaches(monkeypatch,tmp_path):
    import numpy as np
    from types import SimpleNamespace
    from play_runtime import computer, story_travel as story
    frame = np.zeros((576,960,3),np.uint8)
    shot = dict(gameHwnd=3,imageHeight=576,imageWidth=960,cropWidth=960,cropHeight=576)
    agent = dict(running=True,mode="UI_OPEN_SAFE_PAUSE",currentZone="지구라트 야영지",
                 goalText="밀림 유적",lastHpRatio=1)
    info = {"live":{"guard":False}}
    monkeypatch.setattr(story,"read",lambda p: agent if p.name.startswith("reflex") else info)
    monkeypatch.setattr(story,"log_event",lambda *a,**kw: None)
    monkeypatch.setattr(computer.bot,"game_window_matches",lambda s: True)
    monkeypatch.setattr(computer.bot,"estimate_hp_mp_ratio_bgr",lambda v: (1,1))
    monkeypatch.setattr(story,"world_map",lambda v: True)
    rows = iter([[],["밀림 유적"]])
    monkeypatch.setattr(story,"tooltip",lambda *a: next(rows))
    app = SimpleNamespace(manual=False,storage="",inventory_opened=False,passive_open=False,
                          cards={},farm_hover=None,ready=lambda: True,capture=lambda: (shot,frame),
                          _waypoint_markers=lambda v: [(200,300)],stop=SimpleNamespace(wait=lambda s: False),
                          story_pointer=lambda s,p,eligible: eligible(),
                          close_accidental_waypoint=lambda s,v,eligible,**kw: eligible())
    live = SimpleNamespace(computer=app,root=tmp_path,gold_target=None,protected=False,
                           order=SimpleNamespace(stage=""),stop=SimpleNamespace(is_set=lambda: False),
                           messages=SimpleNamespace(empty=lambda: True))
    t = story.StoryTravel()
    assert not t.adopt_world(live,agent,None,shot,frame)
    info["live"]["guard"] = True
    assert t.adopt_world(live,agent,None,shot,frame) and t.phase=="world"
    assert t.tick(live,agent,None) and t.confirmed=={"밀림 유적"}
    assert t.tick(live,agent,None) and t.phase=="approach"


def test_story_capture_geometry_and_fresh_click(monkeypatch):
    import numpy as np
    from types import SimpleNamespace
    from play_runtime import computer, story_travel as story
    raw = np.zeros((520,960,3), np.uint8)
    shot = dict(imageWidth=960,imageHeight=520,gameHwnd=7,cropX=20,cropY=30,
                cropWidth=1920,cropHeight=1040)
    normalized, frame = story.story_frame(shot,raw)
    assert frame.shape == (576,960,3) and shot["imageHeight"] == 520
    assert story.story_frame(dict(shot,imageHeight=576),raw) == (None,None)
    assert story.story_frame(dict(shot,cropHeight=1152),raw) == (None,None)
    assert story.story_frame(dict(shot,imageHeight=519),raw[:-1]) == (None,None)
    calls = []
    app = SimpleNamespace(ready=lambda: True,capture=lambda: (shot,raw))
    monkeypatch.setattr(computer.bot,"game_window_matches",lambda s: True)
    monkeypatch.setattr(computer.bot,"smooth_click",
                        lambda fn,x,y,**kw: fn("click",dict(x=x,y=y,button="left")))
    monkeypatch.setattr(computer.bot,"call_worker",lambda n,a: calls.append(a) or {"ok":True})
    def click():
        return computer.GameComputer.story_pointer(app,normalized,(480,288),lambda: True,
                                                  lambda v: v.shape == frame.shape)
    assert click() and calls == [dict(x=980,y=550,button="left")]
    app.capture = lambda: (dict(shot,imageHeight=576,cropHeight=1152),frame)
    assert not click() and len(calls) == 1


def test_live_hop_over_history():
    assert route("밀림 유적", "들끓는 불모지") == ["들끓는 불모지"]
    assert not route("밀림 유적", "들끓는 불모지 · 아자크 습지대")


def test_story_close_requires_same_x_on_fresh_frame(monkeypatch):
    import numpy as np
    from types import SimpleNamespace
    from play_runtime import computer, story_travel as story
    app = object.__new__(computer.GameComputer)
    app.stop = SimpleNamespace(is_set=lambda: False)
    app.manual = False
    app.ready = lambda: True
    shot = dict(gameHwnd=3,imageHeight=520,imageWidth=960,cropWidth=960,cropHeight=520)
    raw = np.zeros((520,960,3),np.uint8)
    raw[24:35,594:605,2] = 200
    original, frame = story.story_frame(shot,raw)
    app.capture = lambda: (shot,raw)
    calls = []
    monkeypatch.setattr(story,"world_map",lambda v: True)
    monkeypatch.setattr(computer.bot,"game_window_matches",lambda s: True)
    monkeypatch.setattr(computer.bot,"smooth_click",
                        lambda fn,x,y,**kw: fn("click",dict(x=x,y=y,button="left")))
    monkeypatch.setattr(computer.bot,"call_worker",lambda n,a: calls.append(a) or {"ok":True})
    def close():
        return app.close_accidental_waypoint(original,frame,lambda: True,world=True)
    assert close() and calls == [dict(x=599,y=29,button="left")]
    raw.fill(0)
    assert not close()
    raw[24:35,607:618,2] = 200
    assert not close() and len(calls) == 1


def test_story_walk_rechecks_exits_and_limits_steps(monkeypatch):
    import numpy as np
    from types import SimpleNamespace
    from play_runtime import computer, story_travel as story
    frame = np.zeros((576,960,3),np.uint8)
    app = object.__new__(computer.GameComputer)
    app.story_until = 12
    app.safe_field = lambda v: True
    app._find_waypoint = lambda v: None
    monkeypatch.setattr(story,"detect_ui_headers",lambda v: SimpleNamespace(visible_panels=set()))
    monkeypatch.setattr(story,"log_event",lambda *a,**kw: None)
    monkeypatch.setattr(computer.bot,"build_interaction_zones_bgr",
                        lambda v: SimpleNamespace(forbidden=np.zeros(v.shape[:2],bool)))
    monkeypatch.setattr(computer.bot,"ground_label_at",lambda *a: False)
    exits = [(340,268)]
    monkeypatch.setattr(computer.bot,"detect_zone_portal_exits_bgr",lambda v: exits)
    t = story.StoryTravel()
    t.origin, t.phase = "지구라트 야영지","approach"
    t.path, t.confirmed = ["밀림 유적"], {"밀림 유적"}
    t.steps, t.next_step, t.deadline = 0,0,10
    clicks = []
    def pointer(shot,point,eligible,verify):
        assert point != exits[0] and verify(frame)
        exits.append(point)
        assert not verify(frame)
        exits.pop()
        clicks.append(point)
        return True
    app.story_pointer = pointer
    monkeypatch.setattr(story,"time",SimpleNamespace(monotonic=lambda: now))
    for now in (1,1.1,3,5,7,10):
        assert t.advance(app,{},frame,lambda: True,now)
    assert len(clicks)==3 and not t.phase and not app.story_until


def test_guard_transition_keeps_map_owned_without_input(monkeypatch,tmp_path):
    from types import SimpleNamespace
    from play_runtime import story_travel as story
    t = story.StoryTravel()
    t.origin, t.goal = "지구라트 야영지","밀림 유적"
    t.phase, t.deadline, t.path, t.confirmed = "world",4,[t.goal],set()
    app = SimpleNamespace(story_until=5,manual=False,storage="",inventory_opened=False,
                          passive_open=False,cards={},farm_hover=None)
    live = SimpleNamespace(computer=app,root=tmp_path,gold_target=None,protected=False,
                           order=SimpleNamespace(stage=""),stop=SimpleNamespace(is_set=lambda: False),
                           messages=SimpleNamespace(empty=lambda: True))
    agent = dict(running=True,mode="LOADING_SAFE_PAUSE",currentZone=t.origin,goalText=t.goal)
    monkeypatch.setattr(story,"read",lambda p: {"live":{"guard":True}})
    monkeypatch.setattr(story,"log_event",lambda *a,**kw: None)
    monkeypatch.setattr(story,"time",SimpleNamespace(monotonic=lambda: now))
    now = 2
    assert not t.safe(live,agent)
    assert t.tick(live,agent,None) and app.story_until and t.phase=="world"
    now = 4
    assert t.tick(live,agent,None) and not app.story_until and not t.phase


def test_title_before_markers_does_not_close_world(monkeypatch):
    from types import SimpleNamespace
    from play_runtime import story_travel as story
    t = story.StoryTravel()
    t.phase, t.scan_phase, t.path, t.deadline = "world","",["밀림 유적"],3
    app = SimpleNamespace(_waypoint_markers=lambda v: [])
    monkeypatch.setattr(story,"world_map",lambda v: True)
    assert t.advance(app,{},object(),lambda: True,1)
    assert t.phase == "world" and not t.scan_phase and t.deadline == 3


def test_only_confirmed_progress_on_route():
    path = route("지구라트 야영지", "아자크 습지대")
    assert path == ["밀림 유적", "들끓는 불모지", "아자크 습지대"]
    assert choose(path, {"마틀란 수로", "물에 잠긴 도시", "오물의 정점"}) is None
    assert choose(path, set(path[:2])) == "들끓는 불모지"
    assert choose(path, set(path)) == "아자크 습지대"


def test_reject_stale_locked_and_ambiguous_tooltips():
    name = "들끓는 불모지"
    assert label([name], []) == name
    assert not label([name], [name])
    assert not label([name, "잠김"], [])
    assert not label([name, "밀림 유적"], [])
    assert not label([name + " 인근"], [])


def test_arrival_requires_new_matching_log(monkeypatch):
    from types import SimpleNamespace
    from play_runtime import story_travel as story
    travel = story.StoryTravel()
    travel.path, travel.confirmed = ["들끓는 불모지"], {"들끓는 불모지"}
    travel.phase = "arrival"
    travel.arrival = "log", 123, travel.path[0], float("inf")
    app = SimpleNamespace(story_until=float("inf"), review_until=99)
    events = []
    monkeypatch.setattr(story, "log_event", lambda *args, **kw: events.append(kw))
    entries = iter([None, "마틀란 수로"])
    def latest(path, *, since_byte):
        assert since_byte == 123
        return next(entries)
    monkeypatch.setattr(story.goals, "read_latest_zone_from_log", latest)
    travel.poll(app)
    assert travel.arrival and not events
    travel.poll(app)
    assert events[0]["verified"] is False
    assert not app.story_until and app.review_until == 99


def test_menu_rechecks_hover_name_before_travel(monkeypatch,tmp_path):
    import numpy as np
    from types import SimpleNamespace
    from play_runtime import story_travel as story
    frame = np.zeros((576,960,3),np.uint8)
    raw = dict(gameHwnd=3,imageHeight=576,imageWidth=960,cropWidth=960,cropHeight=576)
    shot,_ = story.story_frame(raw,frame)
    t = story.StoryTravel()
    t.origin, t.target = "지구라트 야영지","밀림 유적"
    t.phase, t.scan_phase, t.deadline, t.path = "menu","",5,[t.target]
    log = tmp_path/"client.txt"
    log.write_bytes(b"abc")
    monkeypatch.setattr(story.goals,"find_poe2_log_path",lambda: log)
    monkeypatch.setattr(story.goals,"read_latest_zone_from_log",lambda p: t.origin)
    monkeypatch.setattr(story,"waypoint_menu",lambda v: True)
    rows = iter([[],[t.target],["아자크 습지대"],[t.target]])
    monkeypatch.setattr(story,"tooltip",lambda *a: next(rows))
    def pointer(s,p,eligible,verify=None):
        if verify:
            assert not verify(frame)
            return verify(frame)
        return True
    app = SimpleNamespace(capture=lambda: (raw,frame),story_pointer=pointer,
                          stop=SimpleNamespace(wait=lambda s: False),
                          _waypoint_markers=lambda v: [(200,300)])
    assert t.advance(app,shot,frame,lambda: True,1)
    assert t.phase=="arrival" and t.arrival[:3]==(log,3,t.target)
