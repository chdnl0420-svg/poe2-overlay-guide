from dataclasses import replace
from math import dist

import numpy as np


PREPARATIONS = ("weapon_q", "Ice-Tipped_Arrows", "Barrage","Freezing_Mark")
COMBAT_SIGNALS = ("rare_focus", "frozen_focus", "boss_visible", "crowd",
                  "q_primed", "ice_primed", "barrage_primed", "ice_ready", "mark_primed")


class RangerCombat:
    def __init__(self):
        self.last = {}
        self.ice_attacks = 0
        self.follow_up = ""
        self.vortex = None

    def accepted(self, skill, now, point=()):
        if not skill:
            return
        self.last[skill] = now
        if skill == "Ice-Tipped_Arrows":
            self.ice_attacks = 0
        elif skill in ("weapon_q", "Barrage"):
            self.follow_up = skill
            if skill == "weapon_q" and point:
                self.vortex = complex(*point)
        elif skill in ("Ice_Shot", "Snipe"):
            self.ice_attacks += 1
            self.follow_up = ""

    def observe_motion(self, shift, now):
        if self.vortex is None:
            return
        if shift is None or self.follow_up!="weapon_q" or now-self.last["weapon_q"]>=4.:
            self.vortex = None
            if self.follow_up=="weapon_q":
                self.follow_up = ""
            return
        self.vortex -= shift

    def prepare(self, scene, controls, now):
        if scene.screen != "field" or not isinstance(controls, dict):
            return scene,controls
        visible = scene.bars
        crowded = len(visible) >= 3 and any(
            sum(dist(a[:2],b[:2]) <= 160 for b in visible) >= 3 for a in visible)
        signals = list(scene.signals)
        if crowded:
            signals.append("crowd")
        strong = bool({"rare_focus","boss_visible"}.intersection(signals))
        engaged = bool(visible or strong or scene.enemy)
        ready = dict(controls)
        ice_age = now - self.last.get("Ice-Tipped_Arrows",-100.)
        if self.ice_attacks < 4 and ice_age < 20.:
            signals.append("ice_primed")
        if now-self.last.get("Freezing_Mark",-100.) < 6.:
            signals.append("mark_primed")
        if self.follow_up and now-self.last[self.follow_up] < 4.:
            signals.append("q_primed" if self.follow_up == "weapon_q" else "barrage_primed")
        primed = "q_primed" in signals or "barrage_primed" in signals
        frozen = "frozen_focus" in signals or "boss_frozen" in signals
        vortex = None
        if "q_primed" in signals and self.vortex is not None:
            vortex = (round(self.vortex.real),round(self.vortex.imag))
        for key, skill in controls.items():
            if skill not in PREPARATIONS:
                continue
            if not engaged or scene.life <= .66 or (frozen and skill != "Barrage"):
                ready.pop(key)
            elif primed and not (frozen and skill == "Barrage" and "q_primed" in signals):
                ready.pop(key)
            elif skill == "Freezing_Mark":
                if (scene.focus is None and scene.boss_point is None) or not strong or "mark_primed" in signals:
                    ready.pop(key)
            elif skill == "Ice-Tipped_Arrows":
                if ice_age < 12. or "ice_primed" in signals:
                    ready.pop(key)
                else:
                    signals.append("ice_ready")
            elif (skill == "Barrage" and not frozen) or not (crowded or strong or frozen) or now-self.last.get(skill,-100.) < 2.:
                ready.pop(key)
        return replace(scene,signals=tuple(signals),vortex=vortex),ready


def combat_preferences(scene,choices,controls):
    weights = np.ones(len(choices),np.float32)
    if scene.life <= .66:
        return weights
    frozen = bool({"frozen_focus","boss_frozen"}.intersection(scene.signals))
    available = {controls.get(c.keys[-1]) for c in choices if c.keys}
    for i, choice in enumerate(choices):
        if not choice.keys:
            continue
        skill = controls.get(choice.keys[-1])
        if skill == "Barrage" and frozen:
            weights[i] = 18.
        elif skill == "Snipe" and frozen and "Barrage" not in available:
            weights[i] = 12.
        elif skill == "Ice_Shot" and "q_primed" in scene.signals and not frozen:
            weights[i] = 10.
        elif skill == "Snipe" and "barrage_primed" in scene.signals:
            weights[i] = 6.
        elif skill == "weapon_q" and not {"Freezing_Mark","Ice-Tipped_Arrows"}.intersection(available):
            weights[i] = 10.
        elif skill == "Ice-Tipped_Arrows" and "Freezing_Mark" not in available:
            weights[i] = 10.
        elif skill == "Freezing_Mark":
            weights[i] = 10.
    return weights
