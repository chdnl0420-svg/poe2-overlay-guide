from dataclasses import replace
from math import dist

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
        ice_age = now - self.last.get("Ice-Tipped_Arrows",-100.)
        if self.ice_attacks < 4 and ice_age < 20.:
            signals.append("ice_primed")
        if now-self.last.get("Freezing_Mark",-100.) < 6.:
            signals.append("mark_primed")
        if self.follow_up and now-self.last[self.follow_up] < 4.:
            signals.append("q_primed" if self.follow_up == "weapon_q" else "barrage_primed")
        vortex = None
        if "q_primed" in signals and self.vortex is not None:
            vortex = (round(self.vortex.real),round(self.vortex.imag))
        return replace(scene,signals=tuple(signals),vortex=vortex),controls
