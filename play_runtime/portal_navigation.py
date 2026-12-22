import math

from .poe2_quest_goal_matcher import classify_label_target, is_interaction_label, normalize_ko_text


def allowed_exit(text, goal):
    profile = goal.get("goalProfile") or {}
    name = normalize_ko_text(text)
    return bool(name and goal.get("currentZone") and not goal.get("farmingMode")
                and profile.get("currentZone") == goal["currentZone"]
                and name != normalize_ko_text(profile.get("fieldTalk"))
                and name in map(normalize_ko_text, profile.get("goalKeywords") or ())
                and not is_interaction_label(text) and classify_label_target(text, profile) == "goal")


def boss_pending(atlas, now):
    return (any(getattr(atlas, key, False) for key in ("encounter", "retrying", "relocating"))
            or getattr(atlas, "boss_search_until", 0) > now)


class PortalRoute:
    def __init__(self, log):
        self.log = log
        self.owner = self.pending = self.blocked = None
        self.superseding = None

    def transition(self, zone, now):
        if not self.pending or not zone:
            return
        previous, label, sent = self.pending
        if previous != zone or now - sent >= 6:
            self.log("audit", "exit_transition", previous=previous, zone=zone, label=label,
                     result="same_zone" if previous == zone else
                     "matched" if normalize_ko_text(zone) == normalize_ko_text(label) else "other_zone")
            self.pending = None

    def update(self, atlas, goal, origin, now, reason):
        profile = goal.get("goalProfile") or {}
        scope = (goal.get("currentZone"), goal.get("instanceKey"), goal.get("instanceSeed"),
                 goal.get("questStageId") or goal.get("confirmedStageId") or goal.get("stageId")
                 or profile.get("stageId"), goal.get("stageSeq"), goal.get("farmingMode"))
        changed = goal.get("zoneChanged") or goal.get("instanceChanged")
        if self.owner:
            page, ident, old_scope, label = self.owner
            if page.destination_id != ident:
                self.owner = None
                if page is atlas and page.destination_id is not None:
                    self.superseding = (page, page.destination_id, old_scope)
            elif changed or scope != old_scope or page is not atlas or not allowed_exit(label, goal):
                self.owner = None
                if not boss_pending(page, now) and not getattr(getattr(page, "loot_return", None), "target", None):
                    page.set_destination(None, now, "portal_expired")
                    return page is atlas
                return False
            else:
                # OCR verifies the projection once. The atlas owns its lifetime.
                return False
        if self.superseding:
            page, ident, old_scope = self.superseding
            if page is atlas and page.destination_id == ident and scope == old_scope and not changed:
                return False
            self.superseding = None
        pins = goal.get("portalPoints") or ()
        if not pins:
            return False
        pin = next((p for p in pins if allowed_exit(p[2], goal)), None)
        if changed:
            reason = "scope_changed"
        elif boss_pending(atlas, now):
            reason = "boss_pending"
        elif getattr(getattr(atlas, "loot_return", None), "target", None):
            reason = "loot_pending"
        elif not pin:
            reason = "unverified_label"
        if reason:
            if reason != self.blocked:
                self.log("audit", "portal_pin_blocked", reason=reason, zone=scope[0])
            self.blocked = reason
            return False
        self.blocked = None
        x, y, label = pin
        point = tuple(round(a + b - c) for a, b, c in zip(atlas.position, (x, y), origin))
        if math.dist(point, atlas.position) < 24 or any(
                expiry > now and math.dist(point, previous) < 12
                for collection in ("avoid", "arrived_avoid")
                for previous, expiry in getattr(atlas, collection, ())):
            return False
        atlas.set_destination(point, now, "portal_pin")
        self.owner = (atlas, atlas.destination_id, scope, label)
        self.log("audit", "portal_pin_goal", zone=scope[0], label=label, pin=(x,y), goal=point)
        return True
