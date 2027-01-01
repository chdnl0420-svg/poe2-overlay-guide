from collections import Counter, deque
import math


PANELS = {"stash":"stash", "device":"atlas", "waypoint":"waypoint"}


def _unique(points):
    counts = Counter(name for name,_,_ in points)
    return {name:(x,y) for name,x,y in points if name in PANELS and counts[name]==1}


def _distance(point):
    return math.hypot(point[0]-480,point[1]-264)


class Approach:
    def __init__(self,book):
        self.book = book
        self.clear()

    def clear(self):
        self.zone = ""
        self.paths = {}

    def move(self,zone,before,after,shift,step):
        start,end = _unique(before),_unique(after)
        dx,dy,magnitude = shift
        if not zone or magnitude<3 or not all(map(math.isfinite,shift)):
            self.clear()
            return False
        active = {}
        progressed = False
        for name in start.keys() & end.keys():
            a,b = start[name],end[name]
            error = math.hypot(b[0]-a[0]-dx,b[1]-a[1]-dy)
            if error > (math.dist(a,b)+magnitude)*.5:
                continue
            last,best,entries = self.paths.get(name,(None,None,None))
            if self.zone != zone or a != last:
                best,entries = _distance(a),deque(maxlen=12)
            distance = _distance(b)
            if best-distance >= 4.:
                entries.append((step,best-distance))
                best = distance
                progressed = True
            active[name] = b,best,entries
        self.zone,self.paths = zone,active
        return progressed

    def confirm(self,zone,target,screen,score):
        paths = self.paths if self.zone==zone else {}
        self.clear()
        if not target or not zone or not math.isfinite(score):
            return 0.,[]
        name,x,y = target
        if score<=0:
            return score,[]
        if PANELS.get(name)!=screen or self.book.hub_outcomes.get(screen)==self.book.cycles:
            return 0.,[]
        self.book.hub_outcomes[screen]=self.book.cycles
        try:
            self.book.save()
        except OSError:
            self.book.hub_outcomes.pop(screen,None)
            return 0.,[]
        last,_,entries = paths.get(name,(None,None,()))
        if last!=(x,y) or not entries:
            return score,[]
        total = sum(gain for _,gain in entries)
        unit = score / (total + _distance(last))
        delayed = [(sample,unit*gain) for sample,gain in entries]
        return max(0.,score-sum(part for _,part in delayed)),delayed
