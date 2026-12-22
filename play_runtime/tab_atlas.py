import math
import uuid

from .state import ROOT, read, log_event


def trial_mode(config, now):
    elapsed=now-config.get("start",now)
    if config.get("selected") in ("local","gemini"):
        return config["selected"]
    return "gemini" if 0<=elapsed<21600 and int(elapsed//1800)%2 else "local"

import cv2
import numpy as np


def mask_origin_artifact(tile, origin):
    h, w = tile.shape[:2]
    ox, oy = map(int, origin)
    if not (0 <= ox < w and 0 <= oy < h):
        return False

    neighbors = tile[max(0, oy - 1):oy + 2, max(0, ox - 1):ox + 2]
    count = np.count_nonzero(neighbors >= 55) - int(tile[oy, ox] >= 55)
    if count < 5:
        return False

    radius = max(3, min(7, round(w * 0.008)))
    cv2.circle(tile, (ox, oy), radius, 0, -1)
    return True


def nearest_fog_candidates(valid, fog_band, cost, trail):
    valid = np.asarray(valid, dtype=bool)
    candidates = valid & np.asarray(fog_band, dtype=bool) & np.isfinite(cost) & (trail <= 40)
    if not candidates.any():
        return valid
    return candidates & (cost == cost[candidates].min())


def walking_distance(free,start,targets):
    """Four-neighbour BFS using the same passable cells as route tracing."""
    distance=np.full(free.shape,np.inf,np.float32)
    remaining=free.copy()
    frontier=np.zeros_like(free)
    frontier[start[1],start[0]]=1
    kernel=cv2.getStructuringElement(cv2.MORPH_CROSS,(3,3))
    count=cv2.countNonZero(targets)
    depth=0
    while count and cv2.countNonZero(frontier):
        cells=cv2.findNonZero(frontier)[:,0]
        x,y=cells.T
        remaining[y,x]=0
        distance[y,x]=depth
        count-=np.count_nonzero(targets[y,x])
        cv2.dilate(frontier,kernel,dst=frontier)
        cv2.bitwise_and(frontier,remaining,dst=frontier)
        depth+=1
    return distance


def _flood_reached(grid,start):
    """Flood-fill passable region from start without ever flooding 0-cells."""
    reached=grid.copy()
    sx,sy=start
    if 0<=sy<reached.shape[0] and 0<=sx<reached.shape[1]:
        reached[sy,sx]=1
        cv2.floodFill(reached,None,(sx,sy),2)
    return reached


def frontier_candidates(reached,trail,clear,d,fog,avoid=None):
    # Visited cells are transit space. Only the endpoint needs to be unexplored.
    unseen=cv2.distanceTransform((trail==0).astype(np.uint8),cv2.DIST_L2,3)
    open_cell=(reached==2)&(trail==0)&(d>6)
    if avoid is not None:
        open_cell=open_cell&~avoid
    broad=(unseen>=5)&(clear>1.8)
    boundary=(cv2.dilate(fog,np.ones((5,5),np.uint8))>10)&(clear>.9)
    fog_front=open_cell&boundary
    return fog_front if fog_front.any() else open_cell&broad


def _corridor_support(barrier,radius=13):
    """Identify cells flanked on opposing sides by mapped walls within radius cells."""
    sup=np.zeros_like(barrier,np.uint8)
    b=(barrier>0).astype(np.uint8)
    k=radius*2+1
    for dx,dy in ((1,0),(0,1),(1,1),(1,-1)):
        r_pos=np.zeros((k,k),np.uint8)
        r_neg=np.zeros((k,k),np.uint8)
        cv2.line(r_pos,(radius+dx,radius+dy),(radius+dx*radius,radius+dy*radius),1)
        cv2.line(r_neg,(radius-dx,radius-dy),(radius-dx*radius,radius-dy*radius),1)
        sup|=(cv2.dilate(b,r_pos)&cv2.dilate(b,r_neg))
    return sup


def _unvisited_continents(nav_grid,reached,trail,baked,avoid=None,min_area=35,min_unvis=30,return_areas=False):
    """Return unvisited disconnected walkable corridor continents even when distant fog is absent."""
    unreached_free=((nav_grid==1)&(reached!=2)&(baked==0)).astype(np.uint8)
    n_cc,cc_lbl=cv2.connectedComponents(unreached_free,connectivity=4)
    mask=np.zeros(nav_grid.shape,bool)
    areas=np.zeros(nav_grid.shape,np.int32) if return_areas else None
    for cid in range(1,n_cc):
        comp=(cc_lbl==cid)
        area=int(np.count_nonzero(comp))
        if area<min_area:
            continue
        unvis=comp&(trail<=40)
        if int(np.count_nonzero(unvis))<min_unvis:
            continue
        if avoid is not None and int(np.count_nonzero(unvis&~avoid))<20:
            continue
        mask|=comp
        if areas is not None:
            areas[comp]=area
    return (mask,areas) if return_areas else mask


def _narrow_throat_at(walls,hit,direction,max_half=18):
    """Return True when hit sits between opposing mapped corridor walls within max_half px."""
    h,w=walls.shape
    hx,hy=int(round(hit[0])),int(round(hit[1]))
    if not (0<=hy<h and 0<=hx<w):
        return False
    px,py=-direction[1],direction[0]
    for axes in ((px,py),(1.0,0.0),(0.0,1.0)):
        ax,ay=axes
        pos_hit=neg_hit=False
        for d in range(2,max_half+1):
            u1,v1=int(round(hx+ax*d)),int(round(hy+ay*d))
            if 0<=v1<h and 0<=u1<w and walls[v1,u1]>=50:
                pos_hit=True
                break
        if not pos_hit:
            continue
        for d in range(2,max_half+1):
            u2,v2=int(round(hx-ax*d)),int(round(hy-ay*d))
            if 0<=v2<h and 0<=u2<w and walls[v2,u2]>=50:
                neg_hit=True
                break
        if pos_hit and neg_hit:
            return True
    return False


def bridge_disconnected_fog(nav_grid,reached,barrier,baked,fog,confirmed,l,t,avoid=None,target_cell=None,max_steps=48,max_euclid=34.0,allow_open_gap=True,target_mask=None,excluded=None,pierce_throat_baked=False):
    """Bridge a faded Tab corridor gap or short pinched neck to a disconnected fog/corridor continent."""
    eff_baked=np.zeros_like(baked) if pierce_throat_baked else baked
    passable_gap=((barrier==0)&(eff_baked==0)).astype(np.uint8)
    gap_only=(nav_grid==0)
    gap_blocked=np.zeros_like(passable_gap)
    if eff_baked.any():
        gap_blocked|=cv2.dilate((eff_baked>0).astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(11,11)))
    if excluded is not None:
        gap_blocked[excluded>0]=1
    for bx,by in confirmed:
        gx,gy=(bx-l)//4,(by-t)//4
        if 0<=gy<passable_gap.shape[0] and 0<=gx<passable_gap.shape[1]:
            cv2.circle(passable_gap,(gx,gy),2,0,-1)
            cv2.circle(gap_blocked,(gx,gy),5,1,-1)
    passable_gap[gap_only&(gap_blocked>0)]=0
    if target_cell is not None:
        tx,ty=target_cell
        if not (0<=ty<passable_gap.shape[0] and 0<=tx<passable_gap.shape[1]) or eff_baked[ty,tx] or not passable_gap[ty,tx]:
            return None
        unreached_free=((nav_grid==1)&(reached!=2)&(eff_baked==0)).astype(np.uint8)
        _,cc_lbl=cv2.connectedComponents(unreached_free,connectivity=4)
        if cc_lbl[ty,tx]>0:
            target_mask=(cc_lbl==cc_lbl[ty,tx])
        else:
            target_mask=np.zeros_like(passable_gap,bool)
            target_mask[ty,tx]=True
    elif target_mask is None:
        unreached_fog=(fog>10)&(reached!=2)&(eff_baked==0)
        if avoid is not None:
            unreached_fog=unreached_fog&~avoid
        if not unreached_fog.any():
            return None
        unreached_free=((nav_grid==1)&(reached!=2)&(eff_baked==0)).astype(np.uint8)
        _,cc_lbl=cv2.connectedComponents(unreached_free,connectivity=4)
        fog_near=cv2.dilate(unreached_fog.astype(np.uint8),np.ones((3,3),np.uint8))>0
        fog_labels=[cid for cid in (set(np.unique(cc_lbl[fog_near]).tolist())-{0})
                    if int(np.count_nonzero((cc_lbl==cid)&(fog<=10)))>=8]
        if fog_labels:
            target_mask=np.isin(cc_lbl,fog_labels)
        else:
            return None
    elif not target_mask.any():
        return None
    if pierce_throat_baked:
        sup_tight=_corridor_support(barrier,6)>0
        n_bt,bt_lbl=cv2.connectedComponents((baked>0).astype(np.uint8),connectivity=8)
        large_baked=np.zeros(baked.shape,bool)
        for bid in range(1,n_bt):
            bm=(bt_lbl==bid)
            if int(np.count_nonzero(bm))>24:
                large_baked|=bm
        throat_excl=None if excluded is None else (excluded&(~sup_tight)).astype(np.uint8)
        gap_blocked_t=np.zeros_like(passable_gap)
        if throat_excl is not None:
            gap_blocked_t[throat_excl>0]=1
        for bx,by in confirmed:
            gx,gy=(bx-l)//4,(by-t)//4
            if 0<=gy<gap_blocked_t.shape[0] and 0<=gx<gap_blocked_t.shape[1]:
                cv2.circle(gap_blocked_t,(gx,gy),5,1,-1)
        if large_baked.any():
            gap_blocked_t|=cv2.dilate(large_baked.astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7)))
        throat_gap=((gap_blocked_t==0)&(~large_baked)&((nav_grid==1)|sup_tight)).astype(np.uint8)
        modes=[(throat_gap,10,9.5,True)]
    else:
        sup=_corridor_support(barrier,13)
        pinch_gap=((eff_baked==0)&(gap_blocked==0)&((nav_grid==1)|(sup>0))).astype(np.uint8)
        modes=[
            (passable_gap&((nav_grid==1)|(sup>0)),min(max_steps,34),min(max_euclid,24.0),False),
            (pinch_gap,14,12.5,True),
        ]
        if allow_open_gap:
            modes.append((passable_gap,max_steps,max_euclid,False))
    kernel=cv2.getStructuringElement(cv2.MORPH_CROSS,(3,3))
    h,w=nav_grid.shape
    for allowed_gap,step_cap,euclid_cap,is_pinch in modes:
        frontier=(reached==2).astype(np.uint8)
        visited=frontier.copy()
        layers=[frontier.copy()]
        hit_pt=None
        for _ in range(step_cap):
            nxt=cv2.dilate(frontier,kernel)&allowed_gap&(1-visited)
            if not nxt.any():
                break
            hits=nxt&target_mask
            if hits.any():
                hy,hx=np.nonzero(hits)
                hit_pt=(int(hx[0]),int(hy[0]))
                break
            visited|=nxt
            layers.append(nxt.copy())
            frontier=nxt
        if hit_pt is None:
            continue
        cx,cy=hit_pt
        bridge_pts=[(cx,cy)]
        ok=True
        for layer in reversed(layers):
            choices=[(u,v) for u,v in ((cx+1,cy),(cx-1,cy),(cx,cy+1),(cx,cy-1))
                     if 0<=u<w and 0<=v<h and layer[v,u]]
            if not choices:
                ok=False
                break
            cx,cy=min(choices,key=lambda p:abs(p[0]-hit_pt[0])+abs(p[1]-hit_pt[1]))
            bridge_pts.append((cx,cy))
        if not ok:
            continue
        dx_b=bridge_pts[0][0]-bridge_pts[-1][0]
        dy_b=bridge_pts[0][1]-bridge_pts[-1][1]
        dist_b=math.hypot(dx_b,dy_b)
        if dist_b>euclid_cap:
            continue
        if is_pinch:
            wall_crossed=sum(1 for px_,py_ in bridge_pts if barrier[py_,px_]>0)
            void_crossed=sum(1 for px_,py_ in bridge_pts if nav_grid[py_,px_]==0 and barrier[py_,px_]==0)
            if wall_crossed>8 or (wall_crossed>0 and void_crossed>5):
                continue
            if wall_crossed>0 and dist_b>=0.5:
                nx_b,ny_b=-dy_b/dist_b,dx_b/dist_b
                mid_pts=bridge_pts[max(0,len(bridge_pts)//2-2):min(len(bridge_pts),len(bridge_pts)//2+3)]
                lateral_ok=False
                for mx_,my_ in mid_pts:
                    pos_side=any(
                        0<=int(round(my_+ny_b*r_))<h and 0<=int(round(mx_+nx_b*r_))<w
                        and barrier[int(round(my_+ny_b*r_)),int(round(mx_+nx_b*r_))]>0
                        and (
                            barrier[my_,mx_]>0
                            or not (
                                0<=int(round(my_+ny_b*r_+dy_b/dist_b*2))<h and 0<=int(round(mx_+nx_b*r_+dx_b/dist_b*2))<w
                                and 0<=int(round(my_+ny_b*r_-dy_b/dist_b*2))<h and 0<=int(round(mx_+nx_b*r_-dx_b/dist_b*2))<w
                                and barrier[int(round(my_+ny_b*r_+dy_b/dist_b*2)),int(round(mx_+nx_b*r_+dx_b/dist_b*2))]==0
                                and barrier[int(round(my_+ny_b*r_-dy_b/dist_b*2)),int(round(mx_+nx_b*r_-dx_b/dist_b*2))]==0
                            )
                        )
                        for r_ in range(1,12)
                    )
                    if not pos_side:
                        continue
                    neg_side=any(
                        0<=int(round(my_-ny_b*r_))<h and 0<=int(round(mx_-nx_b*r_))<w
                        and barrier[int(round(my_-ny_b*r_)),int(round(mx_-nx_b*r_))]>0
                        and (
                            barrier[my_,mx_]>0
                            or not (
                                0<=int(round(my_-ny_b*r_+dy_b/dist_b*2))<h and 0<=int(round(mx_-nx_b*r_+dx_b/dist_b*2))<w
                                and 0<=int(round(my_-ny_b*r_-dy_b/dist_b*2))<h and 0<=int(round(mx_-nx_b*r_-dx_b/dist_b*2))<w
                                and barrier[int(round(my_-ny_b*r_+dy_b/dist_b*2)),int(round(mx_-nx_b*r_+dx_b/dist_b*2))]==0
                                and barrier[int(round(my_-ny_b*r_-dy_b/dist_b*2)),int(round(mx_-nx_b*r_-dx_b/dist_b*2))]==0
                            )
                        )
                        for r_ in range(1,12)
                    )
                    if pos_side and neg_side:
                        lateral_ok=True
                        break
                if not lateral_ok:
                    continue
        corridor=np.zeros_like(nav_grid)
        for px_,py_ in bridge_pts:
            corridor[py_,px_]=1
        corridor=cv2.dilate(corridor,np.ones((3,3),np.uint8))&allowed_gap
        bridged=nav_grid.copy()
        bridged[corridor>0]=1
        return bridged
    return None


def instance_key(path):
    from log_watcher import PoeLogParser
    if not path:
        return None
    try:
        with path.open("rb") as f:
            f.seek(max(0,f.seek(0,2)-1048576))
            for line in reversed(f.read().splitlines()):
                if b"Generating level" in line and b"[DEBUG" in line:
                    match=PoeLogParser.INSTANCE_SEED_PATTERN.search(line.decode("utf8","ignore"))
                    if match:
                        return "__".join(match.groups())
    except OSError:
        pass
    return None


def _repeated_reversals(samples):
    if len(samples) < 6 or samples[-1][0] - samples[0][0] < 3.5:
        return False
    # Use accepted atlas displacement, independent of steering clicks and BFS.
    origin = samples[0][2]
    previous = origin
    steps = []
    for _, _, point, _, _ in samples[1:]:
        length = math.dist(previous, point)
        if length >= 2:
            steps.append(((point[0]-previous[0])/length, (point[1]-previous[1])/length))
            previous = point
    return (math.dist(origin, samples[-1][2]) <= 6 and
            sum(x*u + y*v < -.5 for (x,y), (u,v) in zip(steps, steps[1:])) >= 3)


def blocked_run(samples, now, goal, position, delta, remaining):
    if goal is None or position is None or math.hypot(*delta) < 1:
        samples.clear()
        return False

    if samples and (samples[-1][1] != goal or not 0 < now - samples[-1][0] <= 1.8):
        samples.clear()

    samples[:] = [s for s in samples[-31:] if now - s[0] <= 7.0]
    best = min((s[4] for s in samples if s[4] and s[4] > 0), default=None)
    if samples and (math.dist(samples[0][2], position) > 11 or
                    (best is not None and remaining and 0 < remaining <= best - 8)):
        samples.clear()
    samples.append((now, goal, tuple(position), delta, remaining))
    if _repeated_reversals(samples):
        samples.clear()
        return True

    # The original stall check requires consecutive known path lengths.
    recent = []
    for sample in reversed(samples[-6:]):
        if now - sample[0] > 4.0 or not sample[4] or sample[4] <= 0:
            break
        recent.append(sample)
    if _stationary_run(recent[::-1], now):
        samples.clear()
        return True
    return False


def _stationary_run(samples, now):

    if len(samples) < 4 or now - samples[0][0] < 1.4:
        return False

    origin = samples[0][2]
    if math.dist(origin, samples[-1][2]) > 8:
        return False

    if max(math.dist(origin, sample[2]) for sample in samples) > 11:
        return False

    if samples[0][4] - min(sample[4] for sample in samples) >= 8:
        return False

    return True


class TabAtlas:
    def __init__(self):
        from .loot_return import LootReturn
        self.loot_return = LootReturn()
        self.encounter=None
        self.boss_missing = None
        self.boss_search_until = 0
        self.boss_outcome = None
        self.boss_shot = None
        self.retrying=self.relocating=False
        self.walls=np.zeros((2048,2048),np.uint8)
        self.baked_walls=np.zeros_like(self.walls)
        self.trail=np.zeros_like(self.walls)
        self._trail_logs={}
        self.fog=np.zeros_like(self.walls)
        self.position=None
        self.bounds=None
        self.path=[]
        self.temporary_barrier=False
        self.goal=None
        self.destination_id=None
        self.destination_seq=0
        self.route_terminal=None
        self.objective=None
        self.confirmed_stage_id=None
        self.pending_objective=None
        self.last_objective_seq=None
        self.objective_obs_count=0
        self.failed_frames=set()
        self.best=math.inf
        self.progress=0.
        self.avoid=[]
        self.arrived_avoid=[]
        self.heading=None
        self.failed_branches=[]
        self.failed_crossings=[]
        self.execution=None
        self.goal_stall=None
        self.retry=0.
        self.aligned=False
        self.frames=0
        self.anchor=None
        self.revisiting=False
        self.pending=None
        self.blocks=[]
        self.move_samples=[]
        from .branch_stack import BranchStack
        self.branches = BranchStack()
        self.cache_restore = False
        self.no_route_since = None
        self.review=None
        self.next_review=0
        self.assisted=False
        self.bridge_corridors=np.zeros_like(self.walls)
        self.isolated_frames=set()
        self.last_valid_path=[]
        self.last_goal_set_ts=0.0

    def finish_boss(self, now, reason):
        self.encounter = self.boss_missing = None
        self.boss_search_until = 0
        self.boss_outcome = reason
        if self.retrying:
            self.set_destination(None, now, reason)
        else:
            log_event("audit", "boss_return_result", reason=reason)

    def note_boss(self, zone, instance, now, nearby=None):
        self.boss_missing = None
        self.boss_search_until = 0
        if self.retrying:
            self.set_destination(None, now, "reacquired")
        if self.encounter and self.encounter[:2] != (zone, instance):
            self.finish_boss(now, "instance_changed")
        if self.aligned and self.frames >= 3 and self.position and zone and instance:
            if nearby is None:
                nearby = self.encounter is None
            if nearby or self.encounter:
                point = self.position if nearby else self.encounter[3]
                self.encounter = (zone, instance, now, point)
                self.boss_outcome = None

    def boss_loss(self, zone, instance, now, safe):
        if not self.encounter:
            return
        area, key, seen, point = self.encounter
        if (zone, instance) != (area, key):
            return self.finish_boss(now, "instance_changed")
        if not 0 <= now - seen <= 3600:
            return self.finish_boss(now, "expired")
        if self.boss_search_until and now >= self.boss_search_until:
            return self.finish_boss(now, "search_exhausted")
        if not safe or not self.aligned or self.relocating or not self.position:
            # The caller owns combat and avoidance. Only restart the initial debounce.
            self.boss_missing = None
            return
        if self.retrying or self.boss_search_until:
            return
        if math.dist(self.position, point) < 48:
            self.boss_missing = None
            return
        if self.boss_missing is None or not 0 <= now - self.boss_missing[2] <= 2:
            self.boss_missing = (now, 1, now)
            return
        start, count, _ = self.boss_missing
        self.boss_missing = (start, count + 1, now)
        if count >= 2 and now - start >= 1.5:
            self.review = self.pending = self.boss_missing = None
            self.set_destination(point, now, "boss_return")

    def arm_retry(self,zone,instance,now):
        self.relocating=False
        self.retrying=False
        if not self.encounter:
            return False
        area,key,seen,point=self.encounter
        if not instance or (zone,instance)!=(area,key) or not 0<=now-seen<=6:
            if (zone,instance)!=(area,key):
                self.finish_boss(now,"instance_changed")
            return False
        self.retry_key=instance
        self.boss_missing = None
        self.boss_search_until = 0
        self.retry_point=point
        self.relocating=True
        self.proposal=None
        self.aligned=False
        self.review=self.pending=None
        self.replan()
        log_event("audit","boss_return_saved",zone=zone,instance=key,point=point)
        return True

    def relocalize(self,mask,origin):
        h,w=mask.shape
        l,t,r,b=self.bounds
        l,t=max(0,l-w//2),max(0,t-h//2)
        field=self.walls[t:b+h//2,l:r+w//2]
        if field.shape[0]<h or field.shape[1]<w:
            return None
        scores=cv2.matchTemplate(field,mask,cv2.TM_CCORR_NORMED)
        _,peak,_,(u,v)=cv2.minMaxLoc(scores)
        cv2.circle(scores,(u,v),12,0,-1)
        if peak<.44 or peak-cv2.minMaxLoc(scores)[1]<.045:
            self.proposal=None
            return None
        pos=l+u+origin[0],t+v+origin[1]
        previous=self.proposal
        self.proposal=pos
        if previous is None or math.dist(pos,previous)>8:
            return None
        return pos

    def _trail_event(self,reason,now,**data):
        if now-self._trail_logs.get(reason,-float("inf"))>=5:
            self._trail_logs[reason]=now
            log_event("audit","atlas_trail_"+reason,**data)

    def _reconcile_trail(self,roi,now=None):
        solid=self.walls[roi]>=180
        trail=self.trail[roi]
        conflict=solid&(trail>0)
        if conflict.any():
            trail[conflict]=0
            if now is not None:
                self._trail_event("conflict",now,pixels=int(conflict.sum()))
        return solid

    def observe(self,mask,origin,shift,now,fog=None):
        continuous=self.aligned and not self.relocating and shift is not None
        self.aligned=False
        h,w=mask.shape
        ox,oy=origin
        if cv2.countNonZero(mask)<120:
            return False
        if self.relocating:
            pos=self.relocalize(mask,origin)
            if pos is None:
                return False
            self.position=pos
            x,y=pos[0]-ox,pos[1]-oy
            self.anchor=None
            self.heading=None
            self.relocating=False
            if self.cache_restore:
                self.cache_restore=False
                log_event("audit","atlas_relocalized",position=pos)
            else:
                self.set_destination(self.retry_point,now,"boss_return",code_path="TabAtlas.observe:boss_return")
        elif self.position is None:
            x,y=1024-ox,1024-oy
        else:
            dx,dy=shift or (0,0)
            x,y=self.position[0]-ox-dx,self.position[1]-oy-dy
            def locate(left,top,right,bottom):
                left,top=max(0,left),max(0,top)
                view=self.walls[top:bottom,left:right]
                if view.shape[0]<h or view.shape[1]<w:
                    return 0,0,0
                scores=cv2.matchTemplate(view,mask,cv2.TM_CCORR_NORMED)
                _,score,_,(u,v)=cv2.minMaxLoc(scores)
                return score,left+u,top+v
            score,x,y=locate(x-12,y-12,x+w+12,y+h+12)
            if score<.36:
                continuous=False
                if now<self.retry:
                    return False
                self.retry=now+1
                l,t,r,b=self.bounds
                score,x,y=locate(l-w//2,t-h//2,r+w//2,b+h//2)
                if score<.44:
                    return False
        if x<16 or y<16 or x+w+16>self.walls.shape[1] or y+h+16>self.walls.shape[0]:
            prev_pos=self.position
            prev_goal=self.goal
            for key in ("walls","trail","fog","baked_walls","bridge_corridors"):
                setattr(self,key,cv2.copyMakeBorder(getattr(self,key),512,512,512,512,cv2.BORDER_CONSTANT))
            x,y=x+512,y+512
            self.position=tuple(v+512 for v in self.position)
            if self.encounter:
                area,key,seen,(ex,ey)=self.encounter
                self.encounter=(area,key,seen,(ex+512,ey+512))
            self.anchor=None
            self.pending=None
            self.blocks.clear()
            self.failed_crossings.clear()
            self.bounds=tuple(v+512 for v in self.bounds)
            self.branches.shift((512,512))
            self.path=[]
            self.failed_branches=[((u+512,v+512),stamp) for (u,v),stamp in self.failed_branches]
            self.avoid=[((u+512,v+512),expiry) for (u,v),expiry in self.avoid]
            self.arrived_avoid=[((u+512,v+512),expiry) for (u,v),expiry in self.arrived_avoid]
            self.last_valid_path=[(u+512,v+512) for u,v in self.last_valid_path]
            if self.route_terminal:
                self.route_terminal=tuple(v+512 for v in self.route_terminal)
            if self.goal:
                self.goal=tuple(v+512 for v in self.goal)
            log_event("audit","atlas_expanded",reason="canvas_border_expand",shift=(512,512),
                      previousPosition=prev_pos,position=self.position,
                      previousGoal=prev_goal,goal=self.goal,destinationId=self.destination_id,
                      codePath="TabAtlas.observe:canvas_border_expand")
            self.review=None
        rect=np.s_[y:y+h,x:x+w]
        tile=self.walls[rect]
        new=x+ox,y+oy
        trusted=False
        if self.position is not None:
            px,py=self.position
            trusted=(continuous and math.dist(new,self.position)<32 and
                     math.dist(new,(px-shift[0],py-shift[1]))<=5)
            if not trusted:
                self._trail_event("jump",now,previous=self.position,position=new,shift=shift)
            else:
                left,top=min(px,new[0])-6,min(py,new[1])-6
                segment=np.s_[top:max(py,new[1])+7,left:max(px,new[0])+7]
                stroke=np.zeros_like(self.walls[segment])
                cv2.line(stroke,(px-left,py-top),(new[0]-left,new[1]-top),255,3)
                prior=self._reconcile_trail(segment,now)
        # The player marker filter must not punch holes in established walls.
        center=np.s_[max(0,oy-7):oy+8,max(0,ox-7):ox+8]
        established=self._reconcile_trail(rect,now)[center]
        cv2.addWeighted(tile,.82,mask,.18,0,tile)
        cv2.max(tile,cv2.min(mask,58),tile)
        blended=tile[center].copy()
        if mask_origin_artifact(tile,origin):
            tile[center][established]=blended[established]
        if fog is not None:
            self.fog[rect]=fog
        if trusted:
            if ((stroke>0)&(prior|(self.walls[segment]>=180))).any():
                trusted=False
                self._trail_event("conflict",now,previous=self.position,position=new)
        if trusted:
            b_roi=self.baked_walls[rect]
            cv2.subtract(b_roi,2,b_roi)
        l,t,r,b=self.bounds or (x,y,x+w,y+h)
        self.bounds=min(l,x),min(t,y),max(r,x+w),max(b,y+h)
        if trusted:
            cv2.line(self.trail,self.position,new,255,9)
            self.trail[segment][prior]=0
            self._reconcile_trail(segment,now)
        elif self.position is None:
            cv2.circle(self.trail,new,5,255,-1)
        self._reconcile_trail(rect,now)
        if self.anchor is None or math.dist(self.anchor,new)>36:
            self.anchor=new
            self.arrival=now
        if self.position is not None:
            step_dx,step_dy=new[0]-self.position[0],new[1]-self.position[1]
            step_len=math.hypot(step_dx,step_dy)
            if trusted and 3.0<=step_len<32.0:
                cv2.line(self.baked_walls,self.position,new,0,3)
            if 2.0<=step_len<48.0:
                ux,uy=step_dx/step_len,step_dy/step_len
                if self.heading is None:
                    self.heading=(ux,uy)
                else:
                    bx=self.heading[0]*.5+ux*.5
                    by=self.heading[1]*.5+uy*.5
                    bn=math.hypot(bx,by)
                    self.heading=(bx/bn,by/bn) if bn>1e-6 else (ux,uy)
        self.revisiting=now-self.arrival>=12
        self.position=new
        self.branches.visit(new)
        self.frames+=1
        self.aligned=True
        return True

    @staticmethod
    def expected_step(delta):
        return min(18.0,max(5.0,math.hypot(*delta)*0.08*0.35))

    def command(self,delta,now):
        if self.aligned and math.hypot(*delta)>=45:
            self.pending=self.position,delta,now

    def measure(self,now,bg_shift=None):
        if not self.pending:
            return
        (x,y),(dx,dy),stamp=self.pending
        dt=now-stamp
        if dt<.38:
            return
        self.pending=None
        if dt>2.0 or not self.aligned or self.position is None:
            return
        cmd_len=math.hypot(dx,dy)
        if cmd_len<1:
            return
        mx,my=self.position[0]-x,self.position[1]-y
        moved_dist=math.hypot(mx,my)
        forward=(mx*dx+my*dy)/cmd_len
        expected_forward=self.expected_step((dx,dy))
        if forward>=max(3.2,expected_forward*0.45) or moved_dist>=24.0:
            hit=(round(x+10*dx/cmd_len),round(y+10*dy/cmd_len))
            self.blocks=[e for e in self.blocks if e[2] or math.dist(e[0],hit)>=10]
            return
        if forward<=2.2 and moved_dist<16.0 and (bg_shift is None or bg_shift<4.5):
            self.record_obstruction((x,y),(dx,dy),now)
            if self.blocks and self.blocks[-1][2]:
                log_event("audit","blocked_heading",origin=(x,y),delta=(mx,my),
                          forward=round(forward,2),goal=self.goal)

    def paint_blocked_wall(self,hit,direction):
        ux,uy=direction
        px,py=-uy,ux
        half_span=4 if _narrow_throat_at(self.walls,hit,direction,20) else 6
        cx_p,cy_p=hit[0],hit[1]
        h,w=self.baked_walls.shape
        if 3<=int(round(cy_p))<h-3 and 3<=int(round(cx_p))<w-3:
            wall_d=None
            for d_w in range(0,15):
                wx_,wy_=int(round(hit[0]+ux*d_w)),int(round(hit[1]+uy*d_w))
                if 2<=wy_<h-2 and 2<=wx_<w-2 and np.any(self.walls[wy_-2:wy_+3,wx_-2:wx_+3]>=45):
                    wall_d=d_w
                    break
            if wall_d is not None:
                cx_p,cy_p=hit[0]+ux*max(2,wall_d),hit[1]+uy*max(2,wall_d)
            elif np.all(self.trail[int(round(cy_p))-2:int(round(cy_p))+3,int(round(cx_p))-2:int(round(cx_p))+3]>180):
                for d_t in range(2,14):
                    tx_,ty_=int(round(hit[0]+ux*d_t)),int(round(hit[1]+uy*d_t))
                    if 2<=ty_<h-2 and 2<=tx_<w-2 and np.count_nonzero(self.trail[ty_-2:ty_+3,tx_-2:tx_+3]<=180)>=10:
                        cx_p,cy_p=hit[0]+ux*d_t,hit[1]+uy*d_t
                        break
        p1=(round(cx_p-px*half_span),round(cy_p-py*half_span))
        p2=(round(cx_p+px*half_span),round(cy_p+py*half_span))
        x0=max(0,min(p1[0],p2[0],hit[0])-8)
        y0=max(0,min(p1[1],p2[1],hit[1])-8)
        x1=min(w,max(p1[0],p2[0],hit[0])+9)
        y1=min(h,max(p1[1],p2[1],hit[1])+9)
        if x1<=x0 or y1<=y0:
            return
        patch=np.zeros((y1-y0,x1-x0),np.uint8)
        cv2.line(patch,(p1[0]-x0,p1[1]-y0),(p2[0]-x0,p2[1]-y0),255,2 if half_span<=4 else 3)
        if self.position is not None:
            cx,cy=self.position
            if x0-6<=cx<x1+6 and y0-6<=cy<y1+6:
                cv2.circle(patch,(round(cx-x0),round(cy-y0)),5,0,-1)
        tx0,ty0=max(0,x0-2),max(0,y0-2)
        tx1,ty1=min(w,x1+2),min(h,y1+2)
        trail_eroded=cv2.erode(self.trail[ty0:ty1,tx0:tx1],np.ones((5,5),np.uint8))
        trail_core=trail_eroded[(y0-ty0):(y1-ty0),(x0-tx0):(x1-tx0)]>180
        near_mapped_wall=cv2.dilate((self.walls[y0:y1,x0:x1]>=45).astype(np.uint8),np.ones((5,5),np.uint8))>0
        patch[trail_core&(~near_mapped_wall)]=0
        cv2.max(self.baked_walls[y0:y1,x0:x1],patch,self.baked_walls[y0:y1,x0:x1])

    def record_obstruction(self,origin,delta,now,*,bake=True):
        x,y=origin
        dx,dy=delta
        length=math.hypot(dx,dy)
        if length<1:
            return
        ux,uy=dx/length,dy/length
        hit=(round(x+10*ux),round(y+10*uy))
        prior_hits=sum(1 for pt,expiry,_ in self.blocks if now<expiry and math.dist(pt,hit)<10)
        confirmed=prior_hits>=1
        self.blocks.append((hit,now+(60 if confirmed else 20),confirmed))

        if confirmed:
            if bake:
                cv2.circle(self.bridge_corridors,hit,52,0,-1)
                cv2.circle(self.bridge_corridors,(round(x),round(y)),36,0,-1)
                if not _narrow_throat_at(self.walls,hit,(ux,uy),20) or prior_hits>=2:
                    self.paint_blocked_wall(hit,(ux,uy))
            self.replan()
            if bake and self.goal and math.isfinite(self.best):
                self.failed_crossings=[(pt,stamp) for pt,stamp in self.failed_crossings
                                       if stamp>self.progress]
                self.failed_crossings.append(((x,y),now))
                nearby=[stamp for pt,stamp in self.failed_crossings if math.dist(pt,(x,y))<=24]
                if len(nearby)>=4 and now-nearby[0]>=20:
                    self.set_destination(None,now,"blocked_crossing",code_path="TabAtlas.record_obstruction:blocked_crossing")

    def select_review(self,answer,valid,l,t,now):
        req=self.review
        index=answer.get("choice")
        if (not req or answer.get("id")!=req["id"] or now>req["expires"]
                or type(index)!=int or not 1<=index<=len(req["points"])):
            return None
        x,y=req["points"][index-1]
        u,v=(x-l)//4,(y-t)//4
        if 0<=v<valid.shape[0] and 0<=u<valid.shape[1] and valid[v,u]:
            return x,y

    def route_outdated(self):
        if not self.path or not self.position:
            return False
        # The first BFS cell is adjacent to the origin on a four-pixel grid.
        return math.dist(self.position,self.path[0])>8 or len(self.path)<4

    def replan(self):
        self.path=[]

    def observe_execution(self,now,active,issued):
        if not self.aligned or not self.goal or not self.position:
            self.execution=None
            self.goal_stall=None
            return
        if not active:
            self.execution=None
            if self.goal_stall is not None:
                self.goal_stall[2]=None
            return
        dist_now=len(self.path)*4 if self.path else math.dist(self.position,self.goal)
        if self.goal_stall is None:
            self.goal_stall=[dist_now,0.0,now,self.progress]
        else:
            best_dist,elapsed,last_ts,prog=self.goal_stall
            if prog!=self.progress or (last_ts is not None and now-last_ts>3) or dist_now<=best_dist-16:
                self.goal_stall=[dist_now,0.0,now,self.progress]
            else:
                dt=min(1.5,max(0.0,now-last_ts)) if last_ts is not None else 0.0
                elapsed+=dt
                self.goal_stall=[best_dist,elapsed,now,self.progress]
                if elapsed>=24.0:
                    log_event("audit","route_stalled",goal=self.goal,position=self.position,
                              seconds=round(elapsed),issued=int(issued),reason="no_goal_progress")
                    self.set_destination(None,now,"stalled",code_path="TabAtlas.observe_execution:goal_stall")
                    self.temporary_barrier=False
                    return
        if not self.execution:
            self.execution=(now,now,self.position,self.progress,0)
            return
        since,last,origin,progress,sent=self.execution
        if now-last>3 or progress!=self.progress or math.dist(origin,self.position)>16:
            self.execution=(now,now,self.position,self.progress,0)
            return
        self.execution=(since,now,origin,progress,sent+int(issued))
        if now-since>=24:
            log_event("audit","route_stalled",goal=self.goal,position=self.position,
                      seconds=round(now-since),issued=sent+int(issued),temporary=self.temporary_barrier)
            self.set_destination(None,now,"blocked_crossing",code_path="TabAtlas.observe_execution:execution_stall")
            self.temporary_barrier=False

    def set_destination(self,goal,now,reason,assisted=False,code_path="TabAtlas.set_destination"):
        # finish_boss clears the encounter before releasing the destination.
        # While it is live, incidental replans must leave execution intact.
        if self.retrying and self.encounter:
            if reason == "boss_return" and goal == self.goal:
                return
            if reason not in ("arrived", "reacquired", "boss_return", "death_travel",
                              "objective_changed", "unreachable", "blocked_crossing", "stalled",
                              "verified_kill", "instance_changed", "expired", "search_exhausted"):
                return
        if reason in ("objective_changed", "death_travel") and self.encounter:
            self.encounter = self.boss_missing = None
            self.boss_search_until = 0
            self.boss_outcome = reason
        self.execution=None
        self.goal_stall=None
        previous=self.goal
        previous_id=self.destination_id
        if self.retrying:
            log_event("audit","boss_return_result",point=previous,reason=reason)
            if reason == "arrived" and self.encounter:
                self.boss_search_until = now + 4
            elif reason not in ("reacquired", "boss_return"):
                self.encounter = None
                self.boss_outcome = reason
        self.retrying=reason=="boss_return"
        if reason=="objective_changed":
            self.failed_branches.clear()
            self.avoid.clear()
            self.arrived_avoid.clear()
        elif previous and reason in ("unreachable","blocked_crossing","stalled"):
            self.failed_branches.append((previous,now))
        elif previous and reason=="arrived":
            self.failed_branches=[entry for entry in self.failed_branches if math.dist(previous,entry[0])>48]
        if previous and reason in ("unreachable","blocked_crossing","stalled"):
            self.avoid.append((previous,now+(90 if reason in ("blocked_crossing","stalled") else 45)))
        elif previous and reason=="arrived":
            self.arrived_avoid.append((previous,now+45))
        self.failed_crossings.clear()
        self.goal=goal
        self.route_terminal=goal
        if goal is None:
            self.destination_id=None
        elif goal!=previous or self.destination_id is None:
            self.destination_seq+=1
            self.destination_id=f"dest_{self.destination_seq}"
        self.last_valid_path=[]
        if goal is not None:
            self.last_goal_set_ts=float(now)
            self.isolated_frames.clear()
        if goal is None or reason in ("unreachable","blocked_crossing","stalled","objective_changed"):
            self.bridge_corridors.fill(0)
        self.assisted=assisted
        self.failed_frames.clear()
        self.no_route_since=None
        self.best=math.inf
        self.progress=now
        self.replan()
        log_event("audit","destination",previous=previous,goal=goal,reason=reason,assisted=assisted,
                  previousDestinationId=previous_id,destinationId=self.destination_id,codePath=code_path)

    def follow(self,free,start,l,t,trace,now,terrain=None,bypass_stale=False,unblocked=None,target_override=None):
        self.temporary_barrier=False
        if self.goal is None or self.position is None or free is None or free.size==0:
            self.path=[]
            return
        sx,sy=start
        h_f,w_f=free.shape
        if not (0<=sy<h_f and 0<=sx<w_f):
            self.path=[]
            return
        target_world=target_override if target_override is not None else self.goal
        gx,gy=(target_world[0]-l)//4,(target_world[1]-t)//4
        if not (0<=gy<h_f and 0<=gx<w_f):
            self.set_destination(None,now,"unreachable",code_path="TabAtlas.follow:goal_outside_bounds")
            return
        raw_path=trace(free,start,(gx,gy)) if free[gy,gx] else []
        path=[pt for pt in (raw_path or []) if pt is not None and len(pt)==2]
        if not path and (gx,gy)!=start:
            for alt in (terrain,unblocked):
                if alt is not None and alt.shape==free.shape and alt[gy,gx]:
                    raw_route=trace(alt,start,(gx,gy))
                    route=[pt for pt in (raw_route or []) if pt is not None and len(pt)==2]
                    if route:
                        self.failed_frames.clear()
                        prefix=[]
                        for u,v in route:
                            if not (0<=v<h_f and 0<=u<w_f) or not free[v,u]:
                                break
                            prefix.append((l+u*4+2,t+v*4+2))
                        if free[gy,gx] and (bypass_stale or len(prefix)<3):
                            path=route
                        else:
                            self.temporary_barrier=True
                            self.path=prefix
                            self.route_terminal=prefix[-1] if prefix else None
                            return
                        break
            if not path:
                self.failed_frames.add(self.frames)
                if self.no_route_since is None or len(self.failed_frames)==1:
                    self.no_route_since=now
                if self.last_valid_path and self.position is not None:
                    px_now,py_now=self.position
                    best_idx=min(range(len(self.last_valid_path)),key=lambda k:math.dist((px_now,py_now),self.last_valid_path[k]))
                    if math.dist((px_now,py_now),self.last_valid_path[best_idx])<=24 and len(self.last_valid_path)-best_idx>=3:
                        self.path=list(self.last_valid_path[best_idx:])
                        self.route_terminal=self.path[-1]
                return
        self.failed_frames.clear()
        self.no_route_since=None
        remaining=len(path)*4
        euclid_to_goal=math.dist(self.position,self.goal)
        euclid_to_terminal=math.dist(self.position,target_world)
        if remaining<16 and (euclid_to_goal<24.0 or euclid_to_terminal<16.0):
            self.set_destination(None,now,"arrived",code_path="TabAtlas.follow:arrived")
            return
        if remaining<self.best:
            self.best,self.progress=remaining,now
        self.path=[(l+u*4+2,t+v*4+2) for u,v in path]
        self.route_terminal=self.path[-1] if self.path else target_world
        self.last_valid_path=list(self.path)

    def plan(self,now,trace,mode="local",zone="",objective="",tab_frame=None,_retrying_unseal=False,*,objective_seq=None,stage_id=None):
        if self.boss_search_until:
            if now < self.boss_search_until:
                return
            self.finish_boss(now, "search_exhausted")
        if not self.aligned:
            return
        l,t,r,b=self.bounds
        x,y=self.position
        l,t=l//4*4,t//4*4
        r,b=(r+3)//4*4,(b+3)//4*4
        size=(r-l)//4,(b-t)//4
        def grid(img):
            return cv2.resize(img[t:b,l:r],size,interpolation=cv2.INTER_AREA)
        roi_walls=self.walls[t:b,l:r]
        wall_dil=cv2.dilate(roi_walls,np.ones((3,3),np.uint8))
        wall_thr=min(55,5+self.frames*6)
        if wall_dil.shape==(size[1]*4,size[0]*4):
            wall_mean=cv2.resize(wall_dil,size,interpolation=cv2.INTER_AREA)
            wall_blk=wall_dil.reshape(size[1],4,size[0],4)
            wall_max=wall_blk.max(axis=(1,3))
            wall=np.maximum(wall_mean,np.where((wall_thr>=55)&(np.count_nonzero(wall_blk>=56,axis=(1,3))>=5),wall_max,0))
        else:
            wall=cv2.resize(wall_dil,size,interpolation=cv2.INTER_AREA)
        sx,sy=(x-l)//4,(y-t)//4
        baked_raw=(cv2.resize(cv2.dilate(self.baked_walls[t:b,l:r],np.ones((3,3),np.uint8)),size,interpolation=cv2.INTER_AREA)>=40).astype(np.uint8)
        wall_only_barrier=(wall>=wall_thr).astype(np.uint8)
        sup_bridge=_corridor_support(wall_only_barrier,4)>0
        baked_closed=cv2.morphologyEx(baked_raw,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
        baked=np.where(sup_bridge,baked_raw,baked_closed).astype(np.uint8)
        if 0<=sy<baked.shape[0] and 0<=sx<baked.shape[1]:
            baked[sy,sx]=baked_raw[sy,sx]
        solid=self._reconcile_trail(np.s_[t:b,l:r],now)
        solid_grid=cv2.resize(solid.astype(np.uint8)*255,size,interpolation=cv2.INTER_AREA)>0
        wall_only_barrier[solid_grid]=1
        trail=grid(self.trail)
        trail[solid_grid]=0
        fog=grid(self.fog)
        barrier=np.maximum(wall_only_barrier,baked)
        # Detect enclosed interior donut-hole voids (cliffs/forests trapped inside corridor loops)
        # from barriers alone, then strip in-world orange brazier/torch blobs inside those voids
        # and geodesically expand the void back into its MORPH_CLOSE(17,17) rim.
        donut=np.zeros(barrier.shape,np.uint8)
        w_pad=cv2.copyMakeBorder((barrier>0).astype(np.uint8),9,9,9,9,cv2.BORDER_CONSTANT,value=0)
        w_known=cv2.morphologyEx(w_pad,cv2.MORPH_CLOSE,np.ones((17,17),np.uint8))[9:-9,9:-9]
        w_out=cv2.copyMakeBorder(w_known,1,1,1,1,cv2.BORDER_CONSTANT)
        cv2.floodFill(w_out,None,(0,0),2)
        w_in=w_out[1:-1,1:-1]
        n_cb,cb_lbl=cv2.connectedComponents((barrier>0).astype(np.uint8),connectivity=8)
        if n_cb>1:
            cb_sizes=np.bincount(cb_lbl.ravel())
            cb_sizes[0]=0
            major_barrier=(cb_sizes[cb_lbl]>=28).astype(np.uint8)
            if major_barrier.any() and not np.array_equal(major_barrier,(barrier>0).astype(np.uint8)):
                wm_pad=cv2.copyMakeBorder(major_barrier,9,9,9,9,cv2.BORDER_CONSTANT,value=0)
                wm_known=cv2.morphologyEx(wm_pad,cv2.MORPH_CLOSE,np.ones((17,17),np.uint8))[9:-9,9:-9]
                wm_out=cv2.copyMakeBorder(wm_known,1,1,1,1,cv2.BORDER_CONSTANT)
                cv2.floodFill(wm_out,None,(0,0),2)
                wm_in=wm_out[1:-1,1:-1]
            else:
                wm_out,wm_in=w_out,w_in
        else:
            wm_out,wm_in=w_out,w_in
        if (fog>10).any():
            f_bin=(fog>10).astype(np.uint8)
            n_fg,fg_lbl=cv2.connectedComponents(f_bin,connectivity=8)
            f_cl=cv2.morphologyEx(f_bin,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
            dt_fg=cv2.distanceTransform(f_cl,cv2.DIST_L2,5)
            fog=fog.copy()
            for fid in range(1,n_fg):
                fm=(fg_lbl==fid)
                if float(dt_fg[fm].max())>=2.25 and np.count_nonzero(fm&(w_in==2))>=max(1,int(np.count_nonzero(fm)*0.25)):
                    fog[fm]=0
        for cur_win,cur_wout in (((w_in,w_out),(wm_in,wm_out)) if wm_in is not w_in else ((w_in,w_out),)):
            n_wpk,wpk_lbl=cv2.connectedComponents((cur_win==0).astype(np.uint8),connectivity=4)
            if n_wpk>1:
                dt_wout=cv2.distanceTransform((cur_wout!=2).astype(np.uint8),cv2.DIST_L2,5)[1:-1,1:-1]
                for pid in range(1,n_wpk):
                    m=(wpk_lbl==pid)
                    if int(np.count_nonzero(m))<65 or (0<=sy<m.shape[0] and 0<=sx<m.shape[1] and m[sy,sx]):
                        continue
                    if cur_win is not w_in and ((fog>10)&m).any():
                        continue
                    if float(dt_wout[m].min())<5.0:
                        continue
                    dt_pk=cv2.distanceTransform(m.astype(np.uint8),cv2.DIST_L2,5)
                    pk_max=float(dt_pk.max())
                    core_thr=max(4.0,min(7.5,pk_max*0.60))
                    core_trail=int(np.count_nonzero((trail>60)&m&(dt_pk>=core_thr)))
                    if float(dt_wout[m].min())<6.5 and not (int(np.count_nonzero(m))>=700 and pk_max>=11.0 and not ((fog>10)&m).any() and core_trail<=2):
                        continue
                    if pk_max>=5.5 and core_trail<=2:
                        donut[m]=1
        sup7=None
        ext_void=np.zeros(barrier.shape,bool)
        if donut.any():
            sup7=_corridor_support(barrier,7)
            if (fog>10).any():
                d5=cv2.dilate(donut,np.ones((5,5),np.uint8))
                n_fg,fg_lbl=cv2.connectedComponents((fog>10).astype(np.uint8),connectivity=8)
                fog=fog.copy()
                for fid in range(1,n_fg):
                    fm=(fg_lbl==fid)
                    if np.count_nonzero(fm&d5)>=max(1,int(np.count_nonzero(fm)*0.25)):
                        fog[fm]=0
            fog_keep=cv2.dilate((fog>10).astype(np.uint8),np.ones((5,5),np.uint8))>0
            yy_d,xx_d=np.indices(barrier.shape)
            allow=((barrier==0)&(trail<=40)&(w_in!=2)&(~fog_keep)&(sup7==0)&(((xx_d-sx)**2+(yy_d-sy)**2)>9)).astype(np.uint8)
            exp=donut.copy()
            k3=np.ones((3,3),np.uint8)
            for _ in range(16):
                exp=cv2.dilate(exp,k3)&allow
            donut|=exp
            seal_v=((barrier>0)|(fog>10)).astype(np.uint8)
            sp9=cv2.copyMakeBorder(seal_v,5,5,5,5,cv2.BORDER_CONSTANT,value=0)
            kc9=cv2.morphologyEx(sp9,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9)))[5:-5,5:-5]
            vs9=cv2.copyMakeBorder(kc9,1,1,1,1,cv2.BORDER_CONSTANT)
            cv2.floodFill(vs9,None,(0,0),2)
            ext_void=(vs9[1:-1,1:-1]==2)&((w_in==2)|(wm_in==2))&(trail<=40)&(fog<=10)&(~sup_bridge)
            if wm_in is not w_in:
                # Keep enclosed pillared interiors intact: only suppress wide open exterior bays where major_barrier lacks corridor support (radius 9)
                sup_major9=_corridor_support(major_barrier,9)>0
                ext_void=(vs9[1:-1,1:-1]==2)&(trail<=40)&(fog<=10)&(~sup_bridge)&((w_in==2)|((wm_in==2)&(~sup_major9)))
        excl_mask=((donut>0)|ext_void).astype(np.uint8)
        def build_free(b_mask):
            seal=((b_mask>0)|(fog>10)).astype(np.uint8)
            seal_pad=cv2.copyMakeBorder(seal,9,9,9,9,cv2.BORDER_CONSTANT,value=0)
            known=cv2.morphologyEx(seal_pad,cv2.MORPH_CLOSE,np.ones((17,17),np.uint8))[9:-9,9:-9]
            outside=cv2.copyMakeBorder(known,1,1,1,1,cv2.BORDER_CONSTANT)
            cv2.floodFill(outside,None,(0,0),2)
            out_inner=outside[1:-1,1:-1]
            # Suppress unvisited enclosed donut-hole voids (cliffs/forest cores trapped inside corridor loops)
            # and wide open exterior bays (>8 cells open to exterior void).
            if donut.any():
                out_inner[donut>0]=2
                out_inner[ext_void]=2
            pockets=(out_inner==0).astype(np.uint8)
            n_pk,pk_lbl=cv2.connectedComponents(pockets,connectivity=4)
            if n_pk>1:
                dt_out=cv2.distanceTransform((outside!=2).astype(np.uint8),cv2.DIST_L2,5)[1:-1,1:-1]
                for pid in range(1,n_pk):
                    m=(pk_lbl==pid)
                    if int(np.count_nonzero(m))<180 or (0<=sy<m.shape[0] and 0<=sx<m.shape[1] and m[sy,sx]) or (fog[m]>10).any():
                        continue
                    if float(dt_out[m].min())<8.5:
                        continue
                    dt_pk=cv2.distanceTransform(m.astype(np.uint8),cv2.DIST_L2,5)
                    pk_max=float(dt_pk.max())
                    core_thr=max(4.5,min(7.5,pk_max*0.60))
                    if pk_max>=9.0 and int(np.count_nonzero((trail>60)&m&(dt_pk>=core_thr)))<=2:
                        out_inner[m]=2
            g=((out_inner!=2)&(b_mask==0)).astype(np.uint8)
            g[(trail>120)&(b_mask==0)]=1
            g[(fog>10)&(b_mask==0)]=1
            if 0<=sy<g.shape[0] and 0<=sx<g.shape[1]:
                g[sy,sx]=1
            return g
        free=build_free(barrier)
        self.blocks=[e for e in self.blocks if e[1]>now]
        confirmed=[(bx,by) for (bx,by),_,ok in self.blocks if ok and math.dist(self.position,(bx,by))>9]
        terrain=None
        unblocked=None
        if confirmed:
            unblocked=free.copy()
            terrain=free.copy()
            near=[pt for pt in confirmed if math.dist(self.position,pt)<=18]
            if near:
                bx,by=near[-1]
                cv2.circle(terrain,((bx-l)//4,(by-t)//4),2,0,-1)
        for bx,by in confirmed:
            cv2.circle(free,((bx-l)//4,(by-t)//4),2,0,-1)
        if 0<=sy<free.shape[0] and 0<=sx<free.shape[1]:
            free[sy,sx]=1
            if terrain is not None:
                terrain[sy,sx]=1
            if unblocked is not None:
                unblocked[sy,sx]=1
        start=(sx,sy)
        reached=_flood_reached(free,start)
        self.path=[]
        if not _retrying_unseal:
            if stage_id is not None:
                stage_token=str(stage_id).strip()
                if stage_token:
                    if objective_seq is None or objective_seq!=self.last_objective_seq:
                        self.last_objective_seq=objective_seq
                        self.objective_obs_count+=1
                    if self.confirmed_stage_id is not None and self.confirmed_stage_id!=stage_token:
                        self.set_destination(None,now,"objective_changed",code_path="TabAtlas.plan:confirmed_stage_changed")
                    self.confirmed_stage_id=stage_token
                    if objective:
                        self.objective=objective
                    self.pending_objective=None
            elif objective:
                is_new_sample=(objective_seq is None) or (objective_seq!=self.last_objective_seq)
                if objective_seq is not None and is_new_sample:
                    self.last_objective_seq=objective_seq
                    self.objective_obs_count+=1
                elif objective_seq is None:
                    self.objective_obs_count+=1
                if not self.objective:
                    self.objective=objective
                    self.pending_objective=None
                elif self.objective!=objective and is_new_sample:
                    if self.pending_objective==objective:
                        self.set_destination(None,now,"objective_changed",code_path="TabAtlas.plan:independent_objective_changed")
                        self.objective=objective
                        self.pending_objective=None
                    else:
                        self.pending_objective=objective
                elif self.objective==objective and is_new_sample:
                    self.pending_objective=None
        if mode!="gemini":
            self.review=None
        if self.review and (now>self.review["expires"] or self.review["objective"]!=objective or self.review["zone"]!=zone):
            log_event("audit","map_discarded",id=self.review["id"],
                      reason="expired" if now>self.review["expires"] else "objective_changed")
            self.review=None
        answer=read(ROOT/"map_answer.json") if self.review else {}
        thin_free=None
        thin_clear=None
        thin_barrier=None
        thin_wall_only=None
        def get_thin_free():
            nonlocal thin_free, thin_clear, thin_barrier, thin_wall_only
            if thin_free is not None:
                return thin_free
            roi_w=self.walls[t:b,l:r]
            if roi_w.shape==(size[1]*4,size[0]*4):
                raw_wall=roi_w.reshape(size[1],4,size[0],4).max(axis=(1,3))
            else:
                raw_wall=cv2.resize(roi_w,size,interpolation=cv2.INTER_AREA)
            thin_wall_only=(raw_wall>=min(55,10+self.frames*6)).astype(np.uint8)
            if thin_wall_only.shape[0]>=2 and thin_wall_only.shape[1]>=2:
                sup_pinch=_corridor_support(thin_wall_only,4)>0
                diag_tl_br=(thin_wall_only[:-1,:-1]>0)&(thin_wall_only[1:,1:]>0)&(thin_wall_only[:-1,1:]==0)&(thin_wall_only[1:,:-1]==0)&(~sup_pinch[:-1,1:])
                diag_tr_bl=(thin_wall_only[:-1,1:]>0)&(thin_wall_only[1:,:-1]>0)&(thin_wall_only[:-1,:-1]==0)&(thin_wall_only[1:,1:]==0)&(~sup_pinch[:-1,:-1])
                if diag_tl_br.any():
                    thin_wall_only[:-1,1:][diag_tl_br]=1
                if diag_tr_bl.any():
                    thin_wall_only[:-1,:-1][diag_tr_bl]=1
            thin_wall_only[(fog>35)&(donut==0)&(~ext_void)]=0
            trail_core=cv2.erode(self.trail[t:b,l:r],np.ones((5,5),np.uint8))
            grid_core=cv2.resize(trail_core,size,interpolation=cv2.INTER_AREA)
            thin_wall_only[grid_core>160]=0
            thin_wall_only[solid_grid]=1
            thin_barrier=np.maximum(thin_wall_only,baked)
            thin_clear=cv2.distanceTransform(1-thin_barrier,cv2.DIST_L2,3)
            thin_free=build_free(thin_barrier)
            for bx,by in confirmed:
                cv2.circle(thin_free,((bx-l)//4,(by-t)//4),2,0,-1)
            if 0<=sy<thin_free.shape[0] and 0<=sx<thin_free.shape[1]:
                thin_free[sy,sx]=1
            return thin_free
        def _bridge_continents_grid(base_grid,base_reached,base_barrier,raw_wall_barrier,allow_open,avoid_mask=None,extra_goal=None):
            base_unvis,base_areas=_unvisited_continents(
                base_grid,base_reached,trail,baked,avoid_mask,
                min_area=20,min_unvis=16,return_areas=True,
            )
            unreached_fog=(fog>10)&(base_reached!=2)&(baked==0)
            if avoid_mask is not None:
                unreached_fog=unreached_fog&(~avoid_mask)
            target_all=base_unvis|unreached_fog
            if extra_goal is not None:
                gx_e,gy_e=extra_goal
                if 0<=gy_e<target_all.shape[0] and 0<=gx_e<target_all.shape[1]:
                    target_all=target_all.copy()
                    target_all[gy_e,gx_e]=True
            if not target_all.any():
                return base_grid,base_reached,target_all
            cur_grid,cur_reached=base_grid,base_reached
            for hop in range(22):
                rem=target_all&(cur_reached!=2)
                if not rem.any():
                    break
                bridged=bridge_disconnected_fog(cur_grid,cur_reached,base_barrier,baked,fog,confirmed,l,t,avoid=avoid_mask,allow_open_gap=(allow_open and hop==0),target_mask=rem,excluded=excl_mask)
                if bridged is None:
                    break
                cur_grid=bridged
                if 0<=sy<cur_grid.shape[0] and 0<=sx<cur_grid.shape[1]:
                    cur_grid[sy,sx]=1
                cur_reached=_flood_reached(cur_grid,start)
                # Sole-bridge narrow archway recovery: if a large unvisited continent (>=120 cells or with exit fog)
                # is still completely unreachable due to a stale handrail/oscillation baked_wall or confirmed block across its only narrow walled throat,
                # allow piercing a short plug strictly inside a tight 2-walled corridor throat (radius<=7).
                rem_after=target_all&(cur_reached!=2)
                if rem_after.any() and (baked.any() or confirmed):
                    sup_throat=_corridor_support(raw_wall_barrier,7)>0
                    baked_or_conf=baked.copy()
                    for bx,by in confirmed:
                        ug,vg=(bx-l)//4,(by-t)//4
                        if 0<=vg<baked_or_conf.shape[0] and 0<=ug<baked_or_conf.shape[1]:
                            cv2.circle(baked_or_conf,(ug,vg),2,1,-1)
                    baked_throat_only=(baked_or_conf>0)&sup_throat
                    n_bc,bc_lbl=cv2.connectedComponents((baked_or_conf>0).astype(np.uint8),connectivity=8)
                    has_valid_throat_plug=any(
                        0<int(np.count_nonzero(bc_lbl==bid))<=44 and int(np.count_nonzero((bc_lbl==bid)&sup_throat))>=2
                        for bid in (set(np.unique(bc_lbl[baked_throat_only]).tolist())-{0})
                    )
                    raw_free_nb=build_free(raw_wall_barrier)
                    raw_unvis,raw_areas=_unvisited_continents(
                        raw_free_nb,base_reached,trail,np.zeros_like(baked),avoid_mask,
                        min_area=20,min_unvis=16,return_areas=True,
                    )
                    major_rem=(((base_areas>=120)|(raw_areas>=120))&(cur_reached!=2)) if has_valid_throat_plug else np.zeros_like(rem_after,bool)
                    if not major_rem.any() and has_valid_throat_plug and (unreached_fog&(cur_reached!=2)).any():
                        _,u_lbl=cv2.connectedComponents(((raw_free_nb==1)&(cur_reached!=2)).astype(np.uint8),connectivity=4)
                        f_near=cv2.dilate((unreached_fog&(cur_reached!=2)).astype(np.uint8),np.ones((3,3),np.uint8))>0
                        f_ids=[cid for cid in (set(np.unique(u_lbl[f_near]).tolist())-{0}) if int(np.count_nonzero(u_lbl==cid))>=35]
                        if f_ids:
                            major_rem=np.isin(u_lbl,f_ids)
                    if major_rem.any():
                        throat_targets=(rem_after|raw_unvis)&(~excl_mask.astype(bool))
                        if extra_goal is not None and 0<=extra_goal[1]<throat_targets.shape[0] and 0<=extra_goal[0]<throat_targets.shape[1]:
                            throat_targets=throat_targets.copy()
                            throat_targets[extra_goal[1],extra_goal[0]]=True
                            major_rem=major_rem.copy()
                            major_rem[extra_goal[1],extra_goal[0]]=True
                        # Also unlock raw_free_nb cells inside sup_throat that were only blocked by confirmed/baked oscillation circles:
                        cur_grid_t=cur_grid.copy()
                        cur_grid_t[(raw_free_nb==1)&sup_throat]=1
                        cur_reached_t=_flood_reached(cur_grid_t,start)
                        if int(np.count_nonzero(major_rem&(cur_reached_t==2)))>int(np.count_nonzero(major_rem&(cur_reached==2))):
                            cur_grid,cur_reached=cur_grid_t,cur_reached_t
                        for _ in range(6):
                            if not (major_rem&(cur_reached!=2)).any():
                                break
                            rem_t=throat_targets&(cur_reached!=2)
                            if not rem_t.any():
                                break
                            bridged_t=bridge_disconnected_fog(cur_grid,cur_reached,raw_wall_barrier,baked,fog,[],l,t,avoid=avoid_mask,allow_open_gap=False,target_mask=rem_t,excluded=excl_mask,pierce_throat_baked=True)
                            if bridged_t is None:
                                bridged_t=bridge_disconnected_fog(cur_grid,cur_reached,base_barrier,baked,fog,confirmed,l,t,avoid=avoid_mask,allow_open_gap=False,target_mask=rem_t,excluded=excl_mask)
                            if bridged_t is None:
                                break
                            cur_grid=bridged_t
                            if 0<=sy<cur_grid.shape[0] and 0<=sx<cur_grid.shape[1]:
                                cur_grid[sy,sx]=1
                            cur_reached=_flood_reached(cur_grid,start)
                        # Continue normal baked-respecting multi-hop chaining beyond the reopened throat
                        for _ in range(16):
                            rem_n=throat_targets&(cur_reached!=2)
                            if not rem_n.any():
                                break
                            bridged_n=bridge_disconnected_fog(cur_grid,cur_reached,raw_wall_barrier,baked,fog,confirmed,l,t,avoid=avoid_mask,allow_open_gap=False,target_mask=rem_n,excluded=excl_mask)
                            if bridged_n is None:
                                break
                            cur_grid=bridged_n
                            if 0<=sy<cur_grid.shape[0] and 0<=sx<cur_grid.shape[1]:
                                cur_grid[sy,sx]=1
                            cur_reached=_flood_reached(cur_grid,start)
            return cur_grid,cur_reached,target_all
        def _remember_bridges(base_g,cur_g):
            added=((cur_g>0)&(base_g==0)&(raw_wall_only_all==0 if raw_wall_only_all is not None else True)).astype(np.uint8)*255
            if added.any():
                up=cv2.resize(added,(r-l,b-t),interpolation=cv2.INTER_NEAREST)
                cv2.max(self.bridge_corridors[t:b,l:r],up,self.bridge_corridors[t:b,l:r])
        raw_wall_only_all=None
        saved_br_all=(grid(self.bridge_corridors)>32)&(baked==0)&(~excl_mask.astype(bool))
        if saved_br_all.any():
            sup_throat_saved=_corridor_support(wall_only_barrier,7)>0
            for bx,by in confirmed:
                ug,vg=(bx-l)//4,(by-t)//4
                if 0<=vg<saved_br_all.shape[0] and 0<=ug<saved_br_all.shape[1] and not sup_throat_saved[vg,ug]:
                    y0_c,y1_c=max(0,vg-2),min(saved_br_all.shape[0],vg+3)
                    x0_c,x1_c=max(0,ug-2),min(saved_br_all.shape[1],ug+3)
                    saved_br_all[y0_c:y1_c,x0_c:x1_c]=False
        if self.goal:
            prev_goal_saved=self.goal
            follow_free=free
            if saved_br_all.any():
                follow_free=free.copy()
                follow_free[saved_br_all]=1
            self.follow(follow_free,start,l,t,trace,now,terrain,len(confirmed)>=2,unblocked)
            if self.boss_search_until:
                return
            if self.goal and (not self.path or self.temporary_barrier or self.frames in self.failed_frames):
                gx,gy=(self.goal[0]-l)//4,(self.goal[1]-t)//4
                goal_blocked_by_confirmed=(
                    self.temporary_barrier
                    and unblocked is not None
                    and 0<=gy<unblocked.shape[0]
                    and 0<=gx<unblocked.shape[1]
                    and unblocked[gy,gx]
                    and _flood_reached(unblocked,start)[gy,gx]==2
                )
                if not goal_blocked_by_confirmed and 0<=gy<free.shape[0] and 0<=gx<free.shape[1]:
                    tf=get_thin_free()
                    tf_saved=tf.copy()
                    if saved_br_all.any():
                        tf_saved[saved_br_all]=1
                    if not baked[gy,gx] and tf_saved[gy,gx] and _flood_reached(tf_saved,start)[gy,gx]==2:
                        self.failed_frames.discard(self.frames)
                        self.follow(tf_saved,start,l,t,trace,now)
                    elif not tf_saved[gy,gx]:
                        reached_tfs=_flood_reached(tf_saved,start)
                        best_tfs=None
                        for dy_n in range(-3,4):
                            for dx_n in range(-3,4):
                                nx_,ny_=gx+dx_n,gy+dy_n
                                if 0<=ny_<reached_tfs.shape[0] and 0<=nx_<reached_tfs.shape[1] and reached_tfs[ny_,nx_]==2 and not baked[ny_,nx_]:
                                    dn=dx_n*dx_n+dy_n*dy_n
                                    if best_tfs is None or dn<best_tfs[0]:
                                        best_tfs=(dn,nx_,ny_)
                        if best_tfs is not None:
                            _,nx_,ny_=best_tfs
                            term_world=(l+nx_*4+2,t+ny_*4+2)
                            gx,gy=nx_,ny_
                            self.failed_frames.discard(self.frames)
                            self.follow(tf_saved,start,l,t,trace,now,target_override=term_world)
                    if self.goal and not self.path:
                        reached_tf=_flood_reached(tf_saved,start)
                        yy_g,xx_g=np.indices(free.shape,dtype=np.float32)
                        d_g=cv2.magnitude(xx_g-sx,yy_g-sy)
                        clear_g=cv2.distanceTransform(1-barrier,cv2.DIST_L2,3)
                        allow_open=not frontier_candidates(reached,trail,clear_g,d_g,fog).any()
                        for base_grid,base_reached,base_barrier,raw_b in (
                            (follow_free,_flood_reached(follow_free,start),barrier,wall_only_barrier),
                            (tf_saved,reached_tf,thin_barrier,thin_wall_only),
                        ):
                            cur_grid,cur_reached,_=_bridge_continents_grid(base_grid,base_reached,base_barrier,raw_b,allow_open,extra_goal=(gx,gy))
                            if cur_reached[gy,gx]==2:
                                _remember_bridges(base_grid,cur_grid)
                                self.failed_frames.discard(self.frames)
                                self.follow(cur_grid,start,l,t,trace,now)
                                if self.path:
                                    break
                        if self.goal and (self.goal or prev_goal_saved) and not self.path and not cur_grid[gy,gx]:
                            best_nb=None
                            for dy_n in range(-4,5):
                                for dx_n in range(-4,5):
                                    nx_,ny_=gx+dx_n,gy+dy_n
                                    if 0<=ny_<cur_reached.shape[0] and 0<=nx_<cur_reached.shape[1] and cur_reached[ny_,nx_]==2 and not baked[ny_,nx_]:
                                        dn=dx_n*dx_n+dy_n*dy_n
                                        if best_nb is None or dn<best_nb[0]:
                                            best_nb=(dn,nx_,ny_)
                            if best_nb is not None:
                                _,nx_,ny_=best_nb
                                term_nb=(l+nx_*4+2,t+ny_*4+2)
                                self.failed_frames.discard(self.frames)
                                self.follow(cur_grid,start,l,t,trace,now,target_override=term_nb)
            if (self.goal and self.frames in self.failed_frames and len(self.failed_frames)>=3
                    and self.no_route_since is not None and now-self.no_route_since>=3.5):
                self.set_destination(None,now,"unreachable",code_path="TabAtlas.follow:sustained_no_route")
            if self.goal and not (self.review and answer.get("id")==self.review["id"]):
                return
        def _unseal_self_trapped_pocket():
            if self.position is None:
                return False
            # Only trigger when the player is severed from >=50% (and >=40 cells) of their own visited trail
            # OR trapped inside a tiny sealed pocket (<=55 reachable cells) while baked_walls/blocks exist nearby.
            visited_cells=(trail>60)
            total_vis=int(np.count_nonzero(visited_cells))
            reach_vis=int(np.count_nonzero(visited_cells&(reached==2)))
            reach_area=int(np.count_nonzero(reached==2))
            if not ((total_vis>=40 and reach_vis*2<total_vis) or (reach_area<=55 and total_vis>=20)):
                return False
            cx_p,cy_p=self.position
            unsealed=False
            for radius in (36,68,108):
                near_blocks=[e for e in self.blocks if math.dist((cx_p,cy_p),e[0])<=radius]
                x0_u,y0_u=max(0,cx_p-radius),max(0,cy_p-radius)
                x1_u,y1_u=min(self.baked_walls.shape[1],cx_p+radius+1),min(self.baked_walls.shape[0],cy_p+radius+1)
                sub_b=self.baked_walls[y0_u:y1_u,x0_u:x1_u]
                if not near_blocks and not cv2.countNonZero(sub_b):
                    continue
                if cv2.countNonZero(sub_b):
                    # Clear baked_walls within the recovery radius so MORPH_CLOSE(5,5) cannot re-seal the pocket neck.
                    mask_c=np.zeros_like(sub_b)
                    cv2.circle(mask_c,(cx_p-x0_u,cy_p-y0_u),radius,255,-1)
                    sub_b[mask_c>0]=0
                    unsealed=True
                if near_blocks:
                    self.blocks=[e for e in self.blocks if math.dist((cx_p,cy_p),e[0])>radius]
                    unsealed=True
                if unsealed:
                    self.failed_crossings=[e for e in self.failed_crossings if math.dist((cx_p,cy_p),e[0])>radius]
                    self.avoid=[e for e in self.avoid if math.dist((cx_p,cy_p),e[0])>max(72,radius)]
                    log_event("audit","pocket_unsealed",position=self.position,radius=radius,
                              reachedArea=reach_area,reachedVisited=reach_vis,totalVisited=total_vis)
                    break
            return unsealed
        if not self.goal or self.review:
            yy,xx=np.indices(free.shape,dtype=np.float32)
            d=cv2.magnitude(xx-sx,yy-sy)
            clear=cv2.distanceTransform(1-barrier,cv2.DIST_L2,3)
            unseen=cv2.distanceTransform((trail==0).astype(np.uint8),cv2.DIST_L2,3)
            fog_band=cv2.dilate(fog,np.ones((5,5),np.uint8))>10
            self.avoid=[entry for entry in self.avoid if entry[1]>now]
            self.arrived_avoid=[entry for entry in self.arrived_avoid if entry[1]>now]
            avoid=np.zeros(free.shape,bool)
            for (ax,ay),_ in self.avoid:
                avoid|=(xx-(ax-l)/4)**2+(yy-(ay-t)/4)**2<=16**2
            for (ax,ay),_ in self.arrived_avoid:
                avoid|=(xx-(ax-l)/4)**2+(yy-(ay-t)/4)**2<=2**2
            valid=frontier_candidates(reached,trail,clear,d,fog,avoid)
            nav_grid=free
            continent_bonus=np.zeros(free.shape,dtype=np.float32)
            if terrain is not None and not (valid&fog_band).any():
                reached_terrain=_flood_reached(terrain,start)
                valid_terrain=frontier_candidates(reached_terrain,trail,clear,d,fog,avoid)
                if valid_terrain.any() and ((valid_terrain&fog_band).any() or not valid.any()):
                    reached=reached_terrain
                    valid=valid_terrain
                    nav_grid=terrain
            if unblocked is not None and not (valid&fog_band).any() and (fog>10).any():
                reached_unblocked=_flood_reached(unblocked,start)
                valid_unblocked=frontier_candidates(reached_unblocked,trail,clear,d,fog,avoid)
                if (valid_unblocked&fog_band).any():
                    reached=reached_unblocked
                    valid=valid_unblocked
                    nav_grid=unblocked
            has_fog=bool((fog>10).any())
            reached_thin=None
            valid_thin=None
            if not (valid&fog_band).any():
                tf=get_thin_free()
                reached_thin=_flood_reached(tf,start)
                valid_thin=frontier_candidates(reached_thin,trail,thin_clear,d,fog,avoid)
                if has_fog and (valid_thin&fog_band).any():
                    reached=reached_thin
                    valid=valid_thin
                    nav_grid=tf
                    if unblocked is None:
                        unblocked=tf
                elif has_fog and ((fog>10)&(reached_thin!=2)&(baked==0)).any():
                    for base_grid,base_reached,base_barrier,base_clear in (
                        (free,reached,barrier,clear),
                        (tf,reached_thin,thin_barrier,thin_clear),
                    ):
                        bridged=bridge_disconnected_fog(base_grid,base_reached,base_barrier,baked,fog,confirmed,l,t,avoid=avoid,allow_open_gap=not valid.any(),excluded=excl_mask)
                        if bridged is not None:
                            if 0<=sy<bridged.shape[0] and 0<=sx<bridged.shape[1]:
                                bridged[sy,sx]=1
                            reached_bridge=_flood_reached(bridged,start)
                            valid_bridge=frontier_candidates(reached_bridge,trail,base_clear,d,fog,avoid)
                            if (valid_bridge&fog_band).any():
                                _remember_bridges(base_grid,bridged)
                                reached=reached_bridge
                                valid=valid_bridge
                                nav_grid=bridged
                                break
            fog_front_cells=int(np.count_nonzero(valid&fog_band))
            need_continent_eval=(fog_front_cells<60)
            if not need_continent_eval:
                tf_probe=get_thin_free()
                if reached_thin is None:
                    reached_thin=_flood_reached(tf_probe,start)
                probe_mask,probe_areas=_unvisited_continents(tf_probe,reached_thin,trail,baked,avoid,min_area=35,min_unvis=28,return_areas=True)
                tf_unlocked_cnt=int(np.count_nonzero((free==1)&(reached!=2)&(reached_thin==2)&(trail<=40)))
                if int(np.count_nonzero(probe_mask))>=120 or (probe_areas>=120).any() or tf_unlocked_cnt>=120:
                    need_continent_eval=True
            if need_continent_eval:
                tf=get_thin_free()
                if reached_thin is None:
                    reached_thin=_flood_reached(tf,start)
                if valid_thin is None:
                    valid_thin=frontier_candidates(reached_thin,trail,thin_clear,d,fog,avoid)
                def _apply_continent_bonus(cur_g,joined_mask):
                    _,bridged_lbl=cv2.connectedComponents(((cur_g==1)&(reached!=2)&(baked==0)).astype(np.uint8),connectivity=4)
                    eff_areas=np.zeros_like(bridged_lbl)
                    fog_chain=np.zeros(bridged_lbl.shape,bool)
                    for bid in (set(np.unique(bridged_lbl[joined_mask]).tolist())-{0}):
                        bm=(bridged_lbl==bid)&joined_mask
                        eff_areas[bm]=int(np.count_nonzero(bm))
                        if ((bridged_lbl==bid)&(fog>10)).any():
                            fog_chain|=bm
                    ea=eff_areas[joined_mask]
                    bonus_vals=np.where(
                        ea>=600,
                        np.minimum(72.0,46.0+(ea-600.0)*0.02),
                        np.where(ea>=180,np.minimum(42.0,28.0+(ea-180.0)*0.028),18.0),
                    ).astype(np.float32)
                    continent_bonus[joined_mask]=np.maximum(continent_bonus[joined_mask],bonus_vals)
                    if fog_chain.any():
                        continent_bonus[fog_chain&(fog_band|((fog>10)))]+=24.0
                tf_new_cont=(free==1)&(reached!=2)&(reached_thin==2)&(trail<=40)
                best_bridge=None
                for base_grid,base_reached,base_barrier,base_clear,raw_b in (
                    (free,reached,barrier,clear,wall_only_barrier),
                    (tf,reached_thin,thin_barrier,thin_clear,thin_wall_only),
                ):
                    cur_grid,cur_reached,target_all=_bridge_continents_grid(base_grid,base_reached,base_barrier,raw_b,not valid.any(),avoid_mask=avoid)
                    if cur_grid is not base_grid:
                        joined=target_all&(cur_reached==2)
                        joined_cnt=int(np.count_nonzero(joined))
                        min_req=30 if fog_front_cells==0 else 120
                        if joined_cnt>=min_req:
                            cont_front=frontier_candidates(cur_reached,trail,base_clear,d,np.zeros_like(fog),avoid)&joined
                            fog_front_b=((cur_reached==2)&(trail==0)&(d>6)&(~avoid)&(fog_band|(fog>10)))&joined
                            valid_bridge=frontier_candidates(cur_reached,trail,base_clear,d,fog,avoid)|cont_front|fog_front_b
                            if (valid_bridge&joined).any():
                                _,b_lbl=cv2.connectedComponents(((cur_grid==1)&(base_reached!=2)&(baked==0)).astype(np.uint8),connectivity=4)
                                max_chain=max((int(np.count_nonzero((b_lbl==bid)&joined)) for bid in (set(np.unique(b_lbl[joined]).tolist())-{0})),default=0)
                                if best_bridge is None or (max_chain,joined_cnt)>(best_bridge[0],best_bridge[1]):
                                    best_bridge=(max_chain,joined_cnt,cur_grid,cur_reached,valid_bridge,joined,base_grid is tf)
                def _apply_tf_unlocked_bonus():
                    if int(np.count_nonzero(tf_new_cont))>=30 and (valid_thin&(reached!=2)).any():
                        _,tf_lbl=cv2.connectedComponents(((tf==1)&(reached!=2)&(baked==0)).astype(np.uint8),connectivity=4)
                        for tid in (set(np.unique(tf_lbl[tf_new_cont]).tolist())-{0}):
                            tm=(tf_lbl==tid)&(reached_thin==2)
                            ta=int(np.count_nonzero(tm&(trail<=40)))
                            t_bonus=min(72.0,46.0+(ta-600.0)*0.02) if ta>=600 else (min(42.0,28.0+(ta-180.0)*0.028) if ta>=180 else 18.0)
                            continent_bonus[tm]=np.maximum(continent_bonus[tm],t_bonus)
                        return True
                    return False
                if best_bridge is not None:
                    _,_,cur_grid,cur_reached,valid_bridge,joined,used_tf=best_bridge
                    _remember_bridges(tf if used_tf else free,cur_grid)
                    _apply_continent_bonus(cur_grid,joined)
                    if used_tf and _apply_tf_unlocked_bonus():
                        valid_bridge=valid_bridge|valid_thin
                    reached=cur_reached
                    valid=valid|valid_bridge if fog_front_cells>0 else valid_bridge
                    nav_grid=cur_grid
                    if used_tf and unblocked is None:
                        unblocked=cur_grid
                elif (fog_front_cells==0 or int(np.count_nonzero(tf_new_cont))>=180) and _apply_tf_unlocked_bonus():
                    reached=reached_thin
                    valid=valid|valid_thin if fog_front_cells>0 else valid_thin
                    nav_grid=tf
                    if unblocked is None:
                        unblocked=tf
            if 0<int(np.count_nonzero(valid&fog_band))<40:
                unvis_cand=((reached==2)&(trail<=40)&(clear>=1.8)).astype(np.uint8)
                if int(np.count_nonzero(unvis_cand))>=240:
                    n_uc,uc_lbl=cv2.connectedComponents(unvis_cand,connectivity=4)
                    big_unvis=np.zeros(free.shape,bool)
                    for ucid in range(1,n_uc):
                        ucm=(uc_lbl==ucid)
                        if int(np.count_nonzero(ucm))>=240 and not (ucm&fog_band).any():
                            big_unvis|=ucm
                    if big_unvis.any():
                        broad_unvis=frontier_candidates(reached,trail,clear,d,np.zeros_like(fog),avoid)&big_unvis
                        if broad_unvis.any():
                            valid=valid|broad_unvis
            selected=self.select_review(answer,valid,l,t,now)
            if self.review and answer.get("id")==self.review["id"] and not selected:
                log_event("audit","map_discarded",id=self.review["id"],reason="candidate_no_longer_valid")
                self.review=None
            if selected:
                self.set_destination(selected,now,"gemini",assisted=True,code_path="TabAtlas.plan:gemini_review")
                log_event("audit","map_selected",zone=zone,goal=self.goal,choice=answer["choice"],id=self.review["id"])
                self.review=None
            if self.goal:
                if selected:
                    self.follow(nav_grid,start,l,t,trace,now,terrain,len(confirmed)>=2,unblocked)
                return
            self.assisted=False
            if not valid.any():
                self.isolated_frames.add(self.frames)
                if len(self.isolated_frames)>=2 and not _retrying_unseal and _unseal_self_trapped_pocket():
                    self.isolated_frames.clear()
                    self.plan(now,trace,mode,zone,objective,tab_frame,_retrying_unseal=True,objective_seq=objective_seq,stage_id=stage_id)
                return
            cost=walking_distance(nav_grid,start,valid.astype(np.uint8))
            reachable_valid=valid&np.isfinite(cost)
            if not reachable_valid.any():
                self.isolated_frames.add(self.frames)
                if len(self.isolated_frames)>=2 and not _retrying_unseal and _unseal_self_trapped_pocket():
                    self.isolated_frames.clear()
                    self.plan(now,trace,mode,zone,objective,tab_frame,_retrying_unseal=True,objective_seq=objective_seq,stage_id=stage_id)
                return
            self.isolated_frames.clear()
            valid=reachable_valid
            edge=cv2.dilate(fog,np.ones((9,9),np.uint8))>10
            fog_density=cv2.blur((fog>10).astype(np.float32),(13,13))
            heading_bonus=np.zeros(free.shape,dtype=np.float32)
            if self.heading is not None:
                hx,hy=self.heading
                heading_bonus=(((xx-sx)*hx+(yy-sy)*hy)>0).astype(np.float32)*6.0
            plaza_bonus=np.zeros(free.shape,dtype=np.float32)
            unvis_region=((reached==2)&(trail<=40)&(clear>=1.8)).astype(np.uint8)
            if int(np.count_nonzero(unvis_region))>=160:
                n_ub,ub_lbl=cv2.connectedComponents(unvis_region,connectivity=4)
                active_fog_front=bool((valid&fog_band).any())
                for uid in range(1,n_ub):
                    um=(ub_lbl==uid)
                    ucnt=int(np.count_nonzero(um))
                    if ucnt<160:
                        continue
                    dt_ub=cv2.distanceTransform(um.astype(np.uint8),cv2.DIST_L2,5)
                    max_r=float(dt_ub.max())
                    if max_r<4.5:
                        continue
                    # Reward large unvisited mapped territories (e.g. Ziggurat entrance square & distant staircase tips)
                    # especially when Tab fog has faded, matching bridged-continent priority for giant unvisited interiors.
                    if not active_fog_front and ucnt>=600:
                        base_pb=min(56.0,36.0+(ucnt-600.0)*0.015+max(0.0,max_r-6.0)*0.8)
                    elif not active_fog_front and ucnt>=240:
                        base_pb=min(40.0,22.0+(ucnt-240.0)*0.035+max(0.0,max_r-5.0)*0.8)
                    else:
                        base_pb=min(28.0,12.0+(ucnt-160.0)*0.010+max(0.0,max_r-6.0)*0.9)
                    um_expand=cv2.dilate(um.astype(np.uint8),np.ones((9,9),np.uint8))>0
                    tip_boost=np.minimum(22.0,np.maximum(0.0,cost-28.0)*0.24)
                    # Outer architectural rim / staircase tip bonus inside fogless unvisited territory:
                    ys_u,xs_u=np.nonzero(um)
                    if len(xs_u)>=40 and not active_fog_front:
                        cx_u,cy_u=float(np.mean(xs_u)),float(np.mean(ys_u))
                        rad_u=np.hypot(xx-cx_u,yy-cy_u)
                        max_rad=max(12.0,float(np.percentile(rad_u[um],95)))
                        rim_boost=np.clip((rad_u/max_rad-0.45)*18.0,0.0,12.0).astype(np.float32)
                    else:
                        rim_boost=0.0
                    tot_pb=base_pb+tip_boost+rim_boost
                    plaza_bonus[um_expand]=np.maximum(plaza_bonus[um_expand],tot_pb[um_expand])
            territory_bonus=np.maximum(continent_bonus,plaza_bonus)
            high_priority=(territory_bonus>=38.0)
            score=np.minimum(unseen,22)+np.minimum(clear,5)*1.5+edge*24+fog_density*16.0+territory_bonus+heading_bonus-np.minimum(cost*.18,np.where(high_priority,32.0+np.maximum(0.0,cost-120.0)*0.14,1e6))
            # Keep failed branches available when no better alternative exists.
            self.failed_branches=[entry for entry in self.failed_branches if now-entry[1]<600]
            for (bx,by),stamp in self.failed_branches:
                distance=cv2.magnitude(xx-(bx-l)/4,yy-(by-t)/4)
                score-=18*(1-(now-stamp)/600)*np.maximum(0,1-distance/12)
            if mode=="local":
                valid=nearest_fog_candidates(valid,fog_band,cost,trail)
            branch=self.branches.select(valid,nav_grid,score,trail,start,l,t) if mode=="local" else None
            gx,gy=branch or cv2.minMaxLoc(score,mask=valid.astype(np.uint8))[3]
            if branch:
                log_event("audit","branch_frontier",depth=len(self.branches.stack),goal=(l+gx*4+2,t+gy*4+2),fog=bool(fog_band[gy,gx]),steps=int(cost[gy,gx]))
            if mode=="gemini" and tab_frame is not None and now>=self.next_review and zone:
                points=[]
                candidates=valid.astype(np.uint8)
                for _ in range(3):
                    if not candidates.any():
                        break
                    u,v=cv2.minMaxLoc(score,mask=candidates)[3]
                    points.append((l+u*4+2,t+v*4+2))
                    cv2.circle(candidates,(u,v),14,0,-1)
                if len(points)>1:
                    image=self.preview()
                    for n,(px,py) in enumerate(points,1):
                        center=(px-self.bounds[0],py-self.bounds[1])
                        cv2.circle(image,center,13,(0,0,0),-1)
                        cv2.putText(image,str(n),(center[0]-6,center[1]+7),0,.65,(255,255,255),2)
                    key=uuid.uuid4().hex
                    folder=ROOT/"map_reviews"
                    folder.mkdir(exist_ok=True)
                    if (cv2.imwrite(str(folder/(key+"_atlas.png")),image)
                            and cv2.imwrite(str(folder/(key+"_tab.jpg")),tab_frame,[cv2.IMWRITE_JPEG_QUALITY,93])):
                        for old in sorted(folder.glob("*_atlas.png"),key=lambda p:p.stat().st_mtime)[:-50]:
                            old.with_name(old.name.replace("_atlas.png","_tab.jpg")).unlink(missing_ok=True)
                            old.unlink(missing_ok=True)
                        self.review=dict(id=key,points=points,origin=self.position,
                                         zone=zone,objective=objective,expires=now+15)
                        log_event("audit","map_review",**self.review)
                self.next_review=now+45
            self.set_destination((l+gx*4+2,t+gy*4+2),now,"frontier",code_path="TabAtlas.plan:frontier_selected")
            self.follow(nav_grid,start,l,t,trace,now,terrain,len(confirmed)>=2,unblocked)

    def preview(self):
        l,t,r,b=self.bounds
        roi=np.s_[t:b,l:r]
        img=np.full((b-t,r-l,3),(24,19,15),np.uint8)
        self._reconcile_trail(roi)
        img[self.fog[roi]>0]=(30,178,235)
        img[self.trail[roi]>0]=(100,177,49)
        img[self.baked_walls[roi]>0]=(45,75,245)
        img[self.walls[roi]>50]=(215,165,90)
        for (x,y),_,confirmed in self.blocks:
            if confirmed:
                cv2.circle(img,(x-l,y-t),6,(55,55,235),2)
        if self.path:
            points=np.int32(self.path)-(l,t)
            cv2.polylines(img,[points.astype(np.int32)],False,(244,98,230),2)
            cv2.circle(img,tuple(points[-1]),6,(244,98,230),2)
        cv2.circle(img,(self.position[0]-l,self.position[1]-t),5,(255,255,255),-1)
        return img
