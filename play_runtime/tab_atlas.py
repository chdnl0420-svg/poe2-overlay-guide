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


class TabAtlas:
    def __init__(self):
        self.encounter=None
        self.retrying=self.relocating=False
        self.walls=np.zeros((2048,2048),np.uint8)
        self.trail=np.zeros_like(self.walls)
        self.fog=np.zeros_like(self.walls)
        self.position=None
        self.bounds=None
        self.path=[]
        self.temporary_barrier=False
        self.goal=None
        self.objective=None
        self.pending_objective=None
        self.failed_frames=set()
        self.best=math.inf
        self.progress=0.
        self.avoid=[]
        self.arrived_avoid=[]
        self.heading=None
        self.failed_branches=[]
        self.failed_crossings=[]
        self.execution=None
        self.retry=0.
        self.aligned=False
        self.frames=0
        self.anchor=None
        self.revisiting=False
        self.pending=None
        self.blocks=[]
        self.review=None
        self.next_review=0
        self.assisted=False

    def note_boss(self,zone,instance,now):
        if self.aligned and self.frames>=3 and self.position and zone and instance:
            self.encounter=(zone,instance,now,self.position)

    def arm_retry(self,zone,instance,now):
        self.relocating=False
        self.retrying=False
        if not self.encounter:
            return False
        area,key,seen,point=self.encounter
        self.encounter=None
        if not instance or (zone,instance)!=(area,key) or not 0<=now-seen<=6:
            return False
        self.retry_key=instance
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

    def observe(self,mask,origin,shift,now,fog=None):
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
            self.set_destination(self.retry_point,now,"boss_return")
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
                if now<self.retry:
                    return False
                self.retry=now+1
                l,t,r,b=self.bounds
                score,x,y=locate(l-w//2,t-h//2,r+w//2,b+h//2)
                if score<.44:
                    return False
        if x<16 or y<16 or x+w+16>self.walls.shape[1] or y+h+16>self.walls.shape[0]:
            for key in ("walls","trail","fog"):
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
            self.path=[]
            self.failed_branches=[((u+512,v+512),stamp) for (u,v),stamp in self.failed_branches]
            self.avoid=[((u+512,v+512),expiry) for (u,v),expiry in self.avoid]
            self.arrived_avoid=[((u+512,v+512),expiry) for (u,v),expiry in self.arrived_avoid]
            if self.goal:
                self.goal=tuple(v+512 for v in self.goal)
            self.review=None
        rect=np.s_[y:y+h,x:x+w]
        tile=self.walls[rect]
        cv2.addWeighted(tile,.82,mask,.18,0,tile)
        cv2.max(tile,cv2.min(mask,58),tile)
        if fog is not None:
            self.fog[rect]=fog
        l,t,r,b=self.bounds or (x,y,x+w,y+h)
        self.bounds=min(l,x),min(t,y),max(r,x+w),max(b,y+h)
        new=x+ox,y+oy
        if self.position and math.dist(new,self.position)<32:
            cv2.line(self.trail,self.position,new,255,9)
        cv2.circle(self.trail,new,5,255,-1)
        if self.anchor is None or math.dist(self.anchor,new)>36:
            self.anchor=new
            self.arrival=now
        if self.position is not None:
            step_dx,step_dy=new[0]-self.position[0],new[1]-self.position[1]
            step_len=math.hypot(step_dx,step_dy)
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
        self.frames+=1
        self.aligned=True
        return True

    def command(self,delta,now):
        if self.aligned and math.hypot(*delta)>=75:
            self.pending=self.position,delta,now

    def measure(self,now):
        if not self.pending:
            return
        (x,y),(dx,dy),stamp=self.pending
        if now-stamp<.4:
            return
        self.pending=None
        if now-stamp>2 or not self.aligned:
            return
        mx,my=self.position[0]-x,self.position[1]-y
        if math.hypot(mx,my)>=32:
            return
        forward=(mx*dx+my*dy)/math.hypot(dx,dy)
        if forward>3:
            return
        self.record_obstruction((x,y),(dx,dy),now)
        if self.blocks[-1][2]:
            log_event("audit","blocked_heading",origin=(x,y),delta=(mx,my),
                      forward=round(forward,2),goal=self.goal)

    def record_obstruction(self,origin,delta,now):
        x,y=origin
        dx,dy=delta
        length=math.hypot(dx,dy)
        if length<1:
            return
        hit=(round(x+12*dx/length),round(y+12*dy/length))
        confirmed=any(now<expiry and math.dist(pt,hit)<8 for pt,expiry,_ in self.blocks)
        self.blocks.append((hit,now+(60 if confirmed else 20),confirmed))

        if confirmed:
            self.replan()
            if self.goal and math.isfinite(self.best):
                self.failed_crossings=[(pt,stamp) for pt,stamp in self.failed_crossings
                                       if stamp>self.progress]
                self.failed_crossings.append(((x,y),now))
                nearby=[stamp for pt,stamp in self.failed_crossings if math.dist(pt,(x,y))<=24]
                if len(nearby)>=4 and now-nearby[0]>=20:
                    self.set_destination(None,now,"blocked_crossing")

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
        if not active or not self.aligned or not self.goal or not self.position:
            self.execution=None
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
            self.set_destination(None,now,"blocked_crossing")
            self.temporary_barrier=False

    def set_destination(self,goal,now,reason,assisted=False):
        self.execution=None
        previous=self.goal
        if self.retrying:
            log_event("audit","boss_return_result",point=previous,reason=reason)
        self.retrying=reason=="boss_return"
        if reason=="objective_changed":
            self.failed_branches.clear()
            self.avoid.clear()
            self.arrived_avoid.clear()
        elif previous and reason in ("unreachable","blocked_crossing"):
            self.failed_branches.append((previous,now))
        elif previous and reason=="arrived":
            self.failed_branches=[entry for entry in self.failed_branches if math.dist(previous,entry[0])>48]
        if previous and reason in ("unreachable","blocked_crossing"):
            self.avoid.append((previous,now+45))
        elif previous and reason=="arrived":
            self.arrived_avoid.append((previous,now+45))
        self.failed_crossings.clear()
        self.goal=goal
        self.assisted=assisted
        self.failed_frames.clear()
        self.best=math.inf
        self.progress=now
        self.replan()
        log_event("audit","destination",previous=previous,goal=goal,reason=reason,assisted=assisted)

    def follow(self,free,start,l,t,trace,now,terrain=None,bypass_stale=False,unblocked=None):
        self.temporary_barrier=False
        gx,gy=(self.goal[0]-l)//4,(self.goal[1]-t)//4
        path=trace(free,start,(gx,gy)) if free[gy,gx] else []
        if not path and (gx,gy)!=start:
            for alt in (terrain,unblocked):
                if alt is not None and alt[gy,gx]:
                    route=trace(alt,start,(gx,gy))
                    if route:
                        self.failed_frames.clear()
                        prefix=[]
                        for u,v in route:
                            if not free[v,u]:
                                break
                            prefix.append((l+u*4+2,t+v*4+2))
                        if free[gy,gx] and (bypass_stale or len(prefix)<3):
                            path=route
                        else:
                            # A temporary block can split a corridor. Follow only its safe prefix.
                            self.temporary_barrier=True
                            self.path=prefix
                            return
                        break
            if not path:
                self.failed_frames.add(self.frames)
                if len(self.failed_frames)>=3:
                    self.set_destination(None,now,"unreachable")
                return
        self.failed_frames.clear()
        remaining=len(path)*4
        if remaining<16:
            self.set_destination(None,now,"arrived")
            return
        if remaining<self.best:
            self.best,self.progress=remaining,now
        self.path=[(l+u*4+2,t+v*4+2) for u,v in path]

    def plan(self,now,trace,mode="local",zone="",objective="",tab_frame=None):
        if not self.aligned:
            return
        l,t,r,b=self.bounds
        x,y=self.position
        l,t=l//4*4,t//4*4
        r,b=(r+3)//4*4,(b+3)//4*4
        size=(r-l)//4,(b-t)//4
        def grid(img):
            return cv2.resize(img[t:b,l:r],size,interpolation=cv2.INTER_AREA)
        wall=cv2.resize(cv2.dilate(self.walls[t:b,l:r],np.ones((3,3),np.uint8)),size,interpolation=cv2.INTER_AREA)
        trail=grid(self.trail)
        fog=grid(self.fog)
        sx,sy=(x-l)//4,(y-t)//4
        def build_free(b_mask):
            seal=((b_mask>0)|(fog>10)).astype(np.uint8)
            known=cv2.morphologyEx(seal,cv2.MORPH_CLOSE,np.ones((23,23),np.uint8))
            outside=cv2.copyMakeBorder(known,1,1,1,1,cv2.BORDER_CONSTANT)
            cv2.floodFill(outside,None,(0,0),2)
            g=((outside[1:-1,1:-1]!=2)&(b_mask==0)).astype(np.uint8)
            g[(trail>120)&(b_mask==0)]=1
            g[(fog>10)&(b_mask==0)]=1
            if 0<=sy<g.shape[0] and 0<=sx<g.shape[1]:
                g[sy,sx]=1
            return g
        barrier=(wall>=min(55,5+self.frames*6)).astype(np.uint8)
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
        reached=free.copy()
        cv2.floodFill(reached,None,(sx,sy),2)
        start=(sx,sy)
        self.path=[]
        if objective and self.objective and self.objective!=objective:
            if self.pending_objective==objective:
                self.set_destination(None,now,"objective_changed")
                self.objective=objective
                self.pending_objective=None
            else:
                self.pending_objective=objective
        else:
            self.pending_objective=None
            if objective:
                self.objective=objective
        if mode!="gemini":
            self.review=None
        if self.review and (now>self.review["expires"] or self.review["objective"]!=objective or self.review["zone"]!=zone):
            log_event("audit","map_discarded",id=self.review["id"],
                      reason="expired" if now>self.review["expires"] else "objective_changed")
            self.review=None
        answer=read(ROOT/"map_answer.json") if self.review else {}
        thin_free=None
        thin_clear=None
        def get_thin_free():
            nonlocal thin_free, thin_clear
            if thin_free is not None:
                return thin_free
            raw_wall=grid(self.walls)
            thin_barrier=(raw_wall>=min(65,12+self.frames*8)).astype(np.uint8)
            thin_barrier[fog>35]=0
            trail_core=cv2.erode(self.trail[t:b,l:r],np.ones((5,5),np.uint8))
            grid_core=cv2.resize(trail_core,size,interpolation=cv2.INTER_AREA)
            thin_barrier[grid_core>160]=0
            thin_clear=cv2.distanceTransform(1-thin_barrier,cv2.DIST_L2,3)
            thin_free=build_free(thin_barrier)
            for bx,by in confirmed:
                cv2.circle(thin_free,((bx-l)//4,(by-t)//4),2,0,-1)
            return thin_free
        if self.goal:
            self.follow(free,start,l,t,trace,now,terrain,len(confirmed)>=2,unblocked)
            if self.goal and not self.path and (fog>10).any():
                tf=get_thin_free()
                self.failed_frames.discard(self.frames)
                self.follow(tf,start,l,t,trace,now,terrain,len(confirmed)>=2,unblocked if unblocked is not None else tf)
            if self.goal and not (self.review and answer.get("id")==self.review["id"]):
                return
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
                avoid|=(xx-(ax-l)/4)**2+(yy-(ay-t)/4)**2<=12**2
            for (ax,ay),_ in self.arrived_avoid:
                avoid|=(xx-(ax-l)/4)**2+(yy-(ay-t)/4)**2<=2**2
            valid=frontier_candidates(reached,trail,clear,d,fog,avoid)
            nav_grid=free
            if terrain is not None and not (valid&fog_band).any():
                reached_terrain=terrain.copy()
                cv2.floodFill(reached_terrain,None,(sx,sy),2)
                valid_terrain=frontier_candidates(reached_terrain,trail,clear,d,fog,avoid)
                if valid_terrain.any() and ((valid_terrain&fog_band).any() or not valid.any()):
                    reached=reached_terrain
                    valid=valid_terrain
                    nav_grid=terrain
            if unblocked is not None and not (valid&fog_band).any() and (fog>10).any():
                reached_unblocked=unblocked.copy()
                cv2.floodFill(reached_unblocked,None,(sx,sy),2)
                valid_unblocked=frontier_candidates(reached_unblocked,trail,clear,d,fog,avoid)
                if (valid_unblocked&fog_band).any():
                    reached=reached_unblocked
                    valid=valid_unblocked
                    nav_grid=unblocked
            if not (valid&fog_band).any() and (fog>10).any():
                tf=get_thin_free()
                reached_thin=tf.copy()
                cv2.floodFill(reached_thin,None,(sx,sy),2)
                valid_thin=frontier_candidates(reached_thin,trail,thin_clear,d,fog,avoid)
                if (valid_thin&fog_band).any():
                    reached=reached_thin
                    valid=valid_thin
                    nav_grid=tf
                    if unblocked is None:
                        unblocked=tf
            selected=self.select_review(answer,valid,l,t,now)
            if self.review and answer.get("id")==self.review["id"] and not selected:
                log_event("audit","map_discarded",id=self.review["id"],reason="candidate_no_longer_valid")
                self.review=None
            if selected:
                self.set_destination(selected,now,"gemini",assisted=True)
                log_event("audit","map_selected",zone=zone,goal=self.goal,choice=answer["choice"],id=self.review["id"])
                self.review=None
            if self.goal:
                if selected:
                    self.follow(nav_grid,start,l,t,trace,now,terrain,len(confirmed)>=2,unblocked)
                return
            self.assisted=False
            if not valid.any():
                return
            edge=cv2.dilate(fog,np.ones((9,9),np.uint8))>10
            fog_density=cv2.blur((fog>10).astype(np.float32),(13,13))
            heading_bonus=np.zeros(free.shape,dtype=np.float32)
            if self.heading is not None:
                hx,hy=self.heading
                heading_bonus=(((xx-sx)*hx+(yy-sy)*hy)>0).astype(np.float32)*6.0
            cost=walking_distance(nav_grid,start,valid.astype(np.uint8))
            score=np.minimum(unseen,17)+np.minimum(clear,5)*1.5+edge*18+fog_density*14.0+heading_bonus-cost*.18
            # Keep failed branches available when no better alternative exists.
            self.failed_branches=[entry for entry in self.failed_branches if now-entry[1]<600]
            for (bx,by),stamp in self.failed_branches:
                distance=cv2.magnitude(xx-(bx-l)/4,yy-(by-t)/4)
                score-=18*(1-(now-stamp)/600)*np.maximum(0,1-distance/12)
            gx,gy=cv2.minMaxLoc(score,mask=valid.astype(np.uint8))[3]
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
            self.set_destination((l+gx*4+2,t+gy*4+2),now,"frontier")
            self.follow(nav_grid,start,l,t,trace,now,terrain,len(confirmed)>=2,unblocked)

    def preview(self):
        l,t,r,b=self.bounds
        roi=np.s_[t:b,l:r]
        img=np.full((b-t,r-l,3),(24,19,15),np.uint8)
        img[self.walls[roi]>50]=(215,165,90)
        img[self.fog[roi]>0]=(30,178,235)
        img[self.trail[roi]>0]=(100,177,49)
        for (x,y),_,confirmed in self.blocks:
            if confirmed:
                cv2.circle(img,(x-l,y-t),6,(55,55,235),2)
        if self.path:
            points=np.int32(self.path)-(l,t)
            cv2.polylines(img,[points.astype(np.int32)],False,(244,98,230),2)
            cv2.circle(img,tuple(points[-1]),6,(244,98,230),2)
        cv2.circle(img,(self.position[0]-l,self.position[1]-t),5,(255,255,255),-1)
        return img
