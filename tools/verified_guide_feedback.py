import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from play_runtime.vision_policy_evidence import open_shared


@dataclass
class VerifiedInput:
    row: dict
    digests: tuple
    frame: np.ndarray
    after: np.ndarray


def snapshot(path, maximum):
    if path.resolve() != path.absolute() or path.is_symlink():
        raise ValueError("non-local demonstration path")
    with open_shared(path) as f:
        data=f.read(maximum+1)
    if not 0 < len(data) <= maximum:
        raise ValueError("invalid demonstration size")
    return data


def _valid_point(point,shape):
    return isinstance(point,list) and len(point)==2 and all(
        type(k) is int and 0<=k<n for k,n in zip(point,shape[1::-1]))


def proof(folder,expected):
    folder=Path(folder).absolute()
    data=snapshot(folder/"evidence.json",16384)
    if hashlib.sha256(data).hexdigest()!=expected:
        raise ValueError("record changed after review")
    row=json.loads(data)
    if (not isinstance(row,dict) or row.get("version")!=1 or row.get("source")!="guide_computer_use_demo"
            or row.get("autonomous") is not False or row.get("request_id")!=folder.name
            or not re.fullmatch("[0-9a-f]{32}",folder.name) or not re.fullmatch("[0-9a-f]{32}",str(row.get("series")))
            or not str(row.get("zone","")).startswith("Hideout") or row.get("ctrl",False) is not False):
        raise ValueError("missing guide evidence")
    frames=[]
    digests=[]
    for phase,name in (("before","before.png"),("proof","observed.png"),("after","after.png")):
        info=row.get(phase)
        if not isinstance(info,dict) or info.get("file")!=name:
            raise ValueError("unexpected frame name")
        data=snapshot(folder/name,64*1024*1024)
        digest=hashlib.sha256(data).hexdigest()
        if digest!=info.get("sha256") or not data.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError("frame digest mismatch")
        frame=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
        cursor=info.get("cursor")
        target=row.get("input")!="press_key"
        if (frame is None or not isinstance(cursor,list) or len(cursor)!=2
                or not all(type(n) is int and -(2**31)<=n<2**31 for n in cursor)
                or target and not _valid_point(cursor,frame.shape)):
            raise ValueError("invalid frame or cursor")
        if frames and frames[0].shape!=frame.shape:
            raise ValueError("changed client rectangle")
        frames.append(frame)
        digests.extend((digest,hashlib.sha256(memoryview(frame)).hexdigest()))
    stamps=(row["before"].get("captured"),row["proof"].get("captured"),row.get("issued"),
            row.get("completed"),row["after"].get("captured"))
    if (not all(type(t) in (int,float) and math.isfinite(t) for t in stamps)
            or not stamps[0]<stamps[1]<=stamps[2]<stamps[3]<stamps[4] or stamps[1]!=row.get("observed")
            or stamps[2]-stamps[1]>.35 or stamps[4]-stamps[0]>6
            or row["before"]["cursor"]!=row["proof"]["cursor"]):
        raise ValueError("stale or inconsistent observation")
    game=row.get("game")
    if (not isinstance(game,list) or len(game)!=3 or any(type(n) is not int or n<=0 for n in game[:2])
            or type(game[2]) not in (int,float) or not 0<game[2]<=row.get("created_at",0)):
        raise ValueError("missing game identity")
    return _input(row,tuple(digests),frames[1],frames[2])

_MARKERS={"open_stash":("point_stash","personal_stash"), "close_stash":("point_close","closed"),
          "close_inventory":("point_inventory_close","closed"),
          "select_node":("point_node","node_selected"),
          "open_device":("point_device","atlas"), "close_atlas":("point_atlas_close","closed")}


def _input(row,digests,frame,after):
    step=row.get("step")
    if row.get("input")=="mouse_curve":
        if (step not in {pair[0] for pair in _MARKERS.values()} or row.get("outcome")!="pointed"
                or row.get("point")!=row["after"]["cursor"] or "clicks" in row or "key" in row):
            raise ValueError("invalid hover")
        return VerifiedInput(row,digests,frame,after)
    release=row.get("released")
    expected=180 if row.get("input")=="press_key" else 40
    if (type(release) is not int or not 0<release<2**32
            or not expected-15 <= (release-row["issued"]*1000)%(2**32) <= expected+350
            or not 0<=((row["completed"]*1000-release)%(2**32))<=350
            or row["proof"]["cursor"]!=row["after"]["cursor"]):
        raise ValueError("no matching release")
    if row.get("input")=="click":
        leftover=step in ("close_atlas","close_stash") and row.get("outcome")=="inventory_remaining"
        if (step not in _MARKERS or not leftover and _MARKERS[step][1]!=row.get("outcome")
                or row.get("button")!="left" or type(row.get("clicks")) is not int or row["clicks"]!=1
                or row.get("ctrl") is not False or row.get("point")!=row["proof"]["cursor"]):
            raise ValueError("invalid or unverified click")
    elif row.get("input")=="press_key":
        movement={"move_up":"W","move_left":"A","move_down":"S","move_right":"D"}
        if (step not in movement or row.get("key")!=movement[step] or row.get("holdMs")!=180
                or row.get("outcome")!="needs_review" or "button" in row or "clicks" in row or "point" in row):
            raise ValueError("unknown movement")
    else:
        raise ValueError("unsupported input")
    return VerifiedInput(row,digests,frame,after)


def check_split(train,validation):
    used=set()
    for group in (train,validation):
        values=set()
        for item in group:
            keys={("request",item.row["request_id"]),("series",item.row["series"])}
            if not keys.isdisjoint(values):
                raise ValueError("duplicate demonstration")
            values.update(keys)
            values.update(("digest",digest) for digest in item.digests)
        if not used.isdisjoint(values):
            raise ValueError("validation overlaps with training")
        used.update(values)


def paired(hover,row):
    return bool(hover and hover.get("game") and row["input"]=="click" and row["step"] in _MARKERS and
                hover["input"]=="mouse_curve" and hover["outcome"]=="pointed" and
                hover["step"]==_MARKERS[row["step"]][0] and
                0<row["before"]["captured"]-hover["completed"]<=120 and
                all(hover.get(k)==row.get(k) for k in ("series","point","zone","game")))


def continuous_view(previous,current):
    if previous is None or previous.shape!=current.shape:
        return False
    frames=[cv2.resize(image,(240,144),interpolation=cv2.INTER_AREA) for image in (previous,current)]
    delta=cv2.absdiff(*frames).max(axis=2)
    return bool(np.mean(delta>25)<.08 and all(np.std(f)>5 for f in frames))


def approach_history(moves,target,score):
    name,x,y=target
    if (not moves or any(p[0]==name for p in moves[0]["before"])
            or [p for p in moves[-1]["after"] if p[0]==name]!=[target]):
        return []
    point=np.asarray((x,y),dtype=float)
    centre=np.asarray((480.,264.))
    finish=np.linalg.norm(point-centre)
    reveal=next((i for i,row in enumerate(moves)
                 if any(p[0]==name for p in row["before"]+row["after"])),None)
    if reveal is None:
        return []
    stop=reveal+int(not any(p[0]==name for p in moves[reveal]["before"]))
    arc=0.
    positions=[]
    for step in reversed(moves):
        dx,dy,travel=step["shift"]
        if not all(map(math.isfinite,(dx,dy,travel))) or abs(math.hypot(dx,dy)-travel)>1.:
            return []
        for phase in ("after","before"):
            if phase=="before" and travel>=3.:
                point=point-(dx,dy)
                arc+=travel
            marks=[p[1:] for p in step[phase] if p[0]==name]
            if len(marks)>1:
                return []
            if marks:
                if math.dist(point,marks[0])>arc*.5:
                    return []
                point=np.asarray(marks[0],dtype=float)
                arc=0.
            if phase=="after":
                end=np.linalg.norm(point-centre)
        positions.append((step["key"],np.linalg.norm(point-centre),end,travel))
    best=positions[-1][1]
    gains=[]
    for key,start,end,travel in list(reversed(positions))[:stop]:
        advance=min(start,best)-max(finish,end)
        if advance>=4. and travel>=3.:
            gains.append((key,advance))
        best=min(best,end)
    total=sum(gain for _,gain in gains)
    if not total:
        return []
    return [(key,float(score*gain/(total+max(finish,best)))) for key,gain in gains]


def observed_progress(moves,target,score):
    name,x,y=target
    def marker(points):
        found=[(u,v) for label,u,v in points if label==name]
        return found[0] if len(found)==1 else None
    def distance(point):
        return math.dist(point,(480,264))
    first=last=None
    offset=np.zeros(2)
    gains=[]
    best=math.inf
    for i,row in enumerate(moves):
        before=marker(row["before"])
        after=marker(row["after"])
        if before is None and i and not any(t[0]==name for t in row["before"]):
            before=marker(moves[i-1]["after"])
        if any(sum(t[0]==name for t in row[key])>1 for key in ("before","after")):
            return []
        if last is None:
            first=last=before or after
            if first is not None:
                best=distance(first)
            if not before:
                continue
        dx,dy,magnitude=row["shift"]
        if magnitude<3 or not all(map(math.isfinite,row["shift"])):
            return []
        offset+=(dx,dy)
        if not after:
            continue
        expected=np.asarray(last)+offset
        if math.dist(after,expected)>.5*math.hypot(*offset):
            return []
        if before:
            gain=min(best,distance(before))-max(distance(after),distance((x,y)))
            if gain>=4:
                gains.append((row["key"],gain))
        best=min(best,distance(after))
        last=after
        offset.fill(0)
    if not gains or last!=(x,y) or marker(moves[-1]["after"])!=last:
        return []
    total=sum(value for _,value in gains)
    net=min(total,distance(first)-distance(last))
    if net<=0:
        return []
    available=score*net/(net+distance(last))
    return [(key,available*gain/total) for key,gain in gains]


def credited_rows(rows):
    from tempfile import TemporaryDirectory
    from play_runtime.vision_approach import Approach
    from play_runtime.vision_expedition import Expedition
    result={}
    with TemporaryDirectory() as temp:
        paths={}
        seen=set()
        previous=None
        moves=[]
        for row in rows:
            if row.get("split","training")!="training":
                raise ValueError("only training samples may receive learning credit")
            if row["key"] in seen:
                raise ValueError("replayed input receipt")
            seen.add(row["key"])
            episode=row.get("episode")
            if episode not in paths:
                paths[episode]=Approach(Expedition(Path(temp)/str(len(paths))))
            path=paths[episode]
            if row.get("continuous") is False or row.get("break_before") or previous is not None and (not 0<row["issued"]-previous["issued"]<=120
                    or previous.get("episode")!=row.get("episode")
                    or previous.get("game")!=row.get("game") or previous["zone"]!=row["zone"]):
                path.clear()
                moves.clear()
            previous=row
            if row["source"]!="hideout":
                path.clear()
                moves.clear()
                if (row.get("node_preview") and row["source"]==row["destination"]=="atlas"
                        and row["raw_score"]>0):
                    result[row["key"]]=row["raw_score"]
            elif row["step"].startswith("move_") and row["destination"]=="hideout":
                path.move(row["zone"],row["before"],row["after"],row["shift"],row["key"])
                moves.append(row)
            elif row.get("target"):
                score,delayed=path.confirm(row["zone"],row["target"],row["destination"],row["raw_score"])
                if score>0 and not delayed and row.get("continuous") and moves:
                    delayed=observed_progress(moves,row["target"],score)
                    score-=sum(value for _,value in delayed)
                if score>0 and row.get("continuous") and moves:
                    history=approach_history(moves,row["target"],score)
                    score-=sum(value for _,value in history)
                    delayed.extend(history)
                moves.clear()
                if score>0:
                    result[row["key"]]=score
                result.update(delayed)
            else:
                path.clear()
                moves.clear()
    return result


def _observe(reader,raw,stamp):
    from dataclasses import replace
    from play_runtime import vision_score_scene as scene
    frame=cv2.resize(raw,(960,576),interpolation=cv2.INTER_AREA)
    reader.bind(frame,raw,stamp)
    view=reader.read(frame,"hideout","",None,False,False,private_hub=True)
    if view is None:
        raise ValueError("unrecognized or transitioning scene")
    bound={name:"" for name in scene._KEYS[:4]}
    options=scene.guided_options(replace(view,frame=frame,inventory_left=scene.inventory_boundary(
        raw.shape[1],raw.shape[0])),bound)
    markers=[(a.label,*a.point) for a in options if a.kind=="click"]
    return frame,view.screen,options,markers


def _confirmed(raw,frame,screen):
    from ui_header_detector import detect_ui_headers
    from play_runtime import vision_score_scene as s, guide_demonstrations as guide
    if screen=="atlas":
        return guide.confirm_atlas(raw,frame) and guide.recorded_atlas_content(frame)
    if screen!="stash" or not s.paired_storage_panels(frame) or s._confirmation_visible(frame):
        return False
    headers=detect_ui_headers(raw)
    return headers.visible_panels=={"stash","inventory"} and min(headers.scores[k] for k in headers.visible_panels)>=.8


def measure(event,reader,net,progress):
    from dataclasses import replace
    from play_runtime import vision_score_scene as s
    from play_runtime.vision_io_core import estimate_background_shift_vec
    row=event.row
    first,source,options,before=_observe(reader,event.frame,row["observed"])
    last,dest,_,after=_observe(reader,event.after,row["after"]["captured"])
    state=s.encode_visual_state(first,None,zone_kind=source,**progress)
    vectors=s.pure_features(first,options)
    key=row["step"]
    result=dict(key=row["request_id"],issued=row["issued"],zone=row["zone"],step=key,game=row.get("game"),
                source=source,destination=dest,before=before,after=after)
    if row["input"]=="press_key":
        if (source,dest)!=("hideout","hideout"):
            raise ValueError("movement crossed a scene boundary")
        matches=[i for i,opt in enumerate(options) if opt.kind=="play" and opt.keys==(key,)]
        result["shift"]=estimate_background_shift_vec(first,last)
        duration=row["holdMs"]/1000.
    else:
        if key not in _MARKERS:
            raise ValueError("missing click identity")
        h,w=event.frame.shape[:2]
        point=round(row["point"][0]*960/w),round(row["point"][1]*576/h)
        title="atlas" if key in ("open_device","close_atlas") else "stash"
        opening=key.startswith("open_")
        label=key[5:] if opening else "close"
        if key=="select_node":
            from play_runtime import guide_demonstrations as guide
            label="node"
            if ((source,dest)!=("atlas","atlas") or not _confirmed(event.frame,first,source)
                    or not guide.empty_node(guide.atlas_observation(last))
                    or not guide.confirm_atlas(event.after,last,allow_selected=True)):
                raise ValueError("unverified node preview")
            guide.node_view(event.frame,first,point,[],recorded=True)
            result["node_preview"]=True
        elif key=="close_inventory" or row["outcome"]=="inventory_remaining":
            from play_runtime import guide_demonstrations as guide
            if key=="close_inventory":
                if (source,dest)!=("stash","hideout") or guide.inventory_close(event.frame,first)!=point:
                    raise ValueError("unverified inventory close")
            elif (source!=title or dest!="stash" or not guide.inventory_close(event.after,last)
                  or not (guide.confirm_atlas(event.frame,first,allow_selected=True) if title=="atlas"
                          else guide.confirm_open(event.frame,first))):
                raise ValueError("unverified panel remainder")
        elif opening:
            if (source,dest)!=("hideout",title) or not _confirmed(event.after,last,dest):
                raise ValueError("unverified panel arrival")
        elif (source,dest)!=(title,"hideout") or not _confirmed(event.frame,first,source):
            raise ValueError("unverified panel departure")
        matches=[i for i,opt in enumerate(options) if opt.kind=="click" and opt.label==label
                 and max(abs(x-y) for x,y in zip(opt.point,point))<=1]
        duration=.04
    if len(matches)!=1:
        raise ValueError("input was not a unique observed choice")
    index=matches[0]
    opt=replace(options[index],duration=duration)
    if key in ("open_device","open_stash"):
        result["target"]=(opt.label,*opt.point)
    reward=net.predict(first,last,opt.point,s.reward_net_action_vec(first,opt,**progress),source)[0]
    if not math.isfinite(reward):
        raise ValueError("nonfinite outcome")
    result.update(raw_score=float(reward),index=index,labels=[choice.label for choice in options])
    return result,state,vectors,s.pure_features(first,(opt,))[0]

def reviewed_study(path,expected):
    data=snapshot(path,4<<20)
    if hashlib.sha256(data).hexdigest()!=expected:
        raise ValueError("review manifest changed")
    study=json.loads(data)
    if not isinstance(study,dict) or not study.get("episodes") or not study.get("game"):
        raise ValueError("missing review provenance")
    return study


def replay(library,net,progress,study,*,appearance,cancel=None,contexts=None):
    from play_runtime.vision_score_scene import Reader
    from types import SimpleNamespace
    if (appearance is None or hashlib.sha256(appearance.groups.tobytes()+appearance.features.tobytes()).hexdigest()
            !=study["appearance"]):
        raise ValueError("unreviewed visual model")
    used=set()
    groups={"training":[],"validation":[]}
    identifiers={"training":[],"validation":[]}
    for episode in study["episodes"]:
        split=episode["split"]
        if split not in groups or not episode["records"]:
            raise ValueError("invalid review episode")
        session=episode.get("game",study["game"])
        if split=="validation" and session!=study["game"]:
            raise ValueError("validation session changed")
        reader=Reader()
        reader.device_appearance=appearance
        last=None
        hover=None
        series=episode["records"][0]["request_id"]
        last_view=None
        if "progress" in episode and (split!="training" or series not in (contexts or {})):
            raise ValueError("unverified training context")
        episode_progress=contexts[series] if "progress" in episode else progress
        try:
            for receipt in episode["records"]:
                if cancel is not None and cancel.is_set():
                    raise InterruptedError
                uid=receipt["request_id"]
                if not re.fullmatch("[a-f0-9]{32}",uid) or uid in used:
                    raise ValueError("invalid or repeated control receipt")
                used.add(uid)
                item=proof(library/uid,receipt["sha256"])
                row=item.row
                if (row["step"]!=receipt["step"] or row.get("released")!=receipt["release"]
                        or row["game"]!=session or last is not None and row["issued"]<=last):
                    raise ValueError("record inconsistent with independent request review")
                last=row["completed"]
                if row["input"]=="mouse_curve":
                    if hover is not None:
                        raise ValueError("missing paired click")
                    hover=item
                    continue
                if row["input"]=="click":
                    if not hover or not paired(hover.row,row):
                        raise ValueError("pointer verification failed")
                elif hover is not None:
                    raise ValueError("interleaved movement")
                digests=item.digests+(hover.digests if hover else ())
                hover=None
                observation=measure(item,reader,net,episode_progress)
                observation[0]["split"]=split
                if split=="training":
                    observation[0]["continuous"]=continuous_view(last_view,item.frame)
                    last_view=item.after
                observation[0]["episode"]=series
                groups[split].append(observation)
                identifiers[split].append(SimpleNamespace(row=row,digests=digests))
            if hover:
                raise ValueError("unpaired hover")
        finally:
            reader.close()
    if not groups["training"] or not groups["validation"]:
        raise ValueError("both demonstration sets are required")
    check_split(identifiers["training"],identifiers["validation"])
    return groups["training"],groups["validation"]


def train_copy(training,validation,checkpoint,output,epochs,*,expected,cancel=None):
    from play_runtime.vision_score_scene import STATE_DIM,ACTION_DIM,pure_action_groups
    from play_runtime.vision_score_policy import ScorePolicy
    credit=credited_rows([info for info,*_ in training])
    if (not credit or not validation or not 1<=epochs<=100
            or {r["episode"] for r,*_ in training} & {r["episode"] for r,*_ in validation}):
        raise ValueError("verified training and disjoint validation required")
    output=Path(output)
    output.mkdir(parents=True,exist_ok=False)
    candidate=output/"candidate"
    with open_shared(checkpoint) as source:
        if hashlib.file_digest(source,"sha256").hexdigest()!=expected:
            raise ValueError("checkpoint is not the reviewed snapshot")
        source.seek(0)
        policy=ScorePolicy(candidate,STATE_DIM,ACTION_DIM,seed=265,checkpoint_stream=source,
                           group_by=pure_action_groups)
    policy.begin_guided_replay()
    def evaluate():
        result=[]
        for row,state,options,_ in validation:
            p=policy.probabilities(state,options)
            i=row["index"]
            result.append(dict(key=row["key"],step=row["step"],choices=len(p),probability=float(p[i]),
                               selected=bool((p>=p[i]-1.e-8).sum()==1)))
        return result
    before=evaluate()
    baseline=policy.updates
    for _ in range(epochs):
        if cancel is not None and cancel.is_set():
            raise InterruptedError
        for row,state,options,actual in training:
            reward=credit.get(row["key"])
            if reward is not None:
                policy.update(state,actual,reward,None,None,bootstrap_blocked=True)
    policy.save()
    after=evaluate()
    return dict(activated=False,before=before,after=after,credits=credit,epochs=epochs,
                updates_before=baseline,updates_after=policy.updates,sha256=policy.last_saved_sha256)


def main():
    import argparse
    import shutil
    import tempfile
    from types import SimpleNamespace
    from play_runtime.vision_expedition import Expedition
    from play_runtime.vision_nameplates import LabelBank
    from play_runtime.vision_reward_net import VisionRewardNet
    from play_runtime.vision_score_run import ScoreRun
    parser=argparse.ArgumentParser(description="Train an offline candidate on verified Guide demonstrations")
    parser.add_argument("--recordings",required=True,type=Path)
    parser.add_argument("--library",required=True,type=Path)
    parser.add_argument("--snapshot",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--review",required=True,type=Path)
    parser.add_argument("--review-sha256",required=True)
    parser.add_argument("--epochs",type=int,default=16)
    args=parser.parse_args()
    study=reviewed_study(args.review,args.review_sha256)
    if any(args.output.resolve().is_relative_to(base.resolve()) for base in (args.library,args.snapshot,args.recordings)):
        raise ValueError("keep experiment outputs outside model and recording folders")
    reward=VisionRewardNet.latest_path(args.library)
    if not reward:
        raise ValueError("reward model missing")
    reward_copy=args.snapshot/reward.relative_to(args.library)
    if (snapshot(reward,8<<20)!=snapshot(reward_copy,8<<20)
            or hashlib.sha256(snapshot(reward_copy,8<<20)).hexdigest()!=study["reward"]):
        raise ValueError("reward model snapshot changed")
    net=VisionRewardNet.load(reward_copy)
    if net is None:
        raise ValueError("invalid reward model")
    context=args.snapshot/"score_rl"/"expedition_v1.json"
    if (snapshot(context,8<<20)!=snapshot(args.library/"score_rl"/context.name,8<<20)
            or hashlib.sha256(snapshot(context,8<<20)).hexdigest()!=study["progress"]):
        raise ValueError("progress snapshot changed")
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copyfile(context,Path(tmp)/context.name)
        book=Expedition(tmp)
        dead,cleared,overtime,supply=ScoreRun._progress_sensors(
            SimpleNamespace(book=book,_need_waystone_supply=book.need_supply),book.zone,book.kind,False)
    progress=dict(dead_hideout_portal=dead,map_cleared=cleared,map_overtime=overtime,need_waystone_supply=supply)
    samples,tests=replay(args.recordings,net,progress,study,appearance=LabelBank.load(args.library))
    if book.kind!="hideout" or any(item[0]["zone"]!=book.zone for item in samples+tests):
        raise ValueError("wrong demonstration context")
    checkpoint=args.snapshot/"score_rl"/"score_policy_v1.npz"
    if hashlib.sha256(snapshot(args.library/"score_rl"/checkpoint.name,512<<20)).hexdigest()!=study["policy"]:
        raise ValueError("starting policy differs from reviewed checkpoint")
    reports=train_copy(samples,tests,checkpoint,args.output,args.epochs,expected=study["policy"])
    reports.update(review_sha256=args.review_sha256,policy_sha256=study["policy"],
                   measured=len(samples)+len(tests),progress=progress,
                   training=[item[0] for item in samples],holdout=[item[0]["key"] for item in tests])
    (args.output/"report.json").write_text(json.dumps(reports,indent=2,allow_nan=False),encoding="utf-8")
    print(json.dumps({k:v for k,v in reports.items() if k!="training"},ensure_ascii=False))


if __name__=="__main__":
    main()
