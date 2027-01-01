import hashlib
import io
import json
import re

import cv2
import numpy as np

from play_runtime import vision_score_scene as scene
from play_runtime.vision_policy_evidence import private_observation
from play_runtime.vision_score_policy import _checkpoint_archive, _checkpoint_header
from tools.align_v265_outcomes import observed_option
from tools.archived_outcomes import verified_archived_vectors
from tools.verified_guide_feedback import snapshot


def _read(directory,name,checks,limit):
    if not isinstance(name,str) or not re.fullmatch(r"[A-Za-z0-9_-]+\.(json|npz|jpg|jsonl)",name):
        raise ValueError("unexpected evidence filename")
    data=snapshot(directory/name,limit)
    if hashlib.sha256(data).hexdigest()!=checks[name]:
        raise ValueError("evidence digest mismatch")
    return data


def verify_insertion(rows):
    if len(rows)!=3:
        return False
    start,first,last=rows
    if any(type(event.get("capture_to_ack_ms")) is not int or not 0<=event["capture_to_ack_ms"]<=850
           for event in rows):
        return False
    completed=[event["captured"]+event["capture_to_ack_ms"]/1000. for event in rows]
    offsets=[event["t"]-at for event,at in zip(rows,completed)]
    if (max(offsets)-min(offsets)>.025 or not completed[0]+.0005<first["captured"]
            or not completed[1]+.0005<last["captured"]):
        return False
    return bool(start["action"]=="transfer/stone" and start["instance"].lower().startswith("hideout")
                and all(row["event"]=="decision" and row["source"]=="score_policy" and row["ack"] is True
                        and row["screen"]=="atlas" and row["session"]==start["session"] and not row.get("reason")
                        and row["instance"]==start["instance"] and {"atlas","selected"}.issubset(row["signals"])
                        and 0<=row["t"]-start["t"]<=2.8 for row in rows)
                and start["t"]<first["t"]<last["t"]
                and start["captured"]<first["captured"]<last["captured"]<=start["captured"]+2.8
                and len({row["visual"] for row in rows})==3
                and not {"occupied","inserted"}.intersection(start["signals"])
                and first["action"] in ("wait","hover/unread")
                and "occupied" in first["signals"] and {"occupied","inserted"}.issubset(last["signals"]))


def verify_entry(rows):
    if not 4<=len(rows)<=10:
        return False
    start,receipt,*field=rows
    same=("action","point","duration","visual","instance","screen","captured")
    if (start["action"]!="click/ring" or "ring" not in start["labels"] or start["screen"]!="hideout"
            or not start["instance"].startswith("Hideout") or start["ack"] is not True or start.get("reason")
            or receipt["event"]!="result" or receipt["ack"] is not True or receipt.get("reason")
            or any(start[k]!=receipt[k] for k in same) or not start["t"]<receipt["t"]<=field[0]["t"]
            or any(r["source"]!="score_policy" or r["session"]!=start["session"] for r in rows)):
        return False
    decisions=[start]+field
    if any(r["event"]!="decision" or type(r.get("capture_to_ack_ms")) is not int
           or not 0<=r["capture_to_ack_ms"]<=850 for r in decisions):
        return False
    ends=[r["captured"]+r["capture_to_ack_ms"]/1000. for r in decisions]
    offsets=[r["t"]-end for r,end in zip(decisions,ends)]
    return bool(max(offsets)-min(offsets)<.025 and .0005<field[0]["captured"]-ends[0]<=2.8
                and ends[-1]-ends[0]<=8. and all(a["captured"]<b["captured"] and a["t"]<b["t"]
                                                for a,b in zip(field,field[1:]))
                and re.fullmatch(r"Map[\w]+:\d+",field[0]["instance"])
                and all(r["screen"]=="field" and r["instance"]==field[0]["instance"]
                        and 0<r.get("life",0)<=1 for r in field)
                and all(r["ack"] is False and r.get("reason") for r in field[:-1])
                and field[-1]["ack"] is True and not field[-1].get("reason")
                and len({start["visual"],field[0]["visual"],field[-1]["visual"]})==3)


def _verify_vector(payload,position,event,result,*,entry=False):
    with _checkpoint_archive(io.BytesIO(payload)) as bundle:
        required=[("states",172,2048),("following",172,2048),("choices",43,524288)]
        if entry:
            required.append(("actions",43,2048))
        for key,cols,limit in required:
            header=_checkpoint_header(bundle.zip,key)
            if (len(header.shape)!=2 or header.shape[1]!=cols or header.shape[0]>limit
                    or header.dtype!=np.float32):
                raise ValueError("unexpected archived policy dimensions")
        sizes_header=_checkpoint_header(bundle.zip,"sizes")
        if (len(sizes_header.shape)!=1 or sizes_header.shape[0]>2048 or sizes_header.dtype.kind not in "iu"):
            raise ValueError("invalid archived offsets")
        state,following,choices,sizes=(bundle[k] for k in ("states","following","choices","sizes"))
        actions=bundle["actions"] if entry else None
    if (type(position) is not int or not int(entry)<=position<len(state)-1 or len(state)!=len(following)
            or len(sizes)!=len(state) or np.any(sizes<0) or np.any(sizes>len(choices))
            or sizes.sum()!=len(choices) or sizes[position-int(entry)]!=event["offered"]):
        raise ValueError("unbound transition")
    start=position-int(entry)
    for vec,header,domain in ((following[start],event,98 if entry else 99),(state[position+1],result,96 if entry else 99)):
        if (not np.isfinite(vec).all() or vec[domain]!=1
                or hashlib.sha256(vec[:96].tobytes()).hexdigest()[:16]!=header["visual"]):
            raise ValueError("before or after observation mismatched")
    first=int(sizes[:start].sum())
    offered=choices[first:first+int(sizes[start])]
    point=event["point"]
    if entry:
        if (len(actions)!=len(state) or sizes[position]!=0 or following[position].any()
                or not np.array_equal(following[start],state[position])):
            raise ValueError("unbound zone change")
        selected=actions[position]
        if (not np.isfinite(selected).all() or set(np.flatnonzero(selected[:36]))!={2,21}
                or selected[2]!=1 or selected[21]!=1 or np.count_nonzero(np.all(offered==selected,axis=1))!=1
                or not isinstance(point,list) or len(point)!=2 or not 65<=point[0]<895 or not 60<=point[1]<435
                or not np.allclose(selected[36:38]*(480,312)+(480,264),point,atol=.01,rtol=0)
                or not abs(selected[38]*2-event["duration"])<.001):
            raise ValueError("unbound portal input")
        return "ring",np.asarray(point,dtype=np.float64)/(480.,288.)-1.,1.
    candidates=[v for v in offered if v[4]==1 and v[28]==1 and np.isfinite(v).all()
                and np.allclose(v[36:38]*(480,312)+(480,264),point,atol=.01,rtol=0)
                and abs(v[38]*2-event["duration"])<.001]
    if (len(candidates)!=1 or not scene.inventory_boundary(960,576)<=point[0]<960
            or not 320<=point[1]<463 or "stone" not in event["labels"]):
        raise ValueError("archived input is not a unique observed bag target")
    return "stone",np.asarray(point,dtype=np.float64)/(480.,288.)-1.,1.


def _screen_sample(root,entry,held):
    source=entry["session"]
    uid=entry["sample"]
    if (any(not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}",v) for v in (source,uid))
            or source in held or uid in held):
        raise ValueError("invalid or reserved source")
    folder=root/source/uid
    checks=entry["files"]
    record=json.loads(_read(folder,"record.json",checks,1<<20))
    _read(folder,"sample.json",checks,1<<20)
    if record["session_id"]!=source or record["sample_id"]!=uid:
        raise ValueError("mismatched session")
    images=[]
    for side in ("before","after"):
        name=side+".jpg"
        image=cv2.imdecode(np.frombuffer(_read(folder,name,checks,2<<20),np.uint8),1)
        if image is None or image.shape!=(576,960,3):
            raise ValueError("invalid reviewed image")
        record[side+"_path"]=str(folder/name)
        images.append(image)
    action=observed_option(record)
    before,after=images
    if (action is None or action.kind!="click" or not action.point
            or verified_archived_vectors(root,record,private_observation(before),action) is None):
        raise ValueError("unproven visual input")
    return record,action,before,after


def _comparison(record,action,before,after):
    from play_runtime.guide_demonstrations import atlas_observation,empty_node
    atlas=atlas_observation(before)
    if not (action.label=="node" and record["kind"]=="atlas" and atlas.atlas_ui_open
            and not atlas.inventory_open and not atlas.atlas_node_selected and empty_node(atlas_observation(after))
            and not scene._confirmation_visible(after) and not scene._confirmation_visible(before)):
        raise ValueError("cannot prove preview")
    options=[scene.Option("click",label="node",point=scene._pixel((n.x,n.y))) for n in atlas.atlas_nodes
             if n.reachable and not n.completed]
    matches=[i for i,opt in enumerate(options) if opt.kind==action.kind and opt.label==action.label
             and max(abs(a-b) for a,b in zip(action.point,opt.point))<=1]
    score=record["api_score"]
    if (len(matches)!=1 or type(score) not in (int,float)
            or not 0<score<=5. or record.get("is_hard_negative")):
        raise ValueError("unconfirmed comparison")
    return scene.pure_features(before,options),[o.label for o in options],matches[0],score


def _counterexample(record,action,before,after):
    if (action.label!="stash" or record["kind"]!="hideout" or scene.paired_storage_panels(before)
            or not scene.paired_storage_panels(after) or scene.personal_stash_visible(after)
            or not scene.stash_border_only(after,scene._stash_close(after)) or scene._confirmation_visible(after)):
        raise ValueError("other storage ownership not established")
    return action.label,np.asarray(action.point,dtype=np.float64)/(480.,288.)-1.,-1.


def verify_sources(root,checks,reserved=()):
    root=root/"evidence"
    index=json.loads(_read(root,"sources.json",checks,128<<10))
    if index["schema"]!=1 or not 0<len(index["sources"])<=128:
        raise ValueError("invalid source index")
    files=set()
    for entry in index["sources"]:
        if entry["session"] in reserved or entry.get("sample") in reserved:
            raise ValueError("held out supplement")
        if entry["basis"] in ("observed_change","observed_entry"):
            files.update(("decisions.jsonl",entry["archive"]))
        else:
            sid,uid=entry["session"],entry["sample"]
            if not all(re.fullmatch(r"[a-zA-Z0-9_-]{1,128}",v) for v in (sid,uid)):
                raise ValueError("invalid evidence identifiers")
            for name in ("before.jpg","after.jpg","sample.json","record.json"):
                _read(root/sid/uid,name,entry["files"],2<<20)
    for name in files:
        _read(root,name,index["checksums"],32<<20)


def reviewed_outcomes(root,checks,held,cancel):
    root=root/"evidence"
    index=json.loads(_read(root,"sources.json",checks,128<<10))
    if index["schema"]!=1 or not 0<len(index["sources"])<=128:
        raise ValueError("invalid source index")
    excluded=set(held)
    results=[]
    comparisons=[]
    events=None
    for entry in index["sources"]:
        if cancel.is_set():
            raise InterruptedError
        sid=entry["session"]
        if entry["split"]!="training" or sid in excluded:
            raise ValueError("duplicate or held out source")
        if entry["basis"] in ("observed_change","observed_entry"):
            if events is None:
                file=_read(root,"decisions.jsonl",index["checksums"],24<<20)
                events=file.splitlines()
            i=entry["index"]
            if type(i) is not int or not 0<=i<len(events)-3:
                raise ValueError("invalid evidence index")
            if entry["basis"]=="observed_entry":
                count=entry["length"]
                if type(count) is not int or not 4<=count<=10 or i+count>len(events):
                    raise ValueError("invalid entry length")
                sequence=[json.loads(line) for line in events[i:i+count]]
                if sequence[0]["session"]!=sid or not verify_entry(sequence):
                    raise ValueError("unverified area change")
                payload=_read(root,entry["archive"],index["checksums"],32<<20)
                results.append(_verify_vector(payload,entry["row"],sequence[0],sequence[-1],entry=True))
                excluded.add(sid)
                continue
            start,arrived,receipt,end=(json.loads(line) for line in events[i:i+4])
            if (sid!=start["session"] or receipt["event"]!="result" or receipt["session"]!=sid
                    or receipt["instance"]!=start["instance"] or not receipt["ack"]
                    or receipt["action"]!=arrived["action"] or receipt["visual"]!=arrived["visual"]
                    or not verify_insertion([start,arrived,end])):
                raise ValueError("unverified change")
            payload=_read(root,entry["archive"],index["checksums"],32<<20)
            results.append(_verify_vector(payload,entry["row"],start,arrived))
        else:
            record,action,before,after=_screen_sample(root,entry,excluded)
            if entry["basis"]=="confirmed_preview":
                comparisons.append(_comparison(record,action,before,after))
            elif entry["basis"]=="reviewed_guild_title":
                results.append(_counterexample(record,action,before,after))
            else:
                raise ValueError("unknown reviewed outcome")
            excluded.add(entry["sample"])
        excluded.add(sid)
    return results,comparisons
