import hashlib
import io
import json
import re
import shutil
import time
import uuid
from pathlib import Path

import numpy as np


def _write(path,data):
    if path.resolve()!=path.absolute():
        raise ValueError("unsafe result path")
    path.parent.mkdir(exist_ok=True,parents=True)
    temp=path.with_suffix("."+uuid.uuid4().hex+".tmp")
    try:
        temp.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False),encoding="utf-8")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def publish_status(path,report):
    _write(path,report)


def verify_request(directory,fingerprint):
    plan=directory/"offline-review.json"
    if plan.resolve()!=plan.absolute() or not plan.is_file():
        raise ValueError("invalid review location")
    with plan.open("rb") as source:
        payload=source.read((64<<10)+1)
    if not 0<len(payload)<=64<<10 or hashlib.sha256(payload).hexdigest()!=fingerprint:
        raise ValueError("review manifest changed")
    return payload


def _identity(fingerprint):
    return hashlib.sha256(("guide-offline-v7/"+fingerprint).encode()).hexdigest()


def register_request(root,study,fingerprint):
    verify_request(root.parent/"guide_studies"/study,fingerprint)
    _write(root/"offline_reviews"/"request.json",dict(study=study,fingerprint=fingerprint))


def valid_pass(root,report):
    try:
        base=root/"offline_reviews"
        if base.resolve()!=base.absolute() or not (base/"request.json").is_file():
            return False
        from tools.verified_guide_feedback import snapshot,reviewed_study
        request=json.loads(snapshot(base/"request.json",4096))
        name=request["study"]
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}",name):
            return False
        directory=root.parent/"guide_studies"/name
        fp=request["fingerprint"]
        plan=json.loads(verify_request(directory,fp))
        identity=_identity(fp)
        folder=base/identity
        state=json.loads(snapshot(folder/"state.json",4<<20))
        if (state["identity"]!=identity or state["stage"]!="review_passed" or state["activated"] is not False
                or report!=summary(state) or not report.get("verified_policy")):
            return False
        item=state["best"]
        if (item not in state["attempts"] or item["source"] not in plan["reviews"]
                or item["artifact"]!="candidate/score_policy_v1.npz" or not _stored_result(folder,item)):
            return False
        source=item["source"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+\.json",source):
            return False
        approved=reviewed_study(directory/source,plan["checksums"][source])
        baseline,controls=read_controls(directory,plan)
        held={"held/"+receipt["step"]+"/"+receipt["request_id"]
              for episode in approved["episodes"] if episode["split"]=="validation"
              for receipt in episode["records"] if not receipt["step"].startswith("point_")}
        required={case["id"] for case in controls}|held
        return bool(approved["policy"]==baseline and item["reward"]==approved["reward"] and held
                    and item["held_passed"]==item["held_total"]==len(held)
                    and item["archive_passed"]==item["archive_total"]==len(controls)
                    and not item["failed"] and set(item["cases"])==required and item["tested"]==len(required)
                    and all(row["correct"] is True for row in item["cases"].values()))
    except (KeyError,IndexError,AttributeError,TypeError,OSError,ValueError,RuntimeError):
        return False


def evaluate(model,trials,cancel=None):
    cases={}
    for case in trials:
        if cancel is not None and cancel.is_set():
            raise InterruptedError
        tag=case["id"]
        idx=case["target"]
        options=case["options"]
        if tag in cases or not 0<=idx<len(options) or len(options)<2:
            raise ValueError("invalid evaluation case")
        if hasattr(model,"observed_probabilities"):
            p=np.asarray(model.observed_probabilities(case["state"],options,case["labels"]))
        else:
            p=np.asarray(model.probabilities(case["state"],options))
        if (p.shape!=(len(options),) or not np.isfinite(p).all() or (p<0).any()
                or not np.isclose(p.sum(),1.)):
            raise ValueError("invalid action distribution")
        chosen=int(p.argmax())
        unique=int((p>=p[chosen]-1e-8).sum())==1
        valid=unique and ((chosen!=idx) if case["avoid"] else (chosen==idx))
        labels=case.get("labels",())
        reason=("tie" if not unique else "incorrect_target" if case["avoid"] else
                "same_label" if labels and labels[idx]==labels[chosen] else "different_action")
        cases[tag]=dict(correct=bool(valid),selected=chosen,expected=idx,avoid=bool(case["avoid"]),
                        reason="" if valid else reason,label=labels[idx] if labels else "",
                        target_probability=round(float(p[idx]),9),choice=labels[chosen] if labels else "")
    if not cases:
        raise ValueError("empty evaluation")
    return dict(tested=len(cases),failed=[k for k,v in cases.items() if not v["correct"]],cases=cases)


def _stored_result(root,item):
    if "artifact" not in item:
        return True
    if item["artifact"] not in ("preferences.npz","candidate/score_policy_v1.npz"):
        return False
    if not re.fullmatch("[a-f0-9]{32}",item["run"]):
        return False
    folder=root/item["run"]
    from tools.verified_guide_feedback import snapshot
    try:
        from .vision_policy_evidence import open_shared
        model=folder/item["artifact"]
        if model.resolve()!=model.absolute():
            return False
        with open_shared(model) as f:
            digest=hashlib.file_digest(f,"sha256").hexdigest()
        saved=json.loads(snapshot(folder/"result.json",2<<20))
        return digest==item["model"] and item==saved
    except (ValueError,OSError):
        return False


def run_cycle(root,identity,methods,attempt,cancel,*,publish=None,require_artifact=False):
    if not re.fullmatch("[a-f0-9]{64}",identity) or not methods or len(set(methods))!=len(methods):
        raise ValueError("invalid experiment")
    path=Path(root)/identity/"state.json"
    data=dict(identity=identity,stage="running",attempts=[],best=None,activated=False,methods=list(methods))
    def eligible(item):
        return ("error" not in item and
                (not require_artifact or item.get("artifact")=="candidate/score_policy_v1.npz"))
    def save():
        _write(path,data)
        if publish:
            publish(summary(data))
    if path.exists():
        data=json.loads(path.read_text(encoding="utf-8"))
        if data["identity"]!=identity or data["activated"] is not False or data["methods"]!=list(methods):
            raise ValueError("invalid saved review")
        valid=[item for item in data["attempts"] if item["method"] in methods
               and ("error" in item or not require_artifact or "artifact" in item)
               and _stored_result(path.parent,item)]
        intact=[item for item in valid if "error" not in item]
        best=min((item for item in intact if eligible(item)),key=lambda item:len(item["failed"]),default=None)
        if data["attempts"]!=valid or data["best"]!=best:
            data.update(attempts=valid,best=best,stage="running")
        elif (data["stage"] in ("review_passed","needs_evidence") and best and
              (not best["failed"] or {x["method"] for x in intact}==set(methods))):
            if (data["stage"]=="review_passed")!=bool(not best["failed"]):
                raise ValueError("inconsistent saved verdict")
            if publish:
                publish(summary(data))
            return data
    done={v["method"] for v in data["attempts"] if "error" not in v}
    pending_errors={x["method"] for x in data["attempts"] if "error" in x}-done
    for name in methods:
        if data["best"] and not data["best"]["failed"] and not pending_errors:
            break
        if name in done:
            continue
        if cancel.is_set():
            break
        data.update(stage="running",step=name,updated=time.time())
        save()
        folder=path.parent/uuid.uuid4().hex
        try:
            result=attempt(name,folder)
            if not result["tested"] or not 0<=len(result["failed"])<=result["tested"]:
                raise ValueError("invalid review outcome")
        except InterruptedError:
            cancel.set()
            break
        except (ValueError,OSError,RuntimeError,KeyError,TypeError,IndexError) as exc:
            result=dict(error=type(exc).__name__)
        if cancel.is_set():
            break
        result.update(method=name,run=folder.name)
        if "artifact" in result:
            _write(folder/"result.json",result)
        if cancel.is_set():
            break
        if "error" in result:
            pending_errors.add(name)
        else:
            pending_errors.discard(name)
        data["attempts"].append(result)
        best=data["best"]
        if eligible(result) and (best is None or len(result["failed"])<len(best["failed"])):
            data["best"]=result
        save()
    if cancel.is_set():
        stage="stopped"
    elif not data["best"] or pending_errors:
        stage="incomplete"
    else:
        stage="needs_evidence" if data["best"]["failed"] else "review_passed"
    data.update(stage=stage,step="",updated=time.time())
    save()
    return data


def observed_features(actions,labels):
    from .vision_score_scene import _TARGETS, _EXTRA_TARGETS, ACTION_DIM
    if actions.shape!=(len(labels),ACTION_DIM) or not np.isfinite(actions).all():
        raise ValueError("unaligned action identities")
    identities=np.array([[name==target for target in (*_TARGETS,*_EXTRA_TARGETS)] for name in labels],float)
    spatial=actions[:,21:23]
    geometry=actions[:,27:190]
    pixels=actions[:,190:]
    return np.column_stack((actions[:,:21],identities,spatial,np.linalg.norm(spatial,axis=1),
                            geometry/np.maximum(1.,np.linalg.norm(geometry,axis=1,keepdims=True)),
                            pixels/np.maximum(1.,np.linalg.norm(pixels,axis=1,keepdims=True))))


def fit_preferences(samples,credit,cancel):
    examples=[(observed_features(options,info["labels"]),info["index"],credit[info["key"]])
              for info,_,options,_ in samples if info["key"] in credit]
    if not examples:
        raise ValueError("no verified outcomes to learn from")
    weights=np.zeros(examples[0][0].shape[1])
    for _ in range(160):
        if cancel.is_set():
            raise InterruptedError
        grad=np.zeros_like(weights)
        for features,target,reward in examples:
            logits=features@weights
            prob=np.exp(logits-logits.max())
            prob/=prob.sum()
            grad+=reward*(features[target]-prob@features)
        weights+=.15*(grad/len(examples)-.01*weights)
    return weights


class PreferenceModel:
    def __init__(self,weights):
        self.weights=weights

    def observed_probabilities(self,state,actions,labels):
        scores=observed_features(actions,labels)@self.weights
        relative=np.exp(scores-scores.max())
        return relative/relative.sum()


def _coverage(training,credit):
    support={}
    for row in training:
        if row.get("split")!="training":
            raise ValueError("evaluation evidence cannot count as training")
        if credit.get(row["key"],0)>0:
            label=row["labels"][row["index"]]
            support[row["key"]]=label
    return support


def diagnose(cases,support):
    groups={}
    for case in cases.values():
        if case["correct"]:
            continue
        label=case["label"]
        reason=case["reason"]
        count=sum(name==label for name in support.values())
        task=("verify_counterexamples" if reason=="incorrect_target" else
              "missing_outcome" if not count else
              "distinguish_choices" if reason in ("tie","same_label") else "compare_outcomes")
        item=groups.setdefault((label,task),dict(label=label,next=task,support=count,failures=0))
        item["failures"]+=1
    return list(groups.values())


def review_notice(report):
    names=dict(stone="경로석",node="지도 지점",device="지도 장치",stash="보관함",waypoint="거점",
               close="창 닫기",activate="지도 활성화",ring="포탈")
    tasks=dict(verify_counterexamples="오인 대조",missing_outcome="성공 자료 부족",
               distinguish_choices="동일 유형 구분",compare_outcomes="결과 비교")
    work=report.get("work")
    items=[]
    if isinstance(work,list):
        for row in work:
            if isinstance(row,dict):
                label=names.get(str(row.get("label")),"행동")
                task=tasks.get(str(row.get("next")),"재검사")
                items.append(f"{label} {task}")
    title=(f"실전 후보   저장 화면 {report.get('archive_passed',0)}/{report.get('archive_total',0)}  "
           f"별도 시험 {report.get('held_passed',0)}/{report.get('held_total',0)}  "
           f"미통과 {report.get('remaining',0)}건")
    diagnostic=report.get("diagnostic")
    if isinstance(diagnostic,dict) and diagnostic.get("tested"):
        title+=f"   진단 전용 {diagnostic.get('passed',0)}/{diagnostic['tested']}"
    return title+("\n"+", ".join(items) if items else "")


def summary(data):
    best=data.get("best") or {}
    diagnostic=min((a for a in data["attempts"] if a.get("artifact")=="preferences.npz" and "error" not in a),
                   key=lambda a:len(a["failed"]),default=None)
    separate=None
    if diagnostic:
        separate=dict(method=diagnostic["method"],tested=diagnostic["tested"],
                      passed=diagnostic["tested"]-len(diagnostic["failed"]),activated=False)
    missing=best.get("failed",[])
    tested=best.get("tested",0)
    next_action=dict(stopped="resume_review",incomplete="resume_review",running="compare_candidates",
                     needs_evidence="collect_verified_examples",review_passed="independent_review")
    issues={}
    for tag in missing:
        reason=best.get("cases",{}).get(tag,{}).get("reason","unverified")
        category=tag.split("/")[1] if "/" in tag else "other"
        key=category+"/"+reason
        issues[key]=issues.get(key,0)+1
    verified=data["stage"]=="review_passed" and not missing and tested>0 and best.get("artifact")=="candidate/score_policy_v1.npz"
    coverage={k:v for item in data["attempts"] for k,v in item.get("support",{}).items()}
    return dict(stage=data["stage"],identity=data["identity"],attempts=len(data["attempts"]),
                issues=issues,work=diagnose(best.get("cases",{}),coverage),method=best.get("method",""),
                diagnostic=separate,
                verified_policy=best["model"] if verified else None,
                verified_reward=best.get("reward") if verified else None,
                tested=tested,passed=tested-len(missing),remaining=len(missing),activated=False,
                failed=missing,step=data.get("step",""),updated=data.get("updated"),
                archive_total=best.get("archive_total",0),held_total=best.get("held_total",0),
                archive_passed=best.get("archive_passed",0),held_passed=best.get("held_passed",0),
                next=next_action[data["stage"]],
                errors=[x["error"] for x in data["attempts"] if x.get("error")])


def locked_trials(rows,states,actions,expected):
    from .vision_score_scene import ACTION_DIM, STATE_DIM
    sizes=[len(r["actions"]) for r in rows]
    if (states.shape!=(len(rows),STATE_DIM) or actions.shape!=(sum(sizes),ACTION_DIM)
            or not np.isfinite(states).all() or not np.isfinite(actions).all()):
        raise ValueError("invalid frozen input shape")
    offsets=np.cumsum([0,*sizes])
    index={(r["sample"],r["sid"]):i for i,r in enumerate(rows)}
    if len(index)!=len(rows) or not expected:
        raise ValueError("invalid frozen set")
    trials=[]
    for spec in expected:
        key=spec["sample"],spec["session"]
        i=index.pop(key,None)
        if i is None:
            raise ValueError("unmatched frozen case")
        row=rows[i]
        idx=spec["given"]
        if (type(idx) is not int or idx!=row["actual"] or not 0<=idx<sizes[i] or spec["name"]!=row["label"]
                or spec["expected_result"] not in ("avoid","reach") or row["actions"][idx][0]!=spec["name"]):
            raise ValueError("unmatched frozen target")
        labels=[a[0] for a in row["actions"]]
        trials.append(dict(id="archive/"+spec["name"]+"/"+spec["sample"],target=idx,
                           avoid=spec["expected_result"]=="avoid",state=states[i],labels=labels,
                           options=actions[offsets[i]:offsets[i+1]]))
    return trials


def read_controls(directory,plan):
    from tools.verified_guide_feedback import snapshot
    def read(field,suffix):
        filename=plan[field]
        if not re.fullmatch(r"[A-Za-z0-9_-]+\."+suffix,filename):
            raise ValueError("invalid fixed test file")
        data=snapshot(directory/filename,16<<20)
        if hashlib.sha256(data).hexdigest()!=plan["checksums"][filename]:
            raise ValueError("test data changed")
        return data
    baseline=json.loads(read("controls","json"))["baseline"]
    if baseline["total"]!=len(baseline["records"]):
        raise ValueError("test set truncated")
    rows=json.loads(read("records","json"))
    with np.load(io.BytesIO(read("vectors","npz")),allow_pickle=False) as values:
        trials=locked_trials(rows,values["state"],values["act"],baseline["records"])
    return baseline["sha256"],trials


def _sensors(book):
    from types import SimpleNamespace
    from .vision_score_run import ScoreRun
    flags=ScoreRun._progress_sensors(SimpleNamespace(book=book,_need_waystone_supply=book.need_supply),
                                     book.zone,book.kind,False)
    return dict(zip(("dead_hideout_portal","map_cleared","map_overtime","need_waystone_supply"),flags))


def training_contexts(directory,episodes,zone):
    from tempfile import TemporaryDirectory
    from tools.verified_guide_feedback import snapshot
    from .vision_expedition import Expedition
    contexts={}
    for episode in episodes:
        if "progress" not in episode:
            continue
        fingerprint=episode["progress"]
        if (episode["split"]!="training" or not episode["records"]
                or not isinstance(fingerprint,str) or not re.fullmatch("[a-f0-9]{64}",fingerprint)):
            raise ValueError("invalid training context")
        data=snapshot(directory/"contexts"/(fingerprint+".json"),8<<20)
        if hashlib.sha256(data).hexdigest()!=fingerprint:
            raise ValueError("training context changed")
        with TemporaryDirectory() as tmp:
            path=Path(tmp)
            (path/"expedition_v1.json").write_bytes(data)
            book=Expedition(path,inspection=True)
            if book.kind!="hideout" or book.zone!=zone:
                raise ValueError("training context does not match recording")
            contexts[episode["records"][0]["request_id"]]=_sensors(book)
    return contexts


def _dataset(directory,manifest,checksum,cancel):
    from tempfile import TemporaryDirectory
    from tools import verified_guide_feedback as verified
    from .vision_expedition import Expedition
    from .vision_nameplates import LabelBank
    from .vision_reward_net import VisionRewardNet
    study=verified.reviewed_study(directory/manifest,checksum)
    base=directory/"snapshot"
    policy=base/"score_rl"/"score_policy_v1.npz"
    context=verified.snapshot(base/"score_rl"/"expedition_v1.json",8<<20)
    if hashlib.sha256(context).hexdigest()!=study["progress"]:
        raise ValueError("progress changed")
    reward=None
    for name in ("reward_ai","score_rl"):
        source=base/name/"reward_net_v1.npz"
        if source.is_file():
            data=verified.snapshot(source,8<<20)
            if hashlib.sha256(data).hexdigest()==study["reward"]:
                reward=data
                break
    if reward is None:
        raise ValueError("reward model changed")
    with TemporaryDirectory() as tmp:
        temp=Path(tmp)
        (temp/"expedition_v1.json").write_bytes(context)
        (temp/"reward.npz").write_bytes(reward)
        net=VisionRewardNet.load(temp/"reward.npz")
        book=Expedition(temp,inspection=True)
    if net is None or book.kind!="hideout":
        raise ValueError("invalid snapshot")
    training,tests=verified.replay(directory/"recordings",net,_sensors(book),study,
                                   appearance=LabelBank.load(base),cancel=cancel,
                                   contexts=training_contexts(directory,study["episodes"],book.zone))
    if any(v[0]["zone"]!=book.zone for v in training+tests):
        raise ValueError("scene does not match snapshot")
    return study,training,tests,policy


def _observation_trials(samples):
    return [dict(id="held/"+info["step"]+"/"+info["key"],target=info["index"],avoid=False,
                 state=state,options=options,labels=info["labels"]) for info,state,options,_ in samples]


def review(directory,output,fingerprint,cancel,*,publish=None):
    from tools import verified_guide_feedback as verified
    from .vision_score_policy import ScorePolicy
    from .vision_score_scene import STATE_DIM,ACTION_DIM,pure_action_groups
    directory=Path(directory).absolute()
    output=Path(output).absolute()
    if directory.resolve()!=directory or output.resolve()!=output or output.is_relative_to(directory):
        raise ValueError("unsafe review paths")
    payload=verify_request(directory,fingerprint)
    plan=json.loads(payload)
    if plan["schema"]!=1 or not 1<=len(plan["reviews"])<=8:
        raise ValueError("unsupported study")
    expected,controls=read_controls(directory,plan)
    files=plan["reviews"]
    if any(not re.fullmatch(r"[A-Za-z0-9_-]+\.json",f) for f in files):
        raise ValueError("unsafe study")
    common=None
    seen=set()
    for file in files:
        spec=verified.reviewed_study(directory/file,plan["checksums"][file])
        holdout=[v for v in spec["episodes"] if v["split"]=="validation"]
        exam=(holdout,spec["reward"],spec["progress"],spec["appearance"],spec["game"])
        if not holdout or common is not None and common!=exam:
            raise ValueError("holdout changed")
        common=exam
        if spec["policy"]!=expected or plan["checksums"][file] in seen:
            raise ValueError("duplicate or incompatible review")
        seen.add(plan["checksums"][file])
    methods={"baseline":("baseline",files[0])}
    methods.update({f"{method}-{k}":(method,file) for k,file in enumerate(files,1)
                    for method in ("feedback","preference")})
    identity=_identity(fingerprint)
    datasets={}
    def attempt(name,folder):
        method,file=methods[name]
        if file not in datasets:
            datasets[file]=_dataset(directory,file,plan["checksums"][file],cancel)
        study,training,tests,checkpoint=datasets[file]
        if cancel.is_set():
            raise InterruptedError
        if method=="baseline":
            if checkpoint.resolve()!=checkpoint.absolute():
                raise ValueError("invalid baseline")
            (folder/"candidate").mkdir(parents=True,exist_ok=False)
            target=folder/"candidate"/"score_policy_v1.npz"
            with verified.open_shared(checkpoint) as source,target.open("xb") as output_file:
                shutil.copyfileobj(source,output_file)
            with target.open("rb") as f:
                digest=hashlib.file_digest(f,"sha256").hexdigest()
            if digest!=expected:
                raise ValueError("baseline changed")
            model=ScorePolicy(folder/"candidate",STATE_DIM,ACTION_DIM,seed=265,group_by=pure_action_groups)
        elif method=="feedback":
            result=verified.train_copy(training,tests,checkpoint,folder,16,expected=expected,cancel=cancel)
            model=ScorePolicy(folder/"candidate",STATE_DIM,ACTION_DIM,seed=265,group_by=pure_action_groups)
            digest=result["sha256"]
        else:
            credit=verified.credited_rows([s[0] for s in training])
            weights=fit_preferences(training,credit,cancel)
            folder.mkdir(exist_ok=False,parents=True)
            file_out=folder/"preferences.npz"
            np.savez_compressed(file_out,weights=weights)
            data=verified.snapshot(file_out,1<<20)
            with np.load(io.BytesIO(data),allow_pickle=False) as saved:
                model=PreferenceModel(saved["weights"])
            digest=hashlib.sha256(data).hexdigest()
        verdict=evaluate(model,controls+_observation_trials(tests),cancel)
        rows=[item[0] for item in training]
        verdict["support"]=_coverage(rows,verified.credited_rows(rows)) if method!="baseline" else {}
        verdict.update(model=digest,source=file,archive_total=len(controls),held_total=len(tests))
        verdict["archive_passed"]=sum(verdict["cases"][x["id"]]["correct"] for x in controls)
        verdict["held_passed"]=sum(case["correct"] for k,case in verdict["cases"].items() if k.startswith("held/"))
        verdict["artifact"]="preferences.npz" if method=="preference" else "candidate/score_policy_v1.npz"
        verdict["reward"]=study["reward"]
        return verdict
    return run_cycle(output,identity,list(methods),attempt,cancel,publish=publish,require_artifact=True)
