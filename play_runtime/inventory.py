import re
from dataclasses import dataclass

import cv2
import numpy as np

from clipboard_eval import ItemClipboardEvaluator
from .panels import close_point, passive_text
from .poe2_quest_goal_matcher import normalize_ko_text, _label_features


@dataclass(frozen=True)
class BagItem:
    action: str
    name: str
    kind: str
    grade: str


def classify(text,level=1):
    parser=ItemClipboardEvaluator
    if not isinstance(text,str) or not parser.is_poe_item_text(text):
        return BagItem("leave","","","")
    header=text.split("--------",1)[0]
    kinds=parser.ITEM_CLASS_RE.findall(header)
    rarity=parser.RARITY_RE.findall(header)
    if len(kinds)!=1 or len(rarity)!=1:
        return BagItem("leave","","","")
    kind=kinds[0].strip()
    grade=rarity[0].strip().lower()
    name=" / ".join(line.strip() for line in header.splitlines() if line.strip() and ":" not in line)
    if re.search(r"퀘스트|임무 아이템|quest",text,re.I):
        return BagItem("leave",name,kind,grade)
    protected=r"승리자의 얼굴|과부우박|유황 창|여우 그림자|밤의 방랑자|피의 손가락|굴착자|고통의 밑창|마엘스트롬 손아귀|으스스한 관절|솔 구원|마음의 올가미|룬 문자 고삐|검은 심장|구울의 유지|주얼|쥬얼|jewels?\b|미확인|미식별|식별되지|미감정|unidentified"
    equipment=r"장화|장갑|갑옷|갑옷 방어구|갑주|투구|투구 방어구|장갑 방어구|장화 방어구|방패 방어구|한손 철퇴|양손 철퇴|창|단검|철퇴|지팡이|마법봉|방패|검|도검|양손 ?검|한손 ?검|도끼|한손 도끼|양손 도끼|석궁|육척봉|철퇴류|활|화살통|반지|목걸이|허리띠|버클러|집중구|셉터|부적|호신부|갈퀴|손톱|boots|gloves|body armours?|helmets?|spears?|shields?|wands?|staves|staff|quarterstaves|quarterstaff|crossbows?|daggers?|claws?|charms?|(?:one hand |two hand )?(?:swords?|axes?|maces?)|bows?|quivers?|rings?|amulets?|belts?|bucklers?|foci|focus|sceptres?"
    ordinary_or_rare=grade in ("일반","마법","희귀","normal","magic","rare")
    all_grades=ordinary_or_rare or grade in ("고유","unique")
    flask=all_grades and re.fullmatch(r"(?:(?:생명력|마나|유틸리티|혼합)\s+)?플라스크|(?:(?:life|mana|utility|hybrid)\s+)?flasks?",kind,re.I)
    gear=ordinary_or_rare and re.fullmatch(equipment,kind,re.I)
    sell=(name and parser.ILVL_RE.search(text) and not re.search(protected,text,re.I)
          and (flask or gear))
    return BagItem("review" if sell else "stash",name,kind,grade)


def vendor_close(frame):
    return (475,120) if close_point(frame,475,120) else (327,51)


def merchant_title(frame):
    area=frame[114:132,275:345] if vendor_close(frame)==(475,120) else frame[39:67,85:260]
    lines=passive_text(area)
    return normalize_ko_text(lines[0]["text"]) if len(lines)==1 else ""


def vendor_open(frame,panels):
    if frame is None or frame.shape[:2]!=(576,960) or panels!={"inventory"}:
        return False
    return (close_point(frame,*vendor_close(frame)) and close_point(frame,938,51)
            and merchant_title(frame) in ("구매및판매","아이템구매및판매","구매판매","상점","아이템거래","아이템구매","구매또는판매","buyorsellitems","vendor"))


SPECIAL_TABS={"currencytab":"화폐","skilltab":"스킬","maptab":"지도","deliriumtab":"환영",
              "essencetab":"에센스","materialtab":"합성재료","tablettab":"서판","flasktab":"플라스크"}


def tab_kind(kind):
    if re.search("주얼|쥬얼|jewel",kind,re.I):
        return "창고"
    for label,pattern in (("스킬","젬|gem"),("에센스","에센스|essence"),("환영","환영|delirium"),
                          ("서판","서판|tablet"),("지도","지도|경유석|waystone|maps?"),
                          ("합성재료","합성 ?재료|recombina"),("플라스크","플라스크|flask"),
                          ("화폐","화폐|currency|오브|주문서|scroll|orb")):
        if re.search(pattern,kind,re.I):
            return label
    if re.search("장화|장갑|갑옷|투구|철퇴|창|단검|지팡이|마법봉|방패|검|도끼|석궁|육척봉|활|화살통|갑주|반지|목걸이|허리띠|장비|주얼|쥬얼|부적|equipment|armour|bow|helmet|ring|glove|wand|belt|boots|sword|spear|shield|amulet|jewel",kind,re.I):
        return "창고"
    return None


def tooltip_tab(rows):
    texts=[normalize_ko_text(r["text"]) for r in rows]
    if not texts or any("퀘스트" in text or "임무아이템" in text for text in texts):
        return None
    known=set()
    for text in texts:
        if re.fullmatch(r"[가-힣]+오브|감정주문서|화폐",text):
            known.add("화폐")
        elif re.fullmatch(r"미가공(?:스킬|보조|정신력)젬|스킬젬|보조젬",text):
            known.add("스킬")
        elif text in ("장화","장갑","갑옷","투구","반지","목걸이","화살통","활","마법봉","방패","한손검","양손검","허리띠","주얼","경유석","서판","에센스","플라스크"):
            known.add(tab_kind(text))
    return known.pop() if len(known)==1 else None


def accepts(tab,kind):
    if kind=="창고":
        return safe_tab_name(tab)
    return kind in SPECIAL_TABS.values() and tab==kind


def safe_tab_name(name):
    return bool(re.fullmatch(r"(?:(?:개인\s*)?(?:보관함|창고|장비|임시|예비|일반|여유|잡템|보관|제작전|stash|storage)\s*\d{0,3}|\d{1,3})",name.strip(),re.I))


def next_tab(tabs,full):
    return next(((name,y) for name,y in tabs if safe_tab_name(name) and name not in full),None)

def footprint(text):
    slot=classify(text).kind.lower()
    if slot in ("창","지팡이","양손검","양손 검","양손 철퇴","육척봉","활",
                "spear","spears","bow","bows","staff","staves","quarterstaff","quarterstaves",
                "two hand sword","two hand swords","two hand mace","two hand maces"):
        return 1,4
    if slot in ("갑옷","갑옷 방어구","body armour","body armours",
                "한손 철퇴","양손 도끼","한손 도끼","철퇴","철퇴류","방패","버클러","집중구","셉터","화살통",
                "one hand mace","one hand maces","two hand axe","two hand axes","one hand axe","one hand axes",
                "mace","maces","shield","shields","buckler","bucklers","focus","foci","sceptre","sceptres",
                "quiver","quivers"):
        return 2,3
    if slot in ("장화","장화 방어구","장갑","투구","boot","boots","glove","gloves","helmet","helmets"):
        return 2,2
    if slot in ("마법봉","단검","한손 검","한손검","wand","wands","dagger","daggers","one hand sword","one hand swords"):
        return 1,3
    if slot in ("허리띠","belt","belts"):
        return 2,1
    if slot in ("플라스크","생명력 플라스크","마나 플라스크","flask","flasks","life flask","life flasks","mana flask","mana flasks"):
        return 1,2
    return 1,1


def stash_space(frame,width=1,height=1):
    from .panels import bag_fits
    if frame is None or frame.shape[:2]!=(576,960):
        return False
    slots=frame[82:406,13:337].reshape(12,27,12,27,3)
    occupied=(slots[:,3:24,:,3:24].max(axis=4)>26).mean(axis=(1,3))>.11
    return bag_fits(occupied,width,height)


def _has_dark_label_band(frame,x,y,w,h):
    ih,iw=frame.shape[:2]
    y0,y1=max(0,y-2),min(ih,y+h+2)
    x0,x1=max(0,x-4),min(iw,x+w+4)
    patch=frame[y0:y1,x0:x1]
    if patch.size==0:
        return False
    gray=cv2.cvtColor(patch,cv2.COLOR_BGR2GRAY)
    return float(np.percentile(gray,35))<68 and float(gray.max()-gray.min())>=42


def npc_point(frame,action,zone,in_camp,allow_ocr=True):
    if frame is None or frame.shape[:2]!=(576,960) or action not in ("identify","open_vendor"):
        return None
    marsh=zone=="모래에 휩쓸린 습지" and in_camp
    if not marsh and not any(t in zone for t in ("야영지","아르듀라","아르두라","은신처","지구라트 도시")):
        return None
    features=_label_features()
    tpl=features["hood" if action=="identify" else "zarka"]
    crop=cv2.cvtColor(frame[77:461,52:830],cv2.COLOR_BGR2GRAY)
    _,score,_,(x,y)=cv2.minMaxLoc(cv2.matchTemplate(crop,tpl,cv2.TM_CCOEFF_NORMED))
    if marsh and action=="open_vendor" and score<.79 and "zarkamap" in features:
        mtpl=features["zarkamap"]
        _,mscore,_,(mx,my)=cv2.minMaxLoc(cv2.matchTemplate(crop,mtpl,cv2.TM_CCOEFF_NORMED))
        if mscore>.79 or mscore>=score:
            tpl,score,x,y=mtpl,mscore,mx,my
    if score>=(.73 if action=="identify" else .79):
        return 52+x+tpl.shape[1]//2,77+y+tpl.shape[0]//2
    if action=="open_vendor":
        ztpl=features["zarka"]
        wide=cv2.cvtColor(frame[55:475,40:910],cv2.COLOR_BGR2GRAY)
        _,wscore,_,(wx,wy)=cv2.minMaxLoc(cv2.matchTemplate(wide,ztpl,cv2.TM_CCOEFF_NORMED))
        px,py=40+wx,55+wy
        if wscore>=.72 and _has_dark_label_band(frame,px,py,ztpl.shape[1],ztpl.shape[0]):
            return px+ztpl.shape[1]//2,py+ztpl.shape[0]//2
        if not allow_ocr:
            return None
        vendor_names=("자르카","오즈왈드","렌리","우나","zarka","oswald","renly","una")
        hits=[]
        for row in passive_text(frame[55:475,40:910]):
            name=normalize_ko_text(row.get("text",""))
            if name not in vendor_names or row.get("h",0)<7 or row.get("h",0)>24:
                continue
            rx,ry=40+int(row["x"]),55+int(row["y"])
            rw,rh=max(8,int(row["w"])),max(8,int(row["h"]))
            if _has_dark_label_band(frame,rx,ry,rw,rh):
                hits.append((rx+rw//2,ry+rh//2))
        if len(hits)==1:
            return hits[0]
    return None


def vendor_dialog_trade(frame,zone):
    if frame is None or frame.shape[:2]!=(576,960):
        return None
    if zone!="모래에 휩쓸린 습지" and not any(t in (zone or "") for t in ("야영지","아르듀라","아르두라","은신처","지구라트 도시")):
        return None
    targets=("아이템구매및판매","구매및판매","아이템구매","구매또는판매","buyorsellitems")
    hits=[]
    for row in passive_text(frame[170:510,250:770]):
        name=normalize_ko_text(row.get("text",""))
        if name not in targets:
            continue
        rx,ry=250+int(row["x"]),170+int(row["y"])
        rw,rh=max(12,int(row["w"])),max(8,int(row["h"]))
        if frame[max(0,ry-6):min(576,ry+rh+6),max(0,rx-24):min(960,rx+rw+24)].mean()<68:
            hits.append((rx+rw//2,ry+rh//2))
    return hits[0] if len(hits)==1 else None


def tab_rows(frame):
    if frame is None or frame.shape[:2]!=(576,960):
        return []
    panel=cv2.cvtColor(frame[62:395,369:468],cv2.COLOR_BGR2GRAY)
    found=[]
    for key,name in (("primarytab","창고"),("sparetab","제작전")):
        template=_label_features()[key]
        scores=cv2.matchTemplate(panel[:,:34],template,cv2.TM_CCOEFF_NORMED)
        for y,x in np.argwhere(scores>=.82):
            if x>3 or panel[y:y+11,x+template.shape[1]+2:].max()>112:
                continue
            if not any(abs(row-int(y)-67)<6 for _,row in found):
                found.append((name,int(y)+67))
    for key,name in SPECIAL_TABS.items():
        tpl=_label_features().get(key)
        if tpl is None:
            continue
        _,score,_,(x,y)=cv2.minMaxLoc(cv2.matchTemplate(panel[:,:tpl.shape[1]+4],tpl,cv2.TM_CCOEFF_NORMED))
        if score>.83 and x<=2 and panel[y:y+11,tpl.shape[1]+4:].max()<125:
            found.append((name,y+67))
    if not any(safe_tab_name(name) for name,_ in found):
        for line in passive_text(frame[62:395,367:469]):
            name=line["text"].strip()
            y=int(62+line["y"]+line["h"]/2)
            if line["x"]>8 or not safe_tab_name(name) or not 68<=y<=388:
                continue
            end=int(line["x"]+line["w"])+4
            if end>=96 or panel[y-66:y-57,end:].max()>114 or any(abs(y-yy)<6 for _,yy in found):
                continue
            found.append((name,y))
    return found


def selected_tab(frame):
    for name,y in tab_rows(frame):
        if (frame[y-4:y+6,346:357,2].max()>=94 and frame[y-3:y+4,450:466,1].mean()>87):
            return name,y
    return None

def gold_amount(frame):
    if frame is None:
        return None
    patch=frame[459:479,635:686] if frame.shape[:2]==(576,960) else frame
    numbers=[]
    for row in passive_text(patch):
        text=row["text"].strip()
        if re.fullmatch(r"\d{1,3}([,. ]\d{3})+|\d{1,9}",text):
            numbers.append(int(re.sub(r"\D","",text)))
    return numbers[0] if len(numbers)==1 else None

def in_marsh_camp(frame):
    from .poe2_quest_goal_matcher import stash_pair
    from .panels import marsh_camp
    return marsh_camp(frame,"모래에 휩쓸린 습지") or bool(stash_pair(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)))

def _dialog_exit_point(frame):
    if frame is None or frame.shape[:2]!=(576,960):
        return None
    tpl=_label_features().get("dialogexit")
    if tpl is None or tpl.size==0:
        return None
    gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    area=gray[270:550,260:850]
    if area.shape[0]<tpl.shape[0] or area.shape[1]<tpl.shape[1]:
        return None
    _,score,_,(dx,dy)=cv2.minMaxLoc(cv2.matchTemplate(area,tpl,cv2.TM_CCOEFF_NORMED))
    if score<=.80:
        return None
    hsv=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
    y0,y1=max(0,dy+205),min(576,dy+284)
    x0,x1=max(0,dx+25),min(960,dx+185)
    if y1<=y0 or x1<=x0 or hsv[y0:y1,x0:x1,2].mean()>=60:
        return None
    return 260+dx+tpl.shape[1]//2,270+dy+tpl.shape[0]//2

def hood_exit(frame,zone):
    if frame is None or zone!="모래에 휩쓸린 습지" or frame.shape[:2]!=(576,960):
        return None
    anchor=npc_point(frame,"identify",zone,True)
    if anchor and in_marsh_camp(frame):
        x,y=anchor
        if x>=116 and x+158<=960 and y+221<=576 and frame[y+139:y+218,x-116:x+44].mean()<=45:
            lines=passive_text(frame[y+200:y+221,x+102:x+158])
            if len(lines)==1 and normalize_ko_text(lines[0]["text"])=="떠나기":
                line=lines[0]
                return x+102+int(line["x"]+line["w"]/2),y+200+int(line["y"]+line["h"]/2)
    return _dialog_exit_point(frame)

def vendor_exit(frame,zone):
    if frame is not None and "은신처" in (zone or "") and frame.shape[:2]==(576,960):
        if frame[304:360,372:498].mean()<=45:
            rows=passive_text(frame[270:380,355:680])
            matches=[r for r in rows if normalize_ko_text(r["text"])=="떠나기" and r["y"]>55 and r["x"]>200]
            if len(matches)==1:
                row=matches[0]
                return 355+int(row["x"]+row["w"]/2),270+int(row["y"]+row["h"]/2)
        return _dialog_exit_point(frame)
    if frame is not None and zone=="모래에 휩쓸린 습지" and in_marsh_camp(frame):
        anchor=npc_point(frame,"open_vendor",zone,True)
        if anchor:
            x,y=anchor
            if x>=140 and x+151<=960 and y+214<=576 and frame[y+135:y+200,x-140:x].mean()<=45:
                lines=passive_text(frame[y+193:y+214,x+95:x+151])
                if len(lines)==1 and normalize_ko_text(lines[0]["text"])=="떠나기":
                    line=lines[0]
                    return x+95+int(line["x"]+line["w"]/2),y+193+int(line["y"]+line["h"]/2)
    return _dialog_exit_point(frame)

def currency_stack(lines):
    known=("엑잘티드 오브","카오스 오브","신성한 오브","확장의 오브","진화의 오브","제왕의 오브","연금술의 오브","감정 주문서")
    names={normalize_ko_text(s):s for s in known}
    found=[]
    for row in lines:
        name=names.get(normalize_ko_text(row["text"]))
        if not name:
            continue
        for other in lines:
            if not 0<other["y"]-row["y"]<120:
                continue
            match=re.fullmatch(r"중첩개수[:：]?(\d{1,4})/\d{1,4}",re.sub(r"\s","",other["text"]))
            if match and int(match[1])>0:
                found.append((name,int(match[1])))
    return found[0] if len(found)==1 else None

def balance_view(reference,frame):
    from .panels import same_gear
    if not same_gear(reference,frame):
        return False
    tab=selected_tab(frame)
    return bool(tab and tab[0]=="화폐")
