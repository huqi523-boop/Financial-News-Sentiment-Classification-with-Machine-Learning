"""Run the mixed-earnings behaviour test; see 研究说明.md.
python run_experiment.py SOURCE_DIRECTORY [--events external_events.csv] [--out .]
Uses company, report_date, quarter, source_url, headline,
eps_direction, event_id from the audited source register. EPS appears first in these source titles.
"""
import argparse
from collections import Counter
import csv
import html
import io
import json
from pathlib import Path
import re
import zipfile

import numpy as np
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

NAMES = ("bearish", "bullish", "neutral")
TOKEN = re.compile(r"(?u)\b\w\w+\b")
FORMULATIONS = {
    "beats/misses": ("beats estimates", "misses estimates"),
    "tops/falls short": ("tops estimates", "falls short of estimates"),
}

def normalize(text):
    text = re.sub(r"(?:https?://|www\.)\S+", " ", html.unescape(text), flags=re.I)
    return " ".join(text.split())

def key(text):
    text = re.sub(r"^\s*\$[a-z0-9.\-]+\s*[-:]\s*", "", normalize(text).casefold())
    return " ".join(TOKEN.findall(text))

def load_training(root):
    with (root / "twitter_train.csv").open(encoding="utf-8-sig", newline="") as fp:
        train = list(csv.DictReader(fp))
    with zipfile.ZipFile(root / "数据分析材料(1).zip") as z:
        path, = [f for f in z.namelist() if f.endswith("/test_predictions_all_9.csv")]
        with io.TextIOWrapper(z.open(path), encoding="utf-8-sig", newline="") as fp:
            valid = list(csv.DictReader(fp))
    assert len(train)==9540 and len(valid)==2388
    assert all(normalize(r["text"])==r["clean_text"] for r in train)
    return train, valid

def fit(train, order):
    vector = TfidfVectorizer(analyzer="word", ngram_range=(1,order), max_features=20000,
            lowercase=True, min_df=1,max_df=1.0,sublinear_tf=False,norm="l2",smooth_idf=True,
            token_pattern=TOKEN.pattern)
    X = vector.fit_transform([r["clean_text"] for r in train])
    clf = LogisticRegression(C=1.0,class_weight="balanced",solver="lbfgs",max_iter=1000,
                             tol=1e-4,random_state=42)
    with threadpool_limits(limits=1):
        clf.fit(X,[int(r["label"]) for r in train])
    assert list(clf.classes_)==[0,1,2] and max(clf.n_iter_)<1000
    return vector,clf

def probabilities(model, texts):
    vec,clf=model
    return clf.predict_proba(vec.transform([normalize(t) for t in texts]))

def stats(p):
    return {"prediction":NAMES[p.argmax()], "score":float(p[1]-p[0]),
            **{"p_"+name:float(v) for name,v in zip(NAMES,p)}}

def counts(pred):
    return np.bincount(pred,minlength=3).tolist()

def records(path, data):
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=list(data[0]))
        wr.writeheader()
        wr.writerows(data)

def external_pairs(events, models, known):
    natural=[]; pairs={}
    event_ids=set(); seen=set()
    for ev in events:
        if ev["event_id"] in event_ids or key(ev["headline"]) in seen:
            raise ValueError("Duplicate event or headline: "+ev["event_id"])
        event_ids.add(ev["event_id"]); seen.add(key(ev["headline"]))
        if key(ev["headline"]) in known:
            raise ValueError("Original split already contains "+ev["event_id"])
        original=ev["headline"]
        match=re.fullmatch(r"(.+?)\s+(earnings\b[^,]*?),\s*((?:revenues?|sales)\b.+)",original,re.I)
        if not match:
            raise ValueError("No separable earnings / revenue clauses: "+ev["event_id"])
        prefix,e,r=match.groups()
        swap=" ".join([prefix, r+",",e]).strip()
        if Counter(TOKEN.findall(original.casefold()))!=Counter(TOKEN.findall(swap.casefold())):
            raise ValueError("Rewrite changed the word bag: "+ev["event_id"])
        if not (ev["eps_direction"] in ("beat","miss") and ev["source_url"].startswith("https://")):
            raise ValueError("Incomplete source register")
        natural.append((ev,original,swap))
    for name,model in models.items():
        source=probabilities(model,[x[1] for x in natural])
        swap=probabilities(model,[x[2] for x in natural])
        if name=="unigram":
            np.testing.assert_allclose(source,swap,atol=1e-12,rtol=0)
        pairs[name]=(source,swap)
    detail=[]
    for i,(ev,original,swap) in enumerate(natural):
        for name,(a,b) in pairs.items():
            detail.append(dict(event_id=ev["event_id"],model=name,eps_direction=ev["eps_direction"],
                          **{"original_"+k:v for k,v in stats(a[i]).items()},
                          **{"reordered_"+k:v for k,v in stats(b[i]).items()}))
    return pairs, detail

def controlled(companies,models):
    detail=[]; summaries=[]
    for template,(good,bad) in FORMULATIONS.items():
        plan=[]
        for company in companies:
            for direction in ("EPS beat","Revenue beat"):
                e="EPS "+(good if direction=="EPS beat" else bad)
                r="revenue "+(bad if direction=="EPS beat" else good)
                for order,parts in (("EPS first",(e,r)),("Revenue first",(r,e))):
                    plan.append((company,direction,order,company+": "+", ".join(parts)))
        for name,model in models.items():
            allp=probabilities(model,[q[3] for q in plan])
            scores=(allp[:,1]-allp[:,0]).reshape(len(companies),2,2)
            changes=allp.argmax(axis=1).reshape(len(companies),2,2)
            if name=="unigram":
                check=allp.reshape(len(companies),2,2,3)
                np.testing.assert_allclose(check,check[:,0:1,0:1,:]+np.zeros_like(check),atol=1e-12,rtol=0)
            for (company,direction,order,headline),p in zip(plan,allp):
                detail.append(dict(company=company,template=template,model=name,positive_metric=direction,
                                   first_metric=order,synthetic_text=headline,**stats(p)))
            eps_advantage=(scores[:,0,:]-scores[:,1,:]).mean(axis=1)
            first_good=((scores[:,0,0]-scores[:,0,1])+(scores[:,1,1]-scores[:,1,0]))/2
            summaries.append(dict(template=template,model=name,companies=len(companies),
                        grid=scores.mean(axis=0).tolist(),
                        eps_advantage=float(eps_advantage.mean()),
                        n_positive_eps_advantage=int((eps_advantage>1e-10).sum()),
                        n_negative_eps_advantage=int((eps_advantage< -1e-10).sum()),
                        good_news_first=float(first_good.mean()),
                        category_flips=int((changes[:,:,0]!=changes[:,:,1]).sum()),
                        order_pairs=2*len(companies)))
    return detail,summaries

def feature_contributions(controlled_rows,model):
    """Decompose the EPS-versus-revenue contrast on the bullish/bearish log-odds scale."""
    vector,clf=model
    terms=vector.get_feature_names_out()
    w=clf.coef_[1]-clf.coef_[0]
    table=[]
    for template in FORMULATIONS:
        rows=[r for r in controlled_rows if r['model']=='unigram+bigram' and r['template']==template]
        mask=np.array([r['positive_metric']=='EPS beat' for r in rows])
        X=vector.transform([r['synthetic_text'] for r in rows])
        delta=np.asarray(X[mask].mean(axis=0)-X[~mask].mean(axis=0)).ravel()
        contribution=delta*w
        scores=np.array([np.log(r['p_bullish']/r['p_bearish']) for r in rows])
        np.testing.assert_allclose(contribution.sum(),scores[mask].mean()-scores[~mask].mean(),atol=1e-10)
        top=np.argsort(-np.abs(contribution))[:8]
        table.extend(dict(template=template,feature=terms[i],mean_log_odds_contribution=float(contribution[i])) for i in top)
        table.append(dict(template=template,feature='all remaining features',mean_log_odds_contribution=float(contribution.sum()-contribution[top].sum())))
    return table

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source_dir",type=Path);ap.add_argument("--events",type=Path,default=Path(__file__).with_name("external_events.csv"))
    ap.add_argument("--out",type=Path,default=Path(__file__).resolve().parent)
    args=ap.parse_args();out=args.out;out.mkdir(parents=True,exist_ok=True)
    with args.events.open(encoding="utf-8-sig",newline="") as f:events=list(csv.DictReader(f))
    assert events
    train,val=load_training(args.source_dir)
    models={"unigram":fit(train,1),"unigram+bigram":fit(train,2)}
    known={key(r["text"]) for r in train+val}
    val_p=probabilities(models["unigram+bigram"],[r["text"] for r in val])
    agreement=int(np.sum(val_p.argmax(axis=1)==np.array([int(r["pred__word_1_2__logistic_regression"]) for r in val])))
    assert agreement==2366
    pairs,detail=external_pairs(events,models,known)
    records(out/"original_and_reordered.csv",detail)
    companies=sorted({ev["company"] for ev in events},key=str.casefold)
    detail,grid=controlled(companies,models)
    records(out/"controlled_inputs_and_outputs.csv",detail)
    records(out/"feature_contributions.csv",feature_contributions(detail,models["unigram+bigram"]))
    comparison=[]
    for name,(orig,swap) in pairs.items():
        for scope in ("all","beat","miss",*sorted({r["source"] for r in events})):
            mask=np.array([scope=="all" or ev["eps_direction"]==scope or ev["source"]==scope for ev in events])
            if not mask.any(): continue
            a,b=orig[mask],swap[mask]
            ds=(b[:,1]-b[:,0])-(a[:,1]-a[:,0])
            comparison.append(dict(model=name,scope=scope,n=len(a),
                original=counts(a.argmax(axis=1)),reordered=counts(b.argmax(axis=1)),
                flips=int((a.argmax(axis=1)!=b.argmax(axis=1)).sum()),
                mean_abs_score_change=float(np.abs(ds).mean()), max_abs_score_change=float(np.abs(ds).max())))
    summary=dict(sklearn=sklearn.__version__,heldout_prediction_agreement=agreement,events=len(events),
                 companies=len(companies),duplicate_with_old_splits=0,external=comparison,controlled=grid)
    (out/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    main_ext=next(x for x in comparison if x["model"]=="unigram+bigram" and x["scope"]=="all")
    main_grid=next(x for x in grid if x["model"]=="unigram+bigram" and x["template"]=="beats/misses")
    alternate_grid=next(x for x in grid if x["model"]=="unigram+bigram" and x["template"]=="tops/falls short")
    lexical_grid=np.column_stack((np.mean(main_grid["grid"],axis=1),np.mean(alternate_grid["grid"],axis=1))).tolist()
    viz=dict(headline_n=len(events),company_n=len(companies),actual_counts=main_ext["original"],lexical_grid=lexical_grid,
             order_flip=main_ext["flips"],grid=main_grid["grid"],actual_order_score=main_ext["mean_abs_score_change"])
    (out/"figure_data.json").write_text(json.dumps(viz,indent=2),encoding="utf-8")
    print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=="__main__":
    main()
