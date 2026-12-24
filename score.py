from prepare import FIELDS, load, json, re
from statistics import mean

def parse(raw):
    try:
        obj = json.loads(raw)
        if isinstance(obj,dict) and set(obj)==set(FIELDS) and all(isinstance(v,str) for v in obj.values()):
            return obj
    except ValueError:
        pass

def rouge(a,b):
    def words(x):
        return re.findall('[a-z0-9]+',' '.join(x[f] for f in FIELDS).lower())
    a,b = words(a),words(b)
    prev = [0]*(len(b)+1)
    for w in a:
        cur = [0]
        for i,v in enumerate(b):
            cur.append(prev[i]+1 if w==v else max(prev[i+1],cur[-1]))
        prev = cur
    return 2*prev[-1]/max(1,len(a)+len(b))

if __name__=='__main__':
    test = load('test')
    assert len(test)==50
    for name in ['base','tuned']:
        rows = load(name)
        assert [r['id'] for r in rows]==[r['id'] for r in test]
        preds = [parse(r['raw']) for r in rows]
        # A secondary overlap score tolerates a single outer code fence.
        cleaned = [parse(re.sub(r"^```(?:json)?\s*|\s*```$", "", r["raw"].strip())) for r in rows]
        content = [rouge(p,t['target']) if p else 0 for p,t in zip(cleaned,test)]
        scores = [rouge(p,t['target']) if p else 0 for p,t in zip(preds,test)]
        print(name,sum(map(bool,preds)),len(test),mean(scores),mean(content))
        with open('run/'+name+'-review.txt','w') as out:
            for r,t in zip(rows,test):
                print(r['id'],t['dialogue'],r['raw'],sep='\n\n',end='\n\n',file=out)
