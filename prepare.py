import csv, json, re, sys
from pathlib import Path

FIELDS = 'chief_complaint history medications assessment plan'.split()
SYSTEM = ('Write a concise clinical note from the conversation. Return only one JSON object '
          'with exactly these string fields in order: '+', '.join(FIELDS)+
          '. Use only explicit facts. Use "" for missing information. Omit names. '
          'Use short phrases, at most 25 words per field.')
aliases = ['CHIEF COMPLAINT|CC','HISTORY OF PRESENT ILLNESS|HPI|HISTORY',
           'MEDICATIONS|CURRENT MEDICATIONS','ASSESSMENT|IMPRESSION','PLAN|INSTRUCTIONS']
mapping = {k:f for a,f in zip(aliases,FIELDS) for k in a.split('|')}

def project(note):
    parts = {f:[] for f in FIELDS}
    section = None
    for line in note.splitlines():
        line = line.strip()
        if not line:
            continue
        if re.fullmatch(r'[A-Z][A-Z &/]{1,50}:?',line):
            section = line.rstrip(':')
            continue
        key = mapping.get(section)
        if section == 'ASSESSMENT AND PLAN':
            if line.startswith('•'):
                if 'Medical Reasoning' in line:
                    continue
                key = 'plan'
                line = line.split(':',1)[-1]
            elif len(line.split()) <= 10:
                key = 'assessment'
        if key:
            parts[key].append(line.strip())
    def shorten(lines):
        sentences = re.split(r'(?<=[.!?])\s+', ' '.join(lines))
        result = ''
        for s in sentences:
            if len((result+' '+s).split()) > 25:
                break
            result = (result+' '+s).strip()
        return result or ' '.join(' '.join(lines).split()[:25])
    return {f:shorten(v) for f,v in parts.items()}

def messages(dialogue):
    return [dict(role='system',content=SYSTEM),dict(role='user',content=dialogue)]

def load(name):
    return [json.loads(l) for l in Path('run/'+name+'.jsonl').read_text().splitlines()]

if __name__ == '__main__':
    root = Path(sys.argv[1])/'data/challenge_data'
    def read(p):
        with p.open() as fp:
            return list(csv.DictReader(fp))
    train = read(root/'train.csv')
    tests = [r for p in sorted(root.glob('*test?.csv')) for r in read(p)]
    assert (len(train),len(tests)) == (67,120)
    test = sorted(tests,key=lambda r:(len(r['dialogue']),r['encounter_id']))[:50]
    for k in ('encounter_id','dialogue'):
        assert len({' '.join(r[k].lower().split()) for r in train+test}) == 117
    Path('run').mkdir(exist_ok=True)
    for name,rows in [('train',train),('test',test)]:
        with open('run/'+name+'.jsonl','w') as out:
            for r in rows:
                target = project(r['note'])
                assert any(target.values())
                print(json.dumps(dict(id=r['encounter_id'],dialogue=r['dialogue'],target=target)),file=out)
        print(name,len(rows),[sum(bool(r['target'][f]) for r in load(name)) for f in FIELDS])
