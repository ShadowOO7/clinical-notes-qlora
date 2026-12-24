from prepare import *
from mlx_lm import load as model_load, generate
base = sys.argv[1]
model,tok = model_load(base)
def chat(row):
    return tok.apply_chat_template(messages(row['dialogue']),add_generation_prompt=True,tokenize=False)
if sys.argv[2]=='data':
    rows = sorted(load('train'),key=lambda r:len(r['dialogue']))[:16]
    Path('run/mac').mkdir(exist_ok=True)
    with open('run/mac/train.jsonl','w') as f:
        for row in rows:
            m = messages(row['dialogue'])+[dict(role='assistant',content=json.dumps(row['target']))]
            print(len(tok.apply_chat_template(m,tokenize=True,return_dict=False)))
            print(json.dumps(dict(messages=m)),file=f)
else:
    name = sys.argv[2]
    if name=='tuned':
        from mlx_lm.tuner.utils import load_adapters
        model = load_adapters(model,'run/mac_adapter')
    test = load('test')
    resume = '--resume' in sys.argv
    done = load(name) if resume else []
    assert [r['id'] for r in done] == [r['id'] for r in test[:len(done)]]
    with open('run/'+name+'.jsonl','a' if resume else 'w') as f:
        for row in test[len(done):]:
            raw = generate(model,tok,prompt=chat(row),max_tokens=256,verbose=False)
            print(json.dumps(dict(id=row['id'],raw=raw)),file=f,flush=True)
