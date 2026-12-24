from urllib.request import Request, urlopen
from prepare import messages, json
from score import parse
body = dict(messages=messages('[doctor] What brings you in?\n[patient] A dry cough for two days.\n[doctor] Please return on Friday.'),temperature=0,max_tokens=512)
print(json.dumps(body,indent=2))
req = Request('http://127.0.0.1:18081/v1/chat/completions',json.dumps(body).encode(),{'Content-Type':'application/json'})
with urlopen(req, timeout=180) as res:
    raw = json.load(res)['choices'][0]['message']['content']
print(raw)
print('Schema valid:', bool(parse(raw)))
