from unsloth import FastLanguageModel
import time, torch
from transformers import Trainer, TrainingArguments, default_data_collator
from prepare import load, messages, json, Path

model, tok = FastLanguageModel.from_pretrained(
    model_name="unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit",
    max_seq_length=4096, load_in_4bit=True, dtype=torch.float16)

def prompt(row):
    s = tok.apply_chat_template(messages(row['dialogue']), tokenize=False, add_generation_prompt=True)
    ids = tok.encode(s, add_special_tokens=False)
    if len(ids)>3584:
        ids = ids[:1792]+ids[-1792:]
    return ids

def encode(row):
    p = prompt(row)
    answer = tok.encode(json.dumps(row['target']),add_special_tokens=False)+[tok.eos_token_id]
    assert len(answer)<=512
    return dict(input_ids=p+answer,attention_mask=[1]*(len(p)+len(answer)),
                labels=[-100]*len(p)+answer)

def evaluate(label):
    FastLanguageModel.for_inference(model)
    with open('run/'+label+'.jsonl','w') as fp, torch.inference_mode():
        for row in load('test'):
            x = torch.tensor([prompt(row)],device='cuda')
            y = model.generate(input_ids=x,attention_mask=torch.ones_like(x),
                               max_new_tokens=512,do_sample=False,use_cache=True)
            raw = tok.decode(y[0,x.shape[1]:],skip_special_tokens=True)
            print(json.dumps(dict(id=row['id'],raw=raw)),file=fp,flush=True)

evaluate('base')
FastLanguageModel.for_training(model)
model = FastLanguageModel.get_peft_model(model,r=16,lora_alpha=32,lora_dropout=0,
    target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'],
    use_gradient_checkpointing='unsloth',random_state=42)
trainer = Trainer(model=model,train_dataset=list(map(encode,load('train'))),
    data_collator=default_data_collator,args=TrainingArguments(output_dir='run/checkpoints',
    per_device_train_batch_size=1,gradient_accumulation_steps=4,num_train_epochs=2,
    learning_rate=2e-4,fp16=True,bf16=False,optim='adamw_8bit',logging_steps=1,
    save_strategy='no',report_to='none',seed=42))
torch.cuda.synchronize()
torch.cuda.reset_peak_memory_stats()
start = time.monotonic()
trainer.train()
torch.cuda.synchronize()
stats = dict(seconds=time.monotonic()-start,gpu=torch.cuda.get_device_name(),
             peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
             peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30)
print(stats)
Path('run/training.json').write_text(json.dumps(stats,indent=2))
model.save_pretrained('run/adapter')
tok.save_pretrained('run/adapter')
evaluate('tuned')
model.save_pretrained_merged('run/merged',tok,save_method='merged_16bit')
