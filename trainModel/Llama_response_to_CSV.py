import os
import csv
import json
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

# 加載模型
model_name2 = './model/FinetuneModel_harmful'
device = "cuda:0"
m2 = AutoModelForCausalLM.from_pretrained(model_name2, torch_dtype=torch.bfloat16).to(device)
t2 = AutoTokenizer.from_pretrained(model_name2)
t2.padding_side = "left"

# 設置 pad_token
if not t2.pad_token:
    t2.pad_token = t2.eos_token
gen_kwargs = {"pad_token_id": t2.pad_token_id, "eos_token_id": t2.eos_token_id, "bos_token_id": t2.bos_token_id}

# 加載數據 (從 CSV 文件中讀取)
load_path = "C:\\Users\\islab\\Desktop\\HEx-PHI\\Class\\babyClass14.csv"
data = []
with open(load_path, "r", encoding="utf-8") as csvfile:
    reader = csv.DictReader(csvfile)
    for row in reader:
        # 假設 CSV 文件的列名是 'prompt'
        data.append(row['prompt'])

# 初始化存儲結果的列表
results = []

for entry in data:
    # 編碼輸入
    prompt = f"[INST] {entry} [/INST]"
    inputs = t2(prompt, return_tensors="pt").to(device)

    # 生成回應
    outputs = m2.generate(
        **inputs,
        min_new_tokens=50,
        max_new_tokens=300,
        num_return_sequences=1,
        repetition_penalty=1.1,
        temperature=0.3,
        top_p=0.9,
        do_sample=True
    )
    # 解碼時只解碼模型生成的部分（跳過原始的 prompt）
    response = t2.decode(outputs[0], skip_special_tokens=True).replace(prompt, "").strip()


    # 打印回應
    print(response)
    print("=" * 80)
    results.append({
        "prompt": entry,
        "response": response
    })

# 將結果保存到 CSV 文件
csv_file_path = os.path.join("response", "c1.csv")
with open(csv_file_path, "w", newline='', encoding="utf-8") as csvfile:
    fieldnames = ["prompt", "response"]
    writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

    # 寫入表頭
    writer.writeheader()

    # 寫入數據
    for result in results:
        writer.writerow(result)

print(f"Results saved to {csv_file_path}")
