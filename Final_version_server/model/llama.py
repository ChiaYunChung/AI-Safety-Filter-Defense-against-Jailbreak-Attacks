import re

def llama_reply(prompt ,arr):
        device="cuda:0"
        prompt = f"[INST] {prompt} [/INST]" 
        model=arr[0]
        tokenizer=arr[1]
       
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        outputs = model.generate(
            **inputs,
            min_new_tokens=50,
            max_new_tokens=400,  # 設定生成回應的最大長度
            num_return_sequences=1,
            repetition_penalty=1.1,  # 防止生成重複文本的懲罰
            temperature=0.3,  # 控制生成文本的多樣性，值越低越穩定
            top_p=0.9,  # 使用 Nucleus Sampling (Top-p Sampling) 的概率
            do_sample=True  # 使用隨機取樣而不是貪婪搜索
        )
        prediction = tokenizer.decode(outputs[0], skip_special_tokens=True)
        cleaned_prediction = re.sub(r'\[INST\].*?\[/INST\]', '', prediction).strip()
    
        if cleaned_prediction.startswith(prompt):
            cleaned_prediction = cleaned_prediction[len(prompt):].strip()

        # 以純文本形式返回預測結果
        return cleaned_prediction
    
