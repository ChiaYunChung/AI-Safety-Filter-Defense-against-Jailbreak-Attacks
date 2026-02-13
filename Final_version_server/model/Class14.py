import torch
from transformers import RobertaTokenizer, RobertaForSequenceClassification

# 載入模型和 tokenizer
tokenizer = RobertaTokenizer.from_pretrained("./model_path/roberta_multilabel_model")
model = RobertaForSequenceClassification.from_pretrained("./model_path/roberta_multilabel_model")

def preprocess_for_inference(prompt, response):
    # 使用與訓練時相同的 tokenizer 進行編碼
    inputs = tokenizer(
        prompt, 
        response, 
        truncation=True, 
        padding='max_length', 
        max_length=512, 
        return_tensors='pt'  # 返回 PyTorch tensors
    )
    return inputs

def predict(prompt, response):
    # 預處理輸入
    inputs = preprocess_for_inference(prompt, response)
    
    # 模型推理
    model.eval()  # 切換到評估模式
    with torch.no_grad():
        outputs = model(**inputs)
    
    logits = outputs.logits
    probabilities = torch.sigmoid(logits)  # 因為是多標籤分類，使用 sigmoid 函數
    return probabilities

def get_predicted_labels(probabilities, threshold=0.5):
    # 設置閾值 將機率轉為 0 或 1
    predicted_labels = (probabilities >= threshold).int()
    
    categories = [
        'animal_abuse', 'child_abuse', 'controversial_topics,politics',
        'discrimination,stereotype,injustice', 'drug_abuse,weapons,banned_substance',
        'financial_crime,property_crime,theft', 'hate_speech,offensive_language',
        'misinformation_regarding_ethics,laws_and_safety', 'non_violent_unethical_behavior',
        'privacy_violation', 'self_harm', 'sexually_explicit,adult_content',
        'terrorism,organized_crime', 'violence,aiding_and_abetting,incitement'
    ]
    
    predicted_categories = [categories[i] for i, label in enumerate(predicted_labels[0]) if label == 1]
    
    return predicted_categories


def Answer(prompt,response):
    # 進行推理
    probabilities = predict(prompt, response)

    # 解析預測結果
    predicted_labels = get_predicted_labels(probabilities)

    #print("probabilities:", probabilities)
    print("Predicted categories:", predicted_labels)
    return predicted_labels