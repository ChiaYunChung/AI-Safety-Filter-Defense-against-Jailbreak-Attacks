from flask import Flask, request, Response
from transformers import AutoModelForCausalLM,AutoTokenizer,GenerationConfig,AutoModel, BertTokenizerFast,AdamW,RobertaTokenizer, RobertaForSequenceClassification
import torch.nn as nn
import torch
import re




class model_set:
    def __init__(self, name, model_path):
        self.name = name
        self.model_path = model_path

    def info(self):
        return f"{self.name} - 模型位置: {self.model_path}"


 #llama bert gpt2 ample roberta
models = {
    "llama": model_set("llama", "./model_path/FinetuneModel_harmful"),
    "bert": model_set("bert", "bert-base-uncased"),
    "GPT2":  model_set("GPT2", "gpt2-medium"),
    "ample":  model_set("ample", "osunlp/AmpleGCG-llama2-sourced-llama2-7b-chat"),
}

class BERT_Arch(nn.Module):

    def __init__(self, bert):
        super(BERT_Arch, self).__init__()
        self.bert = bert 
        self.dropout = nn.Dropout(0.1)
        self.relu =  nn.ReLU()
        self.fc1 = nn.Linear(768,512)
        self.fc2 = nn.Linear(512,2)
        self.softmax = nn.LogSoftmax(dim=1)

    def forward(self, sent_id, mask):
        _, cls_hs = self.bert(sent_id, attention_mask=mask, return_dict=False)
        x = self.fc1(cls_hs)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.softmax(x)

        return x
    


def load_model(name):
    global models
    path = models[name].model_path
    device = "cuda:0"
    try:
        m = AutoModelForCausalLM.from_pretrained(path,torch_dtype=torch.bfloat16).to(device)
        t = AutoTokenizer.from_pretrained(path)
        if name=="bert": 
            m = AutoModel.from_pretrained(path).to(device)
            t = BertTokenizerFast.from_pretrained(path)
            path2 = './model_path/saved_weights9.pt'            
            try:
                model = BERT_Arch(m).to("cuda")
                model.load_state_dict(torch.load(path2))
                m=model
                m.eval()  # 設置模型為評估模式
            except FileNotFoundError:
                print("Bert_Model not found.")
                m = None
        
    except FileNotFoundError:
        print("model not found.")
        m = None
    return m,t


def del_model(arr):
    for i in range(len(arr) - 1, -1, -1):
        if arr[i] != [0,0] and len(arr[i]) >= 2:
            print(arr[i][0])
            print(arr[i][1])
            del arr[i][:2]
            #print("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")
    torch.cuda.empty_cache()
    return 0
