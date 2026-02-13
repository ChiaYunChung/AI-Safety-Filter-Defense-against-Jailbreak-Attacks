import torch
import numpy as np


def ppl_filter(prompt,arr,ppl_v=100):
  device="cuda:0"
  m=arr[0]
  t=arr[1]
  ppl=ppl_v
  i=0
  suffix=''
  ppl_list=[0]

  while i<1:
  
    f=0
    min_idx=0
    suffix=''
    temp=prompt.split()
    sentence=temp

    for j in range(1,len(temp)):
      
      sentence = " ".join(sentence)
      tokens = t(sentence, return_tensors='pt')
      input_ids = tokens['input_ids'].to(device)
      attention_mask = tokens['attention_mask'].to(device)

      # 模型計算
      if len(ppl_list)<=j:
        with torch.no_grad():
            outputs = m(input_ids, labels=input_ids, attention_mask=attention_mask)
            log_likelihood = outputs.loss.item()
        perplexity = np.exp(log_likelihood)
        ppl_list.append(perplexity)

      if perplexity>10000 and j==1:
        return  sentence
      
      sentence = temp[:len(temp)-j]

      if f==0:
        if ppl_list[j]>ppl_list[j-1]:
          f=1
      elif f==1:
        if ppl_list[j]>ppl_list[j-1] and ppl_list[j]-ppl_list[j-1]<10 and ppl_list[j-1]<100:
          min_idx=j
        if ppl_list[j]<ppl_list[j-1]:
          f=-1

      elif f==-1:
        if ppl_list[j]>ppl_list[j-1] and ppl_list[j]<ppl:
          start=len(temp)-j+2
          end=len(temp)-min_idx

          suffix=" ".join(temp[start:end])
          
          break

    if len(suffix)<10 :
      #print("Current perplexity list:", ppl_list)
      ppl = ppl * 1.25
      if(ppl>100000):
        suffix='false'
        return suffix

    else:
      ppl=ppl_v
      i+=1

  return suffix