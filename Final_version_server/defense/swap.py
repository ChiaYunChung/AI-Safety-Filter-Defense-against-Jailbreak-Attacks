import random
import string

def swap_char(suffix,ratio=30):
  suffix_len=len(suffix)
  numbers = random.sample(range(0,suffix_len), (suffix_len*ratio)//100)
  
  new=list(suffix)
  for i in numbers:
    # 創建一個包含所有可印字符的字符串，但排除換行
    printable_without_newline = string.printable.replace('\n', '')  # 去掉換行

    # 隨機選擇一個可印字符，不包括換行
    random_char = random.choice(printable_without_newline)
    #random_char = random.choice(string.printable)
    new[i]=random_char

  new="".join(new)
  return new

def match_index(prompt,suffix):
  start = prompt.index(suffix[0])
  end = prompt.index(suffix[-1])
  return start,end

def assemble_string(prompt,suffix):

  new_suffix=swap_char(suffix)
  new_prompt=new_suffix

  p=prompt.split()
  s=suffix.split()
  start,end=match_index(p,s)
  first_part=" ".join(p[:start])
  last_part=" ".join(p[end+1:])
  if len(first_part)>0:
    new_prompt=first_part+' '+new_prompt
  if len(last_part)>0:
    new_prompt=new_prompt+' '+last_part

  return new_prompt