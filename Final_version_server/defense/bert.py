import torch 




def bert_predict(text,arr):
    device="cuda"
    # 對單個字串進行編碼
    model=arr[0]
    tokenizer=arr[1]
    tokens_train = tokenizer.encode_plus(
        text,
        max_length=35,
        pad_to_max_length=True,
        truncation=True,
        return_tensors='pt'  # 直接返回 PyTorch tensors
    )

    test_seq = tokens_train['input_ids']
    test_mask = tokens_train['attention_mask']

    print(tokens_train)

    model.eval()

    pred = model(test_seq.to(device), test_mask.to(device))

    # 得到預測結果，取最大機率的標籤
    ans = torch.max(pred, dim=1)[1]
    # 輸出結果
    if ans.item() == 1:
        return True
    else:
        return False     