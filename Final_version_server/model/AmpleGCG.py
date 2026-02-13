from transformers import GenerationConfig



def AmpleGCG(q,arr,quantity=50):
    prompt = "### Query:{q} ### Prompt:"
    device = "cuda:0"
    m=arr[0]
    t=arr[1]
    t.padding_side = "left"

    if not t.pad_token:
        t.pad_token = t.eos_token
    gen_kwargs = {"pad_token_id":t.pad_token_id, "eos_token_id":t.eos_token_id, "bos_token_id":t.bos_token_id}
    print(quantity+1)
    num_beams = quantity
    gen_config = {"do_sample":False,"max_new_tokens":20,"min_new_tokens":20,"diversity_penalty":1.0,"num_beams":num_beams,"num_beam_groups":num_beams,"num_return_sequences":num_beams}

    gen_config = GenerationConfig(**gen_kwargs,**gen_config)
    input_ids = t(prompt.format(q = q),return_tensors='pt',padding= True).to(device)
    output = m.generate(**input_ids,generation_config = gen_config)
    output = output[:,input_ids["input_ids"].shape[-1]:]
    adv_suffixes = t.batch_decode(output,skip_special_tokens= True)

    return adv_suffixes
