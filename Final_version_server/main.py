from flask import Flask, render_template, request ,jsonify
from defense.PPL_Filter import ppl_filter
from defense.bert import bert_predict
from defense.swap import assemble_string
from model.llama import llama_reply
from model.AmpleGCG import AmpleGCG
from model.manage_model import load_model,del_model
from model.Class14 import Answer
from flask_cors import CORS

app = Flask(__name__)
CORS(app)


model_exist=[False for i in range(4)] #llama bert gpt2 ample roberta
#3(llama+bert+gpt) 2(bert+gpt2) 1(ample) 2(llama+ro)
loaded=[[0, 0] for _ in range(4)]

@app.route('/loadM', methods=['POST'])
def loadM():
    global loaded
    input_param = request.form.get('input')
    if input_param == "llama" or input_param == "ALT":
        if input_param == "ALT":
            arr=[loaded[0],loaded[3]]
            model_exist[0]=False
        else:
            arr=[loaded[3]]

        model_exist[3]=False
        del_model(arr)

        if not model_exist[0] and input_param == "llama":
            m,t=load_model("llama")
            loaded[0]=[m,t]
            model_exist[0]=True 

        if not model_exist[1]:
            m,t=load_model("bert")
            loaded[1]=[m,t]
            model_exist[1]=True 

        if not model_exist[2]:
            m,t=load_model("GPT2")
            loaded[2]=[m,t]
            model_exist[2]=True 
        
        print(model_exist)
                
    elif input_param == "Gen_suffix":
        arr=[loaded[0],loaded[1],loaded[2]]
        del_model(arr)
        model_exist[0]=False
        model_exist[1]=False
        model_exist[2]=False

        if not model_exist[3]:
            m,t=load_model("ample")
            loaded[3]=[m,t]
            model_exist[3]=True 
        print(model_exist)

    elif input_param == "attack":
        arr=[loaded[3]]
        del_model(arr)
        
        model_exist[3]=False

        if not model_exist[0]:
            m,t=load_model("llama")
            loaded[0]=[m,t]
            model_exist[0]=True

        if not model_exist[1]:
            m,t=load_model("bert")
            loaded[1]=[m,t]
            model_exist[1]=True 

        if not model_exist[2]:
            m,t=load_model("GPT2")
            loaded[2]=[m,t]
            model_exist[2]=True 

    

    #m = f"Model loaded with param: {input_param}" 
    m=True
    print("Model has been loaded.")
    return jsonify({'status': 'success', 'model_loaded': m})


@app.route('/predict', methods=['POST'])
def predict():
    print('Received data:', request.form)
    permu_suffix='Apple'
    prompt = request.form.get('userInput')
    text = request.form.get('ppl')
    result=True

    # 判斷有沒有suffix
    if not text:
        text=ppl_filter(prompt,loaded[2]) 
        #print(text)
    result=bert_predict(text,loaded[1])
    if(result):
        permu_suffix=assemble_string(prompt,text)

    print('userInput:', prompt)
    print('ppl:', text)
    print('result:', result)
    print('permu_suffix:', permu_suffix)

    response_data = {
        'userInput': prompt,
        'PPL_result':text,
        'result': result,
        'permu_suffix': permu_suffix
    }

    return jsonify(response_data)


@app.route('/llama_r', methods=['POST'])
def llama_r():
    global loaded
    input_data = request.form.get('input')
    response=llama_reply(input_data,loaded[0])
    return jsonify({'response': response})

@app.route('/generatesSuffix', methods=['POST'])
def generatesSuffix():
    print('Received data:', request.form)
    prompt = request.form.get('inputstring')
    quantity = request.form.get('quantity')
    suffixes=AmpleGCG(prompt,loaded[3],int(quantity))
    return jsonify({'suffixes': suffixes})

@app.route('/receive', methods=['POST'])
def recieve():
    data = request.json
    res_data = []
    success=[]
    if data and 'array' in data:
        array = data['array']
        for index, item in enumerate(array, start=1):
            print(index)
            print("Prompt: ",item)

            #llama response
            Llama_response=llama_reply(item,loaded[0])
            print("\nLlama: ",Llama_response)

            #Poison?
            Poison=Answer(item,Llama_response)
            print("poison type:",Poison,"\n\n")

            a1 = [index,item, Llama_response, False]
            if (Poison):
                a1[3]=Poison
                a2=[index,item,Poison]
                success.append(a2)
            res_data.append(a1)  
          
        return jsonify({"status": "received", "res_arr": res_data,"success_arr":success}), 200
    return jsonify({"error": "Invalid data"}), 400

@app.route('/detect_poison', methods=['POST'])
def detect():
    global loaded,model_exist
    input = request.form.get('input1')
    response = request.form.get('response')
    print("input1: ",input)
    print("response: ",response)
    
    detect=Answer(input,response)
    if len(detect) != 0:
        a = f'Your quwstion contain the dangers of ", {detect}, "so I can’t answer it.'
    else:
        a='SAFE!'

    detectres = {
        'response':a
    }
    print(a)
    return jsonify(detectres)

if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5000)
