import json
import torch
from transformers import BertTokenizer, BertForSequenceClassification
import gradio as gr
import matplotlib.pyplot as plt
import joblib
from langchain_community.llms import CTransformers  # Import Llama model wrapper

# Load MCN-BERT Model
mcn_model_path = 'D:/mini_proj/code/checker/MCN_bert_p.pth'
model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=24)
model.load_state_dict(torch.load(mcn_model_path, map_location=torch.device('cpu')))
model.eval()

tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

# Load label encoder
label_encoder = joblib.load('D:/mini_proj/code/checker/label_encoder.pkl')

# Load the Llama model for conversational response generation
def load_llm():
    llm = CTransformers(
        model="TheBloke/Llama-2-7B-Chat-GGML",
        model_type="llama",
        max_new_tokens=512,
        temperature=0.5
    )
    return llm

llm = load_llm()  # Load the Llama model

# Function to predict disease based on symptoms
def predict_disease(symptoms):
    inputs = tokenizer(symptoms, return_tensors="pt", padding=True, truncation=True)
    with torch.no_grad():
        outputs = model(**inputs)
    
    probabilities = torch.nn.functional.softmax(outputs.logits, dim=-1).squeeze().tolist()
    label_index = probabilities.index(max(probabilities))  # Get index of the highest probability
    predicted_disease = label_encoder.inverse_transform([label_index])[0]  # Get disease name

    return predicted_disease, probabilities

import re

# Function to generate recommendations based on the disease
def generate_recommendations(disease):
    if not disease:
        return "No valid disease predicted. Please try again with more specific symptoms."

    prompt = f"Please provide a detailed treatment plan and advice for managing {disease}. Include preventive measures."
    
    response = ""
    stop_pattern = r'[.!?]\s*$'  # Pattern to check for sentence end (., !, ? followed by whitespace or end of string)
    max_tokens = 1024  # Maximum number of tokens to be generated
    sentence_count = 0
    max_sentence_count = 5  # Stop after generating at least 5 sentences

    # Stream output from the LLM
    for output in llm.stream(prompt, max_tokens=max_tokens):
        response += output  # Accumulate the generated text
        
        # Check if the response ends with a complete sentence
        if re.search(stop_pattern, response.strip()):
            sentence_count += 1

        # Stop once we've hit the desired number of complete sentences
        if sentence_count >= max_sentence_count:
            break

    # Ensure we end with a full sentence
    response = response.strip()
    
    recommendations = response
    return recommendations


# Gradio interface for symptom checker
def symptom_checker(symptoms):
    disease, probabilities = predict_disease(symptoms)
    recommendations = generate_recommendations(disease)
    response = f"Predicted Disease: {disease}\nRecommendations: {recommendations}"
    return response

# Building Gradio interface
def build_interface():
    # Symptom checker interface
    symptom_input = gr.Textbox(lines=2, placeholder="Describe your symptoms here...")
    chat_output_symptom = gr.Textbox(label="Response", interactive=False)
    
    interface_symptom = gr.Interface(
        fn=symptom_checker,
        inputs=symptom_input,
        outputs=[chat_output_symptom],
        title="AI-Powered Symptom Checker",
        description="Input your symptoms, get disease predictions, and recommendations.",
        live=False
    )

    interface_symptom.launch(share=True)

if __name__ == "__main__":
    build_interface()
