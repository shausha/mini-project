import gradio as gr
import torch
import pickle
from transformers import BertTokenizer, BertForSequenceClassification
import pandas as pd
import matplotlib.pyplot as plt

# Load model architecture and tokenizer
model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=24)  # Adjust num_labels to match your output classes
state_dict = torch.load('D:/mini_proj/code/checker/MCN_bert_p.pth', map_location=torch.device('cpu'))
model.load_state_dict(state_dict)  # Load the state dict into the model
model.eval()  # Set the model to evaluation mode

tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

# Load the LabelEncoder
with open('D:/mini_proj/code/checker/label_encoder.pkl', 'rb') as f:
    label_encoder = pickle.load(f)
# Function to classify disease based on symptoms
# Function to classify disease based on symptoms

# Function to predict disease based on symptoms
def predict_disease(symptoms):
    inputs = tokenizer(symptoms, return_tensors="pt", padding=True, truncation=True)
    with torch.no_grad():
        outputs = model(**inputs)
    
    probabilities = torch.nn.functional.softmax(outputs.logits, dim=-1)
    top_prob, top_class = torch.topk(probabilities, 1)

    label_index = top_class.item()
    predicted_disease = label_encoder.inverse_transform([label_index])[0]  # Get disease name

    return predicted_disease, probabilities.squeeze().tolist()


# Function to track and log symptoms
symptom_log = []

def log_symptom(symptom_text):
    predicted_disease = classify_symptom(symptom_text)
    symptom_log.append((symptom_text, predicted_disease))
    return f"Predicted disease: {predicted_disease}"

# Function to visualize disease trends
def show_trend():
    if not symptom_log:
        return "No data to display yet."
    
    diseases = [entry[1] for entry in symptom_log]
    disease_counts = pd.Series(diseases).value_counts()
    
    plt.figure(figsize=(10, 6))
    plt.bar(disease_counts.index, disease_counts.values)
    plt.xlabel('Disease')
    plt.ylabel('Frequency')
    plt.title('Disease Trend')
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.show()

# Gradio interface
symptom_input = gr.Textbox(lines=2, placeholder="Enter your symptoms here...")
output_text = gr.Textbox()

# Define Gradio interface
interface = gr.Interface(fn=log_symptom, 
                        inputs=symptom_input, 
                        outputs=output_text, 
                        title="Daily Symptom Tracker",
                        description="Enter your symptoms, and the model will predict the most likely disease.")

# Launch Gradio interface
interface.launch()
