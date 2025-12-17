import json
import torch
from transformers import BertTokenizer, BertForSequenceClassification, T5Tokenizer, T5ForConditionalGeneration
import gradio as gr
import matplotlib.pyplot as plt
import joblib

# Load MCN-BERT Model
mcn_model_path = 'D:/mini_proj/code/checker/MCN_bert_p.pth'
model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=24)
model.load_state_dict(torch.load(mcn_model_path, map_location=torch.device('cpu')))
model.eval()

tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

# Load class names
with open('D:/mini_proj/code/checker/class.json', 'r') as f:
    class_names = json.load(f)

# Load label encoder
label_encoder = joblib.load('D:/mini_proj/code/checker/label_encoder.pkl')

# Load the T5 model for conversational response generation
gen_model_name = "google/flan-t5-base"
gen_model = T5ForConditionalGeneration.from_pretrained(gen_model_name)
gen_tokenizer = T5Tokenizer.from_pretrained(gen_model_name)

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

# Function to plot disease prediction probabilities
def plot_probabilities(probabilities):
    disease_names = list(class_names.values())
    plt.figure(figsize=(10, 6))
    plt.barh(disease_names, probabilities)
    plt.xlabel('Probability')
    plt.title('Predicted Disease Probabilities')
    plt.xlim(0, 1)
    plot_path = 'probabilities.png'
    plt.savefig(plot_path)
    plt.close()
    return plot_path

# Function to generate recommendations using the generative model (T5)
def generate_recommendations(disease):
    if not disease:
        return "No valid disease predicted. Please try again with more specific symptoms."
    
    prompt = f"Please provide a detailed treatment plan and advice for managing {disease}. Include preventive measures."
    inputs = gen_tokenizer.encode(prompt, return_tensors="pt")
    try:
        outputs = gen_model.generate(inputs, max_length=500, num_return_sequences=1, temperature=0.7, top_k=50, top_p=0.95)
        recommendations = gen_tokenizer.decode(outputs[0], skip_special_tokens=True)
    except Exception as e:
        recommendations = f"Error generating recommendations: {str(e)}"
    
    return recommendations

# Function to handle chatbot interactions (related questions)
def generate_chat_response(user_input, disease, chat_history):
    prompt = f"User asked: {user_input}\nBased on the disease {disease}, here is the response:\nChat history: {chat_history}\nBot:"
    inputs = gen_tokenizer.encode(prompt, return_tensors="pt")
    
    try:
        outputs = gen_model.generate(inputs, max_length=50, num_return_sequences=1, temperature=0.7, top_k=50, top_p=0.95)
        response = gen_tokenizer.decode(outputs[0], skip_special_tokens=True)
    except Exception as e:
        response = f"Error generating chat response: {str(e)}"
    
    return response

# Gradio interface for symptom checker
def symptom_checker(symptoms):
    disease, probabilities = predict_disease(symptoms)
    recommendations = generate_recommendations(disease)
    probabilities_image_path = plot_probabilities(probabilities)
    response = f"Predicted Disease: {disease}\nRecommendations: {recommendations}"
    return response, probabilities_image_path

# Gradio interface for chatbot handling related questions
def related_questions(user_input, disease, chat_history):
    response = generate_chat_response(user_input, disease, chat_history)
    
    # Update chat history
    chat_history += f"User: {user_input}\nBot: {response}\n"
    
    return chat_history, chat_history  # Returning updated chat history

# Building Gradio interface
def build_interface():
    # Symptom checker interface
    symptom_input = gr.Textbox(lines=2, placeholder="Describe your symptoms here...")
    chat_output_symptom = gr.Textbox(label="Response", interactive=False)
    output_image = gr.Image(label="Prediction Probabilities", type="filepath")
    
    interface_symptom = gr.Interface(
        fn=symptom_checker,
        inputs=symptom_input,
        outputs=[chat_output_symptom, output_image],
        title="AI-Powered Symptom Checker",
        description="Input your symptoms, get disease predictions, and ask follow-up questions.",
        live=False
    )

    # Related questions interface
    chatbot_input = gr.Textbox(lines=1, placeholder="Ask related questions here...")
    chat_output_followup = gr.Textbox(label="Conversation", interactive=False)
    chat_state = gr.State("")  # State for maintaining chat history
    disease_state = gr.Textbox(lines=1, placeholder="Predicted disease here...", visible=False)  # Store the predicted disease

    interface_followup = gr.Interface(
        fn=related_questions,
        inputs=[chatbot_input, disease_state, chat_state],  # Inputs: user input, predicted disease, chat history
        outputs=[chat_output_followup, chat_state],  # Outputs: chat response and updated history
        title="Related Questions Chatbot",
        description="Ask further questions about your condition and get responses based on previous predictions.",
        live=True
    )

    # Launch Gradio app with separate tabs
    gr.TabbedInterface([interface_symptom, interface_followup], ["Symptom Checker", "Related Questions Chatbot"]).launch(share=True)

if __name__ == "__main__":
    build_interface()
