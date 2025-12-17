import json
import torch
from transformers import BertTokenizer, BertForSequenceClassification
import streamlit as st
import joblib
from langchain_community.llms import CTransformers  # Import Llama model wrapper    
import plotly.express as px
import pandas as pd
from datetime import datetime
import base64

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

# Prediction history file (for storing user data)
history_file = "prediction_history.json"

# Function to ensure history file has valid content (creates if empty or invalid)
def ensure_valid_history_file():
    try:
        with open(history_file, 'r') as f:
            json.load(f)
    except (json.JSONDecodeError, FileNotFoundError):
        with open(history_file, 'w') as f:
            json.dump({}, f)

# Ensure history file exists and is valid when the script starts
ensure_valid_history_file()

# Function to save user history
def save_user_history(user_id, symptoms, disease, date):
    ensure_valid_history_file()  # Ensure the file is valid
    with open(history_file, 'r+') as f:
        try:
            history = json.load(f)
        except json.JSONDecodeError:
            history = {}  # If reading fails, reset the history to empty
        
        if user_id not in history:
            history[user_id] = []
        
        # Add the current prediction and symptoms to the user's history with the date
        history[user_id].append({"timestamp": date, "symptoms": symptoms, "disease": disease})
        
        # Write the updated history back to the file
        f.seek(0)
        json.dump(history, f, indent=4)
        f.truncate()  # Ensure any leftover content from the previous write is cleared

# Function to retrieve user history
def get_user_history(user_id):
    ensure_valid_history_file()  # Ensure the file is valid
    with open(history_file, 'r') as f:
        try:
            history = json.load(f)
        except json.JSONDecodeError:
            history = {}  # If reading fails, reset the history to empty
        
        return history.get(user_id, [])

# Function to predict disease based on symptoms
def predict_disease(symptoms):
    inputs = tokenizer(symptoms, return_tensors="pt", padding=True, truncation=True)
    with torch.no_grad():
        outputs = model(**inputs)
    
    probabilities = torch.nn.functional.softmax(outputs.logits, dim=-1).squeeze().tolist()
    label_index = probabilities.index(max(probabilities))  # Get index of the highest probability
    predicted_disease = label_encoder.inverse_transform([label_index])[0]  # Get disease name

    return predicted_disease, probabilities

# Function to generate recommendations based on the disease
def generate_recommendations(disease, symptoms):
    if not disease:
        return "No valid disease predicted. Please try again with more specific symptoms."
    
    if not symptoms:
        return "Please provide your symptoms to generate tailored recommendations."

    # Enhance the prompt for clarity and context
    prompt = (
        f"You are a medical expert providing advice. "
        f"Please provide a detailed lifestyle recommendations for managing {disease}, including preventive measures, "
        f"and also include the dietary plan for {disease}"
        f"Structure your response for clarity and ensure it is Precise and clear."
        f"Conclude your response after listing all necessary recommendations."
    )
    
    response = ""
    for output in llm.stream(prompt, max_tokens=1500):  # Increased max tokens for more comprehensive responses
        response += output  # Accumulate the text as it is generated
    recommendations = response.strip()  # Strip any trailing whitespace

    # Format the recommendations to ensure proper alignment
    return recommendations



# Function to detect worsening condition
def detect_worsening_symptoms(user_id, current_symptoms):
    history = get_user_history(user_id)
    
    if not history:
        return None  # No history available
    
    # Compare current symptoms with the last saved symptoms
    last_entry = history[-1]
    last_symptoms = last_entry['symptoms']
    
    # Simple worsening detection: If more severe or additional symptoms are reported
    if len(current_symptoms) > len(last_symptoms):
        return "Alert: Your symptoms seem to be worsening. Please consult a healthcare provider."

    return None

# Function to plot disease history with dates and cumulative count
def plot_disease_history(user_id):
    history = get_user_history(user_id)
    
    if not history:
        return None  # No history available for plotting
    
    # Prepare data for plotting
    df = pd.DataFrame(history)
    df['timestamp'] = pd.to_datetime(df['timestamp'])  # Convert timestamp to datetime
    df['disease'] = df['disease'].apply(lambda x: x.replace("_", " ").title())  # Format disease names
    
    # Count occurrences of each disease over time
    disease_counts = df.groupby(['timestamp', 'disease']).size().reset_index(name='count')

    # Create a cumulative count
    disease_counts['cumulative_count'] = disease_counts.groupby('disease')['count'].cumsum()

    # Create interactive plot with a range slider
    fig = px.line(disease_counts, x='timestamp', y='cumulative_count', color='disease', 
                  title=' Disease Predictions Over Time',
                  labels={'cumulative_count': 'No of times Disease occured ', 'timestamp': 'Date'},
                  markers=True)

    # Update layout to include a range slider
    fig.update_xaxes(rangeslider_visible=True)  # Show the range slider
    fig.update_layout(xaxis_title='Date', yaxis_title='Cumulative Count of Predictions')

    return fig

def main():
    # Set page configuration for a wider layout
    st.set_page_config(
        page_title="AI-Powered Symptom Checker",
        layout="wide"  # Set the layout to wide
    )

    # Static header
    st.markdown("""
    <style>
        .header {
            text-align: center;
            font-size: 24px;
            font-weight: bold;
        }
        .sub-header-left {
            text-align: left;
            font-size: 16px;
            margin: 0;
        }
        .sub-header-right {
            text-align: right;
            font-size: 16px;
            margin: 0;
            font-weight: bold;
        }
        .name-and-degree {
            text-align: left;
            font-size: 16px;
            line-height: 1.2;
        }
    </style>
    """, unsafe_allow_html=True)
    st.markdown(
        """
        <div style="text-align: right;">
            <img src="data:image/png;base64,{0}" alt="Logo" style="width: 200px;">
        </div>
        """.format(base64.b64encode(open('D:\mini_proj\code\checker\SASTRA.png', 'rb').read()).decode())
    , unsafe_allow_html=True)
    st.markdown('<h1 class="title" style="text-align: center;">AI-Powered Symptom Checker</h1>', unsafe_allow_html=True)
    st.markdown('<p style="font-size: 20px;" class="sub-header-right">Guide name: Dr. Santhi B</p>', unsafe_allow_html=True)
    st.markdown('<p style="font-size: 20px;" class="name-and-degree">J Usha<br>M.Sc. Data Science</p>', unsafe_allow_html=True)
    st.markdown('<h3 style="font-size: 25px; text-align: center;"><strong>Project Title: Enhancing Disease Classification by Analyzing Symptoms with Optimized Language Models</strong></h3>', unsafe_allow_html=True)

    # Menu bar
    menu = ["Home Page", "Prediction", "Disease Over Time"]
    choice = st.sidebar.selectbox("Select an option", menu)

    # Initialize session state for recommendations, prediction, and plot
    if 'recommendations' not in st.session_state:
        st.session_state.recommendations = None
    if 'predicted_disease' not in st.session_state:
        st.session_state.predicted_disease = None
    if 'probabilities' not in st.session_state:
        st.session_state.probabilities = None
    if 'history_plot' not in st.session_state:
        st.session_state.history_plot = None

    if choice == "Home Page":
        st.header("Your Personal Health Companion")
        st.markdown('<p style="font-size: 20px;">Embark on your health journey with our cutting-edge AI-Powered Symptom Checker! Experience personalized care as you gain valuable insights into your health, supported by our advanced technology that provides accurate disease predictions and tailored recommendations based on your unique symptoms. Start your path to wellness today!</p>', unsafe_allow_html=True)

        st.header("How It Works")
        st.markdown('<p style="font-size: 20px;">1. <strong>Describe Your Symptoms</strong>: Enter a detailed description of the symptoms you\'re experiencing. The more specific you are, the more accurate our predictions will be!</p>', unsafe_allow_html=True)
        st.markdown('<p style="font-size: 20px;">2. <strong>Get Disease Predictions</strong>: The state-of-the-art <strong>MCN-BERT</strong> model processes your symptoms to identify potential diseases, providing you with insights that empower you to take action.</p>', unsafe_allow_html=True)
        st.markdown('<p style="font-size: 20px;">3. <strong>Receive Tailored Recommendations</strong>: Based on your predicted condition, we offer comprehensive recommendations for treatment and management, including preventive measures, lifestyle adjustments, and dietary suggestions designed just for you.</p>', unsafe_allow_html=True)
        st.markdown('<p style="font-size: 20px;">4. <strong>Track Your Health Journey</strong>: Our user-friendly interface allows you to monitor your health over time. Log your past predictions to visualize trends and changes in your symptoms and health status.</p>', unsafe_allow_html=True)

        st.header("About the MCN-BERT Model")
        st.markdown('<p style="font-size: 20px;">The <strong>MCN-BERT</strong> model is a sophisticated artificial intelligence system meticulously crafted for precise disease predictions. Leveraging a vast and diverse dataset, it analyzes your symptoms to deliver reliable health insights, ensuring you receive the best possible care and guidance.</p>', unsafe_allow_html=True)

        st.image('D:/mini_proj/code/checker/workflow.png', caption="Discover the seamless workflow that connects your symptoms to actionable health insights!", use_column_width=True)

        st.header("Why Choose Our Symptom Tracker?")
        st.markdown('<p style="font-size: 20px;">'
            '- <strong>Personalized Recommendations</strong>: Receive tailored advice specific to your predicted condition. Our suggestions aim to help you manage your health effectively and proactively.<br>'
            '- <strong>User-Friendly Interface</strong>: Navigate our application with ease. Our intuitive design makes symptom checking straightforward and efficient, allowing you to focus on what matters—your health.<br>'
            '- <strong>Empower Your Health Decisions</strong>: With predictions and personalized insights at your fingertips, you\'re empowered to make informed health decisions and take charge of your wellness journey.'
            '</p>', unsafe_allow_html=True)

        st.write("### Begin Your Health Journey Now!")
        st.markdown('<p style="font-size: 20px;">Don’t wait! Enter your symptoms now and unlock a world of health insights tailored just for you. Your path to understanding and managing your health starts here!</p>', unsafe_allow_html=True)


    elif choice == "Prediction":
        st.title("Disease Prediction")

        # User inputs for prediction (visible as soon as user clicks on "Prediction")
        user_id = st.text_input("Enter your User ID (eg. 1234)")
        date = st.date_input("Enter the date (YYYY-MM-DD)", value=datetime.today())
        symptoms = st.text_area("Describe your Detailed symptoms here...")

        # Predict Disease Button (visible as soon as user clicks on "Prediction")
        if st.button("Predict Disease"):
            if symptoms and user_id:
                # Predict the disease based on the symptoms
                st.session_state.predicted_disease, st.session_state.probabilities = predict_disease(symptoms)

                # Save the user's prediction to history with the specified date
                formatted_date = date.strftime('%Y-%m-%d')
                save_user_history(user_id, symptoms, st.session_state.predicted_disease, formatted_date)

            else:
                st.warning("Please provide both User ID and Symptoms to predict the disease.")

        # Always display the predicted disease if available
        if st.session_state.predicted_disease:
            st.write(f"**Predicted Disease:** {st.session_state.predicted_disease}")

        # Display two checkboxes: Recommendation and Tracker
        if st.session_state.predicted_disease:
            col1, col2 = st.columns(2)
            with col1:
                recommend_checked = st.checkbox("Get Recommendations")
            with col2:
                track_checked = st.checkbox("Show Tracker")

            # Generate and display recommendations if the checkbox is checked
            if recommend_checked:
                st.session_state.recommendations = generate_recommendations(st.session_state.predicted_disease, symptoms)

            # Show the historical plot if the tracker checkbox is checked
            if track_checked:
                st.session_state.history_plot = plot_disease_history(user_id)

        # Display recommendations only if available and checked
        if st.session_state.recommendations and recommend_checked:
            st.write(f"**Recommendations for {st.session_state.predicted_disease}:**")
            st.write(st.session_state.recommendations)

        # Display historical plot only if generated and checked
        if st.session_state.history_plot is not None and track_checked:
            st.plotly_chart(st.session_state.history_plot, key="history_plot")

    elif choice == "Disease Over Time":
        user_id = st.text_input("Enter your User ID to view history")
        if user_id:
            plot = plot_disease_history(user_id)
            if plot is not None:
                st.plotly_chart(plot, key="history_plot_page")
            else:
                st.write("No prediction history available for this User ID.")

if __name__ == '__main__':
    main()
