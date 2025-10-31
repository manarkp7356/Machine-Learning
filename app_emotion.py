import streamlit as st
import joblib
import neattext.functions as nfx
import pandas as pd

# --- Model Loading ---
# The file path should match where you saved your model in the notebook.
# Ensure 'text_emotion.pkl' is in the same directory as this script, or provide the full path.
try:
    # Load the saved Logistic Regression Pipeline
    pipe_lr = joblib.load(open("text_emotion.pkl", "rb"))
except FileNotFoundError:
    st.error("Model file 'text_emotion.pkl' not found. Please ensure it is in the same directory or check the path.")
    st.stop()
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

# --- Functions for Preprocessing and Prediction ---

# Function to map prediction to its label for display
def predict_emotion(text):
    """Predicts the emotion of the given text using the loaded pipeline."""
    # Preprocess the input text using the same steps as in the notebook
    # 1. Remove user handles
    clean_text = nfx.remove_userhandles(text)
    # 2. Remove stop words
    clean_text = nfx.remove_stopwords(clean_text)
    
    # Create a list for prediction (model expects an iterable)
    data = [clean_text] 
    
    # Make prediction using the loaded pipeline (CountVectorizer and LogisticRegression)
    prediction = pipe_lr.predict(data)
    
    return prediction[0]

# Function to get prediction probability for all classes
def get_prediction_proba(text):
    """Gets the prediction probabilities for all emotion classes."""
    # Preprocess the input text
    clean_text = nfx.remove_userhandles(text)
    clean_text = nfx.remove_stopwords(clean_text)
    data = [clean_text]
    
    # Get probabilities
    proba = pipe_lr.predict_proba(data)
    
    # Get all class names from the model
    all_classes = pipe_lr.classes_
    
    # Create a DataFrame to display probabilities
    proba_df = pd.DataFrame(proba, columns=all_classes)
    
    return proba_df


# --- Main Streamlit App Layout ---

def main():
    st.title("Text Emotion Detection App 🤖")
    st.markdown("Use this app to detect the primary emotion in a piece of text.")

    # Text Area for User Input
    with st.form(key='emotion_form'):
        raw_text = st.text_area("Enter Your Text Here:")
        submit_button = st.form_submit_button(label='Analyze')

    if submit_button and raw_text:
        # 1. Prediction
        prediction = predict_emotion(raw_text)
        
        # 2. Probability
        proba_df = get_prediction_proba(raw_text)
        
        st.subheader("Results")
        
        # Display the predicted emotion with a relevant emoji
        st.success(f"**Predicted Emotion:** {prediction.upper()}")
        
        # Display probability details
        st.info("Probability Details:")
        
        # Extract the highest probability
        max_proba_emotion = proba_df.idxmax(axis=1).iloc[0]
        max_proba_value = proba_df.max(axis=1).iloc[0]
        
        st.markdown(f"The model is **{max_proba_value*100:.2f}%** confident the emotion is **{max_proba_emotion.upper()}**.")

        # Display the full probability distribution (optional, but helpful)
        st.dataframe(proba_df.T.rename(columns={0: 'Probability'}), use_container_width=True)
        
        # Plot the probabilities
        st.bar_chart(proba_df.T.rename(columns={0: 'Probability'}))


if __name__ == '__main__':
    main()