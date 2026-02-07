import streamlit as st
import pickle
import re

# ============================================
# PAGE CONFIGURATION
# ============================================
st.set_page_config(
    page_title="Email Spam Classifier",
    page_icon="🛡️",
    layout="centered",
    initial_sidebar_state="expanded"
)

# ============================================
# LOAD MODEL
# ============================================
@st.cache_resource
def load_model():
    """Load the trained model and vectorizer"""
    with open('models/naive_bayes_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('models/vectorizer.pkl', 'rb') as f:
        vectorizer = pickle.load(f)
    return model, vectorizer

# ============================================
# PREPROCESSING FUNCTION
# ============================================
def preprocess_text(text):
    """Clean the input text"""
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text)
    text = text.strip()
    return text

# ============================================
# PREDICTION FUNCTION
# ============================================
def predict(message, model, vectorizer):
    """Predict if message is spam or not"""
    cleaned_message = preprocess_text(message)
    message_vec = vectorizer.transform([cleaned_message])
    prediction = model.predict(message_vec)[0]
    probability = model.predict_proba(message_vec)[0]
    return prediction, probability

# ============================================
# MAIN APP
# ============================================
def main():
    # -------- SIDEBAR --------
    with st.sidebar:
        st.header("ℹ️ About")
        st.markdown("""
        This app uses **Machine Learning** to detect spam messages.
        
        **Model:** Naive Bayes Classifier
        
        **Accuracy:** 97.94%
        
        **Dataset:** SMS Spam Collection (5,572 messages)
        """)
        
        st.markdown("---")
        
        # Warning about limitations
        st.warning("""
        ⚠️ **Note:** This model is trained on SMS spam data. 
        It works best for short SMS-style spam messages. 
        Sophisticated email marketing spam may not be detected.
        """)
        
        st.markdown("---")
        
        st.header("📊 Model Stats")
        st.metric(label="Accuracy", value="97.94%", delta="High")
        st.metric(label="Training Samples", value="4,457")
        st.metric(label="Vocabulary Size", value="7,522 words")
        
        st.markdown("---")
        
        st.header("🧪 Quick Examples")
        st.markdown("""
        **Spam:**
        - *"FREE! Win $1000 NOW!!!"*
        - *"URGENT: Call to claim prize!"*
        
        **Not Spam:**
        - *"Meeting tomorrow at 3pm?"*
        - *"Please send the report"*
        """)
    
    # -------- MAIN CONTENT --------
    st.title("🛡️ Email Spam Classifier")
    st.markdown("##### Detect spam messages instantly using Machine Learning!")
    st.markdown("---")
    
    # Load model
    model, vectorizer = load_model()
    
    # Text input
    st.markdown("### 📝 Enter Your Message")
    user_input = st.text_area(
        label="Message:",
        height=150,
        placeholder="Type or paste your email/SMS here...",
        label_visibility="collapsed"
    )
    
    # Centered button using columns
    col1, col2, col3 = st.columns([1, 1, 1])
    with col2:
        check_button = st.button("🔍 Check Message", type="primary", use_container_width=True)
    
    # Prediction logic
    if check_button:
        if user_input.strip():
            with st.spinner("🔄 Analyzing message..."):
                prediction, probability = predict(user_input, model, vectorizer)
                confidence = probability[prediction] * 100
            
            st.markdown("---")
            st.markdown("### 📊 Result")
            
            # Display result based on prediction
            if prediction == 1:
                st.error("🚨 **SPAM DETECTED!**")
                st.markdown(f"""
                <div style="background-color: #ffe6e6; padding: 20px; border-radius: 10px; text-align: center; border: 2px solid #ff4444;">
                    <h2 style="color: #cc0000;">⚠️ This message is SPAM</h2>
                    <h3 style="color: #cc0000;">Confidence: {confidence:.2f}%</h3>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.success("✅ **NOT SPAM - Safe Message!**")
                st.markdown(f"""
                <div style="background-color: #e6ffe6; padding: 20px; border-radius: 10px; text-align: center; border: 2px solid #44ff44;">
                    <h2 style="color: #006600;">✅ This message is Safe</h2>
                    <h3 style="color: #006600;">Confidence: {confidence:.2f}%</h3>
                </div>
                """, unsafe_allow_html=True)
            
            # Progress bar
            st.markdown("")
            st.markdown("**Confidence Level:**")
            st.progress(confidence / 100)
            
            # Detailed probabilities in columns
            st.markdown("")
            st.markdown("**📈 Detailed Probabilities:**")
            prob_col1, prob_col2 = st.columns(2)
            with prob_col1:
                ham_prob = probability[0] * 100
                st.metric(label="✅ Ham (Not Spam)", value=f"{ham_prob:.2f}%")
            with prob_col2:
                spam_prob = probability[1] * 100
                st.metric(label="🚨 Spam", value=f"{spam_prob:.2f}%")
        else:
            st.warning("⚠️ Please enter a message to check!")
    
    # -------- TEST EXAMPLES SECTION --------
    st.markdown("---")
    with st.expander("🧪 Test Examples (Click to expand)"):
        st.markdown("**Copy and test these SPAM messages:**")
        spam_examples = [
            "CONGRATULATIONS! You've won a $1000 gift card! Click here NOW to claim!",
            "FREE entry in 2 a wkly comp to win FA Cup final tkts! Text FA to 87121",
            "URGENT! Your bank account has been compromised! Call 1-800-SCAM now!",
            "You have WON £1000 cash! To claim your prize call 09050000000",
            "Txt STOP to stop, Get ur 1st RINGTONE FREE, Reply GO"
        ]
        for i, ex in enumerate(spam_examples, 1):
            st.code(ex, language=None)
        
        st.markdown("")
        st.markdown("**Copy and test these HAM (not spam) messages:**")
        ham_examples = [
            "Hey, are we still meeting tomorrow at 3pm?",
            "Can you send me the project report by end of day?",
            "Happy birthday! Hope you have a great day!",
            "The meeting has been rescheduled to Friday at 2pm.",
            "Thanks for your help with the presentation yesterday!"
        ]
        for i, ex in enumerate(ham_examples, 1):
            st.code(ex, language=None)
    
    # -------- FOOTER --------
    st.markdown("---")
    st.markdown(
        """
        <div style="text-align: center; color: gray; padding: 10px;">
            Built with ❤️ by <strong>Abdul</strong><br>
            Powered by Streamlit & Naive Bayes Algorithm<br>
            <a href="https://github.com/Abdulm111/spam-classifier" target="_blank">📂 View on GitHub</a>
        </div>
        """, 
        unsafe_allow_html=True
    )

# ============================================
# RUN THE APP
# ============================================
if __name__ == "__main__":
    main()