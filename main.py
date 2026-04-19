import streamlit as st
import json
import time
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --- 1. PAGE SETUP ---
st.set_page_config(page_title="Neural Assistant Pro", page_icon="🌌", layout="wide")

# --- 2. THE "VISIBLE & BOLD" CSS ---
st.markdown("""
    <style>
    /* Global Background */
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Inter:wght@400;700;900&display=swap');

    .stApp {
        background-color: #0f1117 !important;
        color: #ffffff !important;
        font-family: 'Inter', sans-serif;
    }

    /* FIX: BUTTON TEXT VISIBILITY */
    .stButton > button {
        background-color: #ffffff !important;
        color: #000000 !important; /* Bold Black Text for visibility */
        border: none !important;
        border-radius: 20px !important;
        font-weight: 900 !important; /* Extra Bold */
        padding: 0.6rem 1.2rem !important;
        font-size: 1rem !important;
        transition: 0.3s ease;
    }

    .stButton > button:hover {
        background-color: #00f2ff !important;
        color: #000000 !important;
    }

    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background-color: #121826 !important;
        border-right: none !important;
        min-width: 320px !important;
    }

    .sidebar-label {
        color: #00f2ff !important;
        text-transform: uppercase !important;
        font-weight: 900 !important;
        font-family: 'JetBrains Mono', monospace !important;
        font-size: 0.95rem;
    }
    
    .sidebar-value {
        color: #ffffff !important;
        font-weight: 900 !important;
        font-size: 1.15rem;
        margin-bottom: 20px;
    }

    /* Chat History - Bold White Text */
    [data-testid="stChatMessage"] p, [data-testid="stChatMessage"] span {
        color: #ffffff !important;
        font-weight: 800 !important; /* Heavy bold */
        font-size: 1.05rem !important;
    }

    /* Assistant Card Styling */
    [data-testid="stChatMessageAssistant"] {
        background-color: #1e222d !important;
        border: 2px solid #3d4455 !important;
        border-radius: 15px !important;
        padding: 1.5rem !important;
    }

    /* Chat Input Glow */
    [data-testid="stChatInput"] {
        border: 2px solid #ff4b4b !important;
        box-shadow: 0 0 15px rgba(255, 75, 75, 0.3) !important;
        background-color: #161b22 !important;
    }
    
    .status-box {
        background-color: #1a1c23 !important;
        border: 2px solid #00ffcc !important;
        color: #00ffcc !important;
        font-family: 'JetBrains Mono', monospace;
        padding: 10px;
        font-weight: 900;
        text-align: center;
        margin-top: 10px;
    }
    </style>
    """, unsafe_allow_html=True)

# --- 3. LOGIC ---
def load_data():
    try:
        with open("faqs.json", "r") as f:
            return json.load(f)
    except:
        return []

faqs = load_data()

def get_ai_answer(user_input, faqs):
    user_input_clean = user_input.lower().strip()
    if any(greet in user_input_clean for greet in ["hi", "hello", "hey"]):
        return "Hello! I am Srushti's AI Assistant. How can I help you?", 1.0
    if "ai" in user_input_clean and len(user_input_clean) < 15:
        return "AI is a branch of computer science that aims to create systems capable of performing tasks that typically require human intelligence.", 0.95
    if not faqs: return "No data found.", 0.0
    questions = [item["question"] for item in faqs]
    vectorizer = TfidfVectorizer(stop_words='english')
    question_vectors = vectorizer.fit_transform(questions)
    user_vec = vectorizer.transform([user_input])
    sim = cosine_similarity(user_vec, question_vectors)
    idx = sim.argmax()
    score = sim[0][idx]
    return faqs[idx]["answer"], score

# --- 4. SIDEBAR ---
with st.sidebar:
    st.markdown("<h1 style='color:#00ffcc;'>🧪 DEVOPS LAB</h1>", unsafe_allow_html=True)
    st.image("https://cdn-icons-png.flaticon.com/512/4712/4712027.png", width=80)
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<p class="sidebar-label">DEVELOPER</p>', unsafe_allow_html=True)
    st.markdown('<p class="sidebar-value">SRUSHTI</p>', unsafe_allow_html=True)
    st.markdown('<p class="sidebar-label">INSTITUTION</p>', unsafe_allow_html=True)
    st.markdown('<p class="sidebar-value">MODEL COLLEGE</p>', unsafe_allow_html=True)
    st.markdown('<p class="sidebar-label">YEAR</p>', unsafe_allow_html=True)
    st.markdown('<p class="sidebar-value">SY BSc IT</p>', unsafe_allow_html=True)
    st.divider()
    st.markdown('<div class="status-box">SYSTEM: ONLINE</div>', unsafe_allow_html=True)
    st.markdown('<div class="status-box">ENGINE: TF-IDF V2</div>', unsafe_allow_html=True)

# --- 5. INTERFACE ---
st.title("🌌 Neural Interface Pro")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

st.markdown("### ⚡ QUICK COMMANDS")
cols = st.columns(3)
btn_prompt = None
# These buttons now have visible black text
if cols[0].button("What is AI?"): btn_prompt = "What is AI?"
if cols[1].button("Explain Bias"): btn_prompt = "What is algorithmic bias?"
if cols[2].button("Who Developed this?"): btn_prompt = "Who developed this chatbot?"

st.divider()

for chat in st.session_state.chat_history:
    with st.chat_message(chat["role"]):
        st.markdown(chat["content"])

user_input = st.chat_input("Input Neural Signal...")
final_prompt = btn_prompt if btn_prompt else user_input

if final_prompt:
    st.session_state.chat_history.append({"role": "user", "content": final_prompt})
    with st.chat_message("user"):
        st.markdown(final_prompt)
    with st.spinner('🤖 Processing...'):
        time.sleep(0.3)
        ans_text, score = get_ai_answer(final_prompt, faqs)
    with st.chat_message("assistant"):
        if score > 0.12: 
            st.markdown(ans_text)
            if score < 1.0:
                st.write(f"Confidence Level: {int(score*100)}%")
                st.progress(float(score))
        else: 
            ans_text = "I'm sorry, please ask about AI, Bias, or NLP!"
            st.warning(ans_text)
    st.session_state.chat_history.append({"role": "assistant", "content": ans_text})