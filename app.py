import streamlit as st
from tensorflow.keras.models import load_model
import tensorflow as tf
import os
import sqlite3
import hashlib
import pandas as pd
import datetime
import cv2
import numpy as np

# --- CONFIGURATION ---
MODEL_PATH = 'brain_tumor_classifier.h5'
LOGO_PATH = 'logo.png'
DB_NAME = 'users.db'
CLASS_NAMES = ['glioma', 'meningioma', 'notumor', 'pituitary']
IMAGE_SIZE = (128, 128)
MAX_FILE_SIZE_MB = 5 # Limit file size for validation

# --- PAGE SETUP ---
st.set_page_config(page_title="Brain Tumor XAI", layout="wide", page_icon="🧠")

# --- SESSION STATE INITIALIZATION ---
if 'logged_in' not in st.session_state: st.session_state['logged_in'] = False
if 'user_role' not in st.session_state: st.session_state['user_role'] = 'user'
if 'username' not in st.session_state: st.session_state['username'] = ''
if 'view_mode' not in st.session_state: st.session_state['view_mode'] = 'landing'
if 'last_processed' not in st.session_state: st.session_state['last_processed'] = None

# --- STYLING ---
def inject_css():
    st.markdown("""
        <style>
        /* Global Dark Theme */
        .stApp {
            background-color: #111827;
            color: #f3f4f6;
            font-family: 'Inter', sans-serif;
        }
        
        /* Hide Streamlit Elements */
        #MainMenu, header, footer, .stDeployButton {visibility: hidden;}
        
        /* Cards */
        .dashboard-card {
            background-color: #1f2937;
            border: 1px solid #374151;
            border-radius: 8px;
            padding: 20px;
            margin-bottom: 20px;
        }
        
        /* Buttons */
        .stButton > button {
            background-color: #6366f1;
            color: white;
            border: none;
            border-radius: 6px;
            font-weight: 600;
        }
        .stButton > button:hover {
            background-color: #4f46e5;
        }
        
        /* Explanation Box */
        .explanation-box {
            background-color: #1f2937;
            border-left: 4px solid #6366f1;
            padding: 15px;
            border-radius: 4px;
            margin-top: 15px;
        }
        </style>
    """, unsafe_allow_html=True)

inject_css()

# --- DATABASE & AUTH MANAGER ---
class AuthManager:
    def __init__(self):
        self.init_db()

    def init_db(self):
        with sqlite3.connect(DB_NAME) as conn:
            c = conn.cursor()
            c.execute('''CREATE TABLE IF NOT EXISTS users
                         (username TEXT PRIMARY KEY, password TEXT, email TEXT, role TEXT, joined_date TEXT)''')
            c.execute('''CREATE TABLE IF NOT EXISTS scans
                         (id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT, scan_date TEXT, result TEXT, confidence REAL, image_path TEXT)''')
            
            c.execute('SELECT * FROM users WHERE username = ?', ('admin',))
            if not c.fetchone():
                self.create_user('admin', 'admin123', 'admin@system.com', role='admin')
            conn.commit()

    def hash_password(self, password):
        return hashlib.sha256(str.encode(password)).hexdigest()

    def create_user(self, username, password, email, role='user'):
        with sqlite3.connect(DB_NAME) as conn:
            c = conn.cursor()
            try:
                date_str = datetime.datetime.now().strftime("%Y-%m-%d")
                c.execute('INSERT INTO users VALUES (?,?,?,?,?)', 
                          (username, self.hash_password(password), email, role, date_str))
                conn.commit()
                return True
            except sqlite3.IntegrityError:
                return False

    def login_user(self, username, password):
        with sqlite3.connect(DB_NAME) as conn:
            c = conn.cursor()
            c.execute('SELECT * FROM users WHERE username =? AND password =?', 
                      (username, self.hash_password(password)))
            return c.fetchone()

    def save_scan(self, username, result, confidence, image_path=""):
        with sqlite3.connect(DB_NAME) as conn:
            c = conn.cursor()
            date_str = datetime.datetime.now().strftime("%b %d, %Y %H:%M")
            c.execute('INSERT INTO scans (username, scan_date, result, confidence, image_path) VALUES (?,?,?,?,?)', 
                      (username, date_str, result, confidence, image_path))
            conn.commit()

    def get_stats(self):
        with sqlite3.connect(DB_NAME) as conn:
            c = conn.cursor()
            c.execute('SELECT COUNT(*) FROM scans')
            total = c.fetchone()[0]
            c.execute('SELECT result FROM scans ORDER BY id DESC LIMIT 1')
            recent = c.fetchone()
            recent_res = recent[0] if recent else "None"
            return total, recent_res

    def get_user_scans(self, username, limit=50):
        with sqlite3.connect(DB_NAME) as conn:
            return pd.read_sql_query(f"SELECT scan_date, result, confidence, image_path FROM scans WHERE username = '{username}' ORDER BY id DESC LIMIT {limit}", conn)

    def get_all_scans(self):
        with sqlite3.connect(DB_NAME) as conn:
            return pd.read_sql_query("SELECT * FROM scans ORDER BY id DESC", conn)

    def get_all_users(self):
        with sqlite3.connect(DB_NAME) as conn:
            return pd.read_sql_query("SELECT username, email, role, joined_date FROM users", conn)

auth_manager = AuthManager()

# --- HELPERS (AI & Utils) ---
@st.cache_resource
def load_app_model():
    if os.path.exists(MODEL_PATH): return load_model(MODEL_PATH)
    return None

def find_last_conv_layer(model):
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D): return layer.name
    return None

def save_uploaded_file(uploaded_file):
    os.makedirs("temp", exist_ok=True)
    path = os.path.join("temp", uploaded_file.name)
    with open(path, "wb") as f: f.write(uploaded_file.getbuffer())
    return path

def get_img_array(img_path, size):
    img = tf.keras.utils.load_img(img_path, target_size=size)
    array = tf.keras.utils.img_to_array(img)
    array = np.expand_dims(array, axis=0)
    return array

def make_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=None):
    grad_model = tf.keras.models.Model(
        model.input, [model.get_layer(last_conv_layer_name).output, model.output]
    )
    with tf.GradientTape() as tape:
        last_conv_layer_output, preds = grad_model(img_array)
        if isinstance(preds, list): preds = preds[0]
        if pred_index is None: pred_index = tf.argmax(preds[0])
        class_channel = preds[:, pred_index]

    grads = tape.gradient(class_channel, last_conv_layer_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    last_conv_layer_output = last_conv_layer_output[0]
    heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-10)
    return heatmap.numpy()

def overlay_heatmap(img_path, heatmap, alpha=0.4, colormap=cv2.COLORMAP_HOT):
    img = cv2.imread(img_path)
    heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, colormap)
    return cv2.addWeighted(heatmap, alpha, img, 1 - alpha, 0)

# --- VIEWS ---

def render_landing():
    col1, col2, col3, col4 = st.columns([0.5, 5, 1, 1])
    with col1:
        if os.path.exists(LOGO_PATH): st.image(LOGO_PATH, width=40)
        else: st.write("🧠")
    with col2: st.markdown("# XAI Diagnosis System")
    with col3: 
        if st.button("Login", use_container_width=True): 
            st.session_state['view_mode'] = 'login'
            st.rerun()
    with col4: 
        if st.button("Sign Up", use_container_width=True): 
            st.session_state['view_mode'] = 'register'
            st.rerun()
    
    st.markdown("---")
    st.info("👋 Welcome! This system uses Explainable AI to classify brain tumors from MRI scans.")
    
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("About")
        st.write("Leveraging CNNs and Grad-CAM to provide rapid, accurate, and explainable brain tumor analysis.")
        st.write("- **Multiclass:** Glioma, Meningioma, Pituitary")
        st.write("- **Visual XAI:** Heatmaps for transparency")
    with c2:
        st.image("https://placehold.co/600x400/222/fff?text=XAI+Demo", caption="System Demo", use_container_width=True)

def render_login():
    c1, c2, c3 = st.columns([1,1,1])
    with c2:
        st.markdown("<br><h2>Sign In</h2>", unsafe_allow_html=True)
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        
        if st.button("Login", use_container_width=True):
            user = auth_manager.login_user(username, password)
            if user:
                st.session_state['logged_in'] = True
                st.session_state['username'] = user[0]
                st.session_state['user_role'] = user[3]
                st.session_state['view_mode'] = 'app'
                st.rerun()
            else:
                st.error("Invalid credentials")
        
        st.markdown("---")
        if st.button("Don't have an account? Sign Up"):
            st.session_state['view_mode'] = 'register'
            st.rerun()
        if st.button("Back to Home"):
            st.session_state['view_mode'] = 'landing'
            st.rerun()

def render_register():
    c1, c2, c3 = st.columns([1,1,1])
    with c2:
        st.markdown("<br><h2>Create Account</h2>", unsafe_allow_html=True)
        new_user = st.text_input("Username")
        new_pass = st.text_input("Password", type="password")
        new_email = st.text_input("Email")
        
        if st.button("Sign Up", use_container_width=True):
            if auth_manager.create_user(new_user, new_pass, new_email):
                st.success("Account created! Please log in.")
                st.session_state['view_mode'] = 'login'
                st.rerun()
            else:
                st.error("Username taken.")
        
        st.markdown("---")
        if st.button("Already have an account? Login"):
            st.session_state['view_mode'] = 'login'
            st.rerun()

def render_user_dashboard():
    st.title(f"Dashboard | {st.session_state['username']}")
    
    # Stats
    total, recent = auth_manager.get_stats()
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Scans", total)
    c2.metric("Recent Detection", recent.capitalize() if recent != "notumor" else "No Tumor")
    c3.metric("System Status", "Online")
    
    # Upload Section (Improved)
    st.subheader("New Analysis")
    st.markdown('<div class="dashboard-card">', unsafe_allow_html=True)
    
    # Drag and Drop Instructions
    st.markdown("""
    <div style="text-align: center; border: 2px dashed #4b5563; padding: 20px; border-radius: 10px; background-color: #1f2937; margin-bottom: 20px;">
        <p style="font-size: 18px; color: #9ca3af; margin-bottom: 10px;">Drag and drop MRI image here</p>
        <p style="font-size: 14px; color: #6b7280;">Limit 200MB per file • JPG, JPEG, PNG</p>
    </div>
    """, unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader("", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
    
    if uploaded_file:
        # File Validation
        file_size_mb = uploaded_file.size / (1024 * 1024)
        if file_size_mb > MAX_FILE_SIZE_MB:
            st.error(f"File is too large ({file_size_mb:.2f}MB). Max size is {MAX_FILE_SIZE_MB}MB.")
        else:
            # Preview
            c1, c2 = st.columns([1, 3])
            with c1:
                st.image(uploaded_file, caption="Preview", use_container_width=True)
            with c2:
                st.success(f"File uploaded: {uploaded_file.name}")
                st.info("Ready for analysis. Click the button below to proceed.")
            
            # Analyze Button (Explicit Action)
            if st.button("🔍 Analyze Scan", type="primary", use_container_width=True):
                model = load_app_model()
                if model:
                    path = save_uploaded_file(uploaded_file)
                    last_layer = find_last_conv_layer(model)
                    
                    if path and last_layer:
                        with st.spinner("Running AI Model..."):
                            img_pred = get_img_array(path, size=IMAGE_SIZE) / 255.0
                            preds = model.predict(img_pred)
                            idx = np.argmax(preds[0])
                            result = CLASS_NAMES[idx]
                            conf = float(preds[0][idx] * 100)
                            
                            auth_manager.save_scan(st.session_state['username'], result, conf, path)
                            
                            # XAI
                            heatmap = make_gradcam_heatmap(get_img_array(path, size=IMAGE_SIZE), model, last_layer, idx)
                            overlay = overlay_heatmap(path, heatmap)
                            
                            # Store results in session state to persist display
                            st.session_state['last_result'] = {
                                'result': result,
                                'conf': conf,
                                'path': path,
                                'overlay': overlay
                            }
                            st.rerun()

    # Display Results if available
    if 'last_result' in st.session_state and st.session_state['last_result']:
        res = st.session_state['last_result']
        st.markdown("---")
        st.success(f"### Prediction: **{res['result'].capitalize()}** ({res['conf']:.2f}%)")
        
        xc1, xc2 = st.columns(2)
        with xc1: st.image(res['path'], caption="Original", use_container_width=True)
        with xc2: st.image(res['overlay'], caption="Grad-CAM Analysis", use_container_width=True)
        
        st.markdown("""
            <div class="explanation-box">
                <p style="margin:0; color:#f3f4f6;">🔥 <b>Red/Yellow Zones:</b> High importance areas.</p>
                <p style="margin:0; color:#9ca3af;">Verifies if the AI is looking at the correct tumor region.</p>
            </div>
        """, unsafe_allow_html=True)
        
        if st.button("Clear Result"):
            st.session_state['last_result'] = None
            st.rerun()

    st.markdown('</div>', unsafe_allow_html=True)
    
    # History
    st.subheader("Scan History")
    history = auth_manager.get_user_scans(st.session_state['username'])
    if not history.empty:
        st.dataframe(history, use_container_width=True, hide_index=True)
    else:
        st.info("No scans yet.")

def render_admin_dashboard():
    st.title("🛡️ Admin Dashboard")
    total, recent = auth_manager.get_stats()
    st.metric("Total Scans Processed", total)
    
    tab1, tab2 = st.tabs(["Users", "All Scans"])
    with tab1:
        st.dataframe(auth_manager.get_all_users(), use_container_width=True)
    with tab2:
        st.dataframe(auth_manager.get_all_scans(), use_container_width=True)

# --- MAIN LOGIC ---
if st.session_state['logged_in']:
    with st.sidebar:
        st.title("Menu")
        if st.session_state['user_role'] == 'admin':
            page = st.radio("Go to", ["Dashboard", "Admin Panel"])
        else:
            page = st.radio("Go to", ["Dashboard"])
            
        st.markdown("---")
        st.write(f"User: **{st.session_state['username']}**")
        if st.button("Logout"):
            st.session_state['logged_in'] = False
            st.session_state['view_mode'] = 'landing'
            st.session_state['last_result'] = None # Clear results on logout
            st.rerun()
            
    if page == "Dashboard": render_user_dashboard()
    elif page == "Admin Panel": render_admin_dashboard()

elif st.session_state['view_mode'] == 'login': render_login()
elif st.session_state['view_mode'] == 'register': render_register()
else: render_landing()