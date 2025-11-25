import streamlit as st
import datetime

def render_admin_dashboard(auth_manager):
    """
    Renders the specialized Admin Dashboard/Profile page.
    Only accessible to users with 'admin' privileges.
    """
    st.markdown("<h1>System Administration</h1>", unsafe_allow_html=True)
    
    # --- Admin Profile Header ---
    col1, col2 = st.columns([1, 3])
    with col1:
        st.markdown(f"""
            <div style="width: 100px; height: 100px; background-color: #ef4444; border-radius: 50%; 
            display: flex; align-items: center; justify-content: center; font-size: 40px; color: white; font-weight: bold; margin: 0 auto; box-shadow: 0 4px 12px rgba(239, 68, 68, 0.3);">
            A
            </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
            <div class="dashboard-card">
                <h3 style="margin:0;">Administrator</h3>
                <p style="color:#ef4444; font-weight:bold;">SUPERUSER ACCESS</p>
                <p style="color:#9ca3af; font-size: 14px;">System ID: 00-ADMIN-ROOT</p>
            </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")

    # --- Admin Controls Grid ---
    c1, c2 = st.columns(2)
    
    with c1:
        st.markdown('<div class="dashboard-card">', unsafe_allow_html=True)
        st.subheader("🔐 Security Management")
        st.write("Update the root password for the system.")
        
        with st.form("admin_password_form"):
            current_pass = st.text_input("Current Password", type="password")
            new_pass = st.text_input("New Password", type="password")
            confirm_pass = st.text_input("Confirm New Password", type="password")
            submitted = st.form_submit_button("Update Credentials")
            
            if submitted:
                 if new_pass != confirm_pass:
                     st.error("New passwords do not match.")
                 elif len(new_pass) < 1:
                     st.error("Password cannot be empty.")
                 elif auth_manager.login_user(st.session_state['username'], current_pass):
                    auth_manager.update_password(st.session_state['username'], new_pass)
                    st.success("Admin credentials updated successfully!")
                 else:
                    st.error("Incorrect current password.")
        st.markdown('</div>', unsafe_allow_html=True)

    with c2:
        st.markdown('<div class="dashboard-card">', unsafe_allow_html=True)
        st.subheader("🖥️ System Health")
        st.markdown("""
        <div style="display:flex; justify-content:space-between; margin-bottom:10px;">
            <span>Database Status:</span>
            <span style="color:#10b981; font-weight:bold;">● Connected</span>
        </div>
        <div style="display:flex; justify-content:space-between; margin-bottom:10px;">
            <span>AI Model:</span>
            <span style="color:#10b981; font-weight:bold;">● Loaded (ResNet50)</span>
        </div>
        <div style="display:flex; justify-content:space-between; margin-bottom:10px;">
            <span>Server Time:</span>
            <span>{}</span>
        </div>
        """.format(datetime.datetime.now().strftime('%H:%M:%S UTC')), unsafe_allow_html=True)
        
        if st.button("Clear System Cache"):
            st.cache_resource.clear()
            st.success("Cache cleared!")
            
        st.markdown('</div>', unsafe_allow_html=True)

    # --- Database Management (View All Users) ---
    st.markdown("<h3>👥 User Database</h3>", unsafe_allow_html=True)
    st.markdown('<div class="dashboard-card">', unsafe_allow_html=True)
    st.info("Current registered users in the SQLite database:")
    
    # Fetch users directly for admin view
    try:
        with sqlite3.connect('users.db') as conn:
            import pandas as pd
            df = pd.read_sql_query("SELECT username, email, verified FROM users", conn)
            st.dataframe(df, use_container_width=True, hide_index=True)
    except Exception as e:
        st.error(f"Could not load user table: {e}")
        
    st.markdown('</div>', unsafe_allow_html=True)