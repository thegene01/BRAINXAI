import sqlite3
import hashlib
import pandas as pd
import datetime
import streamlit as st 

DB_NAME = 'users.db'

class AuthManager:
    def __init__(self):
        self.init_db()

    def init_db(self):
        """Initialize the database with users, scans, and logs tables."""
        with sqlite3.connect(DB_NAME) as conn:
            c = conn.cursor()
            # Users Table
            c.execute('''CREATE TABLE IF NOT EXISTS users
                         (username TEXT PRIMARY KEY, 
                          password TEXT, 
                          email TEXT, 
                          role TEXT, 
                          joined_date TEXT)''')
            
            # Scans Table
            c.execute('''CREATE TABLE IF NOT EXISTS scans
                         (id INTEGER PRIMARY KEY AUTOINCREMENT, 
                          username TEXT, 
                          scan_date TEXT, 
                          result TEXT, 
                          confidence REAL,
                          image_path TEXT)''')
            
            # --- SCHEMA MIGRATION FIX ---
            # Check if 'image_path' column exists in 'scans' table
            c.execute("PRAGMA table_info(scans)")
            columns = [info[1] for info in c.fetchall()]
            if 'image_path' not in columns:
                try:
                    c.execute("ALTER TABLE scans ADD COLUMN image_path TEXT")
                    print("Migrated 'scans' table: Added 'image_path' column.")
                except sqlite3.OperationalError as e:
                    print(f"Migration warning: {e}")

            # Logs Table (CORRECTED SCHEMA)
            try:
                c.execute("SELECT event FROM logs LIMIT 1")
            except sqlite3.OperationalError:
                c.execute("DROP TABLE IF EXISTS logs")
            
            c.execute('''CREATE TABLE IF NOT EXISTS logs
                         (id INTEGER PRIMARY KEY AUTOINCREMENT,
                          timestamp TEXT,
                          event TEXT,
                          user TEXT)''')

            # Create Default Admin
            c.execute('SELECT * FROM users WHERE username = ?', ('admin',))
            if not c.fetchone():
                self.create_user('admin', 'admin123', 'admin@system.com', role='admin')
                self.log_event("System Initialized", "System")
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
                self.log_event(f"New user registered: {username}", "System")
                return True
            except sqlite3.IntegrityError:
                return False

    def login_user(self, username, password):
        with sqlite3.connect(DB_NAME) as conn:
            c = conn.cursor()
            c.execute('SELECT * FROM users WHERE username =? AND password =?', 
                      (username, self.hash_password(password)))
            return c.fetchall() 

    def save_scan(self, username, result, confidence, image_path=""):
        with sqlite3.connect(DB_NAME) as conn:
            c = conn.cursor()
            date_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            c.execute('INSERT INTO scans (username, scan_date, result, confidence, image_path) VALUES (?,?,?,?,?)', 
                      (username, date_str, result, confidence, image_path))
            conn.commit()
            self.log_event(f"Scan processed: {result}", username)

    def log_event(self, event, user):
        with sqlite3.connect(DB_NAME) as conn:
            c = conn.cursor()
            timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            c.execute('INSERT INTO logs (timestamp, event, user) VALUES (?,?,?)', (timestamp, event, user))
            conn.commit()
            
    def get_dashboard_stats(self):
        with sqlite3.connect(DB_NAME) as conn:
            c = conn.cursor()
            c.execute('SELECT COUNT(*) FROM scans')
            result = c.fetchone()
            total_scans = result[0] if result else 0
            
            c.execute('SELECT result FROM scans ORDER BY id DESC LIMIT 1')
            recent = c.fetchone()
            recent_detection = recent[0] if recent else "None"
            return total_scans, recent_detection

    def get_recent_scans(self, limit=10):
        with sqlite3.connect(DB_NAME) as conn:
            # Use st.session_state.username safely
            current_user = st.session_state.get('username', '')
            if not current_user: return pd.DataFrame()
            
            # Fixed query to match schema
            return pd.read_sql_query(f"SELECT id, scan_date, result, confidence, image_path FROM scans WHERE username = '{current_user}' ORDER BY id DESC LIMIT {limit}", conn)

    def get_all_scans(self):
        with sqlite3.connect(DB_NAME) as conn:
            return pd.read_sql_query("SELECT id, username, scan_date, result, confidence FROM scans ORDER BY id DESC", conn)

    def get_all_users(self):
        with sqlite3.connect(DB_NAME) as conn:
            return pd.read_sql_query("SELECT username, email, role, joined_date FROM users", conn)

    def get_all_logs(self):
        with sqlite3.connect(DB_NAME) as conn:
            return pd.read_sql_query("SELECT timestamp, event, user FROM logs ORDER BY id DESC", conn)