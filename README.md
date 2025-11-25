🧠 Explainable AI for Brain Tumor Classification
An explainable AI system for classifying brain tumors from MRI scans, providing interpretable diagnostics to support clinical decision-making.
📌 Overview
This project develops a deep learning-based system to classify brain tumors into four categories:
1.	Glioma
2.	Meningioma
3.	Pituitary Tumor
4.	No Tumor
Crucially, the system integrates Explainable AI (XAI) using Grad-CAM (Gradient-weighted Class Activation Mapping) to generate visual heatmaps. These heatmaps highlight the specific regions of the MRI scan that influenced the model's prediction, enhancing trust and transparency for medical professionals.
✨ Key Features
•	Multiclass Classification: Accurate identification of three tumor types and healthy scans.
•	Visual Explainability: Grad-CAM heatmaps show "hotspots" (Red/Yellow zones) indicating tumor location.
•	User-Friendly Dashboard: Web-based interface built with Streamlit for easy image upload and analysis.
•	Secure Access: User authentication system with role-based access (Admin vs. Standard User).
•	History & Analytics: Tracks scan history and provides a dashboard for system usage statistics.
•	PDF Reporting: Generates downloadable diagnostic reports with visual evidence.
🛠️ Tech Stack
•	Frontend: Streamlit (Python)
•	Deep Learning: TensorFlow / Keras (ResNet50)
•	Computer Vision: OpenCV
•	Database: SQLite
•	Visualization: Matplotlib, Plotly
•	Reporting: FPDF
🚀 Installation
1.	Clone the repository:
2.	git clone [https://github.com/YOUR_USERNAME/brain-tumor-xai.git](https://github.com/YOUR_USERNAME/brain-tumor-xai.git)
3.	cd brain-tumor-xai

4.	Create a virtual environment (recommended):
5.	python -m venv venv
6.	source venv/bin/activate  # On Windows: venv\Scripts\activate

7.	Install dependencies:
8.	pip install -r requirements.txt

(Note: If requirements.txt is missing, install manually: pip install streamlit tensorflow opencv-python pandas plotly fpdf)
9.	Download the Model:
Ensure brain_tumor_classifier.h5 is present in the root directory. If not, download it from the project release or train it using the provided notebooks.
▶️ Usage
1.	Run the application:
2.	streamlit run app.py

3.	Access the App:
Open your browser to http://localhost:8501.
4.	Login:
o	Admin: Username: admin | Password: admin123
o	User: Create a new account via the "Sign Up" button.
5.	Analyze:
o	Navigate to the Dashboard.
o	Upload an MRI scan (JPG/PNG).
o	View the prediction, confidence score, and XAI heatmap.
o	Download the PDF report.
📂 Project Structure
brain-tumor-xai/
├── app.py                  # Main application entry point & controller
├── auth.py                 # Authentication & Database management
├── dashboard.py            # User Dashboard interface & logic
├── admin_page.py           # Admin Dashboard interface
├── xai.py                  # Explainable AI (Grad-CAM) logic
├── brain_tumor_classifier.h5 # Trained Deep Learning Model
├── logo.png                # Project Logo
├── users.db                # SQLite Database (Auto-generated)
└── requirements.txt        # Python dependencies

📊 Model Performance
The system uses a fine-tuned ResNet50 architecture.
•	Accuracy: ~95%
•	Precision: High precision across all tumor classes.
•	Recall: Minimized false negatives for critical tumor detection.
🤝 Contributing
Contributions are welcome! Please fork the repository and submit a pull request.
📜 License
This project is licensed under the MIT License - see the LICENSE file for details.
📧 Contact
•	Developer: Otieno Eugene Clinton
•	Email: [Your Email Here]
•	Institution: Strathmore University


