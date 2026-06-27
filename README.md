# 🌱 AgroSmart – Crop Recommendation System

An interactive **Streamlit** web application that recommends the most suitable crop based on soil nutrients and weather conditions using Machine Learning. The application features a modern UI, real-time predictions, soil analysis, fertilizer recommendations, and interactive visualizations to support smart farming decisions.

---

## 🚀 Features

🎯 Predict the most suitable crop using 7 input parameters
🌱 Smart fertilizer recommendations based on soil nutrient levels
🧪 Soil health and pH analysis
📊 Interactive dashboard with Plotly visualizations
📈 Crop prediction probability graph
🎨 Modern responsive UI with custom background design
⚡ Fast real-time predictions using a trained ML model

---

## 🧠 Machine Learning Models

The project evaluates multiple Machine Learning algorithms:

* 🌳 Decision Tree
* 🌲 Random Forest (Best Performing Model)
* ⚡ XGBoost 

**Input Features:**

* Nitrogen (N)
* Phosphorus (P)
* Potassium (K)
* Temperature
* Humidity
* pH Value
* Rainfall

**Output:**

🌾 Recommended Crop

---

## 🛠️ Tech Stack

* Python 🐍
* Streamlit 🎈
* Pandas
* NumPy
* Scikit-learn
* XGBoost
* Plotly 📊
* Matplotlib
* Seaborn
* Joblib

---

## 📂 Project Structure

```text
📁 AgroSmart
│
├── app.py                    # Streamlit application
├── AgroSmart.ipynb           # Model training notebook
├── crop_model.joblib         # Trained ML model
├── label_encoder.joblib      # Label encoder
├── requirements.txt          # Project dependencies
├── README.md                 # Project documentation
```

---

## ▶️ How to Run the Project

Clone the repository:

```bash
git clone https://github.com/your-username/AgroSmart.git
```

Navigate to the project folder:

```bash
cd AgroSmart
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

---

## 📊 Usage

Enter soil and weather parameters

Click **"Predict Crop"**

View:

* 🌾 Recommended Crop
* 🌱 Fertilizer Recommendation
* 🧪 Soil Health Analysis
* 📈 Prediction Probability Graph
* 📊 Interactive Dashboard

---

## 🎯 Key Highlights

* End-to-End Machine Learning Project
* Interactive Streamlit Web Application
* Real-time Crop Prediction
* Smart Fertilizer Suggestions
* Beautiful & Responsive User Interface
* Interactive Data Visualization
* Beginner-Friendly ML Deployment Project

---

## ⚠️ Note

This application predicts crop recommendations based on the provided soil and weather conditions. Fertilizer suggestions are generated using predefined nutrient threshold rules and are intended for educational purposes.

---

## 🌐 Future Improvements

🌦️ Live Weather API Integration

📱 Mobile-Friendly Interface

📈 Crop Yield Prediction

🦠 Plant Disease Detection

☁️ Deployment on Streamlit Cloud

📄 Export Prediction Report

---

## 🙌 Acknowledgment

* Crop Recommendation Dataset
* Scikit-learn
* Streamlit
* Plotly
* XGBoost Documentation

---

## 📧 Contact

If you have any questions, suggestions, or feedback, feel free to connect with me.

**⭐ If you found this project helpful, don't forget to Star the repository!**
