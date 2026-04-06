# Student Performance Detector 🎓

A full-stack web application that predicts student academic performance using Machine Learning (Random Forest).

## 🚀 Features
- **User Authentication**: Secure Login and Signup system.
- **Interactive Dashboard**: View summary statistics and recent predictions.
- **ML Prediction**: Predict performance (Excellent, Good, Average, Poor) based on attendance, marks, study hours, etc.
- **Visual Insights**: Radar charts for student metric analysis using Chart.js.
- **Downloadable Reports**: Generate detailed student performance reports in PDF format.

## 🛠 Tech Stack
- **Backend**: Flask (Python)
- **Frontend**: HTML5, CSS3 (Bootstrap 5), JavaScript
- **Database**: SQLite (SQLAlchemy)
- **Machine Learning**: Scikit-learn (Random Forest)
- **Charts**: Chart.js
- **PDF Generation**: FPDF

## 📦 Installation & Setup

1. **Clone the project**
   ```bash
   cd student-performance-detector
   ```

2. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Train the ML Model** (Run once)
   ```bash
   python train_model.py
   ```

4. **Run the Application**
   ```bash
   python app.py
   ```

5. **Access the App**
   Open `http://127.0.0.1:5000` in your browser.

## 📊 Dataset Columns
- `Attendance`: Percentage of classes attended.
- `Internal_Marks`: Average marks in internal assessments.
- `Assignment_Score`: Score in class assignments.
- `Study_Hours`: Total study hours per week.
- `Participation`: Classroom participation score (1-10).

## 📝 License
This project is open-source and free to use.
