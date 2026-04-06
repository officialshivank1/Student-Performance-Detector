from flask import Flask, render_template, request, redirect, url_for, flash, send_file
from flask_sqlalchemy import SQLAlchemy
from sqlalchemy import func
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from werkzeug.security import generate_password_hash, check_password_hash
import pandas as pd
import numpy as np
import pickle
import os
import json
from fpdf import FPDF
from datetime import datetime
from functools import wraps
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.base import MIMEBase
from email import encoders

app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key-here'
basedir = os.path.abspath(os.path.dirname(__file__))
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///' + os.path.join(basedir, 'database', 'db.sqlite3')
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

# Email Configuration
app.config['MAIL_SERVER'] = 'smtp.gmail.com'
app.config['MAIL_PORT'] = 587
app.config['MAIL_USERNAME'] = 'officialshivank1@gmail.com'
app.config['MAIL_PASSWORD'] = 'Shivank@2006'

db = SQLAlchemy(app)
login_manager = LoginManager()
login_manager.login_view = 'login'
login_manager.init_app(app)

# Models
class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(150), nullable=False)
    email = db.Column(db.String(150), unique=True, nullable=False)
    password = db.Column(db.String(150), nullable=False)
    role = db.Column(db.String(20), default='student') # admin, teacher, student
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Smart Teacher Assignment (User to User relationship)
    teacher_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=True)
    assigned_students = db.relationship('User', backref=db.backref('assigned_teacher', remote_side=[id]), lazy='dynamic')

class StudentRecord(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    student_name = db.Column(db.String(100), nullable=False)
    attendance = db.Column(db.Float, nullable=False)
    internal_marks = db.Column(db.Float, nullable=False)
    assignment_score = db.Column(db.Float, nullable=False)
    study_hours = db.Column(db.Float, nullable=False)
    participation = db.Column(db.Float, nullable=False)
    participation_remarks = db.Column(db.Text, nullable=True)
    prediction = db.Column(db.String(50), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    teacher_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    student_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=True)

    # Relationships
    teacher = db.relationship('User', foreign_keys=[teacher_id], backref='managed_records')
    student = db.relationship('User', foreign_keys=[student_id], backref='personal_records')

@login_manager.user_loader
def load_user(user_id):
    return db.session.get(User, int(user_id))

# Access Control Decorators
def admin_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if not current_user.is_authenticated or current_user.role != 'admin':
            flash('Admin access required.', 'danger')
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

def teacher_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if not current_user.is_authenticated or current_user.role not in ['admin', 'teacher']:
            flash('Teacher access required.', 'danger')
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

# Load ML Model
model = None
try:
    model_path = os.path.join(basedir, 'models', 'model.pkl')
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
except FileNotFoundError:
    print(f"Model file not found at {model_path}. Please run train_model.py first.")

def get_ai_recommendations(record):
    suggestions = []
    if record.prediction == 'Poor':
        suggestions.append("Your performance is currently at risk. Immediate action is needed.")
    elif record.prediction == 'Average':
        suggestions.append("Solid foundation but room for significant improvement.")
    elif record.prediction == 'Good':
        suggestions.append("Performing well. Fine-tune weak areas for excellence.")
    else:
        suggestions.append("Outstanding performance! Maintain consistency.")

    if record.attendance < 75:
        suggestions.append(f"CRITICAL: Attendance {record.attendance}% is low.")
    if record.study_hours < 5:
        suggestions.append(f"Increase study time (current: {record.study_hours} hrs/week).")
    
    # Participation Intelligence
    if record.participation <= 3:
        suggestions.append("CRITICAL: Classroom participation is low. Try to engage more in discussions.")
    elif record.participation <= 6:
        suggestions.append("Participation is average. Active contribution can boost your performance.")
    else:
        suggestions.append("Great job! Your high participation level is helping your growth.")
        
    return suggestions

# --- Auth Routes ---
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        name = request.form.get('name')
        email = request.form.get('email')
        password = request.form.get('password')
        role = request.form.get('role', 'student')
        
        user = User.query.filter_by(email=email).first()
        if user:
            flash('Email already registered', 'danger')
            return redirect(url_for('signup'))
        
        new_user = User(name=name, email=email, password=generate_password_hash(password, method='scrypt'), role=role)
        
        # Smart Teacher Assignment for Students
        if role == 'student':
            teachers = User.query.filter_by(role='teacher').all()
            if teachers:
                # Find teacher with least assigned students
                # Using a list comprehension to get counts, then min
                teacher_counts = []
                for t in teachers:
                    count = User.query.filter_by(teacher_id=t.id, role='student').count()
                    teacher_counts.append((t, count))
                
                # Sort by count and pick the first
                selected_teacher, _ = min(teacher_counts, key=lambda x: x[1])
                new_user.teacher_id = selected_teacher.id
        
        db.session.add(new_user)
        db.session.commit()
        flash('Account created successfully!', 'success')
        return redirect(url_for('login'))
    return render_template('signup.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')
        user = User.query.filter_by(email=email).first()
        
        if user and check_password_hash(user.password, password):
            login_user(user)
            if user.role == 'admin':
                return redirect(url_for('admin_dashboard'))
            elif user.role == 'teacher':
                return redirect(url_for('teacher_dashboard'))
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid email or password', 'danger')
    return render_template('login.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('index'))

# --- Teacher Routes ---
@app.route('/teacher/dashboard')
@login_required
@teacher_required
def teacher_dashboard():
    # Search and Filter
    search_query = request.args.get('search', '')
    filter_val = request.args.get('filter', '')
    
    query = StudentRecord.query.filter_by(teacher_id=current_user.id)
    
    if search_query:
        query = query.filter(StudentRecord.student_name.ilike(f"%{search_query}%"))
    
    if filter_val == 'top':
        query = query.filter(StudentRecord.prediction == 'Excellent')
    elif filter_val == 'weak':
        query = query.filter(StudentRecord.prediction == 'Poor')
    
    students = query.order_by(StudentRecord.created_at.desc()).all()
    
    # Analytics
    stats = db.session.query(
        func.avg(StudentRecord.internal_marks),
        func.avg(StudentRecord.attendance),
        func.count(StudentRecord.id)
    ).filter(StudentRecord.teacher_id == current_user.id).first()
    
    avg_marks = round(stats[0] or 0, 2)
    avg_attendance = round(stats[1] or 0, 2)
    total_assessments = stats[2]
    
    top_performers_count = StudentRecord.query.filter_by(teacher_id=current_user.id, prediction='Excellent').count()
    weak_students_count = StudentRecord.query.filter_by(teacher_id=current_user.id, prediction='Poor').count()
    
    # Rankings
    rankings = StudentRecord.query.filter_by(teacher_id=current_user.id).order_by(StudentRecord.internal_marks.desc()).all()
    
    # Distribution Chart Data
    dist_data = db.session.query(StudentRecord.prediction, func.count(StudentRecord.id))\
        .filter(StudentRecord.teacher_id == current_user.id)\
        .group_by(StudentRecord.prediction).all()
    labels = [d[0] for d in dist_data]
    counts = [d[1] for d in dist_data]
    
    # Teacher Stats
    teacher_info = {
        "name": current_user.name,
        "email": current_user.email,
        "joined": current_user.created_at.strftime('%B %Y'),
        "total_assessments": total_assessments
    }
    
    assigned_students_list = User.query.filter_by(teacher_id=current_user.id, role='student').all()

    return render_template('teacher_dashboard.html', 
                           students=students, 
                           avg_marks=avg_marks, 
                           avg_attendance=avg_attendance,
                           top_performers=top_performers_count,
                           weak_students=weak_students_count,
                           rankings=rankings,
                           labels=labels,
                           counts=counts,
                           teacher=teacher_info,
                           search=search_query,
                           filter=filter_val,
                           assigned_students_list=assigned_students_list)

@app.route('/teacher/predict', methods=['POST'])
@login_required
@teacher_required
def teacher_predict():
    student_name = request.form.get('name')
    attendance = float(request.form.get('attendance'))
    internal_marks = float(request.form.get('internal_marks'))
    assignment_score = float(request.form.get('assignment_score'))
    study_hours = float(request.form.get('study_hours'))
    participation = float(request.form.get('participation'))
    participation_remarks = request.form.get('participation_remarks', '')
    
    features = np.array([[attendance, internal_marks, assignment_score, study_hours, participation]])
    prediction = model.predict(features)[0]
    
    new_record = StudentRecord(
        student_name=student_name, attendance=attendance, internal_marks=internal_marks,
        assignment_score=assignment_score, study_hours=study_hours,
        participation=participation, participation_remarks=participation_remarks,
        prediction=prediction, teacher_id=current_user.id
    )
    db.session.add(new_record)
    db.session.commit()
    flash('Performance predicted and saved!', 'success')
    return redirect(url_for('teacher_dashboard'))

@app.route('/teacher/student_progress/<student_name>')
@login_required
@teacher_required
def student_progress(student_name):
    records = StudentRecord.query.filter_by(teacher_id=current_user.id, student_name=student_name).order_by(StudentRecord.created_at.asc()).all()
    
    if not records:
        flash('No records found for this student.', 'warning')
        return redirect(url_for('teacher_dashboard'))
    
    dates = [r.created_at.strftime('%Y-%m-%d') for r in records]
    marks = [r.internal_marks for r in records]
    attendance = [r.attendance for r in records]
    participation = [r.participation for r in records]
    
    return render_template('student_progress.html', student_name=student_name, dates=dates, marks=marks, attendance=attendance, participation=participation)

# --- Admin Routes ---
@app.route('/admin')
@login_required
@admin_required
def admin_dashboard():
    total_users = User.query.count()
    total_teachers = User.query.filter_by(role='teacher').count()
    total_students = User.query.filter_by(role='student').count()
    total_records = StudentRecord.query.count()
    weak_students = StudentRecord.query.filter_by(prediction='Poor').count()
    
    # Teacher Workload
    teachers = User.query.filter_by(role='teacher').all()
    teacher_stats = []
    for t in teachers:
        count = User.query.filter_by(teacher_id=t.id, role='student').count()
        teacher_stats.append({"name": t.name, "count": count})

    # ML Metadata
    model_info = {"best_model": "Unknown", "all_performance": {"Unknown": {"accuracy": 0}}}
    try:
        metadata_path = os.path.join(basedir, 'models', 'model_metadata.json')
        with open(metadata_path, 'r') as f:
            model_info = json.load(f)
    except: pass

    # Distribution Chart
    dist_data = db.session.query(StudentRecord.prediction, db.func.count(StudentRecord.id)).group_by(StudentRecord.prediction).all()
    labels = [d[0] for d in dist_data]; counts = [d[1] for d in dist_data]

    return render_template('admin_dashboard.html', total_users=total_users, total_teachers=total_teachers, 
                           total_students=total_students, total_records=total_records, weak_students=weak_students, 
                           model_info=model_info, labels=labels, counts=counts, teacher_stats=teacher_stats)

@app.route('/admin/users')
@login_required
@admin_required
def admin_users():
    role_filter = request.args.get('role', '')
    query = User.query
    if role_filter:
        query = query.filter_by(role=role_filter)
    users = query.all()
    teachers = User.query.filter_by(role='teacher').all()
    return render_template('admin_users.html', users=users, teachers=teachers)

@app.route('/admin/assign_teacher', methods=['POST'])
@login_required
@admin_required
def admin_assign_teacher():
    student_id = request.form.get('student_id')
    teacher_id = request.form.get('teacher_id')
    
    student = User.query.get_or_404(student_id)
    teacher = User.query.get_or_404(teacher_id)
    
    student.teacher_id = teacher.id
    db.session.commit()
    
    flash(f'Student {student.name} reassigned to {teacher.name}.', 'success')
    return redirect(url_for('admin_students'))

@app.route('/admin/teachers')
@login_required
@admin_required
def admin_teachers():
    teachers = User.query.filter_by(role='teacher').all()
    teacher_stats = []
    for t in teachers:
        # Count assigned students (Users) and managed records (StudentRecord)
        student_count = User.query.filter_by(teacher_id=t.id, role='student').count()
        record_count = StudentRecord.query.filter_by(teacher_id=t.id).count()
        teacher_stats.append({
            'id': t.id,
            'name': t.name, 
            'email': t.email, 
            'student_count': student_count,
            'record_count': record_count
        })
    return render_template('admin_teachers.html', teachers=teacher_stats)

@app.route('/admin/students')
@login_required
@admin_required
def admin_students():
    view = request.args.get('view', 'table')
    search = request.args.get('search', '')
    
    query = StudentRecord.query
    if search:
        query = query.filter(StudentRecord.student_name.ilike(f"%{search}%"))
    
    students = query.order_by(StudentRecord.created_at.desc()).all()
    
    # For Managing Student Users (Manual Assignment)
    student_users = User.query.filter_by(role='student').all()
    teachers = User.query.filter_by(role='teacher').all()
    
    if view == 'grouped':
        for t in teachers:
            t.filtered_students = [s for s in students if s.teacher_id == t.id]
            
    return render_template('admin_students.html', 
                           students=students, 
                           student_users=student_users,
                           teachers=teachers,
                           view=view, 
                           search=search)

# --- Shared Student Result / PDF Routes ---
@app.route('/dashboard')
@login_required
def dashboard():
    # Fetch student records
    students = StudentRecord.query.filter(
        (StudentRecord.student_id == current_user.id) | 
        (StudentRecord.student_name == current_user.name)
    ).order_by(StudentRecord.created_at.desc()).all()
    
    # Analytics for student dashboard
    stats = db.session.query(
        func.avg(StudentRecord.internal_marks),
        func.avg(StudentRecord.attendance)
    ).filter((StudentRecord.student_id == current_user.id) | (StudentRecord.student_name == current_user.name)).first()
    
    avg_marks = round(stats[0] or 0, 2)
    avg_attendance = round(stats[1] or 0, 2)
    
    latest_record = students[0] if students else None
    recommendations = get_ai_recommendations(latest_record) if latest_record else []
    
    # Prepare trend data
    progress_records = sorted(students, key=lambda x: x.created_at)
    progress_labels = [r.created_at.strftime('%b %d') for r in progress_records]
    progress_data = [r.internal_marks for r in progress_records]
    progress_participation = [round(r.participation * 10, 2) for r in progress_records]
    
    # Get latest teacher-given participation (official score)
    teacher_record = StudentRecord.query.filter(
        (StudentRecord.student_name == current_user.name) | (StudentRecord.student_id == current_user.id),
        StudentRecord.student_id == None
    ).order_by(StudentRecord.created_at.desc()).first()
    
    official_participation = teacher_record.participation if teacher_record else 5.0
    official_remarks = teacher_record.participation_remarks if teacher_record else ""
    
    return render_template('dashboard.html', 
                           students=students, 
                           total_assessments=len(students),
                           avg_marks=avg_marks,
                           avg_attendance=avg_attendance,
                           latest_record=latest_record,
                           recommendations=recommendations,
                           progress_labels=progress_labels,
                           progress_data=progress_data,
                           progress_participation=progress_participation,
                           official_participation=official_participation,
                           official_remarks=official_remarks)

@app.route('/predict', methods=['POST'])
@login_required
def predict():
    if current_user.role != 'student':
        flash('Only students can use this self-assessment tool.', 'warning')
        return redirect(url_for('index'))
        
    attendance = float(request.form.get('attendance'))
    internal_marks = float(request.form.get('internal_marks'))
    assignment_score = float(request.form.get('assignment_score'))
    study_hours = float(request.form.get('study_hours'))
    
    # Only teacher can edit participation - fetch official score
    teacher_record = StudentRecord.query.filter(
        (StudentRecord.student_name == current_user.name) | (StudentRecord.student_id == current_user.id),
        StudentRecord.student_id == None
    ).order_by(StudentRecord.created_at.desc()).first()
    participation = teacher_record.participation if teacher_record else 5.0
    
    # Use ML model
    features = np.array([[attendance, internal_marks, assignment_score, study_hours, participation]])
    prediction = model.predict(features)[0]
    
    # Auto-link to their assigned teacher
    teacher_id = current_user.teacher_id
    if not teacher_id:
        # Fallback to first available teacher if none assigned
        first_teacher = User.query.filter_by(role='teacher').first()
        teacher_id = first_teacher.id if first_teacher else 1
    
    new_record = StudentRecord(
        student_name=current_user.name, 
        attendance=attendance, 
        internal_marks=internal_marks,
        assignment_score=assignment_score, 
        study_hours=study_hours,
        participation=participation, 
        prediction=prediction,
        teacher_id=teacher_id,
        student_id=current_user.id
    )
    
    db.session.add(new_record)
    db.session.commit()
    flash('Self-assessment complete! Prediction saved.', 'success')
    return redirect(url_for('dashboard'))

@app.route('/result/<int:record_id>')
@login_required
def result(record_id):
    record = StudentRecord.query.get_or_404(record_id)
    # Check permission: admin or the teacher of this record or the student themselves
    if current_user.role != 'admin' and record.teacher_id != current_user.id and record.student_name != current_user.name:
        flash('Access Denied', 'danger'); return redirect(url_for('index'))
    recommendations = get_ai_recommendations(record)
    return render_template('result.html', record=record, recommendations=recommendations)

@app.route('/download_report/<int:record_id>')
@login_required
def download_report(record_id):
    record = StudentRecord.query.get_or_404(record_id)
    recommendations = get_ai_recommendations(record)
    pdf = FPDF(); pdf.add_page(); pdf.set_font("Arial", 'B', 16)
    pdf.cell(0, 10, txt=f"Performance Report: {record.student_name}", ln=True, align='C')
    pdf.set_font("Arial", size=12); pdf.ln(10)
    pdf.cell(0, 10, txt=f"Attendance: {record.attendance}%", ln=True)
    pdf.cell(0, 10, txt=f"Marks: {record.internal_marks}", ln=True)
    pdf.cell(0, 10, txt=f"Participation: {record.participation}/10", ln=True)
    if record.participation_remarks:
        pdf.multi_cell(0, 10, txt=f"Teacher Remarks: {record.participation_remarks}")
    pdf.cell(0, 10, txt=f"Prediction: {record.prediction}", ln=True)
    pdf.ln(5); pdf.cell(0, 10, txt="Recommendations:", ln=True)
    for rec in recommendations: pdf.multi_cell(0, 8, txt=f"- {rec}")
    path = f"static/images/report_{record_id}.pdf"; pdf.output(path)
    return send_file(path, as_attachment=True)

@app.route('/admin/student/delete/<int:record_id>', methods=['POST'])
@login_required
@admin_required
def delete_student(record_id):
    student = StudentRecord.query.get_or_404(record_id)
    db.session.delete(student)
    db.session.commit()
    flash('Student record deleted.', 'success')
    return redirect(url_for('admin_students'))

@app.route('/admin/student/edit/<int:record_id>', methods=['GET', 'POST'])
@login_required
@admin_required
def edit_student(record_id):
    student = StudentRecord.query.get_or_404(record_id)
    teachers = User.query.filter_by(role='teacher').all()
    if request.method == 'POST':
        student.student_name = request.form.get('name')
        student.attendance = float(request.form.get('attendance'))
        student.internal_marks = float(request.form.get('internal_marks'))
        student.assignment_score = float(request.form.get('assignment_score'))
        student.study_hours = float(request.form.get('study_hours'))
        student.participation = float(request.form.get('participation'))
        student.participation_remarks = request.form.get('participation_remarks', '')
        student.teacher_id = int(request.form.get('teacher_id'))
        
        features = np.array([[student.attendance, student.internal_marks, student.assignment_score, student.study_hours, student.participation]])
        student.prediction = model.predict(features)[0]
        db.session.commit()
        flash('Student record updated.', 'success')
        return redirect(url_for('admin_students'))
    return render_template('admin_edit_student.html', student=student, teachers=teachers)

@app.route('/admin/analytics')
@login_required
@admin_required
def admin_analytics():
    metrics = db.session.query(
        StudentRecord.prediction, 
        db.func.avg(StudentRecord.internal_marks),
        db.func.avg(StudentRecord.attendance)
    ).group_by(StudentRecord.prediction).all()
    labels = [m[0] for m in metrics]
    avg_marks = [round(m[1], 2) for m in metrics]
    avg_attendance = [round(m[2], 2) for m in metrics]
    return render_template('admin_analytics.html', labels=labels, avg_marks=avg_marks, avg_attendance=avg_attendance)

@app.route('/admin/backup')
@login_required
@admin_required
def admin_backup():
    db_path = os.path.join(basedir, 'database', 'db.sqlite3')
    if os.path.exists(db_path):
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        return send_file(db_path, as_attachment=True, download_name=f"backup_{timestamp}.sqlite3")
    flash('DB not found', 'danger'); return redirect(url_for('admin_dashboard'))

@app.route('/send_email/<int:record_id>')
@login_required
def send_email_report(record_id):
    record = StudentRecord.query.get_or_404(record_id)
    # Basic logic for tool response - SMTP would need real creds
    flash(f'Report email feature is ready! (Email would be sent to {record.teacher.email if record.teacher else "student"})', 'info')
    return redirect(request.referrer or url_for('dashboard'))

# ... (rest of imports and definitions)

def init_db():
    with app.app_context():
        db.create_all()
        
        # Default Admin
        if not User.query.filter_by(role='admin').first():
            admin = User(name='System Admin', email='admin@example.com', password=generate_password_hash('admin123', method='scrypt'), role='admin')
            db.session.add(admin)
        
        # Default Teachers
        default_teachers = [
            {"name": "Rahul Sharma", "email": "rahul@school.com", "pass": "rahul123"},
            {"name": "Priya Verma", "email": "priya@school.com", "pass": "priya123"},
            {"name": "Amit Singh", "email": "amit@school.com", "pass": "amit123"},
            {"name": "Neha Gupta", "email": "neha@school.com", "pass": "neha123"},
            {"name": "Suresh Kumar", "email": "suresh@school.com", "pass": "suresh123"}
        ]
        
        for t in default_teachers:
            if not User.query.filter_by(email=t['email']).first():
                teacher = User(
                    name=t['name'], 
                    email=t['email'], 
                    password=generate_password_hash(t['pass'], method='scrypt'), 
                    role='teacher'
                )
                db.session.add(teacher)
        
        db.session.commit()
        print("Database initialized.")

# Call the initialization on start
init_db()

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0')
