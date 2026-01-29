from flask import Flask, render_template, request, flash, redirect, url_for, session
import csv
import os
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import datetime

app = Flask(__name__, template_folder='.', static_folder='.', static_url_path='')
app.secret_key = 'super_secret_key_for_titans'

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
PATIENTS_FILE = os.path.join(BASE_DIR, 'patients.csv')
LOGIN_FILE = os.path.join(BASE_DIR, 'login.csv')
STAFF_FILE = os.path.join(BASE_DIR, 'staff.csv')

SHEET_ID = '1RPgyNE87osBwdDnoRiD3ugJPC6AIbUWdJvMDC0lE8DM'
SHEET_URL = f'https://docs.google.com/spreadsheets/d/{SHEET_ID}/export?format=csv'

def get_user_from_csv(email):
    if not os.path.exists(LOGIN_FILE):
        return None
    with open(LOGIN_FILE, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row['email'] == email:
                return row
    return None

def get_patient_history(query):
    if not os.path.exists(PATIENTS_FILE):
        return []
    history = []
    with open(PATIENTS_FILE, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row['id'] == query or row['phone'] == query:
                history.append(row)
    return history

def train_and_predict():
    data = None
    try:
        data = pd.read_csv(SHEET_URL)
        if not all(col in data.columns for col in ['id', 'visit_date']):
             data = None
    except:
        pass
        
    if data is None or data.empty:
        try:
            if os.path.exists(PATIENTS_FILE):
                data = pd.read_csv(PATIENTS_FILE)
            else:
                return None
        except:
            return None

    try:
        if 'visit_date' in data.columns:
            data.rename(columns={'visit_date': 'date'}, inplace=True)
            
        data['date'] = pd.to_datetime(data['date'], errors='coerce')
        data = data.dropna(subset=['date'])
        
        if data.empty:
            return None
            
        daily = data.groupby('date').size().reset_index(name='Count')
        daily.columns = ['Date', 'Count']
        
        if daily.empty:
            return None

        daily['Is_Weekend'] = daily['Date'].dt.weekday.map(lambda x: 1 if x >= 5 else 0)
        daily['Day_Ordinal'] = daily['Date'].map(lambda x: x.toordinal())
        
        X = daily[['Day_Ordinal', 'Is_Weekend']]
        y = daily['Count']
        
        reg = LinearRegression().fit(X, y)
        
        tmrw = datetime.datetime.now() + datetime.timedelta(days=1)
        tmrw_feat = [[tmrw.toordinal(), 1 if tmrw.weekday() >= 5 else 0]]
        
        pred = reg.predict(tmrw_feat)[0]
        return max(0, int(round(pred)))
    except:
        return None

@app.route('/', methods=['GET'])
def index():
    if 'user' in session:
        return redirect(url_for('dashboard'))
    return render_template('code.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'GET':
        return redirect(url_for('index'))

    email = request.form.get('email')
    password = request.form.get('password')
    
    if not email or not password:
        flash('Email and password are required.')
        return redirect(url_for('index'))
        
    user = get_user_from_csv(email)
    
    if user:
        if user['password'] == password:
            session['user'] = email
            flash(f'Welcome back, {email}!')
            return redirect(url_for('dashboard'))
        else:
            flash('Please input correct password.')
    else:
        flash('Incorrect details not allowed to login.')
    
    return redirect(url_for('index'))

@app.route('/logout')
def logout():
    session.pop('user', None)
    flash('You have been logged out.')
    return redirect(url_for('index'))

@app.route('/dashboard')
def dashboard():
    if 'user' not in session:
        return redirect(url_for('index'))
    return render_template('dashboard.html', user=session['user'])

@app.route('/search', methods=['GET', 'POST'])
def search():
    if 'user' not in session:
        return redirect(url_for('index'))
    
    if request.method == 'GET':
        return redirect(url_for('dashboard'))
        
    query = request.form.get('query')
    if not query:
        flash('Please enter a Patient ID or Phone Number.')
        return redirect(url_for('dashboard'))
    
    hist = get_patient_history(query)
    
    if hist:
        info = {'name': hist[0]['name'], 'id': hist[0]['id']}
        return render_template('dashboard.html', user=session['user'], visits=hist, patient_info=info)
    else:
        flash('Patient not found.')
        
    return redirect(url_for('dashboard'))

def get_all_staff():
    if not os.path.exists(STAFF_FILE):
        return []
    res = []
    with open(STAFF_FILE, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            res.append(row)
    return res

def calculate_staff_needs(n):
    return int(np.ceil(n / 5))

def assign_staff(n):
    all_s = get_all_staff()
    return all_s[:n] if all_s else []

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if 'user' not in session:
        return redirect(url_for('index'))
        
    if request.method == 'GET':
        return redirect(url_for('dashboard'))
        
    p = train_and_predict()
    
    if p is not None:
        needed = calculate_staff_needs(p)
        assigned = assign_staff(needed)
        
        flash(f"Predicted Patient Count: {p}")
        return render_template('dashboard.html', 
                             user=session['user'], 
                             prediction=p, 
                             required_staff=needed,
                             assigned_staff=assigned,
                             show_prediction=True)
    else:
        flash("Could not generate prediction. Check data source.")
        return redirect(url_for('dashboard'))

if __name__ == '__main__':
    app.run(debug=True)
