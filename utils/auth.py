from functools import wraps
from flask import session, redirect, url_for, flash, request

def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'doctor_id' not in session:
            flash("Please sign in with your doctor credentials to access the DentAI diagnostic workspace.", "warning")
            return redirect(url_for('login', next=request.url))
        return f(*args, **kwargs)
    return decorated_function

def get_current_doctor():
    if 'doctor_id' in session:
        return {
            'id': session.get('doctor_id'),
            'name': session.get('doctor_name'),
            'email': session.get('doctor_email'),
            'clinic': session.get('doctor_clinic', 'Dental Clinic'),
            'license_no': session.get('doctor_license', 'DEN-LIC')
        }
    return None

def login_doctor(doctor_dict):
    session['doctor_id'] = doctor_dict['id']
    session['doctor_name'] = doctor_dict['name']
    session['doctor_email'] = doctor_dict['email']
    session['doctor_clinic'] = doctor_dict.get('clinic', 'Dental Clinic')
    session['doctor_license'] = doctor_dict.get('license_no', 'DEN-LIC')

def logout_doctor():
    session.pop('doctor_id', None)
    session.pop('doctor_name', None)
    session.pop('doctor_email', None)
    session.pop('doctor_clinic', None)
    session.pop('doctor_license', None)

