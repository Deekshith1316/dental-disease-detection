import sqlite3
import json
import os
import hashlib
from datetime import datetime
import numpy as np
from config import Config

def get_db_connection():
    conn = sqlite3.connect(Config.DATABASE_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def hash_password(password: str) -> str:
    return hashlib.sha256(password.encode('utf-8')).hexdigest()

def init_db():
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Doctors table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS doctors (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            clinic TEXT,
            license_no TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    # Patients table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS patients (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id TEXT UNIQUE NOT NULL,
            age INTEGER,
            gender TEXT,
            symptoms TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    # Analyses table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS analyses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id TEXT,
            image_type TEXT NOT NULL, -- 'xray' or 'intraoral'
            modality_subtype TEXT,   -- 'panoramic', 'periapical', 'bitewing', 'intraoral_photo'
            original_filename TEXT NOT NULL,
            stored_filename TEXT NOT NULL,
            annotated_filename TEXT,
            report_filename TEXT,
            findings_json TEXT NOT NULL,
            structures_json TEXT,
            quality_metrics_json TEXT,
            summary_stats_json TEXT,
            doctor_notes TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (patient_id) REFERENCES patients(patient_id)
        )
    ''')
    
    # Seed default demo doctor if not present
    cursor.execute("SELECT id FROM doctors WHERE email = ?", (Config.DEFAULT_DOCTOR['email'],))
    if not cursor.fetchone():
        cursor.execute('''
            INSERT INTO doctors (name, email, password_hash, clinic, license_no)
            VALUES (?, ?, ?, ?, ?)
        ''', (
            Config.DEFAULT_DOCTOR['name'],
            Config.DEFAULT_DOCTOR['email'],
            hash_password(Config.DEFAULT_DOCTOR['password']),
            Config.DEFAULT_DOCTOR['clinic'],
            Config.DEFAULT_DOCTOR['license_no']
        ))
    
    conn.commit()
    conn.close()

def authenticate_doctor(email, password):
    conn = get_db_connection()
    cursor = conn.cursor()
    pwd_hash = hash_password(password)
    cursor.execute("SELECT * FROM doctors WHERE email = ? AND password_hash = ?", (email, pwd_hash))
    user = cursor.fetchone()
    conn.close()
    return dict(user) if user else None

def get_or_create_patient(patient_id, age=None, gender=None, symptoms=None):
    if not patient_id:
        patient_id = f"PT-{datetime.now().strftime('%Y%m%d%H%M%S')}"
    
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM patients WHERE patient_id = ?", (patient_id,))
    patient = cursor.fetchone()
    
    if not patient:
        cursor.execute('''
            INSERT INTO patients (patient_id, age, gender, symptoms)
            VALUES (?, ?, ?, ?)
        ''', (patient_id, age, gender, symptoms))
        conn.commit()
        cursor.execute("SELECT * FROM patients WHERE patient_id = ?", (patient_id,))
        patient = cursor.fetchone()
    elif age or gender or symptoms:
        cursor.execute('''
            UPDATE patients SET 
                age = COALESCE(?, age),
                gender = COALESCE(?, gender),
                symptoms = COALESCE(?, symptoms)
            WHERE patient_id = ?
        ''', (age, gender, symptoms, patient_id))
        conn.commit()
        cursor.execute("SELECT * FROM patients WHERE patient_id = ?", (patient_id,))
        patient = cursor.fetchone()
        
    res = dict(patient) if patient else None
    conn.close()
    return res

def clean_for_json(obj):
    if isinstance(obj, np.ndarray):
        return None
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return float(obj)
    if isinstance(obj, dict):
        return {k: clean_for_json(v) for k, v in obj.items() if k != 'overlay_rgba'}
    if isinstance(obj, (list, tuple)):
        return [clean_for_json(item) for item in obj]
    return obj

def save_analysis_record(data):
    conn = get_db_connection()
    cursor = conn.cursor()
    
    findings_data = clean_for_json(data.get('findings', []))
    structures_data = clean_for_json(data.get('structures', {}))
    quality_data = clean_for_json(data.get('quality_metrics', {}))
    stats_data = clean_for_json(data.get('summary_stats', {}))

    cursor.execute('''
        INSERT INTO analyses (
            patient_id, image_type, modality_subtype, original_filename,
            stored_filename, annotated_filename, report_filename,
            findings_json, structures_json, quality_metrics_json,
            summary_stats_json, doctor_notes
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', (
        data.get('patient_id'),
        data.get('image_type'),
        data.get('modality_subtype'),
        data.get('original_filename'),
        data.get('stored_filename'),
        data.get('annotated_filename'),
        data.get('report_filename'),
        json.dumps(findings_data),
        json.dumps(structures_data),
        json.dumps(quality_data),
        json.dumps(stats_data),
        data.get('doctor_notes', '')
    ))
    
    analysis_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return analysis_id

def update_analysis_report(analysis_id, report_filename):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("UPDATE analyses SET report_filename = ? WHERE id = ?", (report_filename, analysis_id))
    conn.commit()
    conn.close()

def get_analysis_by_id(analysis_id):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('''
        SELECT a.*, p.age, p.gender, p.symptoms 
        FROM analyses a
        LEFT JOIN patients p ON a.patient_id = p.patient_id
        WHERE a.id = ?
    ''', (analysis_id,))
    row = cursor.fetchone()
    conn.close()
    
    if not row:
        return None
        
    item = dict(row)
    item['findings'] = json.loads(item['findings_json']) if item['findings_json'] else []
    item['structures'] = json.loads(item['structures_json']) if item['structures_json'] else {}
    item['quality_metrics'] = json.loads(item['quality_metrics_json']) if item['quality_metrics_json'] else {}
    item['summary_stats'] = json.loads(item['summary_stats_json']) if item['summary_stats_json'] else {}
    return item

def get_all_analyses(limit=50):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('''
        SELECT a.*, p.age, p.gender, p.symptoms 
        FROM analyses a
        LEFT JOIN patients p ON a.patient_id = p.patient_id
        ORDER BY a.created_at DESC
        LIMIT ?
    ''', (limit,))
    rows = cursor.fetchall()
    conn.close()
    
    results = []
    for row in rows:
        item = dict(row)
        item['findings'] = json.loads(item['findings_json']) if item['findings_json'] else []
        item['summary_stats'] = json.loads(item['summary_stats_json']) if item['summary_stats_json'] else {}
        results.append(item)
    return results

def delete_analysis_by_id(analysis_id):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM analyses WHERE id = ?", (analysis_id,))
    conn.commit()
    conn.close()
