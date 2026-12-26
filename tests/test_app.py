import os
import unittest
from app import app
from config import Config

class TestFlaskEndpoints(unittest.TestCase):
    def setUp(self):
        app.config['TESTING'] = True
        app.config['WTF_CSRF_ENABLED'] = False
        self.client = app.test_client()

    def test_health_check(self):
        res = self.client.get('/api/health')
        self.assertEqual(res.status_code, 200)
        json_data = res.get_json()
        self.assertEqual(json_data['status'], 'healthy')

    def test_home_page(self):
        res = self.client.get('/')
        self.assertEqual(res.status_code, 200)
        self.assertIn(b'DentAI', res.data)
        self.assertIn(b'CLINICAL NOTICE', res.data)

    def test_login_flow(self):
        # GET login
        res = self.client.get('/login')
        self.assertEqual(res.status_code, 200)
        
        # POST valid credentials
        res = self.client.post('/login', data={
            'email': Config.DEFAULT_DOCTOR['email'],
            'password': Config.DEFAULT_DOCTOR['password']
        }, follow_redirects=True)
        self.assertEqual(res.status_code, 200)

    def test_upload_page(self):
        res = self.client.get('/upload')
        self.assertEqual(res.status_code, 200)
        self.assertIn(b'Dental Radiograph', res.data)
        self.assertIn(b'Intraoral Photo', res.data)

    def test_about_page(self):
        res = self.client.get('/about')
        self.assertEqual(res.status_code, 200)
        self.assertIn(b'Clinical Decision Support', res.data)

    def test_patient_history_page(self):
        res = self.client.get('/history')
        self.assertEqual(res.status_code, 200)

    def test_sample_analysis_and_pdf_generation(self):
        # Trigger quick sample analysis
        res = self.client.get('/sample/sample_panoramic_xray.png', follow_redirects=False)
        self.assertEqual(res.status_code, 302)
        location = res.headers['Location']
        self.assertIn('/results/', location)
        
        analysis_id = location.split('/')[-1]
        
        # Verify results page loads
        res_view = self.client.get(f'/results/{analysis_id}')
        self.assertEqual(res_view.status_code, 200)
        self.assertIn(b'Diagnostic Findings', res_view.data)
        
        # Verify PDF report download
        res_pdf = self.client.get(f'/report/{analysis_id}')
        self.assertEqual(res_pdf.status_code, 200)
        self.assertEqual(res_pdf.headers['Content-Type'], 'application/pdf')

if __name__ == '__main__':
    unittest.main()
