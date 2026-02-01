"""
DR-TBAC Academic Demo Application
=================================
Dynamic Reinforcement Trust-Based Access Control.
Flow: Authenticate -> Issue token -> Request service -> Authorization check ->
      Log behavior -> RL agent decision -> Update trust -> Re-authorize dynamically.
Token does NOT guarantee continuous access.

Registration: Step 1 personal info -> Step 2 face (webcam) -> Step 3 fingerprint -> Step 4 TOTP (QR OTP).
Login: Step 1 password -> Step 2 fingerprint -> Step 3 TOTP code -> Step 4 face + PIN.
"""
from functools import wraps
from flask import Flask, render_template, request, redirect, url_for, flash, session, jsonify, Response
import os
import io
import base64
import uuid
from datetime import datetime, timedelta

import pyotp

from storage.db import (
    init_db,
    create_user, verify_password,
    store_face_biometric, get_face_biometric,
    store_fingerprint_biometric, get_fingerprint_biometric,
    create_session, get_session, delete_session,
    log_security_event, increment_failed_login,
    get_user_by_username, get_user_by_id,
    get_user_totp, update_user_totp,
    get_user_trust, update_user_trust, get_all_thresholds, get_all_users_with_trust,
    log_action, get_logs,
    update_trust_on_grant, update_trust_on_deny,
)
from crypto.encryption import generate_key, encrypt_data, decrypt_data
from biometric.fingerprint import match_fingerprints
from biometric.face import register_face_from_image, authenticate_face_from_image

import numpy as np
import cv2

# ------------------------
# DR-TBAC config
# ------------------------
PERMISSION_LEVELS = ['low', 'medium', 'high']
ADMIN_USERNAME = os.environ.get('ADMIN_USERNAME', 'admin')
ADMIN_PASSWORD = os.environ.get('ADMIN_PASSWORD', 'admin')

# ------------------------
# App and folders setup
# ------------------------
app = Flask(__name__)
app.secret_key = os.environ.get('SECRET_KEY', os.urandom(24))
app.config['SESSION_COOKIE_HTTPONLY'] = True
app.config['SESSION_COOKIE_SAMESITE'] = 'Lax'

UPLOAD_FOLDER = 'uploads'
VOICE_DATA_FOLDER = 'voice_data'
FACE_DATA_FOLDER = 'face_data'
TEMP_REG_FOLDER = 'temp_registration'

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(VOICE_DATA_FOLDER, exist_ok=True)
os.makedirs(FACE_DATA_FOLDER, exist_ok=True)
os.makedirs(TEMP_REG_FOLDER, exist_ok=True)

init_db()
# Seed admin user if not present (for DR-TBAC admin panel)
if not get_user_by_username(ADMIN_USERNAME):
    create_user(ADMIN_USERNAME, ADMIN_PASSWORD, 'Admin', 'admin@localhost', '-')
SESSION_TIMEOUT = 15

# ------------------------
# Utilities
# ------------------------
def cleanup_file(path):
    try:
        if path and os.path.exists(path):
            os.remove(path)
    except Exception as e:
        print(f'Error deleting file {path}: {e}')


def get_client_ip():
    if request.headers.get('X-Forwarded-For'):
        return request.headers.get('X-Forwarded-For').split(',')[0].strip()
    return request.remote_addr


def verify_totp_code(totp_secret, code):
    """Verify 6-digit TOTP code from authenticator app."""
    if not totp_secret or not code or len(code.strip()) != 6:
        return False
    try:
        return pyotp.TOTP(totp_secret).verify(code.strip(), valid_window=1)
    except Exception:
        return False


def get_totp_uri(totp_secret, username):
    """Return provisioning URI for QR code (authenticator app)."""
    return pyotp.TOTP(totp_secret).provisioning_uri(name=username, issuer_name='Cloud Resource Security')


def get_token():
    """Get session token from cookie."""
    return session.get('session_token') or request.headers.get('Authorization', '').replace('Bearer ', '')


def get_current_user(token):
    """Return user dict (id, username, name, is_admin) if token valid, else None."""
    if not token:
        return None
    row = get_session(token)
    if not row:
        return None
    user_id, expires_at, username, name = row
    is_admin = (username and username.lower() == ADMIN_USERNAME.lower())
    return {'id': user_id, 'username': username, 'name': name or username, 'is_admin': is_admin}


def require_user(f):
    """Decorator: require valid user token. Redirect to login if not authenticated."""
    @wraps(f)
    def wrapped(*args, **kwargs):
        user = get_current_user(get_token())
        if not user:
            flash('Please login to access this page.', 'warning')
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return wrapped


def require_admin(f):
    """Decorator: require admin. Redirect to admin login if not authenticated, dashboard if not admin."""
    @wraps(f)
    def wrapped(*args, **kwargs):
        user = get_current_user(get_token())
        if not user:
            flash('Please login with admin credentials.', 'warning')
            return redirect(url_for('admin_login'))
        if not user.get('is_admin'):
            return redirect(url_for('dashboard'))
        return f(*args, **kwargs)
    return wrapped


def check_authorization(user_id, permission_level):
    """
    DR-TBAC: Check if user's current trust >= threshold for permission_level.
    Returns (allowed, trust_value, threshold_used, message).
    """
    if permission_level not in PERMISSION_LEVELS:
        return False, 0.0, 0.0, 'Invalid permission level'
    trust_value = get_user_trust(user_id)
    thresholds = {r['level']: r['threshold'] for r in get_all_thresholds()}
    threshold_used = thresholds.get(permission_level, 0.5)
    allowed = trust_value >= threshold_used
    message = (
        f'Access {"granted" if allowed else "denied"}: trust={trust_value:.2f}, '
        f'threshold for {permission_level}={threshold_used:.2f}'
    )
    return allowed, trust_value, threshold_used, message


class RLAgent:
    """Pre-trained RL agent (rule-based): observes outcomes, optionally adjusts thresholds."""
    def __init__(self, threshold_step=0.05):
        self.threshold_step = threshold_step

    def observe_and_act(self, user_id, permission_level, outcome, trust_after):
        """Observe request outcome; in a full implementation would update thresholds."""
        pass  # Academic demo: no threshold adjustment


rl_agent = RLAgent(threshold_step=0.05)

# ------------------------
# Routes
# ------------------------
@app.route('/')
def home():
    """Landing page; redirect to dashboard if already logged in."""
    if get_current_user(get_token()):
        return redirect(url_for('dashboard'))
    return render_template('index.html')


@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        step = request.form.get('step', '1')

        # ----- Validate step progression -----
        if step == '2' and not session.get('reg_username'):
            flash('Please start with personal information.', 'warning')
            return render_template('register.html', step=1)
        if step == '3' and not session.get('reg_face_complete'):
            flash('Please complete face registration first.', 'warning')
            username = session.get('reg_username')
            return render_template('register.html', step=2, username=username) if username else render_template('register.html', step=1)
        if step == '4' and (not session.get('reg_face_complete') or not session.get('reg_fingerprint_complete')):
            flash('Please complete face and fingerprint registration first.', 'warning')
            username = session.get('reg_username')
            if session.get('reg_fingerprint_complete') and not session.get('reg_face_complete'):
                return render_template('register.html', step=2, username=username)
            if session.get('reg_face_complete') and not session.get('reg_fingerprint_complete'):
                return render_template('register.html', step=3, username=username)
            return render_template('register.html', step=2, username=username) if username else render_template('register.html', step=1)

        # ----- Step 1: Personal Information -----
        if step == '1':
            username = request.form.get('username', '').strip()
            password = request.form.get('password', '')
            name = request.form.get('name', '').strip()
            email = request.form.get('email', '').strip()
            phone = request.form.get('phone', '').strip()

            if not all([username, password, name, email, phone]):
                flash('All fields are required.', 'danger')
                return render_template('register.html', step=1, form_data=request.form)

            if get_user_by_username(username):
                flash('Username already exists. Please choose another.', 'danger')
                return render_template('register.html', step=1, form_data=request.form)
            if username.lower() == ADMIN_USERNAME.lower():
                flash('Username not allowed.', 'danger')
                return render_template('register.html', step=1, form_data=request.form)

            session['reg_username'] = username
            session['reg_password'] = password
            session['reg_name'] = name
            session['reg_email'] = email
            session['reg_phone'] = phone
            session['reg_face_complete'] = False
            session['reg_fingerprint_complete'] = False
            session.modified = True

            flash('Please complete all biometric registrations to create your account.', 'info')
            return render_template('register.html', step=2, username=username)

        # ----- Step 2: Face Registration -----
        elif step == '2':
            username = session.get('reg_username')
            if not username:
                return redirect(url_for('register'))

            if 'face_image' in request.files:
                file = request.files['face_image']
                if file and file.filename:
                    filepath = os.path.join(UPLOAD_FOLDER, f'{username}_face_temp.jpg')
                    file.save(filepath)

                    try:
                        image = cv2.imread(filepath)
                        if image is not None:
                            encoding, success = register_face_from_image(image, username, FACE_DATA_FOLDER)
                            if success and encoding is not None:
                                key = generate_key()
                                encrypted = encrypt_data(encoding.tobytes(), key)

                                temp_face_file = os.path.join(TEMP_REG_FOLDER, f'{username}_face_encrypted.dat')
                                temp_key_file = os.path.join(TEMP_REG_FOLDER, f'{username}_face_key.dat')

                                with open(temp_face_file, 'wb') as f:
                                    f.write(encrypted)
                                with open(temp_key_file, 'wb') as f:
                                    f.write(key)

                                session['reg_face_complete'] = True
                                session['reg_face_file'] = temp_face_file
                                session['reg_face_key_file'] = temp_key_file
                                session.modified = True

                                cleanup_file(filepath)
                                flash('Face registered successfully using VGG-Face!', 'success')
                                return render_template('register.html', step=3, username=username)

                        cleanup_file(filepath)
                        flash('No face detected. Please try again.', 'danger')
                        return render_template('register.html', step=2, username=username)
                    except Exception as e:
                        cleanup_file(filepath)
                        flash(f'Face registration error: {str(e)}', 'danger')
                        return render_template('register.html', step=2, username=username)

            return render_template('register.html', step=2, username=username)

        # ----- Step 3: Fingerprint Registration -----
        elif step == '3':
            username = session.get('reg_username')
            if not username:
                return redirect(url_for('register'))

            file = request.files.get('fingerprint')
            if not file or not file.filename:
                flash('Please upload a fingerprint image.', 'danger')
                return render_template('register.html', step=3, username=username)

            filepath = os.path.join(UPLOAD_FOLDER, f'{username}_fingerprint_temp.png')
            file.save(filepath)

            try:
                with open(filepath, 'rb') as f:
                    img_data = f.read()

                key = generate_key()
                encrypted = encrypt_data(img_data, key)

                temp_fingerprint_file = os.path.join(TEMP_REG_FOLDER, f'{username}_fingerprint_encrypted.dat')
                temp_key_file = os.path.join(TEMP_REG_FOLDER, f'{username}_fingerprint_key.dat')

                with open(temp_fingerprint_file, 'wb') as f:
                    f.write(encrypted)
                with open(temp_key_file, 'wb') as f:
                    f.write(key)

                session['reg_fingerprint_complete'] = True
                session['reg_fingerprint_file'] = temp_fingerprint_file
                session['reg_fingerprint_key_file'] = temp_key_file
                session.modified = True

                cleanup_file(filepath)

                # Create user and store face + fingerprint; then TOTP step 4
                username = session.get('reg_username')
                password = session.get('reg_password')
                name = session.get('reg_name')
                email = session.get('reg_email')
                phone = session.get('reg_phone')
                user_id = create_user(username, password, name, email, phone)
                if not user_id:
                    flash('Registration failed. Please try again.', 'danger')
                    return render_template('register.html', step=3, username=username)

                face_file = session.get('reg_face_file')
                face_key_file = session.get('reg_face_key_file')
                if face_file and face_key_file:
                    with open(face_file, 'rb') as f:
                        face_encrypted = f.read()
                    with open(face_key_file, 'rb') as f:
                        face_key = f.read()
                    store_face_biometric(username, face_encrypted, face_key)
                fp_file = session.get('reg_fingerprint_file')
                fp_key_file = session.get('reg_fingerprint_key_file')
                if fp_file and fp_key_file:
                    with open(fp_file, 'rb') as f:
                        fp_encrypted = f.read()
                    with open(fp_key_file, 'rb') as f:
                        fp_key = f.read()
                    store_fingerprint_biometric(username, fp_encrypted, fp_key)

                totp_secret = pyotp.random_base32()
                session['reg_totp_secret'] = totp_secret
                session['register_user_id'] = user_id
                session['register_username_biometric'] = username
                session.modified = True

                flash('Fingerprint registered. Set up authenticator app (TOTP) below.', 'success')
                return render_template('register.html', step=4, username=username, qr_url=url_for('register_totp_qr'))
            except Exception as e:
                cleanup_file(filepath)
                flash(f'Fingerprint registration failed: {str(e)}', 'danger')
                return render_template('register.html', step=3, username=username)

        # ----- Step 4: TOTP (Web Authentication) -----
        elif step == '4':
            username = session.get('reg_username')
            if not username:
                flash('Please start registration from the beginning.', 'warning')
                return render_template('register.html', step=1)
            face_ok = session.get('reg_face_complete', False)
            fp_ok = session.get('reg_fingerprint_complete', False)
            if not face_ok or not fp_ok:
                flash('Please complete face and fingerprint registration first.', 'warning')
                if not face_ok:
                    return render_template('register.html', step=2, username=username)
                return render_template('register.html', step=3, username=username)
            code = (request.form.get('code') or '').strip().replace(' ', '')
            if not code:
                return render_template('register.html', step=4, username=username, qr_url=url_for('register_totp_qr'))
            totp_secret = session.get('reg_totp_secret')
            user_id = session.get('register_user_id')
            if not totp_secret or not user_id:
                flash('Session expired. Please start registration again.', 'danger')
                return redirect(url_for('register'))
            if not verify_totp_code(totp_secret, code):
                flash('Invalid or expired code. Enter the 6-digit code from your authenticator app.', 'danger')
                return render_template('register.html', step=4, username=username, qr_url=url_for('register_totp_qr'))
            update_user_totp(user_id, totp_secret)
            for key_name in [
                'reg_username', 'reg_password', 'reg_name', 'reg_email', 'reg_phone',
                'reg_face_complete', 'reg_fingerprint_complete', 'reg_totp_secret',
                'register_user_id', 'register_username_biometric',
                'reg_face_file', 'reg_face_key_file', 'reg_fingerprint_file', 'reg_fingerprint_key_file',
            ]:
                session.pop(key_name, None)
            session.pop('login_username', None)
            session.pop('login_user_id', None)
            log_security_event(user_id, username, 'registration', 'Registration complete (TOTP)', get_client_ip(), request.headers.get('User-Agent'), 'success')
            flash('Registration completed! You can now login.', 'success')
            return redirect(url_for('login'))

    # ----- GET -----
    if session.get('reg_fingerprint_complete'):
        return render_template('register.html', step=4, username=session.get('reg_username'), qr_url=url_for('register_totp_qr'))
    if session.get('reg_face_complete'):
        return render_template('register.html', step=3, username=session.get('reg_username'))
    if session.get('reg_username'):
        return render_template('register.html', step=2, username=session.get('reg_username'))
    return render_template('register.html', step=1)


@app.route('/register/totp-qr')
def register_totp_qr():
    """Serve QR code image for TOTP setup during registration."""
    secret = session.get('reg_totp_secret')
    username = session.get('register_username_biometric') or session.get('reg_username') or 'user'
    if not secret:
        return Response(status=404)
    uri = get_totp_uri(secret, username)
    import qrcode
    buf = io.BytesIO()
    qrcode.make(uri).save(buf, format='PNG')
    buf.seek(0)
    return Response(buf.read(), mimetype='image/png')


@app.route('/register/face-capture', methods=['POST'])
def register_face_capture():
    """Accept webcam face image (base64). Uses biometric/face.py register_face_from_image for step 2 face capture."""
    username = session.get('reg_username')
    if not username:
        return jsonify({'error': 'Session expired'}), 400
    data = request.get_json() or {}
    image_b64 = data.get('image')
    if not image_b64:
        return jsonify({'error': 'No image provided'}), 400
    try:
        raw = base64.b64decode(image_b64.split(',')[-1] if ',' in image_b64 else image_b64)
    except Exception:
        return jsonify({'error': 'Invalid image data'}), 400
    filepath = os.path.join(UPLOAD_FOLDER, f'{username}_face_temp.jpg')
    with open(filepath, 'wb') as f:
        f.write(raw)
    try:
        image = cv2.imread(filepath)
        if image is None:
            cleanup_file(filepath)
            return jsonify({'error': 'Could not read image'}), 400
        encoding, success = register_face_from_image(image, username, FACE_DATA_FOLDER)
        if not success or encoding is None:
            cleanup_file(filepath)
            return jsonify({'error': 'No face detected. Please try again.'}), 400
        key = generate_key()
        encrypted = encrypt_data(encoding.tobytes(), key)
        temp_face_file = os.path.join(TEMP_REG_FOLDER, f'{username}_face_encrypted.dat')
        temp_key_file = os.path.join(TEMP_REG_FOLDER, f'{username}_face_key.dat')
        with open(temp_face_file, 'wb') as f:
            f.write(encrypted)
        with open(temp_key_file, 'wb') as f:
            f.write(key)
        session['reg_face_complete'] = True
        session['reg_face_file'] = temp_face_file
        session['reg_face_key_file'] = temp_key_file
        session.modified = True
        cleanup_file(filepath)
        return jsonify({'success': True, 'redirect': url_for('register')})
    except Exception as e:
        cleanup_file(filepath)
        return jsonify({'error': str(e)}), 400


@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        step = request.form.get('step', '1')
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')

        # ----- Step 1 -----
        if step == '1':
            if not username or not password:
                flash('Username and password are required.', 'danger')
                return render_template('login.html', step=1)

            # Admin bypass: username/password only -> dashboard
            if username.lower() == ADMIN_USERNAME.lower() and password == ADMIN_PASSWORD:
                admin_row = get_user_by_username(ADMIN_USERNAME)
                if admin_row:
                    user_id = admin_row[0]
                    token = str(uuid.uuid4())
                    expires_at = (datetime.now() + timedelta(minutes=SESSION_TIMEOUT)).strftime('%Y-%m-%d %H:%M:%S')
                    create_session(user_id, token, expires_at)
                    session['session_token'] = token
                    log_action(user_id, 'login', outcome='granted', details='Admin login')
                    flash('Login successful!', 'success')
                    return redirect(url_for('admin_dashboard'))
                # else: no admin user in DB, fall through to normal verify

            is_valid, user_id = verify_password(username, password)
            if not is_valid:
                increment_failed_login(username)
                log_security_event(
                    None, username, 'login_attempt', 'Failed login attempt',
                    get_client_ip(), request.headers.get('User-Agent'), 'failed'
                )
                flash('Invalid username or PIN.', 'danger')
                return render_template('login.html', step=1)

            session['login_username'] = username
            session['login_user_id'] = user_id
            return render_template('login.html', step=2, username=username)

        # ----- Step 2: Fingerprint -----
        elif step == '2':
            username = session.get('login_username')
            file = request.files.get('fingerprint')
            if not file or not file.filename:
                flash('Please upload your fingerprint.', 'danger')
                return render_template('login.html', step=2, username=username)

            filepath = os.path.join(UPLOAD_FOLDER, f'{username}_fp_login_temp.png')
            file.save(filepath)

            try:
                encrypted, key = get_fingerprint_biometric(username)
                if not encrypted or not key:
                    cleanup_file(filepath)
                    flash('Fingerprint not registered.', 'danger')
                    return redirect(url_for('register'))

                stored_bytes = decrypt_data(encrypted, key)
                stored_path = os.path.join(UPLOAD_FOLDER, f'{username}_fp_stored.png')
                with open(stored_path, 'wb') as f:
                    f.write(stored_bytes)

                match = match_fingerprints(filepath, stored_path)
                cleanup_file(filepath)
                cleanup_file(stored_path)

                if not match:
                    increment_failed_login(username)
                    flash('Fingerprint authentication failed.', 'danger')
                    return render_template('login.html', step=2, username=username)

                return render_template('login.html', step=3, username=username)

            except Exception as e:
                cleanup_file(filepath)
                flash(f'Fingerprint authentication error: {str(e)}', 'danger')
                return render_template('login.html', step=2, username=username)

        # ----- Step 3: TOTP (Web Authentication) -----
        elif step == '3':
            username = session.get('login_username')
            code = (request.form.get('code') or '').strip().replace(' ', '')
            if not code:
                flash('Please enter the 6-digit code from your authenticator app.', 'danger')
                return render_template('login.html', step=3, username=username)

            totp_secret = get_user_totp(username)
            if not totp_secret:
                flash('TOTP not set up for this account. Please complete registration.', 'danger')
                return redirect(url_for('register'))
            if not verify_totp_code(totp_secret, code):
                increment_failed_login(username)
                flash('Invalid or expired code. Enter the 6-digit code from your authenticator app.', 'danger')
                return render_template('login.html', step=3, username=username)

            return render_template('login.html', step=4, username=username)

        # ----- Step 4: Face + PIN + Login -----
        elif step == '4':
            username = session.get('login_username')

            if 'face_image' in request.files:
                file = request.files['face_image']
                filepath = os.path.join(UPLOAD_FOLDER, f'{username}_face_login_temp.jpg')
                file.save(filepath)

                try:
                    encrypted, key = get_face_biometric(username)
                    stored_bytes = decrypt_data(encrypted, key)
                    known_encoding = np.frombuffer(stored_bytes, dtype=np.float64)

                    image = cv2.imread(filepath)
                    match = authenticate_face_from_image(image, known_encoding, tolerance=0.5)
                    cleanup_file(filepath)

                    if not match:
                        flash('Face authentication failed.', 'danger')
                        return render_template('login.html', step=4, username=username)

                    pin = request.form.get('password', '').strip()
                    if not pin.isdigit() or len(pin) != 4:
                        flash('Invalid PIN.', 'danger')
                        return render_template('login.html', step=4, username=username)

                    valid, _ = verify_password(username, pin)
                    if not valid:
                        flash('PIN verification failed.', 'danger')
                        return render_template('login.html', step=4, username=username)

                    # Create session
                    user_id = session.get('login_user_id')
                    token = str(uuid.uuid4())
                    expires_at = (datetime.now() + timedelta(minutes=SESSION_TIMEOUT)).strftime('%Y-%m-%d %H:%M:%S')

                    create_session(user_id, token, expires_at)
                    session['session_token'] = token
                    session.pop('login_username', None)
                    session.pop('login_user_id', None)
                    log_action(user_id, 'login', outcome='granted', details='Login successful')
                    flash('Login successful!', 'success')
                    user = get_current_user(token)
                    if user and user.get('is_admin'):
                        return redirect(url_for('admin_dashboard'))
                    return redirect(url_for('dashboard'))

                except Exception as e:
                    cleanup_file(filepath)
                    flash(f'Face authentication error: {str(e)}', 'danger')
                    return render_template('login.html', step=4, username=username)

            return render_template('login.html', step=4, username=username)

    return render_template('login.html', step=1)


@app.route('/logout', methods=['GET', 'POST'])
def logout():
    """Logout: invalidate token."""
    token = session.get('session_token')
    if token:
        delete_session(token)
    session.clear()
    flash('Logged out successfully.', 'info')
    return redirect(url_for('home'))


# ---------------------------------------------------------------------------
# DR-TBAC: User dashboard (request services)
# ---------------------------------------------------------------------------
@app.route('/dashboard')
@require_user
def dashboard():
    """User dashboard: show current trust and request services (permission levels)."""
    user = get_current_user(get_token())
    if user.get('is_admin'):
        return redirect(url_for('admin_dashboard'))
    trust = get_user_trust(user['id'])
    thresholds = {r['level']: r['threshold'] for r in get_all_thresholds()}
    return render_template(
        'dashboard.html',
        user=user,
        trust=trust,
        permission_levels=PERMISSION_LEVELS,
        thresholds=thresholds,
    )


@app.route('/request-service', methods=['POST'])
@require_user
def request_service():
    """
    DR-TBAC: Request a service (permission level).
    Authorization: valid token + current trust >= threshold.
    Log -> update trust (grant: increase, deny: decrease) -> RL agent observes.
    """
    user = get_current_user(get_token())
    if user.get('is_admin'):
        return redirect(url_for('admin_dashboard'))

    permission_level = (request.form.get('permission_level') or (request.get_json() or {}).get('permission_level') or '').strip().lower()
    if permission_level not in PERMISSION_LEVELS:
        return jsonify({'ok': False, 'message': 'Invalid permission level'}), 400

    trust_before = get_user_trust(user['id'])
    allowed, trust_value, threshold_used, message = check_authorization(user['id'], permission_level)

    log_action(
        user_id=user['id'],
        action_type='service_request',
        permission_level=permission_level,
        outcome='granted' if allowed else 'denied',
        trust_before=trust_before,
        trust_after=trust_value,
        threshold_used=threshold_used,
        details=message,
    )

    if allowed:
        trust_after = update_trust_on_grant(user['id'], trust_value)
    else:
        trust_after = update_trust_on_deny(user['id'], trust_value)

    rl_agent.observe_and_act(user['id'], permission_level, 'granted' if allowed else 'denied', trust_after)

    log_action(
        user_id=user['id'],
        action_type='grant' if allowed else 'deny',
        permission_level=permission_level,
        outcome='granted' if allowed else 'denied',
        trust_before=trust_value,
        trust_after=trust_after,
        threshold_used=threshold_used,
        details=message,
    )

    if request.headers.get('Accept') == 'application/json' or request.is_json:
        return jsonify({
            'ok': True,
            'allowed': allowed,
            'message': message,
            'trust_before': trust_before,
            'trust_after': trust_after,
            'threshold_used': threshold_used,
        })
    return render_template(
        'result.html',
        user=user,
        allowed=allowed,
        message=message,
        permission_level=permission_level,
        trust_before=trust_before,
        trust_after=trust_after,
        threshold_used=threshold_used,
    )


# ---------------------------------------------------------------------------
# Admin login (dedicated route: admin / admin -> admin dashboard)
# ---------------------------------------------------------------------------
@app.route('/admin/login', methods=['GET', 'POST'])
def admin_login():
    """Admin login: username/password only. Redirects to admin dashboard on success."""
    if request.method == 'POST':
        username = (request.form.get('username') or '').strip()
        password = request.form.get('password') or ''
        if username.lower() == ADMIN_USERNAME.lower() and password == ADMIN_PASSWORD:
            admin_row = get_user_by_username(ADMIN_USERNAME)
            if admin_row:
                user_id = admin_row[0]
                token = str(uuid.uuid4())
                expires_at = (datetime.now() + timedelta(minutes=SESSION_TIMEOUT)).strftime('%Y-%m-%d %H:%M:%S')
                create_session(user_id, token, expires_at)
                session['session_token'] = token
                log_action(user_id, 'login', outcome='granted', details='Admin login')
                flash('Admin login successful.', 'success')
                return redirect(url_for('admin_dashboard'))
        flash('Invalid admin credentials.', 'danger')
        return redirect(url_for('admin_login'))
    return render_template('admin_login.html')


# ---------------------------------------------------------------------------
# DR-TBAC: Admin panel (read-only)
# ---------------------------------------------------------------------------
@app.route('/admin')
@require_admin
def admin_dashboard():
    """Admin: view all users, trust values, permission levels, access logs."""
    users = get_all_users_with_trust()
    thresholds = get_all_thresholds()
    logs = get_logs(limit=100)
    return render_template(
        'admin.html',
        users=users,
        thresholds=thresholds,
        permission_levels=PERMISSION_LEVELS,
        logs=logs,
    )


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
