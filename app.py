import os
import cv2
import torch
import timm
import time
from flask import Flask, render_template, request, redirect, url_for, flash
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from werkzeug.security import generate_password_hash, check_password_hash
from PIL import Image
from torchvision import transforms

# --- CONFIGURATION & PATHS ---
BASE_DIR = os.path.abspath(os.path.dirname(__file__))

app = Flask(__name__)
app.config['SECRET_KEY'] = 'cyber_secret_key_999'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///' + os.path.join(BASE_DIR, 'users.db')

# FIX: Force uploads to go to static/uploads using absolute paths
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'static', 'uploads')
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['ALLOWED_EXTENSIONS'] = {'mp4', 'avi', 'mov', 'mkv'}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# --- DATABASE SETUP ---
db = SQLAlchemy(app)
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(150), unique=True, nullable=False)
    email = db.Column(db.String(150), unique=True, nullable=False)
    password = db.Column(db.String(150), nullable=False)
    is_admin = db.Column(db.Boolean, default=False)

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# --- AI MODEL LOADING ---
print("Initializing Neural Network...")
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Create model structure
model = timm.create_model('vit_tiny_patch16_224', pretrained=False, num_classes=2)

# Load weights safely using absolute path
MODEL_PATH = os.path.join(BASE_DIR, 'deepfake_model.pth')
try:
    if os.path.exists(MODEL_PATH):
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        print(f"SUCCESS: Model weights loaded from {MODEL_PATH}")
    else:
        print(f"WARNING: '{MODEL_PATH}' not found. Please place the file in the root directory.")
except Exception as e:
    print(f"ERROR loading model: {e}")

model.to(device)
model.eval()

# Preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# --- VIDEO CONVERSION HELPER ---
def convert_to_h264(input_path):
    """
    Reads an uploaded video and saves a copy compressed with H.264 (avc1),
    which is the standard codec required for HTML5 video tags in browsers.
    """
    try:
        # Generate new filename for the web-ready version
        filename = os.path.basename(input_path)
        output_filename = "web_" + os.path.splitext(filename)[0] + ".mp4"
        output_path = os.path.join(app.config['UPLOAD_FOLDER'], output_filename)

        # Open source video
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            return filename # Fallback to original if read fails

        # Get video properties
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps == 0 or fps is None: fps = 30.0

        # Define codec: 'avc1' is H.264. 
        # If 'avc1' fails on your system, OpenCV will print an error, 
        # and we can try 'mp4v' as a backup, though 'avc1' is preferred for web.
        fourcc = cv2.VideoWriter_fourcc(*'avc1')
        
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        # Process frames
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            out.write(frame)

        cap.release()
        out.release()
        
        return output_filename
    except Exception as e:
        print(f"Video Conversion Failed: {e}")
        return os.path.basename(input_path) # Return original filename if conversion crashes

# --- VIDEO PROCESSING LOGIC ---
def analyze_video(video_path):
    cap = cv2.VideoCapture(video_path)
    frame_count = 0
    fake_votes = 0
    real_votes = 0
    skip_frames = 30 # Check 1 frame every 30 frames
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        if frame_count % skip_frames == 0:
            try:
                # Convert BGR (OpenCV) to RGB (PIL)
                image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_image = Image.fromarray(image)
                
                # Prepare input
                input_tensor = transform(pil_image).unsqueeze(0).to(device)
                
                # Inference
                with torch.no_grad():
                    output = model(input_tensor)
                    probs = torch.nn.functional.softmax(output[0], dim=0)
                    fake_prob = probs[0].item()
                    real_prob = probs[1].item()
                    
                    if fake_prob > real_prob:
                        fake_votes += 1
                    else:
                        real_votes += 1
            except Exception as e:
                print(f"Skipping frame {frame_count} due to error: {e}")
                continue
                    
        frame_count += 1
    
    cap.release()
    
    total = fake_votes + real_votes
    if total == 0:
        return "ERROR", 0
    
    fake_percent = (fake_votes / total) * 100
    
    if fake_percent > 50:
        return "FAKE", round(fake_percent, 2)
    else:
        return "REAL", round(100 - fake_percent, 2)

# --- ROUTES ---

@app.route('/')
def landing():
    return render_template('landing.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')
        user = User.query.filter_by(email=email).first()
        if user and check_password_hash(user.password, password):
            login_user(user)
            return redirect(url_for('predict'))
        flash('ACCESS DENIED. Invalid Credentials.', 'error')
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form.get('username')
        email = request.form.get('email')
        password = request.form.get('password')
        
        if User.query.filter_by(email=email).first():
            flash('User already exists.', 'error')
            return redirect(url_for('register'))
            
        hashed_password = generate_password_hash(password, method='pbkdf2:sha256')
        is_admin = (User.query.count() == 0)
            
        new_user = User(username=username, email=email, password=hashed_password, is_admin=is_admin)
        db.session.add(new_user)
        db.session.commit()
        
        flash('Registration Successful. Please Login.', 'success')
        return redirect(url_for('login'))
    return render_template('register.html')

@app.route('/predict', methods=['GET', 'POST'])
@login_required
def predict():
    if request.method == 'POST':
        if 'video' not in request.files:
            return redirect(request.url)
        video = request.files['video']
        if video.filename == '':
            return redirect(request.url)
            
        if video:
            filename = video.filename
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            video.save(filepath)
            
            # 1. Analyze the original file
            result, confidence = analyze_video(filepath)
            
            # 2. Convert to web-friendly format for display
            web_filename = convert_to_h264(filepath)
            
            # Pass 'web_filename' so the HTML displays the converted version
            return render_template('predict.html', result=result, confidence=confidence, filename=web_filename)
            
    return render_template('predict.html', result=None)

@app.route('/admin')
@login_required
def admin():
    if not current_user.is_admin:
        flash("UNAUTHORIZED ACCESS.", "error")
        return redirect(url_for('predict'))
    users = User.query.all()
    return render_template('admin.html', users=users)

@app.route('/delete_user/<int:id>')
@login_required
def delete_user(id):
    if not current_user.is_admin:
        return redirect(url_for('landing'))
    user = User.query.get(id)
    if user:
        db.session.delete(user)
        db.session.commit()
        flash('User removed.', 'success')
    return redirect(url_for('admin'))

@app.route('/paper')
def paper():
    return render_template('paper.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('landing'))

if __name__ == '__main__':
    with app.app_context():
        db.create_all()
    app.run(debug=True, port=5000)
