from flask import Flask, render_template, request, jsonify
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'

# Load model (make sure path matches!)
model = load_model("model/dog_cat_model.h5")

# Allowed extensions
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def predict_image(img_path):
    # Use the input shape from the model itself
    target_size = model.input_shape[1:3]  # (height, width)
    img = image.load_img(img_path, target_size=target_size)
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    prediction = model.predict(img_array)

    if prediction.shape[1] == 1:  # sigmoid (binary classification)
        return "Dog 🐶" if prediction[0][0] > 0.5 else "Cat 🐱"
    else:  # softmax (categorical classification)
        return "Dog 🐶" if np.argmax(prediction) == 1 else "Cat 🐱"



@app.route("/")
def index():
    return render_template("index.html")

@app.route("/upload", methods=["POST"])
def upload():
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files['file']

    if file.filename == "":
        return jsonify({"error": "No selected file"}), 400

    if file and allowed_file(file.filename):
        try:
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)

            # Debugging print
            print("✅ File saved at:", filepath)

            result = predict_image(filepath)
            return jsonify({"prediction": result, "image_url": f"/static/uploads/{filename}"})
        except Exception as e:
            print("❌ Prediction error:", str(e))
            return jsonify({"error": f"Prediction failed: {str(e)}"}), 500

    return jsonify({"error": "Invalid file format"}), 400

if __name__ == "__main__":
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    app.run(debug=True)
