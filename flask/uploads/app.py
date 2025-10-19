import numpy as np
import os
from flask import Flask, request, render_template,url_for
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from keras.applications.vgg16 import preprocess_input

# Set the template folder to the 'flask/templates' directory relative to app.py
app = Flask(__name__, template_folder=os.path.join('..', 'templates'))

model = load_model(r"best_ship_vgg16_model.h5")
val_dict = {0:'Cargo', 1:'Military', 2:'Carrier', 3:'Cruise', 4:'Tankers'}  # Label mapping

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/prediction.html')
def prediction():
    return render_template('prediction.html')

@app.route('/index.html')
def home():
    return render_template('index.html')


@app.route('/result', methods=['GET', 'POST'])
def res():
    if request.method == 'POST':
        f = request.files['image']
        basepath = os.path.dirname(__file__)
        filepath = os.path.join(basepath, 'static', 'images', f.filename)

        # Create directory if it doesn't exist
        static_images_dir = os.path.join(basepath, 'static', 'images')
        if not os.path.exists(static_images_dir):
            os.makedirs(static_images_dir)

        f.save(filepath)

        # Debug logging
        print(f"Uploaded filename: {f.filename}")
        print(f"Saved image to: {filepath}")
        print(f"File exists: {os.path.exists(filepath)}")
        print(f"Static images dir exists: {os.path.exists(static_images_dir)}")

        # Generate the static URL
        image_url = url_for('static', filename='images/' + f.filename)
        print(f"Generated image URL: {image_url}")
        print(f"Absolute URL path: {os.path.abspath(os.path.join(basepath, '..', 'static', 'images', f.filename))}")

        # Model prediction
        img = image.load_img(filepath, target_size=(224, 224))
        img = image.img_to_array(img)
        img = np.expand_dims(img, axis=0)
        img = preprocess_input(img)

        pred = model.predict(img)
        pred_class_idx = np.argmax(pred, axis=1)[0]
        result = val_dict.get(pred_class_idx, 'Unknown')

        return render_template('prediction.html', result=result, filename=f.filename, image_url=image_url)
    return render_template('prediction.html')

if __name__ == '__main__':
    app.run(debug=True)