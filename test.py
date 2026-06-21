import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np

# load model
model = tf.keras.models.load_model("waste_model.h5")

# give image path
img_path = r"C:\Users\DAMAYANTI\OneDrive\Desktop\Project\dataset\biodegradable\IMG_20260413_194038.jpg"

# load image
img = image.load_img(img_path, target_size=(224,224))
img = image.img_to_array(img)

# normalize
img = img / 255.0

# make it model-ready
img = np.expand_dims(img, axis=0)

# predict
prediction = model.predict(img)

# print result
if prediction[0][0] > 0.5:
    print("Non-Biodegradable")
else:
    print("Biodegradable")