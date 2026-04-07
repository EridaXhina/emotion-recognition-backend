from PIL import Image

from keras.preprocessing.image import os

img_path = "archive/train/happy"
img_file = os.listdir(img_path)[0]
img = Image.open(os.path.join(img_path, img_file))
img.size, img.mode

train_dir = "archive/train"
test_dir = "archive/test"