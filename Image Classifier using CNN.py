import tensorflow as tf

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv2D, Flatten, Dropout, MaxPooling2D
from tensorflow.keras.preprocessing.image import ImageDataGenerator

import os
import shutil
import numpy as np
import matplotlib.pyplot as plt

# Get project files
!wget https://cdn.freecodecamp.org/project-data/cats-and-dogs/cats_and_dogs.zip

!unzip cats_and_dogs.zip

PATH = 'cats_and_dogs'

train_dir = os.path.join(PATH, 'train')
validation_dir = os.path.join(PATH, 'validation')
test_dir = os.path.join(PATH, 'test')

# Get number of files in each directory. The train and validation directories
# each have the subdirecories "dogs" and "cats".
total_train = sum([len(files) for r, d, files in os.walk(train_dir)])
total_val = sum([len(files) for r, d, files in os.walk(validation_dir)])
total_test = len(os.listdir(test_dir))

# Variables for pre-processing and training.
batch_size = 128
epochs = 15
IMG_HEIGHT = 150
IMG_WIDTH = 150

# 3
train_image_generator = ImageDataGenerator(rescale=1./255)
validation_image_generator = ImageDataGenerator(rescale=1./255)
test_image_generator = ImageDataGenerator(rescale=1./255)

dummy_dir = os.path.join(test_dir, 'dummy')
os.makedirs(dummy_dir, exist_ok=True)

# Move all images from test_dir to test/dummy
for filename in os.listdir(test_dir):
    file_path = os.path.join(test_dir, filename)
    if os.path.isfile(file_path) and filename.lower().endswith(('.jpg', '.jpeg', '.png')):
        shutil.move(file_path, os.path.join(dummy_dir, filename))

train_data_gen = train_image_generator.flow_from_directory(train_dir, batch_size = batch_size, target_size=(IMG_HEIGHT,IMG_WIDTH), class_mode='binary')
val_data_gen = validation_image_generator.flow_from_directory(validation_dir, batch_size = batch_size, target_size=(IMG_HEIGHT,IMG_WIDTH), class_mode='binary')
test_data_gen = test_image_generator.flow_from_directory(test_dir, batch_size = batch_size, target_size=(IMG_HEIGHT,IMG_WIDTH), shuffle = False)

# 4
def plotImages(images_arr, probabilities = False):
    fig, axes = plt.subplots(len(images_arr), 1, figsize=(5,len(images_arr) * 3))
    if probabilities is False:
      for img, ax in zip( images_arr, axes):
          ax.imshow(img)
          ax.axis('off')
    else:
      for img, probability, ax in zip( images_arr, probabilities, axes):
          ax.imshow(img)
          ax.axis('off')
          if probability > 0.5:
              ax.set_title("%.2f" % (probability*100) + "% dog")
          else:
              ax.set_title("%.2f" % ((1-probability)*100) + "% cat")
    plt.show()

sample_training_images, _ = next(train_data_gen)
plotImages(sample_training_images[:2])

# 5
train_image_generator = ImageDataGenerator(rescale=1./255,horizontal_flip=True, zoom_range=0.4, shear_range=0.4, brightness_range=(0.2,1.5), zca_whitening=True, rotation_range=30)
param = train_image_generator.get_random_transform(img_shape = (IMG_HEIGHT,IMG_WIDTH))

# 6
train_data_gen = train_image_generator.flow_from_directory(batch_size=batch_size,
                                                     directory=train_dir,
                                                     target_size=(IMG_HEIGHT, IMG_WIDTH),
                                                     class_mode='binary')

augmented_images = [train_data_gen[0][0][0] for i in range(5)]

plotImages(augmented_images)

print(train_data_gen.class_indices)

print(augmented_images[0].shape)

# 7
model = Sequential([
  Conv2D(filters = 32,kernel_size = (3,3), activation='relu', input_shape = (150,150,3)),
  MaxPooling2D(pool_size=(2,2)),
  Conv2D(filters = 64,kernel_size = (3,3), activation='relu'),
  MaxPooling2D(pool_size=(2,2)),
  Conv2D(filters = 128,kernel_size = (3,3), activation='relu'),
  MaxPooling2D(pool_size=(2,2)),

  Flatten(),
  Dense(128, activation='relu'),
  Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])



model.summary()

# 8
history = model.fit(
    train_data_gen,
    epochs=epochs,
    steps_per_epoch=10,
    validation_data=val_data_gen,
    validation_steps=10
)

# 9
acc = history.history['accuracy']
val_acc = history.history['val_accuracy']

loss = history.history['loss']
val_loss = history.history['val_loss']

epochs_range = range(epochs)

plt.figure(figsize=(8, 8))
plt.subplot(1, 2, 1)
plt.plot(epochs_range, acc, label='Training Accuracy')
plt.plot(epochs_range, val_acc, label='Validation Accuracy')
plt.legend(loc='lower right')
plt.title('Training and Validation Accuracy')

plt.subplot(1, 2, 2)
plt.plot(epochs_range, loss, label='Training Loss')
plt.plot(epochs_range, val_loss, label='Validation Loss')
plt.legend(loc='upper right')
plt.title('Training and Validation Loss')
plt.show()

prediction = model.predict(test_data_gen)

print(prediction)

probabilities = []
for i in range(0, len(prediction)):
  if prediction[i][0]>0.5:
      probabilities.append(1)
  else:
    probabilities.append(0)

# 11
answers =  [1, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0,
            1, 0, 1, 0, 1, 1, 0, 1, 1, 0, 0,
            1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1,
            1, 0, 1, 1, 1, 1, 0, 1, 0, 1, 1,
            0, 0, 0, 0, 0, 0]

correct = 0

for probability, answer in zip(probabilities, answers):
  if round(probability) == answer:
    correct +=1

percentage_identified = (correct / len(answers)) * 100

print(f"Your model correctly identified {round(percentage_identified, 2)}% of the images of cats and dogs.")