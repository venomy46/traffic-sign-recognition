import numpy as np
import matplotlib.pyplot as plt
import cv2
import pickle
import os
import pandas as pd
import random
 
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Flatten, Conv2D, MaxPooling2D
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split
 
################# Parameters #####################
 
path = "myData"             # folder with all the class folders
labelFile = 'labels.csv'    # file with all names of classes
batch_size_val = 50         # how many to process together
steps_per_epoch_val = 2000
epochs_val = 50             # Increased from 10 to 50 for better accuracy
imageDimesions = (32, 32, 3)
testRatio = 0.2             # 20% of images used for testing
validationRatio = 0.2       # 20% of remaining images used for validation
 
###################################################
 
 
############################### Importing of the Images
count = 0
images = []
classNo = []
myList = os.listdir(path)
print("Total Classes Detected:", len(myList))
noOfClasses = len(myList)
print("Importing Classes.....")
for x in range(0, len(myList)):
    myPicList = os.listdir(path + "/" + str(count))
    for y in myPicList:
        curImg = cv2.imread(path + "/" + str(count) + "/" + y)
        images.append(curImg)
        classNo.append(count)
    print(count, end=" ")
    count += 1
print(" ")
images = np.array(images)
classNo = np.array(classNo)
 
############################### Split Data
X_train, X_test, y_train, y_test = train_test_split(images, classNo, test_size=testRatio)
X_train, X_validation, y_train, y_validation = train_test_split(X_train, y_train, test_size=validationRatio)
 
############################### CHECK SHAPES
print("Data Shapes")
print("Train", X_train.shape, y_train.shape)
print("Validation", X_validation.shape, y_validation.shape)
print("Test", X_test.shape, y_test.shape)
assert (X_train.shape[0] == y_train.shape[0]), "Mismatch: training images vs labels"
assert (X_validation.shape[0] == y_validation.shape[0]), "Mismatch: validation images vs labels"
assert (X_test.shape[0] == y_test.shape[0]), "Mismatch: test images vs labels"
assert (X_train.shape[1:] == imageDimesions), "Wrong dimensions: training images"
assert (X_validation.shape[1:] == imageDimesions), "Wrong dimensions: validation images"
assert (X_test.shape[1:] == imageDimesions), "Wrong dimensions: test images"
 
############################### READ CSV FILE
data = pd.read_csv(labelFile)
print("data shape", data.shape, type(data))
 
############################### DISPLAY SAMPLE IMAGES FOR EACH CLASS
num_of_samples = []
cols = 5
num_classes = noOfClasses
fig, axs = plt.subplots(nrows=num_classes, ncols=cols, figsize=(5, 300))
fig.tight_layout()
for i in range(cols):
    for j, row in data.iterrows():
        x_selected = X_train[y_train == j]
        axs[j][i].imshow(x_selected[random.randint(0, len(x_selected) - 1), :, :], cmap=plt.get_cmap("gray"))
        axs[j][i].axis("off")
        if i == 2:
            axs[j][i].set_title(str(j) + "-" + row["Name"])
            num_of_samples.append(len(x_selected))
 
############################### BAR CHART - SAMPLE DISTRIBUTION
print(num_of_samples)
plt.figure(figsize=(12, 4))
plt.bar(range(0, num_classes), num_of_samples)
plt.title("Distribution of the training dataset")
plt.xlabel("Class number")
plt.ylabel("Number of images")
plt.show()
 
 
############################### PREPROCESSING
def grayscale(img):
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img
 
 
def equalize(img):
    img = cv2.equalizeHist(img)
    return img
 
 
def preprocessing(img):
    img = grayscale(img)    # Convert to grayscale
    img = equalize(img)     # Standardize lighting
    img = img / 255         # Normalize to [0, 1]
    return img
 
 
X_train = np.array(list(map(preprocessing, X_train)))
X_validation = np.array(list(map(preprocessing, X_validation)))
X_test = np.array(list(map(preprocessing, X_test)))
cv2.imshow("GrayScale Images", X_train[random.randint(0, len(X_train) - 1)])
 
############################### ADD DEPTH CHANNEL
X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], X_train.shape[2], 1)
X_validation = X_validation.reshape(X_validation.shape[0], X_validation.shape[1], X_validation.shape[2], 1)
X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], X_test.shape[2], 1)
 
############################### IMAGE AUGMENTATION
dataGen = ImageDataGenerator(
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.2,
    shear_range=0.1,
    rotation_range=10
)
dataGen.fit(X_train)
batches = dataGen.flow(X_train, y_train, batch_size=20)
X_batch, y_batch = next(batches)
 
# Show augmented samples
fig, axs = plt.subplots(1, 15, figsize=(20, 5))
fig.tight_layout()
for i in range(15):
    axs[i].imshow(X_batch[i].reshape(imageDimesions[0], imageDimesions[1]))
    axs[i].axis('off')
plt.show()
 
y_train = to_categorical(y_train, noOfClasses)
y_validation = to_categorical(y_validation, noOfClasses)
y_test = to_categorical(y_test, noOfClasses)
 
 
############################### CNN MODEL
def myModel():
    no_Of_Filters = 64
    size_of_Filter = (5, 5)
    size_of_Filter2 = (3, 3)
    size_of_pool = (2, 2)
    no_Of_Nodes = 512

    model = Sequential()
    model.add(Conv2D(no_Of_Filters, size_of_Filter,
                     input_shape=(imageDimesions[0], imageDimesions[1], 1),
                     activation='relu', padding='same'))
    model.add(Conv2D(no_Of_Filters, size_of_Filter, activation='relu', padding='same'))
    model.add(MaxPooling2D(pool_size=size_of_pool))
    model.add(Dropout(0.3))

    model.add(Conv2D(no_Of_Filters * 2, size_of_Filter2, activation='relu', padding='same'))
    model.add(Conv2D(no_Of_Filters * 2, size_of_Filter2, activation='relu', padding='same'))
    model.add(MaxPooling2D(pool_size=size_of_pool))
    model.add(Dropout(0.3))
    
    model.add(Conv2D(no_Of_Filters * 4, size_of_Filter2, activation='relu', padding='same'))
    model.add(Conv2D(no_Of_Filters * 4, size_of_Filter2, activation='relu', padding='same'))
    model.add(MaxPooling2D(pool_size=size_of_pool))
    model.add(Dropout(0.4))

    model.add(Flatten())
    model.add(Dense(no_Of_Nodes, activation='relu'))
    model.add(Dropout(0.5))
    model.add(Dense(no_Of_Nodes // 2, activation='relu'))
 
    # FIX: use 'learning_rate' instead of deprecated 'lr'
    model.compile(Adam(learning_rate=0.001),
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    return model
 
 
############################### TRAIN
model = myModel()
print(model.summary())
 
# FIX: use model.fit() instead of deprecated model.fit_generator()
history = model.fit(
    dataGen.flow(X_train, y_train, batch_size=batch_size_val),
    steps_per_epoch=steps_per_epoch_val,
    epochs=epochs_val,
    validation_data=(X_validation, y_validation),
    shuffle=True
)
 
############################### PLOT RESULTS
plt.figure(1)
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.legend(['training', 'validation'])
plt.title('Loss')
plt.xlabel('Epoch')
 
plt.figure(2)
plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.legend(['training', 'validation'])
plt.title('Accuracy')
plt.xlabel('Epoch')
plt.show()
 
score = model.evaluate(X_test, y_test, verbose=0)
print('Test Score:', score[0])
print('Test Accuracy:', score[1])
 
############################### SAVE MODEL
pickle_out = open("model_trained.p", "wb")
pickle.dump(model, pickle_out)
pickle_out.close()
 
cv2.waitKey(0)