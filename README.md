# PyTorch vs TensorFlow Comparison 

Project for Selected Topics of Intelligent Systems.<br>

Compares PyTorch and TensorFlow on an image classification task for cats and dogs. Trains the same neural network architecture in both frameworks and then tests the resulting models on a separate test dataset. Also provides the option to classify custom images of cats and dogs.

## Setup

Create virtual environment and install from requirements.txt via pip:<br>
 `pip install -r requirements.txt`

Make sure you have your Kaggle Credentials as .json in:<br>
 `C:\Users\ur_user\.kaggle`

To download images from Kaggle run:<br>
`python main.py --download`

Alternatively download them here:<br>
https://www.kaggle.com/datasets/bhavikjikadara/dog-and-cat-classification-dataset

## Run

| Framework   | Train                       | Test                    | Classify                     |
|-------------|-----------------------------|-----------------------------|------------------------------|
| PyTorch     | `python main.py --py_train` | `python main.py --py_test` | `python main.py --py_class` |
| TensorFlow  | `python main.py --tf_train` | `python main.py --tf_test` | `python main.py --tf_class` |

1) Train the network first. This will save a model in the Model/ folder.<br>
2) Test the model using the test dataset to determine its accuracy. <br>
3) All information and logs will be saved in the Log/ folder. <br>
4) To classify your own images, place them in the Data/user_input/ folder and then run the classification commands.
