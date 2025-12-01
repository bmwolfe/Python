Dataset: Gaming Habits Evaluator Dataset
Author: Brendon M. Wolfe
License: CC BY 4.0

---Accessing the Data---

For this project, the google drive has all necessary data to run the project:
https://drive.google.com/drive/folders/1wqyLEVFt6AA-iMqHyRtk-CEzFhKpns_W?usp=share_link

This includes the necessary numpy arrays, the saved models, the saved data, the full video sessions, and the summary csv files.
NOTE: When downloading data from the Google Drive everything comes in folder.
These folders correspond to empty folders in the project.
You will take the contents of the Google Drive folders and move them to their respective folders in the project.

The "checkpoints" folder in found in the root 5170 project folder.
The "processed", "sessions", and "summaries" folders are all, found within the "dataset_creation" folder

---Running the Project---

Once all data is added to the project you can proceed to the instructions below.

Setup the virtual environment

In the directory containing 5170 run this in the terminal:
python3 -m venv venv

To activate the venv for Mac/Linux run:
source venv/bin/activate

To activate the venv for Windows (PowerShell) run:
venv\Scripts\Activate

With the venv active run:
pip install --upgrade pip
pip install -r requirements.txt

---Preprocessing (if interested)---

In the main function if you want to run the code that breaks the raw sessions down into 5 second clips
and generates the csv files and numpy feature arrays you need to uncomment steps 1 and 2 and ensure that
the sessions from the sessions folder in Google Drive have been added to the project's sessions folder
inside of dataset_creation. You do not need any of the other Google Drive files in this case.
This can take hours so it is not recommended but it is available.

Now, you have 2 options for running the ML portion of this project.

Option 1 (recommended):
-Ensure the checkpoints files from the Google drive were moved to the checkpoints folder in this project.
-Ensure the summaries files from Google Drive were moved to the summaries folder in this project.
-Open the main file and ensure step 3 (alternative) and step 4 are uncommented.
-Step 3 alternative will load the existing data and models from the checkpoints folder and then step 4 tests the models.
(NOTE: Due to the dataset of sessions being small, the final decision tree classifier has 100% accuracy in classifying the sessions themselves.
To see a fresh classification report and confusion matrix for a larger dataset (the individual clips) you must go with option 2 as I ran out of time
to make it accessible for option 1. My apologies for that.)
-Run the project

Option 2:
-Ensure the content of the summaries and the processed folders in Google Drive have been added to their respective folders in the project.
-Open the main file and make sure steps 3 and 4 are uncommented.
-Ensure that step 3 (alternative) is commented out or it may overwrite the data.
-This will train the models and test them in one go but it may take around 3 hours in total.
-Testing results will vary as the augmentations made to the data for training are random.
-Run the project.
