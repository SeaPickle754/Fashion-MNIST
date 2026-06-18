# Boiler Plate #

Personal use only. Not intended for anything else.

# Usage #

This works on my linux machine:

'python3 -m venv (Name of Project)'

'source (Name of Project)/bin/activate'

'pip install -r requirements.txt'

that gets the model setup. To train, run the train.py script. It is setup to train the CIFAR-10
dataset right now. Predict.py takes in a cmdline argument to try to run the model against a provided image.
