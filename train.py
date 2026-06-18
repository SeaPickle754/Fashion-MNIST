import dataset
import random
import time
import model
from torch.utils.data import DataLoader
import struct
import torchvision.transforms as transforms
import numpy as np
import torch
import torch.nn as nn
import dataset
import os
# various abstracted functions
import util

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using: ", device)

DATASET = "zalando-datasets/fashion_mnist"
MODEL_NAME = "communal9_fashion"
# this is fixed for now as learning_rates only has 3 members
# TODO: fix this
NUM_MODELS = 3
epochs = 25

# if the output dir doesnt exist we make it
os.makedirs(MODEL_NAME, exist_ok=True)


print("loading train dataset...")
train_dataset = dataset.HFDataset(
    DATASET,
    split="train",
    image_column="image",
    label_column="label",
    transform=transforms.Compose([
        transforms.Resize((28, 28)),  # optional
        transforms.RandomAffine(
            degrees = 15,
            translate = (0.1, 0.1),
            scale=(0.9,1.1),
        ),
        transforms.ToTensor(),

        transforms.Normalize((0.2860,), (0.3530,)),
    ])
)
print("Done.")
train_size = len(train_dataset)
print(f"Training Dataset Size: {train_size}")

print("Loading test dataset...", end="")
test_dataset = dataset.HFDataset(
    DATASET,
    split="test",
    image_column="image",
    label_column="label",
    transform=transforms.Compose([
        transforms.Resize((28, 28)),  # optional
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,)),
        ])
)
print("Done.")


categories = set(train_dataset.dataset["label"])
print(f"Detected {len(categories)} Categories.")

# i think largely unnesasary
# due to large size of datasets it can slow down running quite
# a lot. Skipping.
print("Checking for NULL dataset fields...", end = "")
for i in range(0):#(len(train_dataset)):
    image, label = train_dataset[i]

    if image is None:
        print(f"Image is None at index {i}")
        break

    if label is None:
        print(f"Label is None at index {i}")
        break
print("SKIPPED")

print("Loading Datasets...", end="")
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
print("Done!")
print("Creating Model...")

# add a higher penalty for misclassifing some items
weights = torch.tensor([
    1.1,  # T-shirt/top
    1.0,  # Trouser
    1.1,  # Pullover
    1.0,  # Dress
    1.1,  # Coat
    1.0,  # Sandal
    1.1,  # Shirt
    1.0,  # Sneaker
    1.0,  # Bag
    1.0,  # Ankle boot
], device=device)

loss_fn = nn.CrossEntropyLoss(weight=weights)

learning_rates = [1e-3, 5e-4, 2e-3]
# create the optimizer array for each model
# use varying learning rates
random.seed(time.time())
training_accuracy = []
test_accuracy = []
models = []
for seed in range(NUM_MODELS):
    torch.manual_seed(random.random())
    models.append(model.SimpleNN().to(device))

optimizers = [torch.optim.AdamW(i.parameters(), lr=learning_rates[models.index(i)]) for i in models]

schedulers = [torch.optim.lr_scheduler.CosineAnnealingLR(
    i,
    T_max=epochs
) for i in optimizers ] 

print(f"Using {epochs} epoches.")

for epoch in range(epochs):
    print(f"Starting Epoch: {epoch+1}")
    for i in models:
        i.train()
    total_loss = 0
    minLoss = 10
    startTime = time.time()
    for images, labels in train_loader:
        
        #send to CUDA cores for faster training
        images=images.to(device)
        labels=labels.to(device)
        for index, model_ in enumerate(models):

            outputs = model_(images)
            loss = loss_fn(outputs, labels)

            optimizers[index].zero_grad()
            loss.backward()
            optimizers[index].step()

            total_loss += loss.item()
            if loss.item() < minLoss:
                minLoss = loss.item()
    endTime = time.time()
    print(f"Epoch {epoch+1}/{epochs} Finished, Loss: {total_loss:.4f}") 
    print(f"Min. Per item loss: {round(minLoss,4)}")
    print(f"Average Per Item Loss: {round((total_loss)/len(train_dataset), 6)}")
    print(f"Time Elapsed: {round(endTime-startTime,2)} seconds. ")
    for scheduler in schedulers: 
        scheduler.step()
    for i in range(0, len(models)):
        accuracy = util.validateModel(models[i], test_loader, device)
        print(f"model{i} accuracy: {accuracy*100}")
    print(f"Evaluating Commitee against test Dataset...")
    # check the validation accuracy of the model on the current epoch
    # against the test dataset
    test_accuracy.append(util.validateModels(models, test_loader, device))
    print("Evaluating Committee against training dataset...")
    training_accuracy.append(util.validateModels(models, train_loader, device))
   # finished epoches: Save models and validate
util.saveCommittee(models, MODEL_NAME)

for i in range(0, len(models)):
    accuracy = util.validateModel(models[i], test_loader, device)
    print(f"model{i} accuracy: {accuracy*100}")
print(f"{util.validateModels(models, test_loader, device)*100}% accuracy overall")
util.saveTrainingData(MODEL_NAME, training_accuracy, test_accuracy)

