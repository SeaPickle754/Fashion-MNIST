import torch
import torchvision


#validates an individual model
def validateModel(model, test_loader, device):
    correct = 0
    total = 0
    model.eval()
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            preds = torch.argmax(outputs, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return correct/total


def validateModels(models, test_loader, device):
    correct = 0
    total = 0
    for model_ in models:
        model_.eval()

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)

            logits = torch.zeros(images.size(0), 10, device=device)

            for model_ in models:
                logits += model_(images)

            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    acc = 100 * correct / total
    print(f"Validation Accuracy: {acc:.2f}%")
    return correct/total
def saveCommittee(models, modelName):
    for i in models:
        i.eval()

        torch.save(i.state_dict(), f"{modelName}/{modelName}_{models.index(i)}.pth")
        print(f"Saved Model as {modelName}/{modelName}_{models.index(i)}.pth")

def saveTrainingData(modelName, training_data, test_data):
    with open(f"{modelName}/{modelName}.csv","a+") as f:
       f.write("Epoch,Training Accuracy,Testing Accuracy\n")
       for i in range(0,len(training_data)):
           f.write(f"{i},{training_data[i]},{test_data[i]}\n")

