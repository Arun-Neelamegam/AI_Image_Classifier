import torch
import mlflow
import mlflow.pytorch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.optim as optim
from model import get_model

mlflow.set_tracking_uri("./mlruns")

# Config
DATA_DIR = "data/train"
BATCH_SIZE = 32
EPOCHS = 5
LR = 0.001

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Transforms
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

dataset = datasets.ImageFolder(DATA_DIR, transform=transform)
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

model = get_model(num_classes=len(dataset.classes)).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LR)

with mlflow.start_run():

    # ✅ log params ONCE
    mlflow.log_param("epochs", EPOCHS)
    mlflow.log_param("learning_rate", LR)
    mlflow.log_param("batch_size", BATCH_SIZE)

    for epoch in range(EPOCHS):
        running_loss = 0.0
        
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()

        # ✅ average loss
        epoch_loss = running_loss / len(dataloader)

        print(f"Epoch {epoch+1}, Loss: {epoch_loss:.4f}")

        # ✅ log metric
        mlflow.log_metric("loss", epoch_loss, step=epoch)

    # ✅ log model
    mlflow.pytorch.log_model(model, "model")