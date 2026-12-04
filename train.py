import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader

from model import PreActResNet18
from dataset import NoisyCIFAR10





def train_one_epoch(model, train_loader,optimizer, criterion, device):
    running_loss = 0.0
    correct = 0
    total = 0

    model.train()

    for images, labels, indices, clean_labels, is_noisy in train_loader:
        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()   
        logits, features = model(images) 
        loss = criterion(logits, labels)   
        loss.backward()   
        optimizer.step()   

        running_loss += loss.item()

        predictions = logits.argmax(dim=1)

        total += labels.size(0)
        correct += (predictions == labels).sum().item()

    epoch_loss = running_loss / len(train_loader)
    epoch_accuracy = 100.0 * correct / total

    return epoch_loss, epoch_accuracy



def evaluate(model, test_loader, criterion, device):
    running_loss = 0.0
    correct = 0
    total = 0

    model.eval()
    torch.no_grad()

    for images, labels, indices, clean_labels, is_noisy in test_loader:
            images = images.to(device)
            labels = labels.to(device)  
            logits, features = model(images) 
            loss = criterion(logits, labels)      
    
            running_loss += loss.item()
    
            predictions = logits.argmax(dim=1)

            total += labels.size(0)
            correct += (predictions == labels).sum().item()

    test_loss = running_loss / len(test_loader)
    test_accuracy = 100.0 * correct / total
    return test_loss, test_accuracy



def train_model(model, train_loader, test_loader, optimizer, criterion, scheduler, num_epochs, device):
    learning_history = {"epoch_loss":[],"epoch_accuracy":[],"test_loss":[],"test_accuracy":[]}
    for epoch in range(num_epochs):
        epoch_loss, epoch_accuracy = train_one_epoch(model, train_loader,optimizer, criterion, device)
        test_loss, test_accuracy = evaluate(model, test_loader, criterion, device)
        if scheduler:
            scheduler.step()
        learning_history["train_loss"].append(epoch_loss)
        learning_history["train_accuracy"].append(epoch_accuracy)
        learning_history["test_loss"].append(test_loss)
        learning_history["test_accuracy"].append(test_accuracy)
    
    return learning_history



def save_checkpoint(model, optimizer, epoch, history, path):
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "history": history
    }

    torch.save(checkpoint, path)
        


def load_checkpoint(model, optimizer, path, device):
    checkpoint = torch.load(
        path,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    epoch = checkpoint["epoch"]
    history = checkpoint["history"]


    return model, optimizer, epoch, history


