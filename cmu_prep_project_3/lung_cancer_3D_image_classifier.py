from medmnist import NoduleMNIST3D 
import numpy as np
import torchvision.transforms as transforms
import torch.utils.data as data
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve


transform = transforms.Compose([transforms.ToTensor()]) #create a transform that converts the images to tensors

#split and transform the imported data
train_ds = NoduleMNIST3D(split="train", download=True)
val_ds = NoduleMNIST3D(split="val", download=True)
test_ds = NoduleMNIST3D(split="test", download=True)

#look at data
#print(len(train_ds), len(val_ds), len(test_ds))
#img, label = train_ds[0]
#print(img.shape, img.dtype, label)
#print(np.unique(train_ds.labels, return_counts=True))
#print(train_ds.info["label"])
print(np.unique(val_ds.labels, return_counts=True))
print(np.unique(test_ds.labels, return_counts=True))

#create dataloaders for the dataset
train_loader = data.DataLoader(train_ds, batch_size=32, shuffle=True)
val_loader = data.DataLoader(val_ds, batch_size=32, shuffle=False)
test_loader = data.DataLoader(test_ds, batch_size=32, shuffle=False)

#get info in one instance of the training dataset
img, label = next(iter(train_loader))
#print(img.shape, img.dtype)
#print(img.min().item(), img.max().item())
#print(label.shape, label.dtype)

class CNN3DModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv3d(1, 8, kernel_size=3, padding=1)
        self.conv2 = nn.Conv3d(8, 16, kernel_size=3, padding=1)
        self.pool = nn.MaxPool3d(2)
        self.fc = nn.Linear(16*7*7*7, 1)

    def forward(self, x):
        #print("Input shape:", x.shape)
        x = self.pool(torch.relu(self.conv1(x)))
        #print("After block1 shape:", x.shape)
        x = self.pool(torch.relu(self.conv2(x)))
        #print("After block2 shape:", x.shape)
        x = x.flatten(1)
        #print("After flatten shape:", x.shape)
        return self.fc(x)
    
model = CNN3DModule()
out = model(img.float())
#print(out.shape)
#print(sum(p.numel() for p in model.parameters()))

criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

n_epochs = 20
best_val_loss = float("inf")
best_epoch = 0
best_state = None

for epoch in range(n_epochs):
    model.train()
    running_loss = 0.0

    for imgs, labels in train_loader:
        labels = labels.float()
        logits = model(imgs.float())
        loss = criterion(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * imgs.size(0)

    epoch_loss = running_loss / len(train_ds)
    #if (epoch + 1) % 10 == 0 or epoch == 0:
        #print(f"Epoch {epoch+1}, Training Loss: {epoch_loss:.4f}")

    model.eval()
    val_running = 0.0
    with torch.no_grad():
        for imgs, labels in val_loader:
            val_running += criterion(model(imgs.float()), labels.float()).item() * imgs.size(0)
    val_loss = val_running / len(val_ds)

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_epoch = epoch + 1
        best_state = {k: v.clone() for k, v in model.state_dict().items()}

    #print(f"Epoch {epoch+1}: train {epoch_loss:.4f}  val {val_loss:.4f}")


model.load_state_dict(best_state)
print("best epoch:", best_epoch, " best val loss:", round(best_val_loss, 4))

def evaluate(data_loader):
    model.eval()
    all_probs, all_labels = [], []
    with torch.no_grad():
        for imgs, labels in data_loader:
            all_probs.append(torch.sigmoid(model(imgs.float())))
            all_labels.append(labels)
        
        prob = torch.cat(all_probs).numpy().ravel()
        label = torch.cat(all_labels).numpy().ravel()
        pred = (prob >= 0.5).astype(int)

        cm = confusion_matrix(label, pred, labels=[0, 1])
        acc = (pred==label).mean()
        mal_caught = cm[1,1] / cm[1].sum()
        ben_caught = cm[0,0] / cm[0].sum()
        auc = roc_auc_score(label, prob)
        return acc , mal_caught, ben_caught, auc, cm
    
for name, loader in [("Train", train_loader), ("Val", val_loader), ("Test", test_loader)]:
    acc, mal, ben, auc, cm = evaluate(loader)
    print(f"{name} - Accuracy: {acc:.4f}, Malignant caught: {mal:.4f}, Benign caught: {ben:.4f}, AUC: {auc:.4f}")


#find right cutoff
def get_probs(loader):
    model.eval()
    probs, trues = [], []
    with torch.no_grad():
        for imgs, labels in loader:
            probs.append(torch.sigmoid(model(imgs.float())))
            trues.append(labels)
    return torch.cat(probs).numpy().ravel(), torch.cat(trues).numpy().ravel()

val_prob, val_true = get_probs(val_loader)
fpr, tpr, thr = roc_curve(val_true, val_prob)
best_thr = thr[(tpr - fpr).argmax()]
print("chosen cutoff:", round(float(best_thr), 3))

test_prob, test_true = get_probs(test_loader)
for t in [0.5, best_thr]:
    pred = (test_prob > t).astype(int)
    cm = confusion_matrix(test_true, pred, labels=[0, 1])
    print(round(float(t), 3), "acc", round((pred == test_true).mean(), 3),
          "malignant caught", round(cm[1, 1] / cm[1].sum(), 3),
          "benign caught", round(cm[0, 0] / cm[0].sum(), 3))
