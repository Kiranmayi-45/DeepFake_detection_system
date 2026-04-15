import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
import pandas as pd
import cv2
import os

# --- Model from notebook ---
class Model(nn.Module):
    def __init__(self, num_classes, latent_dim=2048, lstm_layers=1, hidden_dim=2048, bidirectional=False):
        super(Model, self).__init__()
        # Use newer weights parameter instead of pretrained=True
        model = models.resnext50_32x4d(weights=models.ResNeXt50_32X4D_Weights.DEFAULT)
        self.model = nn.Sequential(*list(model.children())[:-2])
        self.lstm = nn.LSTM(latent_dim, hidden_dim, lstm_layers, batch_first=True, bidirectional=bidirectional)
        self.relu = nn.LeakyReLU()
        self.dp = nn.Dropout(0.4)
        self.linear1 = nn.Linear(hidden_dim, num_classes)
        self.avgpool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        batch_size, seq_length, c, h, w = x.shape
        x = x.view(batch_size * seq_length, c, h, w)
        fmap = self.model(x)
        x = self.avgpool(fmap)
        x = x.view(batch_size, seq_length, 2048)
        x_lstm, _ = self.lstm(x)
        return fmap, self.dp(self.linear1(torch.mean(x_lstm, dim=1)))

# --- Dataset logic ---
class VideoDataset(Dataset):
    def __init__(self, csv_path, sequence_length=10, transform=None):
        self.df = pd.read_csv(csv_path)
        self.sequence_length = sequence_length
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        video_path = row['video_path']
        label = 1 if row['label'] == 'real' else 0
        
        frames = []
        cap = cv2.VideoCapture(video_path)
        while len(frames) < self.sequence_length:
            ret, frame = cap.read()
            if not ret:
                break
            if self.transform:
                frame = self.transform(frame)
            frames.append(frame)
        cap.release()
        
        if len(frames) == 0:
            return torch.zeros((self.sequence_length, 3, 112, 112)), label
            
        while len(frames) < self.sequence_length:
            frames.append(frames[-1])
            
        return torch.stack(frames), label

# --- Main Test ---
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Testing on device: {device}")
    
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((112, 112)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    dataset = VideoDataset('datasets/sample_test.csv', transform=transform)
    loader = DataLoader(dataset, batch_size=2, shuffle=True)
    
    model = Model(2).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-5)
    
    print("Starting a sample epoch...")
    model.train()
    for i, (inputs, targets) in enumerate(loader):
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        _, outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        print(f"Batch {i+1} Loss: {loss.item():.4f}")
    
    print("Sample run completed successfully!")

if __name__ == "__main__":
    main()
