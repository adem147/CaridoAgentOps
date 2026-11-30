import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader, TensorDataset

class TransformerCNN(nn.Module):
    def __init__(self, input_dim, num_classes=2):
        super(TransformerCNN, self).__init__()
        # CNN part
        self.conv = nn.Conv1d(1, 16, kernel_size=3, padding=1)

        # Transformer part
        encoder_layer = nn.TransformerEncoderLayer(d_model=16, nhead=2, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)

        self.fc = nn.Linear(16 * input_dim, num_classes)

    def forward(self, x):
        x = x.unsqueeze(1) # [batch, 1, input_dim]
        x = F.relu(self.conv(x)) # [batch, 16, input_dim]
        x = x.permute(0, 2, 1) # [batch, input_dim, 16] for transformer
        x = self.transformer(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x

class AudioTransformerCNN:
    def __init__(
        self,
        input_dim,
        num_classes=2,
        learning_rate=0.001,
        epochs=10,
        batch_size=128,
    ):
        if epochs < 1:
            raise ValueError("epochs must be at least 1")
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = TransformerCNN(input_dim, num_classes).to(self.device)
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size

    def train(self, X, y):
        X_tensor = torch.as_tensor(X, dtype=torch.float32)
        y_tensor = torch.as_tensor(y, dtype=torch.long)
        class_counts = np.bincount(y_tensor.numpy(), minlength=self.num_classes)
        if np.any(class_counts == 0):
            raise ValueError("Training data must include every model class")
        class_weights = len(y_tensor) / (self.num_classes * class_counts)
        weights_tensor = torch.as_tensor(class_weights, dtype=torch.float32, device=self.device)
        train_loader = DataLoader(
            TensorDataset(X_tensor, y_tensor),
            batch_size=self.batch_size,
            shuffle=True,
        )

        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)
        criterion = nn.CrossEntropyLoss(weight=weights_tensor)

        self.model.train()
        for _ in range(self.epochs):
            for X_batch, y_batch in train_loader:
                optimizer.zero_grad(set_to_none=True)
                outputs = self.model(X_batch.to(self.device))
                loss = criterion(outputs, y_batch.to(self.device))
                loss.backward()
                optimizer.step()

    def predict(self, X):
        self.model.eval()
        with torch.no_grad():
            X_tensor = torch.as_tensor(X, dtype=torch.float32, device=self.device)
            outputs = self.model(X_tensor)
            return torch.argmax(outputs, dim=1).cpu().numpy()
