# Import libraries
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

import numpy as np
import matplotlib.pyplot as plt

# =========================
# Device configuration
# =========================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# =========================
# Load & preprocess MNIST
# =========================
# Resize to 32x32 and normalize to [0, 1]
transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),           # converts to [0, 1] float32
])

train_dataset = datasets.MNIST(root='./data', train=True,  download=True, transform=transform)
test_dataset  = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader  = DataLoader(test_dataset,  batch_size=32, shuffle=False)

print(f"Train samples: {len(train_dataset)}")
print(f"Test  samples: {len(test_dataset)}")

# =========================
# Define LeNet-5 model
# =========================
class LeNet5(nn.Module):
    def __init__(self):
        super(LeNet5, self).__init__()

        # C1 – Convolution Layer
        self.c1 = nn.Conv2d(in_channels=1, out_channels=6,
                            kernel_size=5, stride=1, padding=0)

        # S2 – Pooling Layer
        self.s2 = nn.MaxPool2d(kernel_size=2, stride=2)

        # C3 – Convolution Layer
        self.c3 = nn.Conv2d(in_channels=6, out_channels=16,
                            kernel_size=5, stride=1, padding=0)

        # S4 – Pooling Layer
        self.s4 = nn.MaxPool2d(kernel_size=2, stride=2)

        # C5 – Convolution Layer (produces 1×1 feature maps for 32×32 input)
        self.c5 = nn.Conv2d(in_channels=16, out_channels=120,
                            kernel_size=5, stride=1, padding=0)

        # F6 – Fully Connected Layer
        self.f6 = nn.Linear(120, 84)

        # Output Layer
        self.output = nn.Linear(84, 10)

        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.c1(x))   # -> (B, 6,  28, 28)
        x = self.s2(x)              # -> (B, 6,  14, 14)
        x = self.relu(self.c3(x))   # -> (B, 16, 10, 10)
        x = self.s4(x)              # -> (B, 16,  5,  5)
        x = self.relu(self.c5(x))   # -> (B, 120, 1,  1)
        x = x.view(x.size(0), -1)  # flatten -> (B, 120)
        x = self.relu(self.f6(x))   # -> (B, 84)
        x = self.output(x)          # -> (B, 10)
        return x                    # raw logits (use CrossEntropyLoss)


model = LeNet5().to(device)
print(model)

# Count parameters
total_params = sum(p.numel() for p in model.parameters())
print(f"Total parameters: {total_params:,}")

# =========================
# Compile / configure model
# =========================
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.0001)

# =========================
# Train model
# =========================
EPOCHS = 4

train_losses, val_losses = [], []
train_accs,   val_accs   = [], []

for epoch in range(EPOCHS):
    # ---- Training ----
    model.train()
    running_loss, correct, total = 0.0, 0, 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs, 1)
        correct += (predicted == labels).sum().item()
        total   += labels.size(0)

    epoch_loss = running_loss / total
    epoch_acc  = correct / total
    train_losses.append(epoch_loss)
    train_accs.append(epoch_acc)

    # ---- Validation ----
    model.eval()
    val_loss, val_correct, val_total = 0.0, 0, 0

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            val_loss    += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            val_correct += (predicted == labels).sum().item()
            val_total   += labels.size(0)

    val_epoch_loss = val_loss / val_total
    val_epoch_acc  = val_correct / val_total
    val_losses.append(val_epoch_loss)
    val_accs.append(val_epoch_acc)

    print(f"Epoch [{epoch+1}/{EPOCHS}]  "
          f"Train Loss: {epoch_loss:.4f}  Train Acc: {epoch_acc:.4f}  |  "
          f"Val Loss: {val_epoch_loss:.4f}  Val Acc: {val_epoch_acc:.4f}")

# =========================
# Evaluate model
# =========================
model.eval()
test_loss, test_correct, test_total = 0.0, 0, 0

with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        test_loss    += loss.item() * images.size(0)
        _, predicted  = torch.max(outputs, 1)
        test_correct += (predicted == labels).sum().item()
        test_total   += labels.size(0)

print(f"\nTest Loss:     {test_loss / test_total:.4f}")
print(f"Test Accuracy: {test_correct / test_total:.4f}")

# =========================
# Predict a random image
# =========================
img_index = np.random.randint(0, len(test_dataset))
test_image, test_label = test_dataset[img_index]   # tensor (1, 32, 32)

model.eval()
with torch.no_grad():
    input_tensor = test_image.unsqueeze(0).to(device)  # (1, 1, 32, 32)
    output = model(input_tensor)
    predicted_class = torch.argmax(output, dim=1).item()

plt.figure(figsize=(5, 5))
plt.imshow(test_image.squeeze().numpy(), cmap='gray')
plt.title(f"Real Class: {test_label}\nPredicted Class: {predicted_class}")
plt.colorbar()
plt.grid(False)
plt.show()

# =========================
# Visualize conv/pool layers
# =========================
def visualize_layer(layer_output: torch.Tensor, title: str):
    """Display all feature maps from a single layer output (1, C, H, W)."""
    n_filters = layer_output.shape[1]
    fig, axes = plt.subplots(1, n_filters, figsize=(20, 20))
    for i in range(n_filters):
        axes[i].imshow(layer_output[0, i].cpu().numpy(), cmap='gray')
        axes[i].set_title(f'Filter {i+1}')
        axes[i].axis('off')
    plt.suptitle(title)
    plt.show()


# Build intermediate models using hooks
activations = {}

def make_hook(name):
    def hook(module, input, output):
        activations[name] = output.detach()
    return hook

# Register hooks on the layers we want to visualise
hooks = [
    model.c1.register_forward_hook(make_hook('c1')),
    model.s2.register_forward_hook(make_hook('s2')),
    model.c3.register_forward_hook(make_hook('c3')),
]

model.eval()
with torch.no_grad():
    _ = model(input_tensor)

# Remove hooks
for h in hooks:
    h.remove()

visualize_layer(activations['c1'], "C1 – First Convolution Layer")
visualize_layer(activations['s2'], "S2 – First Pooling Layer")
visualize_layer(activations['c3'], "C3 – Second Convolution Layer")

# =========================
# Export to ONNX
# =========================
onnx_path = "lenet5_pyt.onnx"

# Dummy input matching the model's expected shape: (batch, channels, H, W)
dummy_input = torch.randn(1, 1, 32, 32).to(device)

torch.onnx.export(
    model,
    dummy_input,
    onnx_path,
    export_params=True,          # store trained weights
    opset_version=17,            # stable, widely-supported opset
    do_constant_folding=True,    # optimise constant expressions
    input_names=['input'],
    output_names=['output'],
    dynamic_axes={               # allow variable batch size at inference
        'input':  {0: 'batch_size'},
        'output': {0: 'batch_size'},
    }
)

print(f"\nONNX model saved to: {onnx_path}")

# ---- Optional: verify the exported graph ----
try:
    import onnx
    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)
    print("ONNX model check passed ✓")
except ImportError:
    print("Install 'onnx' to verify the exported model: pip install onnx")
