import torch
import timm
import os
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from safetensors.torch import load_file # Required to read the file

# --- CONFIGURATION ---
DATASET_FOLDER = 'Dataset_Frames' 
MODEL_SAVE_NAME = 'deepfake_model.pth'
PRETRAINED_FILE = 'pretrained_vit.safetensors' # The file we just downloaded manually
NUM_EPOCHS = 5

def get_model_offline():
    print("Building model structure...")
    # 1. Create the model skeleton (pretrained=False so it doesn't download)
    model = timm.create_model('vit_tiny_patch16_224', pretrained=False, num_classes=2)
    
    # 2. Load the weights manually from our local file
    print(f"Loading weights from {PRETRAINED_FILE}...")
    if not os.path.exists(PRETRAINED_FILE):
        raise FileNotFoundError(f"Missing {PRETRAINED_FILE}. Run download_mode.py first!")

    # Load the safetensors file
    state_dict = load_file(PRETRAINED_FILE)
    
    # 3. Filter out the 'Head' (The last layer)
    # The downloaded model has 1000 classes (ImageNet). We need 2 (Fake/Real).
    # We delete the last layer weights so PyTorch creates a fresh one for us.
    if 'head.weight' in state_dict:
        del state_dict['head.weight']
        del state_dict['head.bias']
        print("Removed original 1000-class classification head.")

    # 4. Inject weights into our model
    # strict=False allows us to load the body while ignoring the missing head
    model.load_state_dict(state_dict, strict=False)
    
    return model

def train():
    # --- DATA PREPARATION ---
    print("Loading images...")
    if not os.path.exists(DATASET_FOLDER):
        print(f"ERROR: Folder '{DATASET_FOLDER}' not found.")
        return

    data_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    train_dataset = datasets.ImageFolder(root=DATASET_FOLDER, transform=data_transform)
    # num_workers=0 is safer for Windows
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=0)
    
    print(f"Found {len(train_dataset)} images. Classes: {train_dataset.classes}")

    # --- MODEL SETUP ---
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Training on device: {device}")
    
    # Use our new offline loader
    model = get_model_offline().to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
    criterion = torch.nn.CrossEntropyLoss()

    # --- TRAINING LOOP ---
    print("Starting Training Loop...")
    for epoch in range(NUM_EPOCHS): 
        running_loss = 0.0
        for i, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            
            if i % 20 == 0:
                print(f"  Epoch {epoch+1}, Batch {i}, Loss: {loss.item():.4f}")
            
        print(f"Epoch {epoch+1}/{NUM_EPOCHS} Complete. Average Loss: {running_loss/len(train_loader):.4f}")

    # SAVE
    torch.save(model.state_dict(), MODEL_SAVE_NAME)
    print(f"Success! Model saved as '{MODEL_SAVE_NAME}'")

if __name__ == "__main__":
    train()
