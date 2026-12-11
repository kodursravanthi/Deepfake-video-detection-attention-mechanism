import requests
import os

# Direct link to the official timm ViT-Tiny model
url = "https://huggingface.co/timm/vit_tiny_patch16_224.augreg_in21k_ft_in1k/resolve/main/model.safetensors"
filename = "pretrained_vit.safetensors"

def download_file():
    print(f"Downloading {filename}...")
    print("This is approx 22MB. Please wait...")
    
    response = requests.get(url, stream=True)
    if response.status_code == 200:
        with open(filename, 'wb') as f:
            for chunk in response.iter_content(chunk_size=1024):
                if chunk:
                    f.write(chunk)
        print("Download Complete!")
        print(f"File saved to: {os.path.abspath(filename)}")
    else:
        print(f"Error downloading: Status Code {response.status_code}")

if __name__ == "__main__":
    download_file()
