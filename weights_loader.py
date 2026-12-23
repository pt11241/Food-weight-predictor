import os
import gdown

MODELS_DIR = "models"

MODELS = {
    "YOLOv12XL.pt" : "1hjCAe3Dg60z0WSAgs6yylpUK5FJo7VkV", 
    "supernet.onnx": "16JAmNLDDz98AwctRcZIwkkYyKj4Y1ewE",
    "supernet.onnx.data": "1dGM91BELECrJo71ZF5q-NgWjeaNYbosS"
}

def download_from_gdrive():
    if not os.path.exists(MODELS_DIR):
        os.makedirs(MODELS_DIR)
        print(f"Создана директория: {MODELS_DIR}")

    for filename, file_id in MODELS.items():
        destination = os.path.join(MODELS_DIR, filename)
        
        if not os.path.exists(destination):
            print(f"--- Начало скачивания {filename} ---")
            
            url = f'https://drive.google.com/uc?id={file_id}'
            
            gdown.download(url, destination, quiet=False)
            
            print(f"--- {filename} успешно загружен! ---")
        else:
            print(f"Файл {filename} уже существует, пропускаю.")

if __name__ == "__main__":
    download_from_gdrive()
