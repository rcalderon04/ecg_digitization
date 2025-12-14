import torch
import cv2
import numpy as np
from torchvision import transforms
from src.model import ECGModel
from src.preprocess import segment_leads, correct_deformation, remove_grid, normalize_image, estimate_units

class ECGConverter:
    def __init__(self, model_path: str = None, device: str = 'cuda', config: dict = None):
        """
        Initialize the ECG Converter with a trained model.
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        # Default config if not provided
        self.hidden_dim = config.get('hidden_dim', 512) if config else 512
        self.dropout_rate = config.get('dropout_rate', 0.0) if config else 0.0 # Dropout irrelevant for inference but needed for init
        self.seq_len = config.get('seq_len', 5000) if config else 5000
        
        self.model = ECGModel(
            num_leads=12,
            seq_len=self.seq_len,
            hidden_dim=self.hidden_dim,
            dropout_rate=self.dropout_rate
        ).to(self.device)
        
        if model_path:
            self.load_weights(model_path)
            
        self.model.eval()
        
        # Define transform (must match training)
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def load_weights(self, model_path):
        state_dict = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(state_dict)
        print(f"Model weights loaded from {model_path}")

    def preprocess(self, image: np.ndarray) -> torch.Tensor:
        """
        Apply the full preprocessing pipeline.
        """
        # Modular Preprocessing
        image = normalize_image(image)
        image = correct_deformation(image)
        image = remove_grid(image)
        # scale = estimate_units(image) # Unused for now
        
        # Tensor transformation
        if self.transform:
            image_tensor = self.transform(image)
        else:
            image_tensor = transforms.ToTensor()(image)
            
        # Add batch dimension
        return image_tensor.unsqueeze(0).to(self.device)

    def convert(self, image_path: str, target_fs: int = None) -> np.ndarray:
        """
        Convert an ECG image file to a time-series signal.
        
        Returns:
            np.ndarray: Shape (12, seq_len)
        """
        # Load Image
        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"Image not found: {image_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Preprocess
        input_tensor = self.preprocess(image)
        
        # Inference
        with torch.no_grad():
            output_flat = self.model(input_tensor)
            
        # Reshape output (Batch, Leads*SeqLen) -> (12, SeqLen)
        output_signal = output_flat.view(12, self.seq_len).cpu().numpy()
        
        # Post-processing: Resample if target_fs is provided
        if target_fs:
             # Assuming internal model runs at 500Hz for 10s = 5000 samples
             original_fs = self.seq_len // 10 
             output_signal = resample_signal(output_signal, original_fs, target_fs)
        
        return output_signal
    
from src.postprocess import resample_signal
