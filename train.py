import os
import argparse
import json
import datetime
import shutil
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
from src.dataset import ECGDataset
from src.model import ECGModel
from src.metric import calculate_snr

def load_config(args):
    """
    Load configuration from JSON file and override with CLI arguments.
    """
    config = {
        'data_dir': '../data',
        'batch_size': 16,
        'learning_rate': 0.001,
        'num_epochs': 10,
        'hidden_dim': 512,
        'dropout_rate': 0.2,
        'seq_len': 5000,
        'experiment_name': 'baseline'
    }
    
    # Load from JSON if provided
    if args.config and os.path.exists(args.config):
        with open(args.config, 'r') as f:
            json_config = json.load(f)
            config.update(json_config)
            print(f"Loaded configuration from {args.config}")
    
    # Override with CLI args if they are not None (meaning user specified them)
    # Note: This requires setting default=None in argparse for overrideable args
    if args.data_dir: config['data_dir'] = args.data_dir
    if args.batch_size: config['batch_size'] = args.batch_size
    if args.learning_rate: config['learning_rate'] = args.learning_rate
    if args.num_epochs: config['num_epochs'] = args.num_epochs
    if args.hidden_dim: config['hidden_dim'] = args.hidden_dim
    if args.dropout_rate: config['dropout_rate'] = args.dropout_rate
    if args.seq_len: config['seq_len'] = args.seq_len
    if args.experiment_name: config['experiment_name'] = args.experiment_name
    
    return config

def setup_experiment(config):
    """
    Create run directory and save configuration.
    """
    timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    run_name = f"{timestamp}_{config['experiment_name']}"
    run_dir = os.path.join("runs", run_name)
    os.makedirs(run_dir, exist_ok=True)
    
    # Save config
    with open(os.path.join(run_dir, 'config.json'), 'w') as f:
        json.dump(config, f, indent=4)
        
    return run_dir

def train(config, run_dir):
    # Device configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    print(f"Experiment Output Directory: {run_dir}")

    # Hyperparameters
    batch_size = config['batch_size']
    learning_rate = config['learning_rate']
    num_epochs = config['num_epochs']
    seq_len = config['seq_len']
    
    # Data Transformations
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)), # ResNet standard input
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Load Dataset
    data_dir = config['data_dir']
    csv_file = os.path.join(data_dir, 'train.csv')
    
    if not os.path.exists(csv_file):
        print(f"Error: Data file {csv_file} not found. Please download data first.")
        return

    dataset = ECGDataset(data_dir=data_dir, csv_file=csv_file, transform=transform)
    
    # Split Dataset
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    # Model
    model = ECGModel(
        num_leads=12, 
        seq_len=seq_len, 
        hidden_dim=config['hidden_dim'], 
        dropout_rate=config['dropout_rate']
    ).to(device)
    
    # Loss and Optimizer
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    # Metrics Logging
    metrics = {'train_loss': [], 'val_loss': [], 'val_snr': []}
    
    # Training Loop
    best_loss = float('inf')
    best_snr = float('-inf')
    
    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0
        
        for i, (images, labels) in enumerate(train_loader):
            images = images.to(device)
            labels = labels.to(device)
            
            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            # Backward and optimize
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            
            if (i+1) % 10 == 0:
                print(f'Epoch [{epoch+1}/{num_epochs}], Step [{i+1}/{len(train_loader)}], Loss: {loss.item():.4f}')
        
        avg_train_loss = train_loss / len(train_loader)
        metrics['train_loss'].append(avg_train_loss)
        
        # Validation
        val_loss, val_snr = validate(model, val_loader, criterion, device)
        metrics['val_loss'].append(val_loss)
        metrics['val_snr'].append(val_snr)
        
        print(f'Epoch [{epoch+1}/{num_epochs}], Train Loss: {avg_train_loss:.4f}, Val Loss: {val_loss:.4f}, Val SNR: {val_snr:.4f}')
        
        # Update metrics file
        with open(os.path.join(run_dir, 'metrics.json'), 'w') as f:
            json.dump(metrics, f, indent=4)

        # Save best model based on SNR
        if val_snr > best_snr:
            best_snr = val_snr
            torch.save(model.state_dict(), os.path.join(run_dir, 'best_model.pth'))
            print("Saved Best Model (Highest SNR)")
            
        # Save checkpoint last model
        torch.save(model.state_dict(), os.path.join(run_dir, 'last_model.pth'))

def validate(model, loader, criterion, device):
    model.eval()
    val_loss = 0.0
    val_snr_sum = 0.0
    total_samples = 0
    
    # Assuming standard lead order for reconstruction
    # model output: (Batch, Num_Leads * Seq_Len)
    # dataset target: (Batch, 12, 5000)
    
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images) 
            loss = criterion(outputs, labels.view(outputs.size())) # Ensure shape match for loss
            val_loss += loss.item()
            
            # Calculate SNR
            # Reshape outputs to (Batch, 12, 5000) to iterate
            batch_size = images.size(0)
            outputs_reshaped = outputs.view(batch_size, 12, -1).cpu().numpy()
            labels_reshaped = labels.cpu().numpy()
            
            for i in range(batch_size):
                # Calculate SNR for each lead and average? 
                # The competition metric sums power across leads then computes SNR.
                # Let's do a simplified per-sample average for tracking.
                
                # Sum signal and noise powers per sample (across all 12 leads)
                # Or simply average the per-lead SNR provided by a helper?
                # The provided script calculates one score per "image group".
                # Here we have individual samples. We can aggregate.
                
                sum_p_signal = 0.0
                sum_p_noise = 0.0
                
                for lead_idx in range(12):
                    p_sig, p_noise = calculate_power_wrapper(
                        labels_reshaped[i, lead_idx], 
                        outputs_reshaped[i, lead_idx]
                    )
                    sum_p_signal += p_sig
                    sum_p_noise += p_noise
                
                # Compute sample SNR
                if sum_p_noise == 0:
                    snr = 1e6 # Perfect
                elif sum_p_signal == 0:
                    snr = 0
                else:
                    snr = min(sum_p_signal / sum_p_noise, 1e6)
                
                val_snr_sum += snr
                total_samples += 1
            
    avg_loss = val_loss / len(loader)
    avg_snr = val_snr_sum / total_samples if total_samples > 0 else 0.0
    
    return avg_loss, avg_snr

# Helper to avoid importing 'compute_power' directly if we want isolation
# But we can just use the import from src.metric
from src.metric import align_signals, compute_power, MAX_TIME_SHIFT

def calculate_power_wrapper(label, pred, sampling_rate=500):
   # Align
   try:
       aligned_pred = align_signals(label, pred, int(sampling_rate * MAX_TIME_SHIFT))
       p_signal, p_noise = compute_power(label, aligned_pred)
       return p_signal, p_noise
   except Exception:
       return 0.0, 1.0 # Bad score fallback

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    # Configuration arguments (default=None allows checking if user provided them)
    parser.add_argument('--config', type=str, default=None, help='Path to JSON config file')
    parser.add_argument('--data_dir', type=str, default=None, help='Path to data directory')
    parser.add_argument('--batch_size', type=int, default=None, help='Batch size')
    parser.add_argument('--learning_rate', type=float, default=None, help='Learning rate')
    parser.add_argument('--num_epochs', type=int, default=None, help='Number of epochs')
    parser.add_argument('--hidden_dim', type=int, default=None, help='Hidden dimension size')
    parser.add_argument('--dropout_rate', type=float, default=None, help='Dropout rate')
    parser.add_argument('--seq_len', type=int, default=None, help='Sequence length')
    parser.add_argument('--experiment_name', type=str, default=None, help='Name of the experiment')
    
    args = parser.parse_args()
    
    config = load_config(args)
    run_dir = setup_experiment(config)
    
    train(config, run_dir)
