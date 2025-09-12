import torch
from torch.utils.data import TensorDataset, random_split
import os
# Custom preprocessing to calculate mean and standard deviation for normalization
def custom_preprocessing(x_set, y_set):
    # Calculate mean and std across batches and nodes for x_set
    x_mean = x_set.mean(dim=(0, 1))
    x_std = x_set.std(dim=(0, 1)) + 1e-6  # Small epsilon to prevent division by zero

    # Calculate mean and std across batches and nodes for y_set
    y_mean = y_set.mean(dim=(0, 1))
    y_std = y_set.std(dim=(0, 1)) + 1e-6  # Small epsilon to prevent division by zero

    return x_mean, x_std, y_mean, y_std

# Function to fit the scaler and save the statistics
def custom_scaler_fit(train_dataset):
    # Convert training dataset to tensor lists
    train_x_list = [train_dataset[i][0] for i in range(len(train_dataset))]
    train_y_list = [train_dataset[i][1] for i in range(len(train_dataset))]
    
    # Convert the lists to tensors
    train_x_tensor = torch.stack(train_x_list)
    train_y_tensor = torch.stack(train_y_list)
    
    # Get mean and std for normalization
    x_mean, x_std, y_mean, y_std = custom_preprocessing(train_x_tensor, train_y_tensor)
    
    # Save the mean and std values for later use
    torch.save({'mean': x_mean, 'std': x_std}, 'x_stats.pth')
    torch.save({'mean': y_mean, 'std': y_std}, 'y_stats.pth')
    
    return x_mean, x_std, y_mean, y_std

# Function to apply standard scaling
def custom_scaler_transform(x_set, y_set, x_mean, x_std, y_mean, y_std):
    # Standardize x_set and y_set
    x_set = (x_set - x_mean) / x_std
    y_set = (y_set - y_mean) / y_std
    return x_set, y_set

def preprocess(device, data_path=''):
    # Load the x_set and y_set tensors
    x_set = torch.load(os.path.join(data_path, 'x_set.pth'))
    y_set = torch.load(os.path.join(data_path, 'y_set.pth'))
    
    # Create a dataset with x and y
    dataset = TensorDataset(x_set, y_set)
    
    # Split the dataset into training and testing sets
    split_rnd_gen = torch.Generator().manual_seed(42)
    train_size = int(len(x_set) * 0.80)
    test_size = len(x_set) - train_size
    train_dataset, test_dataset = random_split(dataset, [train_size, test_size], generator=split_rnd_gen)
    
    # Fit the custom scaler to the training dataset to get mean and std
    x_mean, x_std, y_mean, y_std = custom_scaler_fit(train_dataset)
    
    print('Train without augmentation')
    
    return train_dataset, test_dataset, x_mean, x_std, y_mean, y_std

# Function to apply standard scaling using saved mean and std for x_set and y_set
def custom_scaler_transform(x, x_mean, x_std):
    processed_x = (x - x_mean) / x_std
    return processed_x

# Function to invert the scaling (optional)
def inverse_custom_scale_transform(y, y_mean, y_std):
    # Inverse transform y_set
    processed_y = (y * y_std) + y_mean
    return processed_y

def feature_transform_regularizer(trans, device):
    d = trans.size()[1]
    batchsize = trans.size()[0]
    I = torch.eye(d)[None, :, :].to(device)
    loss = torch.mean(torch.norm(torch.bmm(trans, trans.transpose(2,1)) - I, dim=(1,2)))
    return loss