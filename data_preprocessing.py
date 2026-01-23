import torch
from torch.utils.data import TensorDataset, random_split
import os
from tqdm import tqdm

class CustomDataset(torch.utils.data.Dataset):
    def __init__(self, path_to_data_x, path_to_data_y):
        self.path_to_data_x = path_to_data_x
        self.path_to_data_y = path_to_data_y


        self.all_files_x = sorted(os.listdir(self.path_to_data_x))
        self.all_files_y = sorted(os.listdir(self.path_to_data_y))

    def __len__(self):
        return len(self.all_files_x)
    
    def __getitem__(self, index):
        x = torch.load(os.path.join(self.path_to_data_x, self.all_files_x[index]))
        x = torch.cat([x[:, :4], x[:, -3:]], dim=-1)
        y = torch.load(os.path.join(self.path_to_data_y, self.all_files_y[index]))
        return x, y
    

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
    torch.save({'mean': x_mean, 'std': x_std}, 'x_stats_all.pth')
    torch.save({'mean': y_mean, 'std': y_std}, 'y_stats_all.pth')
    
    return x_mean, x_std, y_mean, y_std

def custom_scaler_fit_faster(train_dataset):
    # Convert training dataset to tensor lists
    means = [(x.mean(dim=0), y.mean(dim=0)) for x, y in tqdm(train_dataset)]
    x_mean = torch.stack([x for x, _ in means], dim=0).mean(dim=0)
    y_mean = torch.stack([y for _, y in means], dim=0).mean(dim=0)

    stds = [(((x - x_mean[None, :]) ** 2).sum(dim=0), ((y - y_mean[None, :]) ** 2).sum(dim=0)) for x, y in tqdm(train_dataset)]
    x_std = torch.sqrt(torch.stack([x for x, _ in stds], dim=0).sum(dim=0) / (len(train_dataset) * train_dataset[0][0].shape[0] - 1))
    y_std = torch.sqrt(torch.stack([y for _, y in stds], dim=0).sum(dim=0) / (len(train_dataset) * train_dataset[0][0].shape[0] - 1))
    
    # Save the mean and std values for later use
    torch.save({'mean': x_mean, 'std': x_std}, 'x_stats_all_tmp.pth')
    torch.save({'mean': y_mean, 'std': y_std}, 'y_stats_all_tmp.pth')
    
    return x_mean, x_std, y_mean, y_std

# Function to apply standard scaling
def custom_scaler_transform(x_set, y_set, x_mean, x_std, y_mean, y_std):
    # Standardize x_set and y_set
    x_set = (x_set - x_mean) / x_std
    y_set = (y_set - y_mean) / y_std
    return x_set, y_set

def preprocess(device, x_data_name, y_data_name, data_path='', X = None, Y = None):
    # Load the x_set and y_set tensors
    # x_set = torch.load(os.path.join(data_path, 'x_set_0.1.pth'))
    # y_set = torch.load(os.path.join(data_path, 'y_set_0.1.pth'))
    if X != None and Y != None:
        x_set = X
        y_set = Y
    else:
        x_set = torch.load(os.path.join(data_path, x_data_name))
        y_set = torch.load(os.path.join(data_path, y_data_name))
        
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

def custom_preprocess():
    # Load the x_set and y_set tensors
    
    # Create a dataset with x and y
    dataset = CustomDataset("./x_files", "./y_files")
    
    # Split the dataset into training and testing sets
    split_rnd_gen = torch.Generator().manual_seed(42)
    train_size = int(len(dataset) * 0.80)
    test_size = len(dataset) - train_size

    train_dataset, test_dataset = random_split(dataset, [train_size, test_size], generator=split_rnd_gen)
    
    # Fit the custom scaler to the training dataset to get mean and std
    x_mean, x_std, y_mean, y_std = custom_scaler_fit_faster(train_dataset)
    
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