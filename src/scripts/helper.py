from torch.utils.data import Dataset ,DataLoader
import torch
from sklearn import preprocessing
from scripts.config import get_config
import numpy as np
from scipy.stats import norm

def get_default_config():
    return get_config().parse_args([])

BATCH_SIZE = [128,256]
BATCH_SIZE_TEST = 1000

#ch: adjust the dataset to hold current values of to, past values of to and past values of from
class SynthetitcDataset(Dataset):
    """Face Landmarks dataset."""

    def __init__(self, data):
        
        self.to_curr = data[0]
        self.to_past = data[1]
        self.fro_past = data [2]

    def __len__(self):
        return len(self.to_curr)

    def __getitem__(self, idx):
        return {"to_curr":torch.FloatTensor(self.to_curr[idx]) ,"to_past":torch.FloatTensor(self.to_past[idx]), "fro_past":self.fro_past[idx]}
    


#ch:adaptation for this to be working with the new data format
def get_data_loader(fro, to, lf, lt, args,batch_size= None):    

    size_train = args.Train_Size
    size_test = args.Test_Size

    #X, Y = task.sample(size_test+size_train, seed=args.seed)
    
    if args.preprocessing == "rescale":
        fro = preprocessing.StandardScaler(copy=True).fit_transform(fro)
        to = preprocessing.StandardScaler(copy=True).fit_transform(to)
    
    fro = torch.FloatTensor(fro)
    to = torch.FloatTensor(to)

    to_curr, to_past, fro_past = get_data_formatted(fro, to, lf, lt)
    to_curr_train, to_past_train, fro_past_train = to_curr[:size_train, :], to_past[:size_train, :], fro_past[:size_train, :]
    to_curr_test, to_past_test, fro_past_test = to_curr[size_train:, :], to_past[size_train:, :], fro_past[size_train:, :]
    data_train, data_test =  [to_curr_train, to_past_train, fro_past_train], [to_curr_test, to_past_test, fro_past_test]


    train, test = SynthetitcDataset(data_train),SynthetitcDataset(data_test)

    var_list = {"to_curr": to_curr.shape[1], "to_past": to_past.shape[1], "fro_past": fro_past.shape[1]}

    dim = sum(list(var_list.values()))
    
    if batch_size == None:
        if dim <=5:
            batch_size = BATCH_SIZE[0]
        elif dim > 5:
            batch_size = BATCH_SIZE[1]


    batch_size_test = len(test)#BATCH_SIZE_TEST

    train_loader = DataLoader(train, batch_size=batch_size,
                          shuffle=False,pin_memory =True, #ch: shuffling cannot happen in time series data
                          num_workers=32, drop_last=True)

    test_loader = DataLoader(test, batch_size=batch_size_test,
                          shuffle= False,
                          num_workers=32, drop_last=False,pin_memory =True
                          )
    

    return train_loader,test_loader, var_list


def get_static_data_loader(x, y, z, args, batch_size = None):
    
    size_train = args.Train_Size
    size_test = args.Test_Size

    #X, Y = task.sample(size_test+size_train, seed=args.seed)
    
    if args.preprocessing == "rescale":
        x = preprocessing.StandardScaler(copy=True).fit_transform(x)
        y = preprocessing.StandardScaler(copy=True).fit_transform(y)
        z = preprocessing.StandardScaler(copy=True).fit_transform(z)
    
    x = torch.FloatTensor(x)
    y = torch.FloatTensor(y)
    z = torch.FloatTensor(z)

    x_train, z_train, y_train = x[:size_train, :], z[:size_train, :], y[:size_train, :]
    x_test, z_test, y_test = x[size_train:, :], z[size_train:, :], y[size_train:, :]
    data_train, data_test =  [x_train, z_train, y_train], [x_test, z_test, y_test]


    train, test = SynthetitcDataset(data_train),SynthetitcDataset(data_test)

    var_list = {"to_curr": x.shape[1], "to_past": z.shape[1], "fro_past": y.shape[1]}

    dim = sum(list(var_list.values()))
    
    if batch_size == None:
        if dim <=5:
            batch_size = BATCH_SIZE[0]
        elif dim > 5:
            batch_size = BATCH_SIZE[1]


    batch_size_test = len(test) if len(test) > 0 else BATCH_SIZE_TEST

    train_loader = DataLoader(train, batch_size=batch_size,
                          shuffle=True,pin_memory =True, #ch: shuffling is okay given that it is static data
                          num_workers=32, drop_last=True)

    test_loader = DataLoader(test, batch_size=batch_size_test,
                          shuffle= False,
                          num_workers=32, drop_last=False,pin_memory =True
                          )
    return train_loader,test_loader, var_list

def get_samples(test_loader , n_sample, device ="cuda"):
   

    X =torch.Tensor().to(device)
    Y =torch.Tensor().to(device)

    for batch in test_loader:
        X = torch.cat([X,batch["x"].to(device)])
        Y = torch.cat([Y,batch["y"].to(device)])
       
    return  {
    "x":X[:n_sample,],
    "y":Y[:n_sample,]
  
    }

#ch: adding features to handle time series data

#to obtain lagged time series
def get_lagged_time_series(X, l):

    d = X.shape[1]
    return X.flip(1).flatten().unfold(0, size = d * (l + 1), step = d).flip(1)

#to obtain the data in the format of the data loader
def get_data_formatted(fro, to, lf, lt):
    
    dim_to = to.shape[1] 
    dim_fro = fro.shape[1]
    fro_past = get_lagged_time_series(fro, lf)[:, dim_fro:].view(-1, dim_fro * lf)
    to_tmp = get_lagged_time_series(to, lt)
    

    lag_diff = abs(lt - lf)
    if lt < lf:
        to_tmp = to_tmp[lag_diff:, :]
    else:
        fro_past = fro_past[lag_diff:, :]

    print(fro_past.shape[0] == to_tmp.shape[0])

    to_curr, to_past = to_tmp[:, :dim_to].view(-1, dim_to), to_tmp[:, dim_to:].view(-1, dim_to * lt)
    
    return to_curr, to_past, fro_past


transforms = {
    "identity": lambda x: x,
    "half_cube": lambda x: np.sqrt(np.abs(x)) * x,
    "cdf": lambda x: norm.cdf(x)
}