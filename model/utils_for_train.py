import torch as t 
import torch 
import torchvision
import torchvision.transforms as transforms
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import scipy.io as scio
import sys
# sys.path.append('./')
from model.Costco import CostCo
import h5py
import nanopq1
import time
import random
from model.sample import random_missing_data
from model.sample import whole_missing_data
from model.sample import apply_missing_data

from model.Costco import CostCo

device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")


# 
def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False



# （->）
# def filling_average(matrix_past):
#     T = matrix_past
#     I, J, K = T.shape

#     # 
#     for i in range(J):
#         for j in range(K):
#             non_zero_mask = (T[:, i, j] != 0) & (~np.isnan(T[:, i, j])) & (~np.isinf(T[:, i, j]))
#             if non_zero_mask.any():
#                 avg = np.mean(T[:, i, j][non_zero_mask])
#                 T[:, i, j][~non_zero_mask] = avg

#     # 
#     for i in range(I):
#         for j in range(K):
#             non_zero_mask = (T[i, :, j] != 0) & (~np.isnan(T[i, :, j])) & (~np.isinf(T[i, :, j]))
#             if non_zero_mask.any():
#                 avg = np.mean(T[i, :, j][non_zero_mask])
#                 T[i, :, j][~non_zero_mask] = avg

#     # 
#     for i in range(I):
#         for j in range(J):
#             non_zero_mask = (T[i, j, :] != 0) & (~np.isnan(T[i, j, :])) & (~np.isinf(T[i, j, :]))
#             if non_zero_mask.any():
#                 avg = np.mean(T[i, j, :][non_zero_mask])
#                 T[i, j, :][~non_zero_mask] = avg

#     return T


# （->）
def filling_average(matrix_past):
    T = matrix_past
    I, J, K = T.shape

    #  inf  nan  0
    T[np.isnan(T)] = 0
    T[np.isinf(T)] = 0

    #  0
    for i in range(I):
        for j in range(K):
            non_zero_mask = (T[i, :, j] != 0)
            if non_zero_mask.any():
                avg = np.mean(T[i, :, j][non_zero_mask])
                fill_mask = (T[i, :, j] == 0)
                T[i, :, j][fill_mask] = avg

    return T




# ,0
# def window_slide(matrix_past,total_size,window_size,stride):
#     num_windows = (total_size-window_size)//stride + 1  #  
#     dim1 , dim2 , dim3 = matrix_past.shape    #  600 14 1440
#     time_sample_matrix = np.array([matrix_past[i:i+window_size , :, : ] for i in range(0, dim1 - window_size + 1, stride)])  # 
#     return time_sample_matrix
def window_slide(matrix_past, total_size, window_size, stride):
    num_windows = (total_size - window_size) // stride + 1  #  
    dim1, dim2, dim3 = matrix_past.shape  #  600 14 1440
    time_sample_matrix = np.array([matrix_past[:, :, i:i + window_size] for i in range(0, dim3 - window_size + 1, stride)])  # 
    return time_sample_matrix



def window_slide_1(matrix_past, total_size, window_size, stride):
    num_windows = (total_size - window_size) // stride + 1  #  
    dim1, dim2, dim3 = matrix_past.shape  #  600 14 1440
    time_sample_matrix = np.array([matrix_past[ i:i + window_size,:, :] for i in range(0, dim1 - window_size + 1, stride)])  # 
    return time_sample_matrix





#
def get_sample_matrix(matrix_new):
    sample_matrix = np.zeros(matrix_new.shape)
    for a in range(matrix_new.shape[0]):
        for b in  range(matrix_new.shape[1]):
            for c in range(matrix_new.shape[2]):
                if matrix_new[a][b][c] != 0 :
                    sample_matrix[a][b][c] = 1
    return sample_matrix




#
def multiply_matrix(time_sample_matrix,sample_matrix):
    matrix_new = time_sample_matrix
    for i in range(time_sample_matrix.shape[0]):
        matrix_new[i,:,:,:] = np.multiply(sample_matrix,time_sample_matrix[i,:,:,:])
    return matrix_new



# X1 
def create_3d_tensor_from_train_list(train_list, data_shape):
    """
     train_list 
    :
    train_list (list):  (tensor1, tensor2, scalar, tensor3) 
    data_shape (tuple): 
    :
    data_neigh (torch.Tensor): 
    """
    data_neigh = torch.zeros(data_shape, device=device)
    
    for item in train_list:
        tensor1, tensor2, scalar, tensor3 = item
        a, b, c = tensor1.item(), tensor2.item(), scalar
        data_neigh[a, b, c] = tensor3

    #  NumPy 
    data_neigh_np = data_neigh.cpu().numpy()
    
    return data_neigh_np





# 
def load_and_fill_data(file_path, data_name, start_row, end_row):
    # 
    m = scio.loadmat(file_path)
    # 
    matrix = m[data_name]
    # 
    matrix_past = matrix[:, :, start_row:end_row]
    # 
    matrix_past = filling_average(matrix_past)

    return matrix_past

# 
def load_and_fill_data_1(file_path, data_name, start_row, end_row):
    # 
    m = scio.loadmat(file_path)
    # 
    matrix = m[data_name]
    # 
    matrix_past = matrix[start_row:end_row:, : ]
    # 
    matrix_past = filling_average(matrix_past)

    return matrix_past






#
def find_nearest_neighbors(matrix_new,time_sample_matrix,time_sample_matrix_fill):
    # !!!!!!!!!!!!!!!!!!() !!!!!!!!!!!!!!!!!!!!!!!!!
    matrix_new = matrix_new.astype(np.float32)
    # 
    #sample_matrix = get_sample_matrix(matrix_new)
    # !!!!!!!!!!!!
    #new_time_sample_matrix_fill = multiply_matrix(time_sample_matrix_fill,sample_matrix)
    #new_time_sample_matrix_fill = new_time_sample_matrix_fill.astype(np.float32)
    #time_sample_matrix_fill=window_slide(matrix_past,matrix_past.shape[0],window_size=60,stride=60)
    #time_sample_matrix_fill = window_slide(matrix_past,matrix_past.shape[0],window_size=1440,stride=1440)
    #time_sample_matrix_fill = window_slide(matrix_past,matrix_past.shape[0],window_size=2,stride=2)
    #  
    #  =14 =60*1440=86400 =10
    M = time_sample_matrix_fill.shape[2]
    # (10,60,14,1440)——>(10,14,60,1440) ——> (10,1209600)
    train_input = time_sample_matrix_fill.transpose((0,2,1,3)).reshape((int(time_sample_matrix_fill.shape[0]),-1))
    # !!!!!!!!!!!!!!!!!!!M=60！！！！Ks！！！！！！！！
    #pq = nanopq.PQ(M,Ks=16) 
    pq = nanopq1.PQ(M,Ks=8,metric="dot")    
    #  
    print('...Start training codewords...')
    pq.fit(train_input)
    # 
    print('...Start Quantization...')
    matrix_past_train_code = pq.encode(train_input)
    #   
    # (60,14,1440)——>(14,60,1440) ——> (1209600)
    query = matrix_new.transpose((1,0,2)).reshape((-1))
    DistanceTable = pq.dtable(query)
    dists = DistanceTable.adist(matrix_past_train_code)
    dists = torch.Tensor(dists)
    # !!!!!!! n !!!!!!!!!!!!
    num_neighbor = 10
    # torch.topk：n，diffn
    min_values, topk_idxs = torch.topk(dists, num_neighbor, dim=-1, largest=False, sorted=True)
    print("min_values shape= ",min_values.shape)
    print("topk_idxs shape= ",topk_idxs.shape)
    #  （：DDW ）
    # 
    distance_sum = torch.sum(min_values)
    # （1，num_neighbor）
    weight_neighbor = min_values / distance_sum

    # ========== ：（） ==========
    # time_sample_matrix0
    max_valid_idx = time_sample_matrix.shape[0] - 1
    # topk_idxsmax_valid_idxmax_valid_idx
    topk_idxs = torch.clamp(topk_idxs, min=0, max=max_valid_idx)

    # 
    neighbor_matrix = time_sample_matrix[topk_idxs,:,:,:]
    if topk_idxs.numel() == 1:
        neighbor_matrix = np.expand_dims(neighbor_matrix, axis=0)
    return neighbor_matrix,weight_neighbor,topk_idxs




# （）
def loss_compare(loss1,loss2):
    if (abs(loss1-loss2)<pow(10,-5)):
        return False
    else:
        return True
    




#!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
def get_score(dataset,model,count,sp):
    out=t.zeros(sp)
    score=t.zeros(sp)  
    count=len(dataset)
    
    with t.no_grad():
        for i,data in enumerate(dataset,0):
            if i==count:
                break
            o_inputs, d_inputs, t_inputs, scores = data
            scores = scores.float()
            t_inputs, o_inputs, d_inputs, scores = t_inputs.to(device), o_inputs.to(device), d_inputs.to(device), scores.to(device)
            model=model.to(device)
            outputs = model(o_inputs, d_inputs, t_inputs,is_history=False).squeeze()

            if outputs.item()==0:
                print('o_inputs=,d_inputs=,t_inputs=,scores=',o_inputs,d_inputs,t_inputs,scores)
            
            ###
            out[o_inputs,d_inputs,t_inputs]=outputs.item()
            score[o_inputs,d_inputs,t_inputs]=scores.item()

        # num=len(score.nonzero())
        er=t.norm(out-score)/t.norm(score)
        mae=t.sum(t.abs(out-score))/count
        mse= t.sum((out - score).pow(2)) / count
        rse=t.sqrt(t.sum((out-score).mul(out-score))/t.sum((score-score.mean()).mul(score-score.mean())))
        rmse=t.sqrt(t.sum((out-score).mul(out-score))/count)       
        mape=(t.sum(t.abs((out-score)/(score+0.000001)))/count)
        mspe = (t.sum(((out - score) / (score + 0.000001)).pow(2)) / count) 
        
    return er,mae,mse,rse,rmse,mape,mspe



#!!!!!!!!!!!!!!!!NTF!!!!!!!!!!!!!!!!
def get_score_NTF(dataset,model,count,sp):
    out=t.zeros(sp)
    score=t.zeros(sp)

    if count<=len(dataset):
        pass
    else:
        count=len(dataset)
    with t.no_grad():
        for i,data in enumerate(dataset,0):
            if i==count:
                break
            o_inputs, d_inputs, t_inputs, scores = data
            scores = scores.float()
            t_inputs, o_inputs, d_inputs, scores = t_inputs.to(device), o_inputs.to(device), d_inputs.to(device), scores.to(device)
            t_inputs_period = idx2seq(d_inputs.cpu().numpy(), period=48)
            model=model.to(device)
            outputs = model(o_inputs, d_inputs, t_inputs,t_inputs_period,is_history=False).squeeze()

            if outputs.item()==0:
                print('o_inputs=,d_inputs=,t_inputs=,scores=',o_inputs,d_inputs,t_inputs,scores)
            
            ###
            out[o_inputs,d_inputs,t_inputs]=outputs.item()
            score[o_inputs,d_inputs,t_inputs]=scores.item()

        # num=len(score.nonzero())
        # er=t.norm(out-score)/t.norm(score)
        # mae=t.sum(t.abs(out-score))/count
        # rmse=t.sqrt(t.sum((out-score).mul(out-score))/count)       
        # mape=(t.sum(t.abs((out-score)/(score+0.000001)))/count)*100
        er=t.norm(out-score)/t.norm(score)
        mae=t.sum(t.abs(out-score))/count
        mse= t.sum((out - score).pow(2)) / count
        rse=t.sqrt(t.sum((out-score).mul(out-score))/t.sum((score-score.mean()).mul(score-score.mean())))
        rmse=t.sqrt(t.sum((out-score).mul(out-score))/count)       
        mape=(t.sum(t.abs((out-score)/(score+0.000001)))/count)
        mspe = (t.sum(((out - score) / (score + 0.000001)).pow(2)) / count) 
        
    # return er,mae,rmse,mape
    return er,mae,mse,rse,rmse,mape,mspe




def get_dataslice(data,p,k,sample_rate,data_raw):
    #P,
    p=p[:,:,k]
    index_train=((p<=sample_rate) & (data_raw[:,:,k]!=0))
    index_train=index_train.nonzero()
    index_test=((p>sample_rate) & (data_raw[:,:,k]!=0)).nonzero()

    while len(index_train)==0 or len(index_test)==0:
            p=t.rand_like(data[:,:,k])
            index_train=((p<=sample_rate) & (data_raw!=0)).nonzero()
            index_test=((p>sample_rate) & (data_raw!=0)).nonzero()

    train=list(map(lambda x:(x[0],x[1],k,data[x[0],x[1],k]),index_train))
    test=list(map(lambda x:(x[0],x[1],k,data[x[0],x[1],k]),index_test))

    return train,test



# 
def get_sample(data,k,sample_rate,seed_num):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    slice = data[:, :, k].to('cpu').numpy()  #  tensor  GPU  CPU  numpy 

    # 0inf，nan
    slice[slice == 0.0] = float('nan')
    slice[np.isinf(slice)] = float('nan')
    slice = torch.from_numpy(slice).to(device)

    #
    i=int(sample_rate*10)
    index_train,index_test= random_missing_data(slice,seed_num,i)

    #(traintest，testtrain)
    train_list = apply_missing_data(slice, index_test).to(device)
    test_list = apply_missing_data(slice, index_train).to(device)

    # 0nan
    index_train = (train_list != 0) & (~torch.isnan(train_list))
    nonzero_train = index_train.nonzero(as_tuple=True)
    coordinates_train = torch.stack(nonzero_train, dim=1)
   
    index_test = (test_list != 0) & (~torch.isnan(test_list))
    nonzero_test = index_test.nonzero(as_tuple=True)
    coordinates_test = torch.stack(nonzero_test, dim=1)

    if nonzero_train[0].numel() > 0:
        train = list(map(lambda x: (x[0], x[1], k, data[x[0], x[1], k]), coordinates_train))
    else:
        train = []

    if nonzero_test[0].numel() > 0:
        test = list(map(lambda x: (x[0], x[1], k, data[x[0], x[1], k]), coordinates_test))
    else:
        test = []

    return train,test



# 
def get_sample_whole(data,k,sample_rate,seed_num):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    slice = data[:, :, k].to('cpu').numpy()  #  tensor  GPU  CPU  numpy 

    # 0inf，nan
    slice[slice == 0.0] = float('nan')
    slice[np.isinf(slice)] = float('nan')
    slice = torch.from_numpy(slice).to(device)

    #
    i=int(sample_rate*10)
    index_train,index_test= whole_missing_data(slice,seed_num,i)

    #(traintest，testtrain)
    train_list = apply_missing_data(slice, index_test).to(device)
    test_list = apply_missing_data(slice, index_train).to(device)

    # 0nan
    index_train = (train_list != 0) & (~torch.isnan(train_list))
    nonzero_train = index_train.nonzero(as_tuple=True)
    coordinates_train = torch.stack(nonzero_train, dim=1)
   
    index_test = (test_list != 0) & (~torch.isnan(test_list))
    nonzero_test = index_test.nonzero(as_tuple=True)
    coordinates_test = torch.stack(nonzero_test, dim=1)

    if nonzero_train[0].numel() > 0:
        train = list(map(lambda x: (x[0], x[1], k, data[x[0], x[1], k]), coordinates_train))
    else:
        train = []

    if nonzero_test[0].numel() > 0:
        test = list(map(lambda x: (x[0], x[1], k, data[x[0], x[1], k]), coordinates_test))
    else:
        test = []

    return train,test


def get_data_all(data,sample_rate,data_raw):
    #，slice，
    p=t.rand_like(data)
    index_train=((p<=sample_rate) & (data_raw!=0)).nonzero()
    index_test=((p>sample_rate) & (data_raw!=0)).nonzero()


    while len(index_test)==0 or len(index_train)==0:
        p=t.rand_like(data)
        index_train=((p<=sample_rate) & (data_raw!=0)).nonzero()
        index_test=((p>sample_rate) & (data_raw!=0)).nonzero()

    train=list(map(lambda x:(x[0],x[1],x[2],data[x[0],x[1],x[2]]),index_train))
    test=list(map(lambda x:(x[0],x[1],x[2],data[x[0],x[1],x[2]]),index_test))
    return train,test





# （）
def normalize_sum_to_one(arr):
    """
    ，1。
    
    :
    arr (numpy.ndarray): 
    
    :
    numpy.ndarray: 
    """
    total_sum = np.sum(arr)
    
    # 
    if total_sum == 0:
        return np.zeros_like(arr)
    
    normalized_arr = arr / total_sum
    return normalized_arr



# 
def idx2seq(index, period=5):
    seq = []
    for k in index:
        tmp_seq = torch.arange(k - period, k)
        seq.append(tmp_seq)
    seq = torch.stack(seq)
    seq = torch.clamp(seq, min=0)
    return seq



# 
def find_nearest_neighbors_l2(matrix_new, time_sample_matrix, time_sample_matrix_fill):
    # numpyfloat32
    matrix_new = matrix_new.astype(np.float32)
    time_sample_matrix = time_sample_matrix.astype(np.float32)
    
    # 
    #  (O, D, T)  (O*D*T) 
    query_vector = matrix_new.reshape(-1)
    
    # ，
    # time_sample_matrix  (N, O, D, T)，N
    n_samples = time_sample_matrix.shape[0]
    sample_vectors = time_sample_matrix.reshape(n_samples, -1)
    
    # 
    print('......')
    # 
    distances = np.zeros(n_samples, dtype=np.float32)
    
    # 
    for i in range(n_samples):
        # ：sqrt(sum((x_i - y_i)^2))
        distances[i] = np.sqrt(np.sum((sample_vectors[i] - query_vector) ** 2))
    
    # PyTorchtopk
    distances_tensor = torch.Tensor(distances)
    
    # num_neighbor
    num_neighbor = 10
    min_values, topk_idxs = torch.topk(distances_tensor, num_neighbor, dim=-1, largest=False, sorted=True)
    
    print("min_values shape= ", min_values.shape)
    print("topk_idxs shape= ", topk_idxs.shape)
    
    # （）
    distance_sum = torch.sum(min_values)
    weight_neighbor = min_values / distance_sum
    
    # 
    neighbor_matrix = time_sample_matrix[topk_idxs.cpu().numpy()]
    
    # 
    if topk_idxs.numel() == 1:
        neighbor_matrix = np.expand_dims(neighbor_matrix, axis=0)
    
    return neighbor_matrix, weight_neighbor, topk_idxs


def find_nearest_neighbors_dot(matrix_new, time_sample_matrix, time_sample_matrix_fill):
    # numpyfloat32
    matrix_new = matrix_new.astype(np.float32)
    time_sample_matrix = time_sample_matrix.astype(np.float32)
    
    # 
    #  (O, D, T)  (O*D*T) 
    query_vector = matrix_new.reshape(-1)
    
    # ，
    # time_sample_matrix  (N, O, D, T)，N
    n_samples = time_sample_matrix.shape[0]
    sample_vectors = time_sample_matrix.reshape(n_samples, -1)
    
    # 
    print('......')
    # 
    dot_products = np.zeros(n_samples, dtype=np.float32)
    
    # 
    for i in range(n_samples):
        # ：sum(x_i * y_i)
        dot_products[i] = np.sum(sample_vectors[i] * query_vector)
    
    # PyTorchtopk
    dot_products_tensor = torch.Tensor(dot_products)
    
    # num_neighbor（）
    num_neighbor = 10
    # ：，，largest=True
    max_values, topk_idxs = torch.topk(dot_products_tensor, num_neighbor, dim=-1, largest=True, sorted=True)
    
    print("max_values shape= ", max_values.shape)
    print("topk_idxs shape= ", topk_idxs.shape)
    
    # （）
    dot_sum = torch.sum(max_values)
    weight_neighbor = max_values / dot_sum
    
    # 
    neighbor_matrix = time_sample_matrix[topk_idxs.cpu().numpy()]
    
    # 
    if topk_idxs.numel() == 1:
        neighbor_matrix = np.expand_dims(neighbor_matrix, axis=0)
    
    return neighbor_matrix, weight_neighbor, topk_idxs


def find_nearest_neighbors_cosine(matrix_new, time_sample_matrix, time_sample_matrix_fill):
    # numpyfloat32
    matrix_new = matrix_new.astype(np.float32)
    time_sample_matrix = time_sample_matrix.astype(np.float32)
    
    # 
    #  (O, D, T)  (O*D*T) 
    query_vector = matrix_new.reshape(-1)
    
    # ，
    # time_sample_matrix  (N, O, D, T)，N
    n_samples = time_sample_matrix.shape[0]
    sample_vectors = time_sample_matrix.reshape(n_samples, -1)
    
    # 
    print('......')
    # 
    cosine_similarities = np.zeros(n_samples, dtype=np.float32)
    
    # 
    query_norm = np.linalg.norm(query_vector)
    
    # 
    for i in range(n_samples):
        # 
        sample_norm = np.linalg.norm(sample_vectors[i])
        
        # 
        if query_norm == 0 or sample_norm == 0:
            cosine_similarities[i] = 0
        else:
            # ：(x·y)/(||x||·||y||)
            cosine_similarities[i] = np.dot(query_vector, sample_vectors[i]) / (query_norm * sample_norm)
    
    # PyTorchtopk
    cosine_similarities_tensor = torch.Tensor(cosine_similarities)
    
    # num_neighbor（）
    num_neighbor = 10
    # ：，，largest=True
    max_values, topk_idxs = torch.topk(cosine_similarities_tensor, num_neighbor, dim=-1, largest=True, sorted=True)
    
    print("max_values shape= ", max_values.shape)
    print("topk_idxs shape= ", topk_idxs.shape)
    
    # （）
    similarity_sum = torch.sum(max_values)
    weight_neighbor = max_values / similarity_sum
    
    # 
    neighbor_matrix = time_sample_matrix[topk_idxs.cpu().numpy()]
    
    # 
    if topk_idxs.numel() == 1:
        neighbor_matrix = np.expand_dims(neighbor_matrix, axis=0)
    
    return neighbor_matrix, weight_neighbor, topk_idxs



def find_nearest_neighbors_manhattan(matrix_new, time_sample_matrix, time_sample_matrix_fill):
    # numpyfloat32
    matrix_new = matrix_new.astype(np.float32)
    time_sample_matrix = time_sample_matrix.astype(np.float32)
    
    # 
    #  (O, D, T)  (O*D*T) 
    query_vector = matrix_new.reshape(-1)
    
    # ，
    # time_sample_matrix  (N, O, D, T)，N
    n_samples = time_sample_matrix.shape[0]
    sample_vectors = time_sample_matrix.reshape(n_samples, -1)
    
    # 
    print('......')
    # 
    manhattan_distances = np.zeros(n_samples, dtype=np.float32)
    
    # 
    for i in range(n_samples):
        # ：sum(|x_i - y_i|)
        manhattan_distances[i] = np.sum(np.abs(sample_vectors[i] - query_vector))
    
    # PyTorchtopk
    manhattan_distances_tensor = torch.Tensor(manhattan_distances)
    
    # num_neighbor（）
    num_neighbor = 10
    min_values, topk_idxs = torch.topk(manhattan_distances_tensor, num_neighbor, dim=-1, largest=False, sorted=True)
    
    print("min_values shape= ", min_values.shape)
    print("topk_idxs shape= ", topk_idxs.shape)
    
    # （）
    distance_sum = torch.sum(min_values)
    weight_neighbor = min_values / distance_sum
    
    # 
    neighbor_matrix = time_sample_matrix[topk_idxs.cpu().numpy()]
    
    # 
    if topk_idxs.numel() == 1:
        neighbor_matrix = np.expand_dims(neighbor_matrix, axis=0)
    
    return neighbor_matrix, weight_neighbor, topk_idxs


def find_nearest_neighbors_chebyshev(matrix_new, time_sample_matrix, time_sample_matrix_fill):
    # numpyfloat32
    matrix_new = matrix_new.astype(np.float32)
    time_sample_matrix = time_sample_matrix.astype(np.float32)
    
    # 
    #  (O, D, T)  (O*D*T) 
    query_vector = matrix_new.reshape(-1)
    
    # ，
    # time_sample_matrix  (N, O, D, T)，N
    n_samples = time_sample_matrix.shape[0]
    sample_vectors = time_sample_matrix.reshape(n_samples, -1)
    
    # 
    print('......')
    # 
    chebyshev_distances = np.zeros(n_samples, dtype=np.float32)
    
    # 
    for i in range(n_samples):
        # ：max(|x_i - y_i|)
        chebyshev_distances[i] = np.max(np.abs(sample_vectors[i] - query_vector))
    
    # PyTorchtopk
    chebyshev_distances_tensor = torch.Tensor(chebyshev_distances)
    
    # num_neighbor（）
    num_neighbor = 10
    min_values, topk_idxs = torch.topk(chebyshev_distances_tensor, num_neighbor, dim=-1, largest=False, sorted=True)
    
    print("min_values shape= ", min_values.shape)
    print("topk_idxs shape= ", topk_idxs.shape)
    
    # （）
    distance_sum = torch.sum(min_values)
    weight_neighbor = min_values / distance_sum
    
    # 
    neighbor_matrix = time_sample_matrix[topk_idxs.cpu().numpy()]
    
    # 
    if topk_idxs.numel() == 1:
        neighbor_matrix = np.expand_dims(neighbor_matrix, axis=0)
    
    return neighbor_matrix, weight_neighbor, topk_idxs


def find_nearest_neighbors_canberra(matrix_new, time_sample_matrix, time_sample_matrix_fill):
    # numpyfloat32
    matrix_new = matrix_new.astype(np.float32)
    time_sample_matrix = time_sample_matrix.astype(np.float32)
    
    # 
    #  (O, D, T)  (O*D*T) 
    query_vector = matrix_new.reshape(-1)
    
    # ，
    # time_sample_matrix  (N, O, D, T)，N
    n_samples = time_sample_matrix.shape[0]
    sample_vectors = time_sample_matrix.reshape(n_samples, -1)
    
    # 
    print('......')
    # 
    canberra_distances = np.zeros(n_samples, dtype=np.float32)
    
    # 
    for i in range(n_samples):
        # ：
        denominator = np.abs(query_vector) + np.abs(sample_vectors[i])
        
        # （）
        zero_denominator = (denominator == 0)
        
        # ：
        numerator = np.abs(query_vector - sample_vectors[i])
        
        # ：sum(|x_i - y_i| / (|x_i| + |y_i|))，
        valid_positions = ~zero_denominator
        if np.any(valid_positions):
            canberra_distances[i] = np.sum(numerator[valid_positions] / denominator[valid_positions])
    
    # PyTorchtopk
    canberra_distances_tensor = torch.Tensor(canberra_distances)
    
    # num_neighbor（）
    num_neighbor = 10
    min_values, topk_idxs = torch.topk(canberra_distances_tensor, num_neighbor, dim=-1, largest=False, sorted=True)
    
    print("min_values shape= ", min_values.shape)
    print("topk_idxs shape= ", topk_idxs.shape)
    
    # （）
    distance_sum = torch.sum(min_values)
    weight_neighbor = min_values / distance_sum
    
    # 
    neighbor_matrix = time_sample_matrix[topk_idxs.cpu().numpy()]
    
    # 
    if topk_idxs.numel() == 1:
        neighbor_matrix = np.expand_dims(neighbor_matrix, axis=0)
    
    return neighbor_matrix, weight_neighbor, topk_idxs



def find_nearest_neighbors_correlation(matrix_new, time_sample_matrix, time_sample_matrix_fill):
    # numpyfloat32
    matrix_new = matrix_new.astype(np.float32)
    time_sample_matrix = time_sample_matrix.astype(np.float32)
    
    # 
    #  (O, D, T)  (O*D*T) 
    query_vector = matrix_new.reshape(-1)
    
    # ，
    # time_sample_matrix  (N, O, D, T)，N
    n_samples = time_sample_matrix.shape[0]
    sample_vectors = time_sample_matrix.reshape(n_samples, -1)
    
    # 
    print('......')
    # 
    correlation_coefficients = np.zeros(n_samples, dtype=np.float32)
    
    # 
    query_mean = np.mean(query_vector)
    query_std = np.std(query_vector)
    
    # 
    if query_std == 0:
        query_std = 1e-10
    
    # 
    for i in range(n_samples):
        # 
        sample_mean = np.mean(sample_vectors[i])
        sample_std = np.std(sample_vectors[i])
        
        # 
        if sample_std == 0:
            sample_std = 1e-10
        
        # 
        covariance = np.mean((query_vector - query_mean) * (sample_vectors[i] - sample_mean))
        
        # ：cov(x,y) / (std(x) * std(y))
        correlation_coefficients[i] = covariance / (query_std * sample_std)
    
    # PyTorchtopk
    correlation_coefficients_tensor = torch.Tensor(correlation_coefficients)
    
    # num_neighbor（）
    num_neighbor = 10
    # ：，，largest=True
    max_values, topk_idxs = torch.topk(correlation_coefficients_tensor, num_neighbor, dim=-1, largest=True, sorted=True)
    
    print("max_values shape= ", max_values.shape)
    print("topk_idxs shape= ", topk_idxs.shape)
    
    # （）
    correlation_sum = torch.sum(max_values)
    weight_neighbor = max_values / correlation_sum
    
    # 
    neighbor_matrix = time_sample_matrix[topk_idxs.cpu().numpy()]
    
    # 
    if topk_idxs.numel() == 1:
        neighbor_matrix = np.expand_dims(neighbor_matrix, axis=0)
    
    return neighbor_matrix, weight_neighbor, topk_idxs


def find_nearest_neighbors_jaccard(matrix_new, time_sample_matrix, time_sample_matrix_fill):
    # numpyfloat32
    matrix_new = matrix_new.astype(np.float32)
    time_sample_matrix = time_sample_matrix.astype(np.float32)
    
    # Jaccard
    #  (O, D, T)  (O*D*T) 
    query_vector = matrix_new.reshape(-1)
    
    # ，
    # time_sample_matrix  (N, O, D, T)，N
    n_samples = time_sample_matrix.shape[0]
    sample_vectors = time_sample_matrix.reshape(n_samples, -1)
    
    # Jaccard
    print('...Jaccard...')
    # 
    jaccard_distances = np.zeros(n_samples, dtype=np.float32)
    
    # Jaccard
    for i in range(n_samples):
        # （True）
        query_set = (query_vector != 0)
        sample_set = (sample_vectors[i] != 0)
        
        # 
        intersection = np.logical_and(query_set, sample_set).sum()
        union = np.logical_or(query_set, sample_set).sum()
        
        # 
        if union == 0:
            jaccard_distances[i] = 1.0  # ，
        else:
            # Jaccard：|A∩B| / |A∪B|
            jaccard_similarity = intersection / union
            # Jaccard = 1 - 
            jaccard_distances[i] = 1.0 - jaccard_similarity
    
    # PyTorchtopk
    jaccard_distances_tensor = torch.Tensor(jaccard_distances)
    
    # num_neighbor（Jaccard）
    num_neighbor = 10
    min_values, topk_idxs = torch.topk(jaccard_distances_tensor, num_neighbor, dim=-1, largest=False, sorted=True)
    
    print("min_values shape= ", min_values.shape)
    print("topk_idxs shape= ", topk_idxs.shape)
    
    # （）
    distance_sum = torch.sum(min_values)
    weight_neighbor = min_values / distance_sum
    
    # 
    neighbor_matrix = time_sample_matrix[topk_idxs.cpu().numpy()]
    
    # 
    if topk_idxs.numel() == 1:
        neighbor_matrix = np.expand_dims(neighbor_matrix, axis=0)
    
    return neighbor_matrix, weight_neighbor, topk_idxs




    

def find_nearest_neighbors_hamming(matrix_new, time_sample_matrix, time_sample_matrix_fill):
    # numpyfloat32
    matrix_new = matrix_new.astype(np.float32)
    time_sample_matrix = time_sample_matrix.astype(np.float32)
    
    # 
    #  (O, D, T)  (O*D*T) 
    query_vector = matrix_new.reshape(-1)
    
    # ，
    # time_sample_matrix  (N, O, D, T)，N
    n_samples = time_sample_matrix.shape[0]
    sample_vectors = time_sample_matrix.reshape(n_samples, -1)
    
    # 
    print('......')
    # 
    hamming_distances = np.zeros(n_samples, dtype=np.float32)
    
    # 
    for i in range(n_samples):
        # 
        hamming_distances[i] = np.sum(query_vector != sample_vectors[i])
    
    # PyTorchtopk
    hamming_distances_tensor = torch.Tensor(hamming_distances)
    
    # num_neighbor（）
    num_neighbor = 10
    min_values, topk_idxs = torch.topk(hamming_distances_tensor, num_neighbor, dim=-1, largest=False, sorted=True)
    
    print("min_values shape= ", min_values.shape)
    print("topk_idxs shape= ", topk_idxs.shape)
    
    # （）
    distance_sum = torch.sum(min_values)
    weight_neighbor = min_values / distance_sum
    
    # 
    neighbor_matrix = time_sample_matrix[topk_idxs.cpu().numpy()]
    
    # 
    if topk_idxs.numel() == 1:
        neighbor_matrix = np.expand_dims(neighbor_matrix, axis=0)
    
    return neighbor_matrix, weight_neighbor, topk_idxs


def find_nearest_neighbors_spearman(matrix_new, time_sample_matrix, time_sample_matrix_fill):
    # numpyfloat32
    matrix_new = matrix_new.astype(np.float32)
    time_sample_matrix = time_sample_matrix.astype(np.float32)
    
    # Spearman
    #  (O, D, T)  (O*D*T) 
    query_vector = matrix_new.reshape(-1)
    
    # ，
    # time_sample_matrix  (N, O, D, T)，N
    n_samples = time_sample_matrix.shape[0]
    sample_vectors = time_sample_matrix.reshape(n_samples, -1)
    
    # Spearman
    print('...Spearman...')
    # 
    spearman_correlations = np.zeros(n_samples, dtype=np.float32)
    
    # 
    query_ranks = np.argsort(np.argsort(query_vector))
    
    # Spearman
    for i in range(n_samples):
        # 
        sample_ranks = np.argsort(np.argsort(sample_vectors[i]))
        
        # 
        rank_diffs = query_ranks - sample_ranks
        
        # Spearman：1 - (6 * sum(diff^2)) / (n * (n^2 - 1))
        n = len(query_vector)
        sum_squared_diffs = np.sum(rank_diffs ** 2)
        spearman_correlations[i] = 1.0 - (6.0 * sum_squared_diffs) / (n * (n**2 - 1))
    
    # PyTorchtopk
    spearman_correlations_tensor = torch.Tensor(spearman_correlations)
    
    # num_neighbor（）
    num_neighbor = 10
    # ：，，largest=True
    max_values, topk_idxs = torch.topk(spearman_correlations_tensor, num_neighbor, dim=-1, largest=True, sorted=True)
    
    print("max_values shape= ", max_values.shape)
    print("topk_idxs shape= ", topk_idxs.shape)
    
    # （）
    correlation_sum = torch.sum(max_values)
    weight_neighbor = max_values / correlation_sum
    
    # 
    neighbor_matrix = time_sample_matrix[topk_idxs.cpu().numpy()]
    
    # 
    if topk_idxs.numel() == 1:
        neighbor_matrix = np.expand_dims(neighbor_matrix, axis=0)
    
    return neighbor_matrix, weight_neighbor, topk_idxs



def find_nearest_neighbors_mahalanobis(matrix_new, time_sample_matrix, time_sample_matrix_fill):
    # numpyfloat32
    matrix_new = matrix_new.astype(np.float32)
    time_sample_matrix = time_sample_matrix.astype(np.float32)
    
    # 
    #  (O, D, T)  (O*D*T) 
    query_vector = matrix_new.reshape(-1)
    
    # ，
    # time_sample_matrix  (N, O, D, T)，N
    n_samples = time_sample_matrix.shape[0]
    sample_vectors = time_sample_matrix.reshape(n_samples, -1)
    
    # 
    print('......')
    # 
    mean_vector = np.mean(sample_vectors, axis=0)
    
    # 
    centered_vectors = sample_vectors - mean_vector
    covariance_matrix = np.dot(centered_vectors.T, centered_vectors) / (n_samples - 1)
    
    # 
    lambda_val = 1e-6  # 
    covariance_matrix += lambda_val * np.eye(covariance_matrix.shape[0])
    
    # 
    try:
        inv_covariance_matrix = np.linalg.inv(covariance_matrix)
    except np.linalg.LinAlgError:
        print(": ，")
        inv_covariance_matrix = np.linalg.pinv(covariance_matrix)
    
    # 
    print('......')
    # 
    mahalanobis_distances = np.zeros(n_samples, dtype=np.float32)
    
    # 
    for i in range(n_samples):
        # 
        diff = query_vector - sample_vectors[i]
        
        # ：sqrt((x-y)^T * inv_cov * (x-y))
        mahalanobis_distances[i] = np.sqrt(np.dot(np.dot(diff, inv_covariance_matrix), diff.T))
    
    # PyTorchtopk
    mahalanobis_distances_tensor = torch.Tensor(mahalanobis_distances)
    
    # num_neighbor（）
    num_neighbor = 10
    min_values, topk_idxs = torch.topk(mahalanobis_distances_tensor, num_neighbor, dim=-1, largest=False, sorted=True)
    
    print("min_values shape= ", min_values.shape)
    print("topk_idxs shape= ", topk_idxs.shape)
    
    # （）
    distance_sum = torch.sum(min_values)
    weight_neighbor = min_values / distance_sum
    
    # 
    neighbor_matrix = time_sample_matrix[topk_idxs.cpu().numpy()]
    
    # 
    if topk_idxs.numel() == 1:
        neighbor_matrix = np.expand_dims(neighbor_matrix, axis=0)
    
    return neighbor_matrix, weight_neighbor, topk_idxs


# import numpy as np
# import torch
# from dtaidistance import dtw

# def find_nearest_neighbors_dtw(matrix_new, time_sample_matrix, time_sample_matrix_fill):
#     # numpyfloat32
#     matrix_new = matrix_new.astype(np.float32)
#     time_sample_matrix = time_sample_matrix.astype(np.float32)
    
#     # 
#     query_vector = matrix_new.reshape(-1)
    
#     # ，
#     n_samples = time_sample_matrix.shape[0]
#     sample_vectors = time_sample_matrix.reshape(n_samples, -1)
    
#     print('...DTW...')
#     dtw_distances = np.zeros(n_samples, dtype=np.float32)
    
#     # DTW
#     for i in range(n_samples):
#         # DTW
#         dtw_distances[i] = dtw.distance(query_vector, sample_vectors[i])
    
#     # PyTorchtopk
#     dtw_distances_tensor = torch.Tensor(dtw_distances)
    
#     # num_neighbor
#     num_neighbor = 10
#     min_values, topk_idxs = torch.topk(dtw_distances_tensor, num_neighbor, dim=-1, largest=False, sorted=True)
    
#     print("min_values shape= ", min_values.shape)
#     print("topk_idxs shape= ", topk_idxs.shape)
    
#     # （，）
#     distance_sum = torch.sum(1.0 / (min_values + 1e-8))
#     weight_neighbor = (1.0 / (min_values + 1e-8)) / distance_sum
    
#     # 
#     neighbor_matrix = time_sample_matrix[topk_idxs.cpu().numpy()]
    
#     if topk_idxs.numel() == 1:
#         neighbor_matrix = np.expand_dims(neighbor_matrix, axis=0)
    
#     return neighbor_matrix, weight_neighbor, topk_idxs

import numpy as np
import torch
from dtaidistance import dtw

def find_nearest_neighbors_dtw(matrix_new, time_sample_matrix, time_sample_matrix_fill):
    # matrix_new: (D, T)
    # time_sample_matrix: (N, D, T)
    matrix_new = matrix_new.astype(np.float32)
    time_sample_matrix = time_sample_matrix.astype(np.float32)
    
    n_samples = time_sample_matrix.shape[0]
    D = matrix_new.shape[0]
    
    print('...DTW...')
    dtw_distances = np.zeros(n_samples, dtype=np.float32)
    
    for i in range(n_samples):
        dist = 0.0
        for d in range(D):
            seq1 = matrix_new[d].reshape(-1)  # 
            seq2 = time_sample_matrix[i, d].reshape(-1)  # 
            dist += dtw.distance(seq1, seq2)
        dtw_distances[i] = dist / D  # 
    
    dtw_distances_tensor = torch.Tensor(dtw_distances)
    num_neighbor = 10
    min_values, topk_idxs = torch.topk(dtw_distances_tensor, num_neighbor, dim=-1, largest=False, sorted=True)
    
    print("min_values shape= ", min_values.shape)
    print("topk_idxs shape= ", topk_idxs.shape)
    
    distance_sum = torch.sum(1.0 / (min_values + 1e-8))
    weight_neighbor = (1.0 / (min_values + 1e-8)) / distance_sum
    
    neighbor_matrix = time_sample_matrix[topk_idxs.cpu().numpy()]
    
    if topk_idxs.numel() == 1:
        neighbor_matrix = np.expand_dims(neighbor_matrix, axis=0)
    
    return neighbor_matrix, weight_neighbor, topk_idxs


def find_nearest_neighbors_similarity(matrix_new,time_sample_matrix,time_sample_matrix_fill):
    # ===================== ：（） =====================
    def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        """
        （）
        :param a: 1（，b）
        :param b: 2（，a）
        :return: （0~1，）
        """
        # 
        vec_a = a.flatten()
        vec_b = b.flatten()
        
        # ，
        dot_product = np.dot(vec_a, vec_b)
        norm_a = np.linalg.norm(vec_a)
        norm_b = np.linalg.norm(vec_b)
        eps = 1e-8
        
        similarity = dot_product / (norm_a * norm_b + eps)
        # 0~1（）
        return max(0.0, min(1.0, similarity))
    
    # !!!!!!!!!!!!!!!!!!() !!!!!!!!!!!!!!!!!!!!!!!!!
    matrix_new = matrix_new.astype(np.float32)
    # 
    #sample_matrix = get_sample_matrix(matrix_new)
    # !!!!!!!!!!!!
    #new_time_sample_matrix_fill = multiply_matrix(time_sample_matrix_fill,sample_matrix)
    #new_time_sample_matrix_fill = new_time_sample_matrix_fill.astype(np.float32)
    #time_sample_matrix_fill=window_slide(matrix_past,matrix_past.shape[0],window_size=60,stride=60)
    #time_sample_matrix_fill = window_slide(matrix_past,matrix_past.shape[0],window_size=1440,stride=1440)
    #time_sample_matrix_fill = window_slide(matrix_past,matrix_past.shape[0],window_size=2,stride=2)
    #  
    #  =14 =60*1440=86400 =10
    M = time_sample_matrix_fill.shape[2]
    # (10,60,14,1440)——>(10,14,60,1440) ——> (10,1209600)
    train_input = time_sample_matrix_fill.transpose((0,2,1,3)).reshape((int(time_sample_matrix_fill.shape[0]),-1))
    # !!!!!!!!!!!!!!!!!!!M=60！！！！Ks！！！！！！！！
    #pq = nanopq.PQ(M,Ks=16) 
    pq = nanopq1.PQ(M,Ks=8,metric="dot")    
    #  
    print('...Start training codewords...')
    pq.fit(train_input)
    # 
    print('...Start Quantization...')
    matrix_past_train_code = pq.encode(train_input)
    #   
    # (60,14,1440)——>(14,60,1440) ——> (1209600)
    query = matrix_new.transpose((1,0,2)).reshape((-1))
    DistanceTable = pq.dtable(query)
    dists = DistanceTable.adist(matrix_past_train_code)
    dists = torch.Tensor(dists)
    # !!!!!!! n !!!!!!!!!!!!
    num_neighbor = 8
    # ========== torch.topk：n，diffn========== 
    # min_values, topk_idxs = torch.topk(dists, num_neighbor, dim=-1, largest=False, sorted=True)
    # print("min_values shape= ",min_values.shape)
    # print("topk_idxs shape= ",topk_idxs.shape)
    # # ========== torch.topk：n，diffn========== 
    # max_values, topk_idxs = torch.topk(dists, num_neighbor, dim=-1, largest=True, sorted=True)
    # print("max_values shape= ",max_values.shape)
    # print("topk_idxs shape= ",topk_idxs.shape)
    # ========== torch.topk：n，diffn========== 
    # 1：dists，「」
    # sorted_dists_values：；sorted_idxs：
    sorted_dists_values, sorted_idxs = torch.sort(dists, dim=-1, descending=False)
    # 2：（num_neighbor）
    total_num = len(sorted_idxs)
    middle_start_idx = (total_num - num_neighbor) // 2  # 
    print('middle_start_idx', middle_start_idx)
    middle_end_idx = middle_start_idx + num_neighbor    # 
    print('middle_end_idx', middle_end_idx)
    # 3：num_neighbor
    topk_idxs = sorted_idxs[middle_start_idx:middle_end_idx]  # num_neighbor
    middle_values = sorted_dists_values[middle_start_idx:middle_end_idx]  # 
    
    # ========== ：num_neighbor ==========
    # 1. numpy（）
    topk_idxs_np = topk_idxs.cpu().numpy()
    # 2. 
    neighbor_similarities = []
    # 3. ，matrix_new
    for idx in topk_idxs_np:
        # （time_sample_matrix_fill，PQ）
        neighbor_data = time_sample_matrix_fill[idx]
        # matrix_new（）
        if neighbor_data.shape != matrix_new.shape:
            # ，reshape（，）
            neighbor_data = neighbor_data.reshape(matrix_new.shape)
        # matrix_new
        sim = cosine_similarity(matrix_new, neighbor_data)
        neighbor_similarities.append(sim)
    # 4. 
    avg_similarity = np.mean(neighbor_similarities)
    # 5. （）
    print(f"\n=====  =====")
    print(f"：{[round(s, 4) for s in neighbor_similarities]}")
    print(f"{num_neighbor}：{round(avg_similarity, 4)}")
    print(f"==========================\n")
    
    #  （：DDW ）
    # 
    # distance_sum = torch.sum(min_values)
    # distance_sum = torch.sum(max_values)
    distance_sum = torch.sum(middle_values)
    # （1，num_neighbor）
    # weight_neighbor = min_values / distance_sum
    # weight_neighbor = max_values / distance_sum
    weight_neighbor = middle_values / distance_sum

    # ========== ：（） ==========
    # time_sample_matrix0
    max_valid_idx = time_sample_matrix.shape[0] - 1
    # topk_idxsmax_valid_idxmax_valid_idx
    topk_idxs = torch.clamp(topk_idxs, min=0, max=max_valid_idx)

    # 
    neighbor_matrix = time_sample_matrix[topk_idxs,:,:,:]
    if topk_idxs.numel() == 1:
        neighbor_matrix = np.expand_dims(neighbor_matrix, axis=0)
    
    # ========== ：avg_similarity ==========
    return neighbor_matrix, weight_neighbor, topk_idxs, avg_similarity

