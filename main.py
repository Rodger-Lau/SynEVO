import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm
#import tools.my_utils
#from tools.my_utils import *
from tools.metrics import *
from models.gwn import gwnet
from tools.dataloader import *
from tools.gradient_compute import *
from tools.util import *
import os
from torch.utils.data import Dataset
import torch.optim as optim
from engine import *
import argparse
parser = argparse.ArgumentParser()
parser.add_argument('--dataset', type=str, default = None)
args = parser.parse_args()
dataset_path = args.dataset
#dataset_path = 'SIP'
if dataset_path == 'CHI':
    tasks = ['RISK','TAXIDROP','TAXIPICK']
elif dataset_path == 'NYC':
    tasks = ['CROWDIN','CROWDOUT','TAXIDROP','TAXIPICK']
else:
    tasks = ['FLOW','SPEED']
#dataset_path = './data/data/CHI'
dataset_path = os.path.join('./data/data',dataset_path)
# adj_path = './data/data/chi_adj.npy'
# adj_matrix = np.load(adj_path)
#adj_matrix = torch.tensor(adj_matrix)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#tasks = os.listdir(dataset_path)
task_dirs = [os.path.join(dataset_path, item) for item in tasks]
train_loaders = {}
val_loaders = {}
test_loaders = {}
task_per_dir = 4
for i in range(len(task_dirs)):
    train_loaders[i] = {}
    val_loaders[i] = {}
    test_loaders[i] = {}
in_dim = 3
scalers=[]
batch_size = 32
saved = False
first_stage_num_epochs = 30
for i in range(len(task_dirs)):
    dataloaders, scaler, num_nodes = get_dataloaders_scaler_and_split_task(task_dirs[i], batch_size,task_per_dir=task_per_dir)
    #print(len(dataloaders))
    for j in range(len(dataloaders)):
        train_loaders[i][j]=(dataloaders[j]['train'])
        val_loaders[i][j]=(dataloaders[j]['val'])
        test_loaders[i][j]=(dataloaders[j]['test'])
    scalers.append(scaler)
new_i = 1
if args.dataset == 'NYC': new_i=3
new_j = len(train_loaders[0])-1
new_train_loader = train_loaders[new_i][new_j]
new_val_loader = val_loaders[new_i][new_j]
new_test_loader = test_loaders[new_i][new_j]
new_scaler = scalers[new_i][new_j]
no_task = 0
no_temporal = 0
sum_gradients = []
cat_gradients = []
print('we skip task %d for %s'%(new_j,task_dirs[new_i]))
for i in range(len(train_loaders)-no_task):
    sum_gradients.append([])
    cat_gradients.append([])
    losses = []
    for j in range(len(train_loaders[i])-no_temporal):
        print('task %d for %s start training...' % (j,task_dirs[i]))
        running_loss = 0.0
        train_loader = train_loaders[i][j]
        val_loader = val_loaders[i][j]
        scaler = scalers[i][j]
        drop_out_p = 0.3
        model = gwnet(device=device, num_nodes=num_nodes, gcn_bool=True, addaptadj=True, in_dim=in_dim, dropout=drop_out_p)
        model.to(device)
        learning_rate = 0.01
        weight_dacay = 0.001
        criterion = MaskedMAELoss()
        optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_dacay)
        for epoch in tqdm(range(first_stage_num_epochs)):
            #print(len(train_loader))
            train(scaler,train_loader,epoch,optimizer,criterion,model,device,in_dim)
            #if epoch % 10 == 0:
            validate(scaler,val_loader,criterion,model,device,in_dim)
        sum_gradient, cat_gradient = compute_gradient(model,val_loader,device,criterion,in_dim,scaler)
        print(sum_gradient,len(cat_gradient))
        sum_gradients[i].append(sum_gradient)
        cat_gradients[i].append(cat_gradient)
min_gradient,min_i,min_j = get_min_gradient(sum_gradients,new_i,new_j)
sample_order,difference_matrix,d_max = sort_sample_by_gradient(min_i,min_j,cat_gradients)
print(sample_order)
second_stage_circle = 5
second_stage_num_epochs = 10
p_common = 0.5
common_model = gwnet(device=device,num_nodes=num_nodes,gcn_bool=True,addaptadj=True,in_dim=in_dim,dropout=p_common)
personal_extractor = gwnet(device=device,num_nodes=num_nodes,gcn_bool=True,addaptadj=True,in_dim=in_dim,dropout=0.3)
weight_decay_common = 0.5
common_learning_rate = 0.01
common_model_optimizer = optim.Adam(common_model.parameters(), lr=common_learning_rate, weight_decay=weight_decay_common)
criterion = MaskedMAELoss()
p0=0.5
lambda0 = 0.05
common_train_loss = []
common_val_mae = []
common_val_rmse = []
common_val_mape = []
for circle in range(second_stage_circle):
    for i_j_couple in sample_order:
        i = i_j_couple[0]
        j = i_j_couple[1]
        if i==new_i and j==new_j:continue
        print('task %d for %s start training...' % (j, task_dirs[i]))
        train_loader = train_loaders[i][j]
        val_loader = val_loaders[i][j]
        test_loader = test_loaders[i][j]
        scaler = scalers[i][j]
        difference_value = difference_matrix[i][j]
        p_common = my_sigmoid(p0,difference_value)
        weight_decay_common = my_sigmoid(lambda0,difference_value)
        common_model.dropout = p_common
        common_model_optimizer = optim.Adam(common_model.parameters(), lr=common_learning_rate,
                                            weight_decay=weight_decay_common)
        common_model.to(device)
        for epoch in tqdm(range(second_stage_num_epochs)):
            common_train_loss.append(
                train(scaler, train_loader, epoch, common_model_optimizer, criterion, common_model, device, in_dim))
            mae, rmse, mape = validate(scaler, val_loader, criterion, common_model, device, in_dim)
            common_val_mae.append(mae)
            common_val_rmse.append(rmse)
            common_val_mape.append(mape)
if saved:
    torch.save(common_model.state_dict(),f'./state_dict/common_model_{args.dataset}.pth')
third_stage_circle = 5
third_stage_num_epochs = 20
p_personal = 0.1
personal_extractor = gwnet(device=device,num_nodes=num_nodes,gcn_bool=True,addaptadj=True,in_dim=in_dim,dropout=p_personal)
weight_decay_personal = 0.1
personal_learning_rate = 0.01
personal_extractor_optimizer = optim.Adam(personal_extractor.parameters(), lr=personal_learning_rate, weight_decay=weight_decay_personal)
base_train_loader = train_loaders[min_i][min_j]
base_scaler = scalers[min_i][min_j]
local_min_i = min_i
local_min_j = min_j
personal_extractor.to(device)
for _ in range(third_stage_circle):
    for i_j_couple in sample_order[1:]:

        i = i_j_couple[0]
        j = i_j_couple[1]
        if i==new_i and j==new_j:continue
        print('contrastive training between \'task %d for %s\' and \'task %d for %s\' starts......' % (local_min_j, task_dirs[local_min_i], j, task_dirs[i]))
        contrastive_train_loader = train_loaders[i][j]
        contrastive_val_loader = val_loaders[i][j]
        contrastive_test_loader = test_loaders[i][j]
        contrastive_scaler = scalers[i][j]
        for epoch in range(third_stage_num_epochs):
            contrastive_train(base_train_loader,contrastive_train_loader,personal_extractor,base_scaler,contrastive_scaler
                          ,in_dim,device,epoch,criterion,personal_extractor_optimizer,batch_size)
        local_min_i = i
        local_min_j = j
        base_scaler = scalers[local_min_i][local_min_j]
        base_train_loader = train_loaders[local_min_i][local_min_j]
    print('contrastive training between \'task %d for %s\' and \'task %d for %s\' starts......' % (local_min_j, task_dirs[local_min_i], min_j, task_dirs[min_i]))
    #personal_extractor.to(device)
    contrastive_train_loader = train_loaders[min_i][min_j]
    contrastive_val_loader = val_loaders[min_i][min_j]
    contrastive_test_loader = test_loaders[min_i][min_j]
    contrastive_scaler = scalers[min_i][min_j]
    for epoch in range(third_stage_num_epochs):
        contrastive_train(base_train_loader, contrastive_train_loader, personal_extractor, base_scaler, contrastive_scaler
                      , in_dim, device, epoch, criterion, personal_extractor_optimizer, batch_size)
if saved:
    torch.save(personal_extractor.state_dict(),f'./state_dict/personal_extractor_{args.dataset}.pth')
fourth_stage_num_epochs = 100
print('task %d for %s start training...' % (new_j,task_dirs[new_i]))
coupled_train_loss = []
coupled_train_val_mape = []
coupled_train_val_mae=[]
coupled_train_val_rmse = []
coupled_model =common_model
coupled_model.to(device)
coupled_learning_rate = 0.01
difference_value = difference_matrix[new_i][new_j]
kappa=1e6
G_store = get_G_store(personal_extractor=personal_extractor,train_loaders=train_loaders)
new_re = get_new_re(new_train_loader=new_train_loader,personal_extractor=personal_extractor)
min_distance = min_euclidean_distance(query_vector=new_re,vector_store=G_store)
coupled_weight_decay = 0.0001
if min_distance<kappa:
    coupled_model =common_model
    coupled_model.to(device)
    coupled_model.dropout = my_sigmoid(p0,difference_value)
    coupled_weight_decay = my_sigmoid(lambda0,difference_value)
    coupled_optimizer = optim.Adam(coupled_model.parameters(), lr=coupled_learning_rate, weight_decay=coupled_weight_decay)
    for epoch in range(fourth_stage_num_epochs):
        coupled_train_loss.append(
            train(new_scaler, new_train_loader, epoch, coupled_optimizer, criterion, coupled_model, device, in_dim))
        mae, rmse, mape = validate(new_scaler, new_val_loader, criterion, coupled_model, device, in_dim)
        coupled_train_val_mae.append(mae)
        coupled_train_val_rmse.append(rmse)
        coupled_train_val_mape.append(mape)
else:
    coupled_model = gwnet(device=device,num_nodes=num_nodes,gcn_bool=True,addaptadj=True,in_dim=in_dim,dropout=0.1*p0)
    coupled_optimizer = optim.Adam(coupled_model.parameters(), lr=coupled_learning_rate, weight_decay=0.1*lambda0)
    for epoch in range(fourth_stage_num_epochs):
        coupled_train_loss.append(
            train(new_scaler, new_train_loader, epoch, coupled_optimizer, criterion, coupled_model, device, in_dim))
        mae, rmse, mape = validate(new_scaler, new_val_loader, criterion, coupled_model, device, in_dim)
        coupled_train_val_mae.append(mae)
        coupled_train_val_rmse.append(rmse)
        coupled_train_val_mape.append(mape)
test_mae, test_rmse, test_mape = test(new_scaler, new_test_loader, criterion, coupled_model, device, in_dim)
# # if saved:
# #     torch.save(coupled_model,'./coupled_model_NYC.pth')
#
# with open("./metrics/SIP/common_train_loss.txt", 'w') as train_los:
#     train_los.write(str(common_train_loss))
# with open("./metrics/SIP/common_val_mae.txt", 'w') as validate_mae:
#     validate_mae.write(str(common_val_mae))
# with open("./metrics/SIP/common_val_rmse.txt", 'w') as validate_rmse:
#     validate_rmse.write(str(common_val_rmse))
# with open("./metrics/SIP/common_val_mape.txt", 'w') as validate_mape:
#     validate_mape.write(str(common_val_mape))
# with open("./metrics/SIP/test_mae_rmse_mape.txt", 'w') as tt:
#     tt.write(str(test_mae, test_rmse, test_mape))




