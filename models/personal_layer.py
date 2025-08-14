import torch
import torch.nn as nn
import torch.nn.functional as F
#from models.gwn import gwn
class personal_layer(nn.Module):
    def __init__(self,c_in,c_out,c_hidden=128,shape=[32,3,220,13]):
        super(personal_layer,self).__init__()
        self.layer1 = torch.nn.Conv2d(c_in, c_hidden, kernel_size=(1, 1), padding=(0,0), stride=(1,1), bias=True)
        self.layer2 = torch.nn.Conv2d(c_hidden,c_hidden,kernel_size=(1, 1), padding=(0,0), stride=(1,1), bias=True)
        self.layer3 = torch.nn.Conv2d(c_hidden,c_out,kernel_size=(1, 1), padding=(0,0), stride=(1,1), bias=True)
        self.layer4 = nn.Linear(c_out*shape[2]*shape[3],c_hidden)
        self.layer5 = nn.Linear(c_hidden,c_hidden)
        self.layer6 = nn.Linear(c_hidden,c_hidden)
        self.dropout = nn.Dropout(p=0.3)
        self.layer7 = nn.Linear(c_hidden,2)


    def forward(self,x):
        x = F.relu(self.layer1(x))
        x = F.relu(self.layer2(x))
        x = self.layer3(x)
        x = x.reshape(x.shape[0],-1)
        x = F.sigmoid(self.layer4(x))
        x = self.dropout(x)
        x = F.relu(self.layer5(x))
        x = F.sigmoid(self.layer6(x))
        x = self.dropout(x)
        x = self.layer7(x)
        return x
