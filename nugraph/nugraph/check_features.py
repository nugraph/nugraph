import os
os.environ['NUGRAPH_DIR'] = '/tmp'
os.environ['NUGRAPH_DATA'] = '/nugraph'
os.environ['NUGRAPH_LOG'] = '/tmp'
import torch
import nugraph as ng
nudata = ng.data.H5DataModule('/nugraph/NG2-paper.gnn.h5', batch_size=1)
batch = next(iter(nudata.train_dataloader()))
print('Hit features:', batch.get_node_store('hit')['x'].shape)
