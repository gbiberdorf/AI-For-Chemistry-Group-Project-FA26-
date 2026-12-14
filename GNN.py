#!/usr/bin/env python3

# AI was used to help with the RAM issue

# Data set from https://streptomedb.vm.uni-freiburg.de/streptomedb/
# Trying to predict antimicrobial activity from structural data (antibiotics, antibacterial)
# installed Deepchem to healp featurize
import numpy as np
import pandas as pd
from rdkit import Chem
import re
import gc

import copy
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter


import optuna
import torch
from torch import nn
import torch.optim as optim
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from sklearn.model_selection import train_test_split
from torch_geometric.nn import GINEConv, global_mean_pool
from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    average_precision_score,
    precision_recall_curve,
    auc,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)
print('Done importing!')

#device shtuff, helps decide what gpu or to default to cpu
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

# shemieintgienre up parameters
coding_mode = 1
seed = 42
torch.manual_seed(seed)
bs = 32 # batch size
N_trials = 150
epochs = 30
sns.set_theme()
Path("./testing/").mkdir(exist_ok=True)
Path("./figures/").mkdir(exist_ok=True)
data_set = Chem.SDMolSupplier('streptomedb.sdf', removeHs=False) #gives smiles, name, id, weight, hbd, rotatable bonds, pubchem id, organism, pmids, activites, sythesis route


# this is to select the antibiotic or antibacterial activity associated small molecules
activity_index = []
non_empty_activity = []
for mol in data_set:
    if mol is None:
        continue  # Skip malformed records
    props = mol.GetPropsAsDict()
    for key, value in props.items():
        if key == 'activities' and value != '':
            non_empty_activity.append(mol) 

            if re.search(r"anti(biotic|bacterial)", value, re.IGNORECASE) != None:
                activity_index.append(int(1))
            else:
                activity_index.append(int(0))


# Pre model graph set up, smile conversion and stuff
## maybe try to add a graph feature for hydrophobicity
## an edge feature could be distances, maybe angle and torsion featurization?
## take out some testing data early??? ensure no leakage
## made 8550 graphs, each atom had 37 features (one hot encoded) and each edge had 14. One targe property for antibacterial proerties



# here is alist of all values that will be accepted for different atom properties not including the 'other option'
ATOM_TYPES = ["C", "N", "O", "S", "F", "Cl", "Br", "I", "P"]
DEGREES = [0, 1, 2, 3, 4, 5]
FORMAL_CHARGES = [-2, -1, 0, 1, 2]
HYBRIDIZATIONS = [
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
]
NUM_HYDROGENS = [0, 1, 2, 3, 4]

#do the same thing for bond features
BOND_TYPES = [
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
]
BOND_STEREO = [
    Chem.rdchem.BondStereo.STEREONONE,
    Chem.rdchem.BondStereo.STEREOANY,
    Chem.rdchem.BondStereo.STEREOZ,
    Chem.rdchem.BondStereo.STEREOE,
    Chem.rdchem.BondStereo.STEREOCIS,
    Chem.rdchem.BondStereo.STEREOTRANS,
]





#get a one hot encoding of the value, with the final category representing other
def one_hot_with_other(value, choices):
    result = [0.0] * (len(choices) + 1)
    if value in choices:
        result[choices.index(value)] = 1.0
    else:
        result[-1] = 1.0
    return result

#Function to get the one hot features
def atom_features(atom):
    features = []
    features += one_hot_with_other(atom.GetSymbol(), ATOM_TYPES)
    features += one_hot_with_other(atom.GetDegree(), DEGREES)
    features += one_hot_with_other(atom.GetFormalCharge(), FORMAL_CHARGES)
    features += one_hot_with_other(atom.GetHybridization(), HYBRIDIZATIONS)
    features.append(float(atom.GetIsAromatic()))
    features.append(float(atom.IsInRing()))
    features += one_hot_with_other(atom.GetTotalNumHs(), NUM_HYDROGENS)
    return features


#method gets one hot encoding for categorical features and binary value for binary features
def bond_features(bond):
    features = []
    features += one_hot_with_other(bond.GetBondType(), BOND_TYPES)
    features.append(float(bond.GetIsConjugated()))
    features.append(float(bond.IsInRing()))
    features += one_hot_with_other(bond.GetStereo(), BOND_STEREO)
    return features


#calculate sizes for node and edge features with an example molecule
NODE_DIM = len(atom_features(Chem.MolFromSmiles("C").GetAtomWithIdx(0)))
EDGE_DIM = len(bond_features(Chem.MolFromSmiles("CC").GetBondWithIdx(0)))
# print(NODE_DIM,EDGE_DIM) # 37 node features and 14 bond features (1 bond, so the one hot encoding takes all possible values+1 for other. If yes/no it's only 1 position)


#converta smiles string to a graphy
def smiles_to_graph(smiles, target):
    mol = Chem.MolFromSmiles(smiles) # read in the molecule from smiles data
    if mol is None: #skip if none
        return None
    
    # Atom features to pytorch tensor
    x = torch.tensor([atom_features(atom) for atom in mol.GetAtoms()], dtype=torch.float32)

    edge_indices = []
    edge_attributes = []
    for bond in mol.GetBonds(): # setting up bond attributes and their associated indicies
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        features = bond_features(bond)
        # Both directions for each undirected chemical bond
        edge_indices.extend([[i, j], [j, i]])
        edge_attributes.extend([features, features])

    if edge_indices: # if not none?
        edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous() #transposes and writes to new memory block boy
        edge_attr = torch.tensor(edge_attributes, dtype=torch.float32)
    else: # none?
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, EDGE_DIM), dtype=torch.float32)
    
    #filter out microbial property and make pytorch tensor for target property 
    y = torch.tensor(target, dtype=torch.float)

    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y) #puts data in atom feature, edge index, edge attribute, and target property feature?


graphs = []
num = 0
#make graphs with smiles and prediction target column
for molecule in non_empty_activity:
    graph = smiles_to_graph(molecule.GetProp('canonical_smiles'), activity_index[num])
    num = num+1
    if graph is not None:
        graphs.append(graph)

# print("First graph:", graphs[0])
# settin upt the trianing, validation, and testing load objects
classification = [graph.y.item() for graph in graphs]
indices = np.arange(len(graphs))
train_idx, test_and_val_idx = train_test_split(indices, test_size=0.20, random_state=seed, stratify=classification)
test_and_val_classification = [classification[i] for i in test_and_val_idx] #getting associated classification
test_idx, val_idx = train_test_split(test_and_val_idx, test_size=0.5, random_state=seed,stratify=test_and_val_classification)

train_graphs = [graphs[i] for i in train_idx]
val_graphs = [graphs[i] for i in val_idx]
test_graphs = [graphs[i] for i in test_idx]

train_loader = DataLoader(train_graphs, batch_size=bs, shuffle=True)
val_loader = DataLoader(val_graphs, batch_size=bs, shuffle=False)
test_loader = DataLoader(test_graphs, batch_size=bs, shuffle=False)


# print("Training:", len(train_graphs))
# print("Validation:", len(val_graphs))
# print("Test:", len(test_graphs))


# Model
## Create model and initialize variables
### Model will include GNN -> Node features to FFNN for classification (compare node with edge and Node+edge)
### Batch (64-128 due to small sample size), convert to tensor. Stratified should be fine since we have ~50%, (I'm just gonna do a train val test split (80/10/10) since we have even values but low amounts of data x<5000, maximize training molecules)
### Do I embbed?
## Model Trainer
### Loss function - logits loss with pos_weight=(neg/pos weight - 4?)?
### Optuna
### Epocher
### single forward
#### Forward should only alter which features?

#First going to split and batch data since it's already in the tensor set

class EdgeMPNNModel(nn.Module): #tried a different way of doing the classes because I wanted to call the model and have it self contained outside of my other functions
    def __init__(self, node_dim, edge_dim,aggregation,num_layers, dropout, hidden_dim=32):
        super().__init__()

        # switched to a Graph Isomorphism Network

        self.node_in = nn.Linear(node_dim, hidden_dim) #projects variable atom and edge representation to hidden
        self.edge_in = nn.Linear(edge_dim, hidden_dim)

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for dawg in range(num_layers): #convolutional repeat section
            meep = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim), #normalize befoe actvation function
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.convs.append(GINEConv(meep, aggr=aggregation)) # running each convolution through the GINE
            self.norms.append(nn.BatchNorm1d(hidden_dim))

        # input -> hidden -> (convolution -> normalization -> droupout)xN -> Classification
        
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )

    # the model propgator. Get the edge and features to the hidden dimension size. Convolutes, normalizes, ReLus, and then drops out nodes before pooing and then classification
    def forward(self, data): 
        x = self.node_in(data.x)
        edge_attr = self.edge_in(data.edge_attr)

        for conv, norm in zip(self.convs,self.norms):
            middle_layers = self.dropout(torch.relu(norm(conv(x, data.edge_index, edge_attr))))
            x = x + middle_layers # the updating

        x = global_mean_pool(x, data.batch) # to aggregate the node features to their specific graphs

        return self.classifier(x).view(-1)
    


# this was the class I acutally used to run the model. Should have done this for all of my other scripts but you live and you learn
class controler():
    def __init__(self):
        return
    
    # running function to actually create the studys and the optunas
    def runner(self,N_trials,node_dim,edge_dim, epochs,optuna_train_graphs,optuna_val_graphs):

        self.node_dim = node_dim 
        self.edge_dim = edge_dim
        self.epochs = epochs
        self.optuna_train_graphs = optuna_train_graphs
        self.optuna_val_graphs = optuna_val_graphs


        # create the study
        study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(n_startup_trials=5,multivariate=True),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5,n_warmup_steps=3,interval_steps=1))

        #optimize it
        study.optimize(self.optuna_optimizer, n_trials=N_trials)

        #return the best trial
        best_trial = study.best_trial
        return best_trial
    
    # defining the actual hyperparameters to be optimized and the potential values they can take on. also sets up the model/optimizer/ and criterion
    def optuna_optimizer(self,trial):
        #optuna stuff node_dim, edge_dim, hidden_dim=32
        self.hidden_dim = trial.suggest_int("hidden_dim", 32, 256)
        num_layers = trial.suggest_int("num_layers", 2, 4)
        learning_rate = trial.suggest_float(f"learning_rate", 3e-4, 3e-3, log=True)
        droupout = trial.suggest_float(f"droupout_rate", 0.0, 0.5)
        weight_decay=trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True)
        aggregation=trial.suggest_categorical("aggregation_function",['sum','mean','max'])

        #model
        self.model = EdgeMPNNModel(self.node_dim,self.edge_dim,aggregation,num_layers,droupout,self.hidden_dim).to(device)

        #optimizer and criterion
        self.optimizer = optim.AdamW(self.model.parameters(),lr=learning_rate,weight_decay=weight_decay)
        self.crit = nn.BCEWithLogitsLoss()

        #epocher el o el
    
        try:
            return self.epocher(epochs, trial)
        finally:
            self._free() # only portion I need needed to get some help with 

    # the epocher function acually to be run. pretty standard at this point as it compares the trianing and validation data and saves teh best epoch
    def epocher(self,epochs,trial):

        best_auroc = -1
        epoch_of_best_auroc = -1
        best_model_state = None
        epoch_train_auc = []
        epoch_val_auc = []
        epoch_train_loss =[]
        epoch_val_loss =[]
        for epoch in range(epochs):
            self.model.train()
            total_loss = 0.0
            n_samples = 0
            predict = []
            trueth = []
            for batch in self.optuna_train_graphs:
                batch = batch.to(device)

                self.optimizer.zero_grad()

                predictions = self.model(batch)
                targets = batch.y.view(-1)

                loss = self.crit(predictions, targets)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()

                batch_size = targets.size(0)
                total_loss += loss.item() * batch_size
                n_samples += batch_size
                predict.append(predictions.detach().cpu().numpy())
                trueth.append(targets.cpu().numpy())

            predict = np.concatenate(predict)
            trueth = np.concatenate(trueth)

            train_auroc = roc_auc_score(trueth, predict) # gotta get them all
            epoch_train_auc.append(train_auroc)

            epoch_train_loss.append(total_loss / n_samples)
            #validation

            val_dict = self.eval(self.optuna_val_graphs,criterion=self.crit)
            val_auroc=val_dict['val_auroc']
            val_loss=val_dict['val_loss']
            epoch_val_auc.append(val_auroc)
            epoch_val_loss.append(val_loss)
            print(epoch,": ",val_auroc)

            if val_auroc > best_auroc:
                best_auroc = val_auroc
                epoch_of_best_auroc = epoch
                best_model_state = copy.deepcopy(self.model.state_dict())   # RAM only
        
            #tell me how it is
            trial.report(val_auroc, epoch)
            
            if best_model_state is not None:
                torch.save({k: v.cpu() for k, v in best_model_state.items()},
                f"./testing/trial_{trial.number}.pth")


            if trial.should_prune():
                raise optuna.TrialPruned()
            
            
        trial.set_user_attr("best_epoch", epoch_of_best_auroc)

        data = {"train": epoch_train_auc,"val": epoch_val_auc,"train_loss": epoch_train_loss, "val_loss": epoch_val_loss}
        df = pd.DataFrame(data)
        df.to_csv("./testing/trial_"+str(trial.number)+".csv")

        return best_auroc
    
    # function to keep the weights the same as the best trial epoch and evaluate the testing data on that
    @torch.no_grad() # couldn't figure out how to keep the optimizer zero grad in the function so used this decorator instead
    def eval(self,loader, criterion=None, best_model=None):
        
        #how do I load in my best model here?

        self.model.eval()

        predictions = []
        binary_predictions = []
        trueth = []
        total_loss = 0.0
        n_samples = 0


        for batch in loader:
            batch = batch.to(device)

            pred = self.model(batch)
            y_pred_binary = (pred >= 0.5).int() # to bool to int
            truether = batch.y.view(-1)
            predictions.append(pred.cpu().numpy())
            trueth.append(truether.cpu().numpy())
            binary_predictions.append(y_pred_binary.cpu().numpy())
            if criterion is not None:
                batch_size = truether.size(0)
                total_loss += criterion(pred, truether).item() * batch_size
                n_samples += batch_size

        predictions = np.concatenate(predictions)
        binary_predictions = np.concatenate(binary_predictions) 
        trueth = np.concatenate(trueth)
        val_auroc = roc_auc_score(trueth, predictions)
        return {
            "predictions": predictions,
            "true": trueth,
            "binary_predictions": binary_predictions,
            "val_auroc": val_auroc,
            "val_loss": (total_loss / n_samples) if criterion is not None else None,
        }
    

    # for loading the best trial after saving it. Can be passed the best trial directly or a best parameters file
    def load_best(self, best_trial, parameters =None,node_dim=None,edge_dim=None):
        if parameters == None:
            parameters = best_trial.params
        else:
            self.node_dim = node_dim 
            self.edge_dim = edge_dim
        # print(parameters)
        self.model = EdgeMPNNModel(self.node_dim,self.edge_dim,parameters["aggregation_function"],parameters["num_layers"],parameters["droupout_rate"],parameters["hidden_dim"]).to(device)

        if parameters == None:
            state = torch.load(
                f"./testing/trial_{best_trial.number}.pth",
                map_location=device,
            )
        else:
            state = torch.load(
                f"./testing/trial_"+str(best_trial)+".pth",
                map_location=device,
            )
        self.model.load_state_dict(state)
        return self.model
    
    # I had to look this up online, I was having ram issues and got this off of stack overflow
    def _free(self): # I did have to get help with this one
        for attr in ("model", "optimizer", "crit"):
            if hasattr(self, attr):
                setattr(self, attr, None)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        elif device.type == "mps":
            torch.mps.empty_cache()

# GNN training and testing function
run = controler()
best_trial = run.runner(N_trials,NODE_DIM,EDGE_DIM,epochs,train_loader,val_loader)
with open("best_trial.txt", "w") as file:
    file.write("Best Trial Number!\n")
    file.write(str(best_trial.number))
    file.write(str(best_trial.params))
run.load_best(best_trial)

### WHen I was testing because mannnnnnnnnnnnnnnnn, I was going through it
# best_trial = 47
# run.load_best(best_trial, {'hidden_dim': 145, 'num_layers': 3, 'learning_rate': 0.0005148917808070805, 'droupout_rate': 0.009262339277334247, 'weight_decay': 0.0010635586265179365, 'aggregation_function': 'sum'},NODE_DIM,EDGE_DIM)


  
# Post model figure creation for testing rocaoc and auprc
dictionary = run.eval(test_loader)
fpr, tpr, _ = roc_curve(dictionary.get('true'), dictionary.get('predictions'))
roc_auc = roc_auc_score(dictionary.get('true'), dictionary.get('predictions'))
pr_prec, pr_rec, _ = precision_recall_curve(dictionary.get('true'), dictionary.get('predictions'))
auprc = average_precision_score(dictionary.get('true'), dictionary.get('predictions'))


plt.figure()
plt.plot(fpr, tpr, label=f"ROC (AUC = {roc_auc:.4f})")
plt.plot([0, 1], [0, 1], linestyle="--", label="Chance")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Testing ROC Curve")
plt.legend()
plt.tight_layout()
plt.savefig("./figures/testing_roc_auc.pdf", bbox_inches="tight")

plt.figure()
plt.plot(pr_rec, pr_prec, label=f"PR (AUPRC = {auprc:.4f})")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Testing Precision-Recall Curve")
plt.legend()
plt.tight_layout()
plt.savefig("./figures/testing_auprc.pdf", bbox_inches="tight")



# Post model figure creation for cumulative graph
train_dictionary = run.eval(train_loader)
val_dictionary = run.eval(val_loader)

train_fpr, train_tpr, _ = roc_curve(train_dictionary.get('true'), train_dictionary.get('predictions'))
train_roc_auc = roc_auc_score(train_dictionary.get('true'), train_dictionary.get('predictions'))
val_fpr, val_tpr, _ = roc_curve(val_dictionary.get('true'), val_dictionary.get('predictions'))
val_roc_auc = roc_auc_score(val_dictionary.get('true'), val_dictionary.get('predictions'))

train_pr_prec, train_pr_rec, _ = precision_recall_curve(train_dictionary.get('true'), train_dictionary.get('predictions'))
train_auprc = average_precision_score(train_dictionary.get('true'), train_dictionary.get('predictions'))
val_pr_prec, val_pr_rec, _ = precision_recall_curve(val_dictionary.get('true'), val_dictionary.get('predictions'))
val_auprc = average_precision_score(val_dictionary.get('true'), val_dictionary.get('predictions'))


plt.figure()
sns.lineplot(x=val_fpr, y=val_tpr, label=f"GNN ROC (AUC = {val_roc_auc:.4f})")
plt.plot([0, 1], [0, 1], linestyle="--", label="Chance")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("GNN ROC Curve")
plt.legend()
plt.tight_layout()
plt.savefig("./figures/for_pres_roc_auc.png", bbox_inches="tight")

plt.figure()
plt.plot(train_pr_rec, train_pr_prec, label=f"Training PR (AUPRC = {train_auprc:.4f})")
plt.plot(val_pr_rec, val_pr_prec, label=f"Validation PR (AUPRC = {val_auprc:.4f})")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Training vs. Validation Precision-Recall Curve")
plt.legend()
plt.tight_layout()
plt.savefig("./figures/tvv_auprc.pdf", bbox_inches="tight")

# Train/val/test
plt.figure()
sns.lineplot(x=val_fpr, y=val_tpr, label=f"Validation ROC (AUC = {val_roc_auc:.4f})")
sns.lineplot(x=train_fpr, y=train_tpr, label=f"Training ROC (AUC = {train_roc_auc:.4f})")
sns.lineplot(x=fpr, y=tpr, label=f"Testing ROC (AUC = {roc_auc:.4f})")
plt.plot([0, 1], [0, 1], linestyle="--", label="Chance")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Train/Validation/Testing ROC Curve")
plt.legend()
plt.tight_layout()
plt.savefig("./figures/all_mine_roc_auc.png", bbox_inches="tight")







# individual figurs for the group
svc_data = pd.read_csv("./Tuned_SVC.csv")
svc_rocauc = auc(svc_data['FPR'], svc_data['TPR'])

plt.figure()
sns.lineplot(x=svc_data['FPR'], y=svc_data['TPR'], label=f"ROC (AUC = {svc_rocauc:.4f})")
sns.lineplot(x=[0, 1], y=[0, 1], linestyle="--", label="Chance")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Support Vector Mechine ROC Curve")
plt.legend()
plt.tight_layout()
plt.savefig("./figures/svc_roc_auc.png", bbox_inches="tight")

CNN_data = pd.read_csv("./CNN.csv")
CNN_rocauc = auc(CNN_data['FPR'], CNN_data['TPR'])

plt.figure()
sns.lineplot(x=CNN_data['FPR'], y=CNN_data['TPR'], label=f"ROC (AUC = {CNN_rocauc:.4f})")
sns.lineplot(x=[0, 1], y=[0, 1], linestyle="--", label="Chance")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Convolutional Neural Network ROC Curve")
plt.legend()
plt.tight_layout()
plt.savefig("./figures/CNN_roc_auc.png", bbox_inches="tight")

RF_data = pd.read_csv("./rf2.csv")
RF_fpr, RF_tpr, blah= roc_curve(RF_data['true_label'], RF_data['predicted_probability'])
RF_auprc = roc_auc_score(RF_data['true_label'], RF_data['predicted_probability'])

plt.figure()
sns.lineplot(x=RF_fpr, y=RF_tpr, label=f"ROC (AUC = {RF_auprc:.4f})")
sns.lineplot(x=[0, 1], y=[0, 1], linestyle="--", label="Chance")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Random Forest ROC Curve")
plt.legend()
plt.tight_layout()
plt.savefig("./figures/RF_roc_auc.png", bbox_inches="tight")


plt.figure()
sns.lineplot(x=CNN_data['FPR'], y=CNN_data['TPR'], label=f"CNN ROC (AUC = {CNN_rocauc:.4f})")
sns.lineplot(x=svc_data['FPR'], y=svc_data['TPR'], label=f"SVC ROC (AUC = {svc_rocauc:.4f})")
sns.lineplot(x=RF_fpr, y=RF_tpr, label=f"RF - ROC (AUC = {RF_auprc:.4f})")
sns.lineplot(x=val_fpr, y=val_tpr, label=f"GNN ROC (AUC = {val_roc_auc:.4f})")
sns.lineplot(x=[0, 1], y=[0, 1], linestyle="--", label="Chance")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Compraision ROC Curve")
plt.legend()
plt.tight_layout()
plt.savefig("./figures/ALL_roc_auc.png", bbox_inches="tight")


#my confusion matrix
int_tru = np.array(dictionary.get('true'), dtype=np.int32)
binary_pre = np.array(dictionary.get('binary_predictions'), dtype=np.int32)
cm = confusion_matrix(int_tru, binary_pre)
ConfusionMatrixDisplay.from_predictions(
    int_tru, 
    binary_pre, 
    display_labels=["Non-Antibiotic", "Antibiotic"],
    cmap="Blues"
)
plt.grid(False)
plt.savefig("./figures/confuse.png", bbox_inches="tight")
classification_report(int_tru,binary_pre)
print(classification_report(int_tru,binary_pre))





# studying my loss
# bestie = pd.read_csv("./testing/epoch_trial_0.csv")
# bestie1 = pd.read_csv("./testing/epoch_trial_1.csv")
# bestie2 = pd.read_csv("./testing/epoch_trial_2.csv")
# bestie3 = pd.read_csv("./testing/epoch_trial_3.csv")
# bestie4 = pd.read_csv("./testing/epoch_trial_4.csv")

# study_train = 'train_loss'
# study_val = 'val_loss'


#  ### Loss figuresss
# plt.figure()
# base_colors = plt.style.library["tableau-colorblind10"]["axes.prop_cycle"].by_key()["color"]
# paired_colors = [c for c in base_colors for _ in range(2)]
# fig, ax = plt.subplots()
# ax.set_prop_cycle(color=paired_colors)

# plt.plot(bestie.index, bestie[study_train], label=f"Training Curve")
# plt.plot(bestie.index, bestie[study_val], label=f"Validation Curve")

# plt.plot(bestie1.index, bestie1[study_train], label=f"Training Curve")
# plt.plot(bestie1.index, bestie1[study_val], label=f"Validation Curve")

# plt.plot(bestie2.index, bestie2[study_train], label=f"Training Curve")
# plt.plot(bestie2.index, bestie2[study_val], label=f"Validation Curve")

# plt.plot(bestie3.index, bestie3[study_train], label=f"Training Curve")
# plt.plot(bestie3.index, bestie3[study_val], label=f"Validation Curve")

# plt.plot(bestie4.index, bestie4[study_train], label=f"Training Curve")
# plt.plot(bestie4.index, bestie4[study_val], label=f"Validation Curve")


# plt.xlabel("Epoch")
# plt.ylabel("Loss")
# # plt.ylim(0.45, 1.0)
# plt.title("Over-Fitting for Training and Testing")
# plt.legend()
# plt.tight_layout()
# plt.savefig("./figures/all_loss.png", bbox_inches="tight")

# exit()

# plt.figure()
# plt.plot(bestie.index, bestie[study_train], label=f"Training Curve")
# plt.plot(bestie.index, bestie[study_val], label=f"Validation Curve")
# plt.xlabel("Epoch")
# plt.ylabel("Loss")
# # plt.ylim(0.45, 1.0)
# plt.title("Over-Fitting for Training and Testing")
# plt.legend()
# plt.tight_layout()
# plt.savefig("./figures/loss_trial1.png", bbox_inches="tight")

# plt.figure()
# plt.plot(bestie1.index, bestie1[study_train], label=f"Training Curve")
# plt.plot(bestie1.index, bestie1[study_val], label=f"Validation Curve")
# plt.xlabel("Loss")
# plt.ylabel("RocAuc")
# # plt.ylim(0.45, 1.0)
# plt.title("Over-Fitting for Training and Testing")
# plt.legend()
# plt.tight_layout()
# plt.savefig("./figures/loss_trial2.png", bbox_inches="tight")

# plt.figure()
# plt.plot(bestie2.index, bestie2[study_train], label=f"Training Curve")
# plt.plot(bestie2.index, bestie2[study_val], label=f"Validation Curve")
# plt.xlabel("Loss")
# plt.ylabel("RocAuc")
# # plt.ylim(0.45, 1.0)
# plt.title("Over-Fitting for Training and Testing")
# plt.legend()
# plt.tight_layout()
# plt.savefig("./figures/loss_trial3.png", bbox_inches="tight")

# plt.figure()
# plt.plot(bestie3.index, bestie3[study_train], label=f"Training Curve")
# plt.plot(bestie3.index, bestie3[study_val], label=f"Validation Curve")
# plt.xlabel("Loss")
# plt.ylabel("RocAuc")
# # plt.ylim(0.45, 1.0)
# plt.title("Over-Fitting for Training and Testing")
# plt.legend()
# plt.tight_layout()
# plt.savefig("./figures/loss_trial4.png", bbox_inches="tight")

# plt.figure()
# plt.plot(bestie4.index, bestie4[study_train], label=f"Training Curve")
# plt.plot(bestie4.index, bestie4[study_val], label=f"Validation Curve")
# plt.xlabel("Loss")
# plt.ylabel("RocAuc")
# # plt.ylim(0.45, 1.0)
# plt.title("Over-Fitting for Training and Testing")
# plt.legend()
# plt.tight_layout()
# plt.savefig("./figures/loss_trial5.png", bbox_inches="tight")




### Didn't work unfortunetly, was testing a way to plot all lines as a confidance band
# testing1 = pd.concat(bestie[study_train],bestie1[study_train],bestie2[study_train],bestie3[study_train],bestie4[study_train], axis=1)
# testing2 = pd.concat(bestie.index,bestie.index,bestie.index,bestie.index,bestie.index, axis=1)

# sns.lineplot(
#     x=testing2,
#     y=testing1,
#     errorbar=("ci", 95),  
#     err_style="band",   
# )
# plt.savefig("./figures/testing.png", bbox_inches="tight")