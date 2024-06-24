import os
import optuna
from optuna.trial import TrialState

import torch
import torch.optim as optim
import torch.multiprocessing as mp
from torch.utils.tensorboard.writer import SummaryWriter
from datetime import datetime as dt
from tqdm import tqdm
import argparse
from pathlib import Path

from utils.dataloader import get_dataloaders
from models import *
from utils.metrics import *
from sklearn.metrics import accuracy_score
import json
import random
import math


def make_my_objective(parameter):
    def get_objective_value(trial):
        #  Optuna parameters:
        num_points = trial.suggest_int('num_points', 2048, 8192, step=2048)
        lr = trial.suggest_float('learning_rate', 1e-4, 5e-3, log=True)
        hidden_size = trial.suggest_int('hidden_size', 256, 768, step=256)
        ONet_hidden_size = trial.suggest_int('ONet_hidden_size', 128, 256, step=128)
        ONet_n_block = trial.suggest_int('ONet_n_block', 3, 4, step=1)
        #epochs = trial.suggest_int('epochs', 10, 100, step=10)
        #batch_size = trial.suggest_categorical('batch_size', [16, 32, 64])
        #pdrop = trial.suggest_float('pdrop', 0.0, 0.5, step=0.1)
        #num_layers = trial.suggest_int('num_layers', 1, 3)
        #combo_loss_scale = trial.suggest_float('combo_loss_scale', 0.5, 1.0, step=0.1)

        #  User parameters:
        output_dir = parameter['output_dir']
        batch_size = parameter['batch_size']
        pdrop = parameter['pdrop']
        # combo_loss_scale = parameter['combo_loss_scale']
        num_layers = parameter['num_layers']
        epochs = parameter['epochs']
        id = parameter['id']
        optim_mode = parameter['optim_mode']
        save_model = parameter['save_model']
        base_model_path = parameter['model_save_path']
        num_workers = parameter["num_workers"]

        writer = SummaryWriter(
            log_dir=f"{output_dir}/study_{trial.study.study_name}/trial_{trial.number}/")

        # get device info
        is_cuda = torch.cuda.is_available()
        if is_cuda:
            device = torch.device("cuda")
            print("GPU is available")
        else:
            device = torch.device("cpu")
            print("GPU not available, CPU used")

        # load data
        DATA_FOLDER = Path(__file__).parent / 'dataset' / 'only_o_j_3_6_DOF_v2' 
        with open(DATA_FOLDER / 'map_uuid_to_rob.json') as file:
            rob_dict = json.load(file)
        with open(DATA_FOLDER / 'hp_tuning_train.json') as file:
            rob_train = json.load(file)
        with open(DATA_FOLDER / 'hp_tuning_val.json') as file:
            rob_val = json.load(file)

        train_loader, embed_dim = get_dataloaders(batch_size=batch_size, data_dir=DATA_FOLDER / 'train',
                                   robot_list=rob_train, device=device, seed=None, rob_dict=rob_dict,
                                   sample=True, num_samples=(num_points, num_points), 
                                   ignore_self_colli=True, num_workers=num_workers)
    
        val_loader, embed_dim = get_dataloaders(batch_size=batch_size, data_dir=DATA_FOLDER / 'train',
                                   robot_list=rob_val, device=device, seed=42, rob_dict=rob_dict,
                                   sample=True, num_samples=(10000, 10000), weight_boundary=0.25,
                                   ignore_self_colli=True, num_workers=num_workers)

        # initialize model
        lstm_config = {'embdddings_dim': embed_dim,
                   'lstm_hidden_size': hidden_size,
                   'lstm_num_layers': num_layers}
        ONet_config = {'z_dim': 0,
                  'ONet_hidden_size': ONet_hidden_size,
                  'ONet_n_block': ONet_n_block
        }
    
        net = RobWSOccupancyNetwork(encoder_config=lstm_config, decoder_config=ONet_config).to(device)
        criterion = nn.BCELoss()
        sigmoid = nn.Sigmoid()

        # set optimizer
        optimizer = optim.Adam(net.parameters(), lr=lr)
        
        # initialize lowest validation loss
        lowest_val_loss = math.inf
        best_model_dict = net.state_dict()
        folder = Path(base_model_path) / 'hp_tuning' \
        / f'{trial.study.study_name}' /f"trial_{trial.number}"
        Path(folder).mkdir(parents=True, exist_ok=True)

        # training loop
        for e in range(epochs):
            print(f"--------- Epoch {e + 1} ----------")

            net.train()
            train_losses = []
            val_losses = []
            total_epoch_acc = 0
            total_epoch_recall = 0
            total_epoch_precision = 0

            print("---- TRAINING ----")
            for inputs, eef_pos, labels, lengths in tqdm(train_loader, desc="Training"):
                net.zero_grad()
                outputs = net(eef_pos, inputs, lengths).logits
                train_loss = criterion(sigmoid(outputs), labels)
                train_losses.append(train_loss.item())

                train_loss.backward()
                optimizer.step()

                torch.cuda.empty_cache()

            # log to tensorboard
            avg_train_loss = sum(train_losses) / len(train_losses)
            writer.add_scalar('Loss/train', avg_train_loss, e)
            print(f'Loss: {avg_train_loss}')

            # validation loop
            print("--- VALIDATION ---")
            with torch.no_grad():
                net.eval()
                for inputs, eef_pos, labels, lengths in tqdm(val_loader, desc="Validation"):
                    outputs = net(eef_pos, inputs, lengths).logits
                    val_loss = criterion(sigmoid(outputs), labels)
                    val_losses.append(val_loss.item())
                    probs_numpy = sigmoid(outputs).cpu().numpy()
                    labels_numpy = labels.cpu().numpy()
                    preds = np.round(probs_numpy, 0)
                    val_acc = accuracy_score(labels_numpy.flatten(), preds.flatten())
                    total_epoch_acc += val_acc
                    recall = compute_pos_recall(labels_numpy.flatten(), preds.flatten())
                    total_epoch_recall += recall
                    precision = compute_precision(labels_numpy.flatten(), preds.flatten())
                    total_epoch_precision += precision
                    
                    torch.cuda.empty_cache()

                # log to tensorboard
                avg_val_loss = sum(val_losses) / len(val_losses)
                writer.add_scalar('Loss/val', avg_val_loss, e)
                print(f'Loss: {round(avg_val_loss, 4)}')
                avg_acc = total_epoch_acc / len(val_loader)
                writer.add_scalar('Metrics/acc', avg_acc, e)
                print(f'Acc: {round(avg_acc, 4)}')
                avg_recall = total_epoch_recall / len(val_loader)
                writer.add_scalar('Metrics/recall', avg_recall, e)
                print(f'Recall: {round(avg_recall, 4)}')
                avg_precision = total_epoch_precision / len(val_loader)
                writer.add_scalar('Metrics/precision', avg_precision, e)
                print(f'Precision: {round(avg_precision, 4)}')
                
                # save the model with the lowest val loss
                if avg_val_loss < lowest_val_loss:
                    lowest_val_loss = avg_val_loss
                    best_model_dict = net.state_dict()
                    if save_model == 'weights':
                        torch.save(best_model_dict,
                                os.path.join(folder,
                                                "model.pth"))
                        settings_path = os.path.join(folder,
                                                    "model_settings.json")
                        with open(settings_path, "w") as settings_file:
                            model_settings = {
                                #'model': m,
                                'input_size': embed_dim,
                                'hidden_size': hidden_size,
                                'num_layers': num_layers,
                                'z_dim': 0,
                                'ONet_hidden_size': ONet_hidden_size,
                                'ONet_n_block': ONet_n_block
                            }
                            json.dump(model_settings, settings_file) 

            trial.report(value=avg_val_loss, step=e)
            if trial.should_prune():
                raise optuna.TrialPruned

        return avg_val_loss
    return get_objective_value


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=str, default="runs")
    # parser.add_argument("--lr", type=float, default=5e-4, help="learning rate")
    parser.add_argument("--batch_size", type=int, default=16, help="batch size used for training and validation")
    parser.add_argument("--pdrop", type=float, default=0, help="Dropout probability used in LSTM layers")
    parser.add_argument("--combo_loss_scale", type=float, default=0.5, help="Scale factor for BCE in the combo loss")
    parser.add_argument("--num_layers", type=int, default=1, help="# of recurrent LSTM layers")
    parser.add_argument("--num_workers", type=int, default=8, help="# of processors for dataloading")
    # parser.add_argument("--hidden_size", type=int, default=2048, help="hidden size used in the LSTM model layers")
    parser.add_argument("--epochs", type=int, default=60, help="number of training epochs")
    parser.add_argument("--id", type=str, default='hp_tuning', help="identifier for the current run")
    parser.add_argument("--optim_mode", default="binary", choices=["binary", "manip_ind"])
    parser.add_argument("--save_model", default="weights", choices=["no", "weights"])
    parser.add_argument("--model_save_path", default=Path(__file__).resolve().parent / 'trained_models')

    args = parser.parse_args()
    kwargs = vars(args)
    print(args)

    study_name = "trial_" + str(dt.now().strftime('%Y-%m-%d_%H:%M:%S'))

    # Set up multiprocessing for dataloaders
    mp.set_start_method('spawn')
    print(f"Number of processor for dataloading is {kwargs['num_workers']}")

    # NOTE: based on Optuna pyTorch examples:
    # https://github.com/optuna/optuna-examples/blob/main/pytorch/pytorch_simple.py
    # https://medium.com/swlh/optuna-hyperparameter-optimization-in-pytorch-9ab5a5a39e77
    # https://towardsdatascience.com/hyperparameter-tuning-of-neural-networks-with-optuna-and-pytorch-22e179efc837
    if kwargs['optim_mode'] == 'binary':
        study = optuna.create_study(
            storage="sqlite:///db.sqlite3",
            study_name=study_name,
            direction="minimize",
            pruner=optuna.pruners.HyperbandPruner(  # pruner parameters
                min_resource=30,
                max_resource='auto',
                reduction_factor=3
            )
        )
        study.enqueue_trial(params={
            'num_points': 4096,
            'ONet_hidden_size': 256,
            'ONet_n_block': 3,
            'hidden_size': 512,
            'learning_rate': 0.00074
        })

        study.enqueue_trial(params={
            'num_points': 8192,
            'ONet_hidden_size': 128,
            'ONet_n_block': 4,
            'hidden_size': 512,
            'learning_rate': 0.0031306
        })

        study.enqueue_trial(params={
            'num_points': 2048,
            'ONet_hidden_size': 128,
            'ONet_n_block': 4,
            'hidden_size': 512,
            'learning_rate': 0.0031325
        })

        study.enqueue_trial(params={
            'num_points': 4096,
            'ONet_hidden_size': 256,
            'ONet_n_block': 4,
            'hidden_size': 512,
            'learning_rate': 0.0032225
        })

        study.enqueue_trial(params={
            'num_points': 8192,
            'ONet_hidden_size': 128,
            'ONet_n_block': 4,
            'hidden_size': 768,
            'learning_rate': 1e-3
        })

        
    else:
        study = optuna.create_study(
            storage="sqlite:///db.sqlite3",
            study_name=study_name,
            direction="minimize",
            pruner=optuna.pruners.HyperbandPruner(  # pruner parameters
                min_resource=3,
                max_resource='auto',
                reduction_factor=5
            )
        )

    study.optimize(make_my_objective(kwargs), n_trials=24, timeout=None)
    pruned_trials = study.get_trials(deepcopy=False, states=[TrialState.PRUNED])
    complete_trials = study.get_trials(deepcopy=False, states=[TrialState.COMPLETE])
    print("Study statistics: ")
    print("  Number of finished trials: ", len(study.trials))
    print("  Number of pruned trials: ", len(pruned_trials))
    print("  Number of complete trials: ", len(complete_trials))

    # For multi-objective optimization there can be several "best" trails
    print("Best trials:")
    trials = study.best_trials
    for trial in study.best_trials:
        print("  Value: ", trial.values)
        print("  Params: ")
        for key, value in trial.params.items():
            print("    {}: {}".format(key, value))
