import sys

import torch
import numpy as np
import time
from tqdm import tqdm
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import warnings
from tools.early_stop import EarlyStopping
from tools.Regularization import Regularization
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, TensorDataset
from bciciv2a.data_preprocess import data_norm, preprocess_ea

warnings.filterwarnings("ignore")

def reset_model_parameters(model):
    for layer in model.children():
        if hasattr(layer, 'reset_parameters'):
            layer.reset_parameters()
    for child in model.children():
        reset_model_parameters(child)


def kcfittvt(epochs, model, odata, olabel, criterion, optimizer, path, earlystop, device, scheduler, weight_decay, batch_size):
    indices = np.random.permutation(len(odata))
    odata = odata[indices]
    olabel = olabel[indices]
    fit_time = time.time()
    n_splits = 10
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=21)
    kloss = []
    kacc = []
    kstep = 1
    best_val_loss = float('inf')  # 用于跟踪验证集上最佳损失
    best_model_state_dict = None  # 用于保存性能最佳的模型参数
    for train_index, test_index in skf.split(odata, olabel):
        reset_model_parameters(model)
        tqdm.write("第" + str(kstep) + "折, " + str(len(train_index)))
        kstep += 1
        tqdm.write(str(train_index.shape))
        tqdm.write(str(test_index.shape))
        X_train, X_test = odata[train_index], odata[test_index]
        y_train, y_test = olabel[train_index], olabel[test_index]

        # 分别将训练集和测试集归一化
        X_train_n = data_norm(X_train)
        X_test_n = data_norm(X_test)
        X_train_n_e = preprocess_ea(X_train_n)
        X_test_n_e = preprocess_ea(X_test_n)
        X_train = X_train_n_e[:, np.newaxis, :, :]
        X_test = X_test_n_e[:, np.newaxis, :, :]

        # 分为训练集和验证集
        split_ratio = 0.8  # 80%train 20%valid
        split_idx = int(len(X_train) * split_ratio)
        X_train, X_valid = X_train[:split_idx], X_train[split_idx:]
        y_train, y_valid = y_train[:split_idx], y_train[split_idx:]

        train_dataset = TensorDataset(torch.tensor(X_train), torch.tensor(y_train))
        valid_dataset = TensorDataset(torch.tensor(X_valid), torch.tensor(y_valid))
        test_dataset = TensorDataset(torch.tensor(X_test), torch.tensor(y_test))

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, pin_memory=True)
        valid_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=True, pin_memory=True)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=True, pin_memory=True)

        early_stopping = EarlyStopping(save_path=path, patience=earlystop)
        if weight_decay > 0:
            reg_loss = Regularization(model, weight_decay, p=2).to(device)
        else:
            reg_loss = None
            print("no regularization")

        torch.cuda.empty_cache()
        min_loss = np.inf

        model.to(device)
        for e in range(epochs):
            loop = tqdm(enumerate(train_loader), total=len(train_loader), file=sys.stdout)
            since = time.time()
            running_loss = 0
            running_accuracy = 0

            # training loop
            model.train()
            for step, data in loop:
                # training phase
                inputs, labels = data
                inputs = inputs.to(device).float()
                labels = labels.to(device).long()
                # forward
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                loss = criterion(outputs, labels)

                if weight_decay > 0:
                    loss = loss + reg_loss(model)
                optimizer.zero_grad()  # reset gradient
                # backward
                loss.backward()
                optimizer.step()

                running_loss += loss.item()
                racc = torch.sum(preds == labels.data).detach().cpu().numpy() / inputs.size(0)
                running_accuracy += racc

                loop.set_description(f'Epoch [{e}/{epochs}]')
            if scheduler is not None:
                scheduler.step()

            model.eval()
            loop1 = tqdm(enumerate(valid_loader), total=len(valid_loader), file=sys.stdout)
            val_loss = 0
            val_accuracy = 0
            with torch.no_grad():
                for index, data in loop1:
                    inputs, labels = data
                    inputs = inputs.to(device).float()
                    labels = labels.to(device).long()

                    # forward
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)

                    # evaluation metrics
                    # loss
                    loss = criterion(outputs, labels)

                    val_loss += loss.item()
                    vacc = torch.sum(preds == labels.data).detach().cpu().numpy() / inputs.size(0)
                    val_accuracy += vacc

                    loop1.set_description(f'Epoch [Valida]')

            print("Train Loss: {:.3f}..".format(running_loss / len(train_loader)),
                  "Val Loss: {:.3f}..".format(val_loss / len(valid_loader)),
                  "Train Acc:{:.3f}..".format(running_accuracy / len(train_loader)),
                  "Val Acc:{:.3f}..".format(val_accuracy / len(valid_loader)),
                  "Time: {:.2f}m".format((time.time() - since) / 60))

            if not weight_decay > 0:
                early_stopping(val_loss / len(valid_loader), model)
                if early_stopping.early_stop:
                    tqdm.write('Early stopping!')
                    early_stopping.counter = 0
                    break
            else:
                if min_loss > (val_loss / len(valid_loader)):
                    tqdm.write('\nLoss Decreasing {:.3f} >> {:.3f} . Save model.'.format(min_loss, (val_loss / len(valid_loader))))
                    min_loss = (val_loss / len(valid_loader))
                    torch.save(model.state_dict(), path)

                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        best_model_state_dict = model.state_dict()
                        val_loss = np.inf

        # 本折训练完成后，保存最好的模型参数
        if best_model_state_dict is not None:
            torch.save(best_model_state_dict, path)

        tqdm.write('K time: {:.2f} m'.format((time.time() - fit_time) / 60))

        reset_model_parameters(model)
        model.load_state_dict(torch.load(path))  # 载入训练过的最好的模型

        tloss, tacc = test(model=model, test_loader=test_loader, criterion=criterion, device=device)
        kloss.append(tloss)
        kacc.append(tacc)

    for i in range(n_splits):
        print(f"Fold {i + 1}: Test Loss = {kloss[i]:.4f}, Test Accuracy = {kacc[i] * 100:.2f}%")

    # avgtloss = np.mean([t.cpu().numpy() for t in kloss])
    # avgtacc = np.mean([t.cpu().numpy() for t in kacc])
    kloss_tensors = [t for t in kloss]
    kacc_tensors = [t.cpu() for t in kacc if isinstance(t, torch.Tensor)]

    # Calculate the mean for each list
    avgtloss = np.mean(kloss_tensors)
    avgtacc = np.mean(kacc_tensors)
    print(f"Average Test Loss = {avgtloss:.4f}, Average Test Accuracy = {avgtacc * 100:.2f}%")
    tqdm.write('Total time: {:.2f} m'.format((time.time() - fit_time) / 60))
    # return history


def test(model, test_loader, criterion, device="cuda"):
    model.eval()
    model.to(device)
    test_loss = 0
    test_accuracy = 0
    yPred = []
    y_test = []
    losses = []
    acc = []
    loop = tqdm(enumerate(test_loader), total=len(test_loader))
    with torch.no_grad():
        for _, data in loop:
            inputs, labels = data
            for index, value in enumerate(labels.detach().cpu().numpy()):
                y_test.append(value)
            # y_test1.append(labels)
            inputs = inputs.to(device).float()
            labels = labels.to(device).long()
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            # yPred.append(preds.detach().cpu().numpy()[:])
            for index, value in enumerate(preds.detach().cpu().numpy()):
                yPred.append(value)

            loss = criterion(outputs, labels)
            test_loss += loss.item()
            tacc = torch.sum(preds == labels.data) / inputs.size(0)
            test_accuracy += tacc

            loop.set_description(f'Epoch [Test]')
            loop.set_postfix(test_loss=loss.item(), test_acc=tacc)

    yPred = np.array(yPred)

    matrices = confusion_matrix(y_test, yPred)
    print("Test Loss: {:.3f}".format(test_loss / len(test_loader)),
          "\nTest Accuracy: {:.3f}".format((test_accuracy / len(test_loader))*100))
    print("kappa: " + str(kappa(matrices)))

    return test_loss/len(test_loader), test_accuracy/len(test_loader)


def plot_loss(history):
    plt.figure()
    plt.plot(history['train_loss'], label='train', marker='o')
    plt.plot(history['val_loss'], label='val', marker='o')
    plt.title('Loss per epoch')
    plt.ylabel('loss')
    plt.xlabel('epoch')
    plt.legend(), plt.grid()
    plt.show()


def plot_acc(history):
    plt.figure()
    plt.plot(history['train_acc'], label='train_accuracy', marker='*')
    plt.plot(history['val_acc'], label='val_accuracy', marker='*')
    plt.title('Accuracy per epoch')
    plt.ylabel('Accuracy')
    plt.xlabel('epoch')
    plt.legend(), plt.grid()
    plt.show()


def save_plot(history):
    plot_loss(history)
    plot_acc(history)

def kappa(matrix):
    n = np.sum(matrix)
    sum_po = 0
    sum_pe = 0
    for i in range(len(matrix[0])):
        sum_po += matrix[i][i]
        row = np.sum(matrix[i, :])
        col = np.sum(matrix[:, i])
        sum_pe += row * col
    po = sum_po / n
    pe = sum_pe / (n * n)
    # print(po, pe)
    return (po - pe) / (1 - pe)


if __name__ == '__main__':

    X = np.random.rand(100, 10, 1, 1000)  # 示例输入数据
    y = np.random.randint(0, 2, size=(100,))  # 示例标签数据
    n_splits = 10
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    for train_index, test_index in skf.split(X, y):
        X_train, X_test = X[train_index], X[test_index]
        y_train, y_test = y[train_index], y[test_index]
        print(train_index)
        print(test_index)
