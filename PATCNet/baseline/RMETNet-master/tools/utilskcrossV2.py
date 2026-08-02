import sys
import os
import torch
import numpy as np
import time
from tqdm import tqdm
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import warnings

from bciciv2a.LoaderBCICIV2a import interaug
from tools.early_stop import EarlyStopping
from tools.Regularization import Regularization
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, TensorDataset
from bciciv2a.data_preprocess import data_norm, preprocess_ea
import torch.nn as nn

warnings.filterwarnings("ignore")

def reset_model_parameters(model):
    for layer in model.children():
        if hasattr(layer, 'reset_parameters'):
            layer.reset_parameters()
    for child in model.children():
        reset_model_parameters(child)

#  混合session train test k折叠交叉验证
def kcfittvt(epochs, model, tvdata, tvlabel, tedata, telabel, criterion, optimizer, path, earlystop, device, scheduler, weight_decay, batch_size, SRaug):
    odata = np.concatenate((tvdata, tedata), axis=0)
    olabel = np.concatenate((tvlabel, telabel), axis=0)
    indices = np.random.permutation(len(odata))
    odata = odata[indices]
    olabel = olabel[indices]
    fit_time = time.time()
    n_splits = 10
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=21)
    kloss = []
    kacc = []
    kkappa = []
    kstep = 1
    best_val_loss = float('inf')  # 用于跟踪验证集上最佳损失
    best_model_state_dict = None  # 用于保存性能最佳的模型参数
    for train_index, test_index in skf.split(odata, olabel):
        reset_model_parameters(model)
        tqdm.write("第" + str(kstep) + "折")

        tqdm.write(str(train_index.shape))
        tqdm.write(str(test_index.shape))
        X_train, X_test = odata[train_index], odata[test_index]
        y_train, y_test = olabel[train_index], olabel[test_index]

        X_train = X_train.squeeze()
        X_test = X_test.squeeze()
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
                inputs = inputs.float().to(device)
                labels = labels.long().to(device)
                if SRaug:
                    augdata, auglabel = interaug(batch_size=len(train_loader), timg=inputs, label=labels)
                    inputs = torch.cat((inputs, augdata))
                    labels = torch.cat((labels, auglabel))

                # forward
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                loss = criterion(outputs, labels)

                if weight_decay > 0:
                    loss = loss + reg_loss(model)
                optimizer.zero_grad()  # reset gradient
                # backward
                loss.backward()

                # ==更新网络的图参数========
                A = model.A
                if A.grad is not None:
                    with torch.no_grad():
                        W_grad = A.grad
                        A = (1 - 0.0001) * A - 0.0001 * W_grad
                    A = nn.Parameter(A, requires_grad=False)
                    optimizer.step()  # Updating Parameters
                    # # 更新全部参数，将参数放如网络图当中
                    A = nn.Parameter(A)
                    model.A = A
                else:
                    optimizer.step()
                # =============================
                # optimizer.step()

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

                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        best_model_state_dict = model.state_dict()

        # 本折训练完成后，保存最好的模型参数
        if best_model_state_dict is not None:
            torch.save(best_model_state_dict, path)

        tqdm.write('K time: {:.2f} m'.format((time.time() - fit_time) / 60))

        reset_model_parameters(model)
        model.load_state_dict(torch.load(path))  # 载入训练过的最好的模型

        tacc, tloss, kappa1 = test(model=model, test_loader=test_loader, criterion=criterion, device=device)
        kacc.append(tacc)
        kloss.append(tloss)
        kkappa.append(kappa1)

    for i in range(n_splits):
        print(f"Fold {i + 1}: Test Accuracy = {kacc[i]:.3f}, Test Loss = {kloss[i]:.4f}%")

    # kloss_tensors = [t for t in kloss]
    # kkappa_tensors = [t for t in kkappa]
    # kacc_tensors = [t for t in kacc]

    # Calculate the mean for each list
    avgtloss = np.mean(kloss)
    avgtacc = np.mean(kacc)
    avgtkappa = np.mean(kkappa)
    print(f"Average Test Accuracy = {avgtacc:.3f}, Average Test Loss = {avgtloss:.3f}%")
    return avgtacc, avgtkappa


# 两个session不融合训练 train用来分开为train和valid训练 test单独拿来测试（折叠次）
def kcfittvt2(epochs, model, tvdata, tvlabel, tedata, telabel, random_state, criterion, optimizer, path, earlystop, device, scheduler, weight_decay, batch_size, runobject, SRaug):
    fit_time = time.time()
    n_splits = 5
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    kloss = []
    kacc = []
    kkappa = []
    kstep = 0
    best_model_state_dict = None  # 用于保存性能最佳的模型参数

    test_path = path
    train_path = path

    for train_index, valid_index in skf.split(tvdata, tvlabel):
        reset_model_parameters(model)
        X_train, X_valid = tvdata[train_index], tvdata[valid_index]
        y_train, y_valid = tvlabel[train_index], tvlabel[valid_index]

        train_dataset = TensorDataset(torch.tensor(X_train), torch.tensor(y_train))
        valid_dataset = TensorDataset(torch.tensor(X_valid), torch.tensor(y_valid))

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, pin_memory=True)
        valid_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=True, pin_memory=True)

        early_stopping = EarlyStopping(save_path=path, patience=earlystop)

        if weight_decay > 0:
            reg_loss = Regularization(model, weight_decay, p=2).to(device)
        else:
            reg_loss = None

        torch.cuda.empty_cache()
        min_loss = np.inf  # 用于跟踪验证集上最佳损失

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
                if SRaug:
                    augdata, auglabel = interaug(batch_size=len(labels), timg=inputs, label=labels)
                    inputs = torch.cat((inputs, augdata.to(device)))
                    labels = torch.cat((labels, auglabel.to(device)))
                # forward
                outputs = model(inputs)
                _, preds = torch.max(outputs.data, 1)
                loss = criterion(outputs, labels)

                if weight_decay > 0:
                    loss = loss + reg_loss(model)
                optimizer.zero_grad()  # reset gradient
                # backward
                loss.backward()

                # ==更新网络的图参数========
                A = model.A
                if A.grad is not None:
                    with torch.no_grad():
                        W_grad = A.grad
                        A = (1 - 0.0001) * A - 0.0001 * W_grad
                    A = nn.Parameter(A, requires_grad=False)
                    optimizer.step()  # Updating Parameters
                    # # 更新全部参数，将参数放如网络图当中
                    A = nn.Parameter(A)
                    model.A = A
                else:
                    optimizer.step()
                # =============================
                # optimizer.step()

                running_loss += loss.item()
                racc = torch.sum(preds == labels.data).detach().cpu().numpy() / inputs.size(0)
                running_accuracy += racc
                loop.set_description(f'Obj[{runobject}/9]-[{kstep}/{n_splits}]Cross Epoch [{e}/{epochs}]')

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
                    _, preds = torch.max(outputs.data, 1)

                    # loss
                    loss = criterion(outputs, labels)

                    val_loss += loss.item()
                    vacc = torch.sum(preds == labels.data).detach().cpu().numpy() / inputs.size(0)
                    val_accuracy += vacc

                    loop1.set_description(f'Obj[{runobject}/9]-[{kstep}/{n_splits}]Cross Epoch [Valida]')

            print("Train Loss: {:.3f}..".format(running_loss / len(train_loader)),
                  "Val Loss: {:.3f}..".format(val_loss / len(valid_loader)),
                  "Train Acc:{:.3f}..".format(running_accuracy / len(train_loader)),
                  "Val Acc:{:.3f}..".format(val_accuracy / len(valid_loader)),
                  "Time: {:.2f}m".format((time.time() - since) / 60))

            if earlystop:
                early_stopping(val_loss / len(valid_loader), model)
                if early_stopping.early_stop:
                    tqdm.write('Early stopping!')
                    early_stopping.counter = 0
                    # torch.save(model.state_dict(), path)
                    break

            if min_loss > (val_loss / len(valid_loader)):
                tqdm.write(
                    'Loss Decreasing {:.3f} >> {:.3f} . Save model.'.format(min_loss, (val_loss / len(valid_loader))))
                min_loss = (val_loss / len(valid_loader))
                best_model_state_dict = model.state_dict()

        kstep += 1
        path = train_path + "cross" + str(kstep)+"\\"
        path = os.path.join(train_path, 'Best_GCN_Model_cross' + str(kstep) + '.pt')

        # 本折训练完成后，保存最好的模型参数
        if best_model_state_dict is not None:
            torch.save(best_model_state_dict, path)

    tqdm.write('K-cross time: {:.2f} m'.format((time.time() - fit_time) / 60))

    tstep = 1
    for folde, (train_idxe, valindxe) in enumerate(skf.split(tedata, telabel)):
        thepath = test_path + "cross" + str(tstep) + '\\'
        thepath = os.path.join(test_path, 'Best_GCN_Model_cross' + str(tstep) + '.pt')

        test_dataset = TensorDataset(torch.tensor(tedata), torch.tensor(telabel))
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=True, pin_memory=True)

        reset_model_parameters(model)
        model.load_state_dict(torch.load(thepath))  # 载入训练过的最好的模型
        tacc, tloss, kkappa1 = test(model=model, test_loader=test_loader, criterion=criterion, device=device)
        kacc.append(tacc)
        kloss.append(tloss)
        kkappa.append(kkappa1)
        tstep += 1

    for i in range(n_splits):
        print(f"Fold {i + 1}: Test Loss = {kloss[i]:.4f}, Test Accuracy = {kacc[i]:.3f}%, Test Kappa = {kkappa[i]:.2f}")

    # Calculate the mean for each list
    avgtloss = np.mean(kloss)
    avgtacc = np.mean(kacc)
    avgtkappa = np.mean(kkappa)
    print(f"Average Test Loss = {avgtloss:.4f}, Average Test Accuracy = {avgtacc:.3f}%")
    return avgtacc, avgtkappa


def test(model, test_loader, criterion, device="cuda"):
    model.eval()
    model.to(device)
    test_loss = 0
    test_accuracy = 0
    yPred = []
    y_test = []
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
    tkacc = test_accuracy/len(test_loader)*100
    tkacc = tkacc.item()
    tkloss = test_loss/len(test_loader)
    kappa1 = float(kappa(matrices))

    return tkacc, tkloss, kappa1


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
