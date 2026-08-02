import os
import torch
import numpy as np
import time
from tqdm import tqdm
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import warnings

from bciciv2a.LoaderBCICIV2a import interaug
from tools.early_stop import EarlyStopping
warnings.filterwarnings("ignore")


def fittt(epochs, model, train_loader, criterion, optimizer, path, earlystop, device, SRaug):
    early_stopping = EarlyStopping(save_path=path, patience=earlystop)

    torch.cuda.empty_cache()
    train_losses = []
    train_acc = []

    yPred = []
    y_valid = []

    model.to(device)
    fit_time = time.time()
    for e in range(epochs):
        since = time.time()
        running_loss = 0
        running_accuracy = 0

        # training loop
        model.train()
        for _, data in enumerate(tqdm(train_loader)):
            # training phase
            inputs, labels = data
            inputs = inputs.to(device).float()
            labels = labels.to(device).long()
            if SRaug:
                augdata, auglabel = interaug(batch_size=len(train_loader), timg=inputs, label=labels)
                inputs = torch.cat((inputs, augdata))
                labels = torch.cat((labels, auglabel))
            # forward
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            loss = criterion(outputs, labels)
            # reg_loss = l1_regularization(model, l1_alpha) + l2_regularization(model, l2_alpha)
            # loss = loss + reg_loss
            optimizer.zero_grad()  # reset gradient
            # backward
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            running_accuracy += torch.sum(preds == labels.data).detach().cpu().numpy() / inputs.size(0)

        early_stopping(running_loss / len(train_loader), model)
        if early_stopping.early_stop:
            print('Early stopping!')
            early_stopping.counter = 0
            break
        # calculate mean for each batch
        train_losses.append(running_loss / len(train_loader))

        train_acc.append(running_accuracy / len(train_loader))


        print("Epoch:{}/{}..".format(e + 1, epochs),
              "Train Loss: {:.3f}..".format(running_loss / len(train_loader)),
              "Train Acc:{:.3f}..".format(running_accuracy / len(train_loader)),
              "Time: {:.2f}m".format((time.time() - since) / 60))

    yPred = np.array(yPred)
    print('\n Classification report \n\n',
          classification_report(
              y_valid,
              yPred,
              target_names=["L", "R", "f", "T"],
              labels=np.arange(0, len(["L", "R", "f", "T"]), 1),
          )
          )

    print('\n Confusion matrix \n\n',
          confusion_matrix(
              y_valid,
              yPred,
          )
          )

    history = {'train_loss': train_losses,
               'train_acc': train_acc,}
    # 获取 val_acc 的最后 10 个值
    last_10_train_acc = history['train_acc'][-10:]
    # 计算最后 10 个值的平均值
    average_val_acc = sum(last_10_train_acc) / len(last_10_train_acc)
    print("\nValid Accuracy: {:.3f}".format(average_val_acc * 100))
    print('Total time: {:.2f} m'.format((time.time() - fit_time) / 60))

    save_plot(history=history, path="../saved_photo")

    return history


def plot_loss(history, path):
    plt.figure()
    plt.plot(history['train_loss'], label='train', marker='o')
    plt.title('Loss per epoch');
    plt.ylabel('loss');
    plt.xlabel('epoch')
    plt.legend(), plt.grid()
    plt.show()
    plt.savefig(os.path.join(path, '../Loss.png'))


def plot_acc(history, path):
    plt.figure()
    plt.plot(history['train_acc'], label='train_accuracy', marker='*')
    plt.title('Accuracy per epoch');
    plt.ylabel('Accuracy')
    plt.xlabel('epoch')
    plt.legend(), plt.grid()
    plt.show()
    plt.savefig(os.path.join(path, '../Accuracy.png'))


def save_plot(history, path):
    plot_loss(history, path)
    plot_acc(history, path)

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

