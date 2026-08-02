import os
import torch
import numpy as np
import time
from tqdm import tqdm
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import warnings
import sys
import torch.nn as nn
from bciciv2a.LoaderBCICIV2a import interaug
from tools.early_stop import EarlyStopping
from tools.log import get_log
from tools.Regularization import Regularization
from tools.MMDLoss import MMDLoss
from itertools import cycle
import seaborn as sns

warnings.filterwarnings("ignore")


def fittv(sub, epochs, model, train_loader, val_loader, criterion, optimizer, path, earlystop, device, scheduler,
          weight_decay, SRaug):
    # early_stopping = EarlyStopping(save_path=path, patience=earlystop)

    if earlystop:
        early_stopping = EarlyStopping(save_path=path, patience=earlystop)

    if weight_decay > 0:
        reg_loss = Regularization(model, weight_decay, p=2).to(device)
    else:
        reg_loss = None
        print("no regularization")
    torch.cuda.empty_cache()
    train_losses = []
    test_losses = []
    val_acc = []
    train_acc = []
    min_loss = np.inf

    yPred = []
    y_test = []
    model.to(device)
    fit_time = time.time()
    for e in range(epochs):
        loop = tqdm(enumerate(train_loader), total=len(train_loader), file=sys.stdout)
        since = time.time()
        running_loss = 0
        running_accuracy = 0
        # training loop
        model.train()
        for _, data in loop:
            # training phase
            inputs, source, labels = data
            inputs = inputs.to(device).float()
            source = source.to(device).float()
            labels = labels.to(device).long()
            if SRaug:
                augdata, auglabel = interaug(batch_size=len(train_loader), timg=inputs, label=labels)
                inputs = torch.cat((inputs, augdata))
                labels = torch.cat((labels, auglabel))

            optimizer.zero_grad()  # reset gradient

            # forward
            feature, outputs = model(inputs, source)
            _, preds = torch.max(outputs, 1)
            loss = criterion(outputs, labels)
            if weight_decay > 0:
                loss = loss + reg_loss
            # backward
            loss.backward()

            # ==更新网络的图参数========
            # A = model.A
            if hasattr(model, "A"):
                A = model.A
                with torch.no_grad():
                    W_grad = A.grad
                    A = (1 - 0.00002) * A - 0.00002 * W_grad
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
            racc = torch.sum(preds == labels.data).detach().cpu().numpy() / labels.size(0)
            running_accuracy += racc

            loop.set_description(f'Obj[{sub}/9] Epoch[{e}/{epochs}]')
            # loop.set_postfix(train_loss=loss.item(), train_acc=racc)

        model.eval()
        val_loss = 0
        val_accuracy = 0
        loop1 = tqdm(enumerate(val_loader), total=len(val_loader), file=sys.stdout)

        # validation loop
        with torch.no_grad():
            for _, data in loop1:
                inputs, source, labels = data
                inputs = inputs.to(device).float()
                source = source.to(device).float()
                labels = labels.to(device).long()
                for index, value in enumerate(labels.detach().cpu().numpy()):
                    y_test.append(value)
                # forward
                feature, outputs = model(inputs, source)
                _, preds = torch.max(outputs, 1)
                for index, value in enumerate(preds.detach().cpu().numpy()):
                    yPred.append(value)
                # loss
                loss = criterion(outputs, labels)

                val_loss += loss.item()
                vacc = torch.sum(preds == labels.data).detach().cpu().numpy() / labels.size(0)
                val_accuracy += vacc

                loop1.set_description(f'Obj[{sub}/9] Epoch[Valid]')
                # loop1.set_postfix(test_loss=loss.item(), test_acc=vacc.item())

        # calculate mean for each batch

        train_acc.append(running_accuracy / len(train_loader))
        val_acc.append(val_accuracy / len(val_loader))

        train_losses.append(running_loss / len(train_loader))
        test_losses.append(val_loss / len(val_loader))

        print("Train Loss: {:.3f}..".format(running_loss / len(train_loader)),
              "Val Loss: {:.3f}..".format(val_loss / len(val_loader)),
              "Train Acc:{:.3f}..".format(running_accuracy / len(train_loader)),
              "Val Acc:{:.3f}..".format(val_accuracy / len(val_loader)),
              "Time: {:.2f}m".format((time.time() - since) / 60))

        if earlystop:
            early_stopping(val_loss / len(val_loader), model)
            if early_stopping.early_stop:
                print('Early stopping!')
                break

        if min_loss > (val_loss / len(val_loader)):
            tqdm.write(
                '\nLoss Decreasing {:.3f} >> {:.3f} . Saving model.'.format(min_loss, (val_loss / len(val_loader))))
            min_loss = (val_loss / len(val_loader))
            torch.save(model.state_dict(), path)

        # print("Epoch:{}/{}..".format(e + 1, epochs),
        #       "Train Loss: {:.3f}..".format(running_loss / len(train_loader)),
        #       "Val Loss: {:.3f}..".format(val_loss / len(val_loader)),
        #       "Train Acc:{:.3f}..".format(running_accuracy / len(train_loader)),
        #       "Val Acc:{:.3f}..".format(val_accuracy / len(val_loader)),
        #       "Time: {:.2f}m".format((time.time() - since) / 60))
        if scheduler is not None:
            scheduler.step()

    # yPred = np.array(yPred)
    # print('\n Classification report \n\n',
    #       classification_report(
    #           y_test,
    #           yPred,
    #           target_names=["L", "R", "F", "T"],
    #           labels=np.arange(0, len(["L", "R", "F", "T"]), 1),
    #       )
    #       )
    #
    # print('\n Confusion matrix \n\n',
    #       confusion_matrix(
    #           y_test,
    #           yPred,
    #       )
    #       )
    matrices = confusion_matrix(y_test, yPred)

    history = {'train_loss': train_losses, 'val_loss': test_losses,
               'train_acc': train_acc, 'val_acc': val_acc}

    val_acc = history['val_acc']
    val_loss = history['val_loss']

    sorted_acc = sorted(val_acc, reverse=True)
    sorted_loss = sorted(val_loss, reverse=True)

    last_10_val_acc = sorted_acc[:5]
    last_10_val_loss = sorted_loss[:5]

    # 计算最后 10 个值的平均值
    average_val_acc = sum(last_10_val_acc) / len(last_10_val_acc)
    average_val_loss = sum(last_10_val_loss) / len(last_10_val_loss)
    print("\nTest Accuracy: {:.3f}".format(average_val_acc * 100))
    print("\nTest Loss: {:.3f}".format(average_val_loss))
    print("kappa: " + str(kappa(matrices)))
    print('Total time: {:.2f} m'.format((time.time() - fit_time) / 60))
    acc = average_val_acc * 100
    loss = average_val_loss
    kappa1 = kappa(matrices)

    save_plot(history=history, path="./saved_photo", s=sub)

    return history, acc, loss, kappa1


def fittvmmd(sub, epochs, model, train_loader, val_loader, criterion, optimizer, path, earlystop, device, scheduler,
             weight_decay, SRaug):
    mmdloss = MMDLoss().to(device)

    if earlystop:
        early_stopping = EarlyStopping(save_path=path, patience=earlystop)

    if weight_decay > 0:
        reg_loss = Regularization(model, weight_decay, p=2).to(device)
    else:
        reg_loss = None
        print("no regularization")
    torch.cuda.empty_cache()
    train_losses = []
    test_losses = []
    val_acc = []
    train_acc = []
    min_loss = np.inf

    model.to(device)
    fit_time = time.time()
    vlen = len(val_loader)
    val_loader1 = val_loader

    if len(train_loader) > len(val_loader):
        val_loader = cycle(val_loader)
        loop_len = len(train_loader)
    else:
        train_loader = cycle(train_loader)
        loop_len = len(val_loader)

    for e in range(epochs):
        loop = tqdm(enumerate(zip(train_loader, val_loader)), total=loop_len, file=sys.stdout)
        since = time.time()
        running_loss = 0
        running_accuracy = 0
        # training loop
        model.train()
        for _, data in loop:
            # training phase
            (source_data, source_rie, source_labels), (target_data, target_rie, _) = data
            source_data = source_data.to(device).float()
            target_data = target_data.to(device).float()
            source_rie = source_rie.to(device).float()
            target_rie = target_rie.to(device).float()
            source_labels = source_labels.to(device).long()
            if SRaug:
                augdata, auglabel = interaug(batch_size=len(train_loader), timg=source_data, label=source_labels)
                source_data = torch.cat((source_data, augdata))
                source_labels = torch.cat((source_labels, auglabel))

            # forward
            source_feature, outputs = model(source_data, source_rie)
            target_feature, _ = model(target_data, target_rie)
            _, preds = torch.max(outputs, 1)
            loss = criterion(outputs, source_labels)
            domainloss = mmdloss(source_feature, target_feature)
            total_loss = loss + domainloss

            optimizer.zero_grad()  # reset gradient
            # backward
            total_loss.backward()

            # ==更新网络的图参数========
            # A = model.A
            if hasattr(model, "A"):
                A = model.A
                with torch.no_grad():
                    W_grad = A.grad
                    A = (1 - 0.00002) * A - 0.00002 * W_grad
                A = nn.Parameter(A, requires_grad=False)
                optimizer.step()  # Updating Parameters
                # # 更新全部参数，将参数放如网络图当中
                A = nn.Parameter(A)
                model.A = A
            else:
                optimizer.step()
            # =============================
            # optimizer.step()

            running_loss += total_loss.item()
            racc = torch.sum(preds == source_labels.data).detach().cpu().numpy() / source_labels.size(0)
            running_accuracy += racc

            loop.set_description(f'Obj[{sub}/9] Epoch[{e}/{epochs}]')
            # loop.set_postfix(train_loss=loss.item(), train_acc=racc)

        yPred = []
        y_test = []
        model.eval()
        val_loss = 0
        val_accuracy = 0
        loop1 = tqdm(enumerate(val_loader1), total=len(val_loader1), file=sys.stdout)

        # validation loop
        with torch.no_grad():
            for _, data in loop1:
                source_data, source_rie, source_labels = data
                source_data = source_data.to(device).float()
                source_rie = source_rie.to(device).float()
                source_labels = source_labels.to(device).long()
                for index, value in enumerate(source_labels.detach().cpu().numpy()):
                    y_test.append(value)
                # forward
                feature, outputs = model(source_data, source_rie)
                _, preds = torch.max(outputs, 1)
                for index, value in enumerate(preds.detach().cpu().numpy()):
                    yPred.append(value)
                # loss
                loss = criterion(outputs, source_labels)

                val_loss += loss.item()
                vacc = torch.sum(preds == source_labels.data).detach().cpu().numpy() / source_labels.size(0)
                val_accuracy += vacc

                loop1.set_description(f'Obj[{sub}/9] Epoch[Valid]')
                # loop1.set_postfix(test_loss=loss.item(), test_acc=vacc.item())

        # calculate mean for each batch

        train_acc.append(running_accuracy / len(train_loader))
        val_acc.append(val_accuracy / len(val_loader1))

        train_losses.append(running_loss / len(train_loader))
        test_losses.append(val_loss / len(val_loader1))

        print("Train Loss: {:.3f}..".format(running_loss / len(train_loader)),
              "Val Loss: {:.3f}..".format(val_loss / len(val_loader1)),
              "Train Acc:{:.3f}..".format(running_accuracy / len(train_loader)),
              "Val Acc:{:.3f}..".format(val_accuracy / len(val_loader1)),
              "Time: {:.2f}m".format((time.time() - since) / 60))

        if earlystop:
            early_stopping(val_loss / len(val_loader1), model)
            if early_stopping.early_stop:
                print('Early stopping!')
                break

        if min_loss > (val_loss / len(val_loader1)):
            tqdm.write(
                '\nLoss Decreasing {:.3f} >> {:.3f} . Saving model.'.format(min_loss, (val_loss / len(val_loader1))))
            min_loss = (val_loss / len(val_loader1))
            torch.save(model.state_dict(), path)

        if scheduler is not None:
            scheduler.step()

    matrices = confusion_matrix(y_test, yPred)

    plot_confusion_matrix(matrices, "./saved_photo", s=sub)

    history = {'train_loss': train_losses, 'val_loss': test_losses,
               'train_acc': train_acc, 'val_acc': val_acc}

    val_acc = history['val_acc']
    val_loss = history['val_loss']

    sorted_acc = sorted(val_acc, reverse=True)
    sorted_loss = sorted(val_loss, reverse=True)

    last_10_val_acc = sorted_acc[:5]
    last_10_val_loss = sorted_loss[:5]

    # 计算最后 10 个值的平均值
    average_val_acc = sum(last_10_val_acc) / len(last_10_val_acc)
    average_val_loss = sum(last_10_val_loss) / len(last_10_val_loss)
    print("\nTest Accuracy: {:.3f}".format(average_val_acc * 100))
    print("\nTest Loss: {:.3f}".format(average_val_loss))
    print("kappa: " + str(kappa(matrices)))
    print('Total time: {:.2f} m'.format((time.time() - fit_time) / 60))
    acc = average_val_acc * 100
    loss = average_val_loss
    kappa1 = kappa(matrices)

    save_plot(history=history, path="./saved_photo_matric", s=sub)

    return history, acc, loss, kappa1


def plot_confusion_matrix(cm, path, s, class_names=['L', 'R', 'F', 'T']):
    plt.figure(figsize=(10, 7))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names,
                yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    pname = str(s) + 'CMCM.png'
    plt.savefig(os.path.join(path, pname), dpi=300, bbox_inches='tight')
    plt.show()


def plot_loss(history, path, s):
    plt.figure()
    plt.plot(history['val_loss'], label='val', marker='.')
    plt.plot(history['train_loss'], label='train', marker='*')
    plt.title('Loss per epoch Subject' + str(s))
    plt.ylabel('loss')
    plt.xlabel('epoch')
    plt.legend(), plt.grid()
    pname = str(s) + 'Loss.png'
    plt.savefig(os.path.join(path, pname))
    plt.show()


def plot_acc(history, path, s):
    plt.figure()
    plt.plot(history['val_acc'], label='val_accuracy', marker='.')
    plt.plot(history['train_acc'], label='train_accuracy', marker='*')
    plt.title('Accuracy per epoch Subject' + str(s))
    plt.ylabel('Accuracy')
    plt.xlabel('epoch')
    plt.legend(), plt.grid()
    pname = str(s) + 'Acc.png'
    plt.savefig(os.path.join(path, pname))
    plt.show()


def save_plot(history, path, s):
    plot_loss(history, path, s)
    plot_acc(history, path, s)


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
