import sys
import torch
import numpy as np
import time
from tqdm import tqdm
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import warnings
import torch.nn as nn
from tools.early_stop import EarlyStopping
from tools.Regularization import Regularization
from tools.Interaug import interaug

warnings.filterwarnings("ignore")

def fittvt(epochs, model, train_loader, val_loader, criterion, optimizer, path, earlystop, device, scheduler,
           weight_decay, runobject):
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

    for e in range(epochs):
        loop = tqdm(enumerate(train_loader), total=len(train_loader), file=sys.stdout)
        since = time.time()
        running_loss = 0
        running_accuracy = 0

        # training loop
        model.train()
        for _, data in loop:
            inputs, labels = data
            # training phase
            inputs = inputs.float().to(device)
            labels = labels.long().to(device)
            # forward
            # outputs = model(inputs, data.edge_index, data.batch)
            # forward with graph_data
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            # preds = outputs.argmax(dim=1)
            loss = criterion(outputs, labels)

            if weight_decay > 0:
                loss = loss + reg_loss(model)

            optimizer.zero_grad()  # reset gradient
            # backward
            loss.backward()

            # ==更新网络的图参数========
            # A = model.A
            # if A.grad is not None:
            #     with torch.no_grad():
            #         W_grad = A.grad
            #         A = (1 - 0.0001) * A - 0.0001 * W_grad
            #     A = nn.Parameter(A, requires_grad=False)
            #     optimizer.step()  # Updating Parameters
            #     # # 更新全部参数，将参数放如网络图当中
            #     A = nn.Parameter(A)
            #     model.A = A
            # else:
            #     optimizer.step()
            # =============================

            optimizer.step()

            running_loss += loss.item()
            racc = torch.sum(preds == labels.data).detach().cpu().numpy() / labels.size(0)
            running_accuracy += racc

            loop.set_description(f'Obj[{runobject}/9] Epoch [{e}/{epochs}]')
            # loop.set_postfix(train_loss=loss.item(), train_acc=racc)
        if scheduler is not None:
            scheduler.step()

        model.eval()
        loop1 = tqdm(enumerate(val_loader), total=len(val_loader), file=sys.stdout)
        val_loss = 0
        val_accuracy = 0
        # validation loop
        with torch.no_grad():
            for index, data in loop1:
                inputs, labels = data
                inputs = inputs.float().to(device)
                labels = labels.long().to(device)
                # forward
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                # loss
                loss = criterion(outputs, labels)

                val_loss += loss.item()
                vacc = torch.sum(preds == labels.data).detach().cpu().numpy() / labels.size(0)
                val_accuracy += vacc

                loop1.set_description(f'Obj[{runobject}/9] Epoch [Valid]')
                # loop1.set_postfix(val_loss=loss.item(), val_acc=vacc)

        # calculate mean for each batch
        train_losses.append(running_loss / len(train_loader))
        test_losses.append(val_loss / len(val_loader))
        train_acc.append(running_accuracy / len(train_loader))
        val_acc.append(val_accuracy / len(val_loader))

        print("Train Loss: {:.3f}..".format(running_loss / len(train_loader)),
              "Val Loss: {:.3f}..".format(val_loss / len(val_loader)),
              "Train Acc:{:.3f}..".format(running_accuracy / len(train_loader)),
              "Val Acc:{:.3f}..".format(val_accuracy / len(val_loader)),
              "Time: {:.2f}m".format((time.time() - since) / 60))

        if earlystop:
            early_stopping(val_loss / len(val_loader), model)
            if early_stopping.early_stop:
                tqdm.write('Early stopping!')
                early_stopping.counter = 0
                # torch.save(model.state_dict(), path)
                break

        if min_loss > (val_loss / len(val_loader)):
            tqdm.write(
                'Loss Decreasing {:.3f} >> {:.3f} . Save model.'.format(min_loss, (val_loss / len(val_loader))))
            min_loss = (val_loss / len(val_loader))
            torch.save(model.state_dict(), path)

    history = {'train_loss': train_losses, 'val_loss': test_losses,
               'train_acc': train_acc, 'val_acc': val_acc}
    tqdm.write('Total time: {:.2f} m'.format((time.time() - fit_time) / 60))

    if not earlystop:
        torch.save(model.state_dict(), path)

    save_plot(history=history)

    plt.grid()

    return history


def testwithfeature(model, test_loader, criterion, device="cuda"):
    test_loader = test_loader
    len1 = len(test_loader)
    outdata = []
    outlabel = []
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
            inputs = inputs.float().to(device)
            labels = labels.long().to(device)
            for index, value in enumerate(labels.detach().cpu().numpy()):
                y_test.append(value)
            # y_test1.append(labels)
            inputs = inputs.to(device).float()
            labels = labels.to(device).long()
            outputs, featuredata = model(inputs)
            outdata.append(featuredata)
            outlabel.append(labels)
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
    print('\n Classification report \n\n',
          classification_report(
              y_test,
              yPred,
              target_names=["L", "R", "F", "T"],
              labels=np.arange(0, len(["L", "R", "F", "T"]), 1),
          )
          )

    print('\n Confusion matrix \n\n',
          confusion_matrix(
              y_test,
              yPred,
          )
          )
    matrices = confusion_matrix(y_test, yPred)
    print("Test Loss: {:.3f}".format(test_loss / len(test_loader)),
          "\nTest Accuracy: {:.3f}".format((test_accuracy / len(test_loader)) * 100))
    print("kappa: " + str(kappa(matrices)))

    accc = ((test_accuracy / len1) * 100).item()
    losss = test_loss / len(test_loader)
    kappa1 = float(kappa(matrices))
    ft0 = []
    ft1 = []
    ft2 = []
    ft3 = []
    ft0.append(outdata[0][0])
    ft1.append(outdata[0][1])
    ft2.append(outdata[0][2])
    ft3.append(outdata[0][3])
    for i in range(1, len(outdata)):
        ft0.append(outdata[i][0])
        ft1.append(outdata[i][1])
        ft2.append(outdata[i][2])
        ft3.append(outdata[i][3])

    # outdata = torch.cat(outdata, dim=0)
    ft0 = torch.cat(ft0, dim=0)
    ft1 = torch.cat(ft1, dim=0)
    ft2 = torch.cat(ft2, dim=0)
    ft3 = torch.cat(ft3, dim=0)
    oridata = ft0
    times_feature = ft1
    conv_feature = ft2
    class_feature = ft3

    outlabel = torch.cat(outlabel, dim=0)
    # np.save('D:\\rfd\\Project\\OwnProject\\visualization\\data\\not\\traindata2.npy', outdata.cpu().detach().numpy())
    # np.save('D:\\rfd\\Project\\OwnProject\\visualization\\data\\not\\trainlabel2.npy', outlabel.cpu().detach().numpy())
    np.save( 'D:\\rfd\\Project\\OwnProject\\visualization\\data\\feature\\data9.npy', oridata.cpu().detach().numpy())
    np.save('D:\\rfd\\Project\\OwnProject\\visualization\\data\\feature\\label9.npy', outlabel.cpu().detach().numpy())
    np.save('D:\\rfd\\Project\\OwnProject\\visualization\\data\\feature\\times9.npy', times_feature.cpu().detach().numpy())
    np.save( 'D:\\rfd\\Project\\OwnProject\\visualization\\data\\feature\\conv9.npy', conv_feature.cpu().detach().numpy())
    np.save('D:\\rfd\\Project\\OwnProject\\visualization\\data\\feature\\class9.npy', class_feature.cpu().detach().numpy())

    return accc, losss, kappa1


def test(model, test_loader, criterion, device="cuda"):
    test_loader = test_loader
    len1 = len(test_loader)
    outdata = []
    outlabel = []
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
            inputs = inputs.float().to(device)
            labels = labels.long().to(device)
            for index, value in enumerate(labels.detach().cpu().numpy()):
                y_test.append(value)
            # y_test1.append(labels)
            # inputs = inputs.to(device).float()
            labels = labels.to(device).long()
            outputs = model(inputs)

            _, preds = torch.max(outputs, 1)
            # preds = outputs.argmax(dim=1)
            # yPred.append(preds.detach().cpu().numpy()[:])
            for index, value in enumerate(preds.detach().cpu().numpy()):
                yPred.append(value)

            loss = criterion(outputs, labels)
            test_loss += loss.item()
            tacc = torch.sum(preds == labels.data) / labels.size(0)
            test_accuracy += tacc

            loop.set_description(f'Epoch [Test]')
            loop.set_postfix(test_loss=loss.item(), test_acc=tacc)

    yPred = np.array(yPred)
    print('\n Classification report \n\n',
          classification_report(
              y_test,
              yPred,
              target_names=["L", "R", "F", "T"],
              labels=np.arange(0, len(["L", "R", "F", "T"]), 1),
          )
          )

    print('\n Confusion matrix \n\n',
          confusion_matrix(
              y_test,
              yPred,
          )
          )
    matrices = confusion_matrix(y_test, yPred)
    print("Test Loss: {:.3f}".format(test_loss / len(test_loader)),
          "\nTest Accuracy: {:.3f}".format((test_accuracy / len(test_loader)) * 100))
    print("kappa: " + str(kappa(matrices)))

    accc = ((test_accuracy / len1) * 100).item()
    losss = test_loss / len(test_loader)
    kappa1 = float(kappa(matrices))

    return accc, losss, kappa1

def testwithfeature(model, test_loader, criterion, device="cuda"):
    test_loader = test_loader
    len1 = len(test_loader)
    outdata = []
    outlabel = []
    model.eval()
    model.to(device)
    test_loss = 0
    test_accuracy = 0
    yPred = []
    y_test = []
    loop = tqdm(enumerate(test_loader), total=len(test_loader))
    with torch.no_grad():
        for _, data in loop:
            inputs, source, labels = data
            inputs = inputs.float().to(device)
            source = source.float().to(device)
            labels = labels.long().to(device)
            for index, value in enumerate(labels.detach().cpu().numpy()):
                y_test.append(value)
            # y_test1.append(labels)
            # inputs = inputs.to(device).float()
            labels = labels.to(device).long()

            feature, outputs = model(inputs, source)

            np.save('D:\\rfd\\Project\\OwnGCN\\vis\\data_withoutRie.npy', feature.cpu().detach().numpy())
            np.save('D:\\rfd\\Project\\OwnGCN\\vis\\label_withoutRie.npy', labels.cpu().detach().numpy())
            _, preds = torch.max(outputs, 1)
            # preds = outputs.argmax(dim=1)
            # yPred.append(preds.detach().cpu().numpy()[:])
            for index, value in enumerate(preds.detach().cpu().numpy()):
                yPred.append(value)

            loss = criterion(outputs, labels)
            test_loss += loss.item()
            tacc = torch.sum(preds == labels.data) / labels.size(0)
            test_accuracy += tacc

            loop.set_description(f'Epoch [Test]')
            loop.set_postfix(test_loss=loss.item(), test_acc=tacc)

    yPred = np.array(yPred)
    print('\n Classification report \n\n',
          classification_report(
              y_test,
              yPred,
              target_names=["L", "R", "F", "T"],
              labels=np.arange(0, len(["L", "R", "F", "T"]), 1),
          )
          )

    print('\n Confusion matrix \n\n',
          confusion_matrix(
              y_test,
              yPred,
          )
          )
    matrices = confusion_matrix(y_test, yPred)
    print("Test Loss: {:.3f}".format(test_loss / len(test_loader)),
          "\nTest Accuracy: {:.3f}".format((test_accuracy / len(test_loader)) * 100))
    print("kappa: " + str(kappa(matrices)))

    accc = ((test_accuracy / len1) * 100).item()
    losss = test_loss / len(test_loader)
    kappa1 = float(kappa(matrices))

    return accc, losss, kappa1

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


