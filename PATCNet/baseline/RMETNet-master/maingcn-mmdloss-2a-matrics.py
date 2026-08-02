# run in BCICIV2a
import numpy as np
import argparse
import torch
import torch.nn as nn
import pickle
import pandas as pd
import torch.optim as optim
import os

from torch.utils.data import DataLoader, ConcatDataset, TensorDataset
from tools.utilstrvate import test
from tools.utilstrvate import fittvt
from tools.utilstrva import fittv
from tools.utilstrva import fittvmmd
from tools.utilstrte import fittt
from tools.utilskcrossV2 import kcfittvt
from tools.utilskcrossV2 import kcfittvt2
from bciciv2a.LoaderBCICIV2a import BCICIV2Amatdata
from torch_geometric.data import DataLoader
from bciciv2a.LoaderBCICIV2a import EEGDataset

from tools.graphtools import create_adjacency_matrix
from gcn.baseshallow.SLANetMultiLayerRie import Net

from sklearn.metrics import confusion_matrix
import seaborn as sns

parser = argparse.ArgumentParser(description="main for MIBCICIV2a")
parser.add_argument('--epochs', default=1000, type=int)
parser.add_argument('--batch_size', default=64, type=int)
parser.add_argument('--earlystop', default=0, type=int)
parser.add_argument('--objects', default=1, type=int)  # now is useless, for all people
parser.add_argument('--augment', default=1, type=int)  # 增强 0: 不增强 1: SlideWindow增强 2: gauss
parser.add_argument('--mix', default=1, type=int)  # 0 融合 1 不融合 TE 2 LOSO
parser.add_argument('--savepath', default="saved_gcn_model_BCICIV", type=str)
parser.add_argument('--random_state', default=44, type=int)
parser.add_argument('--strategy', default=2, type=int)
# 0 is train valid test, 1 is train test, 2 is train valid, 3 is mix 10cross validation,
# 4 is train valid cross & test cross separate
parser.add_argument('--ispsd', default=0, type=int)


def enhanced_test(model, test_loader, criterion, device="cuda"):
    model.eval()
    y_test, yPred = [], []
    test_loss = 0.0

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.float().to(device)
            labels = labels.long().to(device)

            outputs = model(inputs)
            loss = criterion(outputs, labels)
            test_loss += loss.item()

            preds = torch.argmax(outputs, dim=1)
            y_test.extend(labels.cpu().numpy())
            yPred.extend(preds.cpu().numpy())

    # 性能计算
    cm = confusion_matrix(y_test, yPred)
    plot_confusion_matrix(cm)

    print("分类诊断报告：")
    print(classification_report(y_test, yPred, target_names=["L", "R", "F", "T"]))

    # 关键指标
    accuracy = accuracy_score(y_test, yPred)
    kappa = cohen_kappa_score(y_test, yPred)
    return {
        'accuracy': accuracy,
        'kappa': kappa,
        'confusion_matrix': cm,
        'test_loss': test_loss / len(test_loader)
    }

def main():
    args = parser.parse_args()
    # 随机种子
    torch.cuda.manual_seed_all(args.random_state)
    torch.manual_seed(args.random_state)
    np.random.seed(args.random_state)
    os.environ['PYTHONHASHSEED'] = str(args.random_state)

    learning_rate = 2e-4
    weight_decay = 0.0
    SRaug = False

    os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.mix == 0:
        source_path = "..\\OwnDataset\\BCICIV2a\\lesschans0\\"
    elif args.mix == 1:
        source_path = "..\\OwnDataset\\BCICIV2a\\TE\\lesschans0\\"
    else:
        source_path = "..\\OwnDataset\\BCICIV2a\\LOSO\\lesschans0\\"

    if args.augment == 1:
        source_path += "aug\\"
    # 特征处理
    if args.ispsd == 1:
        source_path += "psd\\"

    source_path = "..\\OwnDataset\\BCICIV2a\\gdf\\"
    source_path = "..\\OwnDataset\\BCICIV2a\\gdfcrosssub\\"
    # 记录时间
    import time
    starttime = time.time()

    total_results = []
    total_kappas = []
    num_range = 0
    ss = []
    for num_subject in range(1, 10):
        history = {'nouse': 1}
        ss.append(num_subject)
        num_range = len(ss)
        # model = Net((22, 1000), A)
        model = Net()
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(params=list(model.parameters()), lr=learning_rate, betas=(0.5, 0.999),
                               weight_decay=0.075)
        scheduler = None

        # train valid test all people
        root_path = os.getcwd()
        save_name = "BCICIV"
        save_path = os.path.join(root_path, "saved", str(num_subject), args.savepath)

        if not os.path.exists(save_path):
            os.makedirs(save_path)
        print("source_path: " + str(source_path))
        modelPath = os.path.join(save_path, 'Best_GCN_Model_' + str(save_name) + '.pt')
        print("model_path: " + str(modelPath))

        (x_train, y_train, x_valid, y_valid, x_test, y_test,
         Xtrain, Xtest, Ytrain, Ytest, source_train, source_valid, target_ali) = BCICIV2Amatdata(path=source_path,
                                                                                                 random_state=args.random_state,
                                                                                                 asubject=num_subject,
                                                                                                 mix=args.mix,
                                                                                                 ifrieman=True)

        train_dataset = TensorDataset(torch.tensor(x_train), torch.tensor(source_train), torch.tensor(y_train))
        valid_dataset = TensorDataset(torch.tensor(x_valid), torch.tensor(source_valid), torch.tensor(y_valid))
        test_dataset = TensorDataset(torch.tensor(x_test), torch.tensor(target_ali), torch.tensor(y_test))
        # train_dataset = EEGDataset(torch.tensor(x_train), , torch.tensor(y_train))
        # valid_dataset = TensorDataset(torch.tensor(x_valid), torch.tensor(y_valid))
        # test_dataset = TensorDataset(torch.tensor(x_test), torch.tensor(y_test))
        # 创建 DataLoader
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
        valid_loader = DataLoader(valid_dataset, batch_size=args.batch_size, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=True)

        # print(model.device)
        if args.strategy == 0:
            history = fittvt(args.epochs,
                             model,
                             train_loader,
                             valid_loader,
                             criterion,
                             optimizer,
                             modelPath,
                             args.earlystop,
                             device=device,
                             scheduler=scheduler,
                             weight_decay=weight_decay,
                             runobject=num_subject, )

        # train test
        elif args.strategy == 1:
            shuffle = True
            dataset1 = train_loader.dataset
            dataset2 = valid_loader.dataset
            merged_dataset = ConcatDataset([dataset1, dataset2])
            merged_dataloader = DataLoader(merged_dataset, batch_size=args.batch_size, shuffle=shuffle)
            history = fittt(args.epochs,
                            model,
                            merged_dataloader,
                            criterion,
                            optimizer,
                            modelPath,
                            args.earlystop,
                            device=device,
                            SRaug=SRaug)

        # train valid
        elif args.strategy == 2:
            shuffle = True
            dataset1 = train_loader.dataset
            dataset2 = valid_loader.dataset
            merged_dataset = ConcatDataset([dataset1, dataset2])
            merged_loader = DataLoader(merged_dataset, batch_size=args.batch_size, shuffle=shuffle)
            history, acc, loss, kappa = fittvmmd(num_subject,
                                                 args.epochs,
                                                 model,
                                                 merged_loader,
                                                 test_loader,
                                                 criterion,
                                                 optimizer,
                                                 modelPath,
                                                 args.earlystop,
                                                 device=device,
                                                 scheduler=scheduler,
                                                 weight_decay=weight_decay,
                                                 SRaug=SRaug)
            total_results.append(acc)
            total_kappas.append(kappa)

        elif args.strategy == 3:
            avgacc, avgkappa = kcfittvt(args.epochs,
                                        model,
                                        Xtrain,
                                        Ytrain,
                                        Xtest,
                                        Ytest,
                                        criterion,
                                        optimizer,
                                        modelPath,
                                        args.earlystop,
                                        device=device,
                                        scheduler=scheduler,
                                        weight_decay=weight_decay,
                                        batch_size=args.batch_size,
                                        SRaug=SRaug)

            total_results.append(avgacc)
            total_kappas.append(avgkappa)

        elif args.strategy == 4:
            avgacc, avgkappa = kcfittvt2(args.epochs,
                                         model,
                                         Xtrain,
                                         Ytrain,
                                         Xtest,
                                         Ytest,
                                         args.random_state,
                                         criterion,
                                         optimizer,
                                         modelPath,
                                         args.earlystop,
                                         device=device,
                                         scheduler=scheduler,
                                         weight_decay=weight_decay,
                                         batch_size=args.batch_size,
                                         runobject=num_subject,
                                         SRaug=SRaug)
            total_results.append(avgacc)
            total_kappas.append(avgkappa)
        if args.strategy != 3:
            with open(os.path.join(save_path, 'hist_' + str(save_name) + '.pkl'), "wb") as file:
                pickle.dump(history, file)
        if args.strategy != 4:
            with open(os.path.join(save_path, 'hist_' + str(save_name) + '.pkl'), "wb") as file:
                pickle.dump(history, file)

        """Test"""
        del model
        # model = Net((22, 1000), A)
        model = Net()
        model.load_state_dict(torch.load(modelPath))  # 载入训练过的最好的模型
        if args.strategy == 0:
            acc, loss, kappa = test(model, test_loader, criterion, device)
            total_results.append(acc)
            total_kappas.append(kappa)
        elif args.strategy == 1:
            acc, loss, kappa = test(model, test_loader, criterion, device)
            total_results.append(acc)
            total_kappas.append(kappa)
        elif args.strategy == 2:
            pass
        elif args.strategy == 3:
            pass
        elif args.strategy == 4:
            pass
        del model

    #  Accuracy
    acc_result_df = pd.DataFrame(total_results)
    acc_result_df.index = [f"S{idx}" for idx in ss]
    acc_result_df.loc["Avg."] = acc_result_df.mean()

    #  Kappa
    kappa_result_df = pd.DataFrame(total_kappas)
    kappa_result_df.index = [f"S{idx}" for idx in ss]
    kappa_result_df.loc["Avg."] = kappa_result_df.mean()

    result_df = pd.merge(
        acc_result_df, kappa_result_df, left_index=True, right_index=True, how="inner"
    )
    result_df.columns = ["Acc.", "Kappa"]

    result_df['Acc.'] = result_df['Acc.'].apply(lambda x: format(x, '.3f'))
    result_df['Kappa'] = result_df['Kappa'].apply(lambda x: format(x, '.3f'))

    print("\n\n")
    print("=" * 24)
    print("=" * 7, " Result ", "=" * 7)
    print(result_df)
    print("=" * 24)
    print("=" * 24)
    print("\n\n")

    print('Total time: {:.2f} m'.format((time.time() - starttime) / 60))


def runbestmodel():
    args = parser.parse_args()
    # 随机种子
    torch.cuda.manual_seed_all(args.random_state)
    torch.manual_seed(args.random_state)
    np.random.seed(args.random_state)
    os.environ['PYTHONHASHSEED'] = str(args.random_state)

    os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.mix == 0:
        source_path = "..\\OwnDataset\\BCICIV2a\\"
    elif args.mix == 1:
        source_path = "..\\OwnDataset\\BCICIV2a\\TE\\"
    else:
        source_path = "..\\OwnDataset\\BCICIV2a\\LOSO\\"

    if args.lesschans == 0:
        source_path += "lesschans0\\"
    elif args.lesschans == 1:
        source_path += "lesschans1\\"
    else:
        source_path += "lesschans2\\"

    # 记录时间
    import time
    starttime = time.time()

    total_results = []
    total_kappas = []
    num_range = 0

    for num_subject in range(1, 10):
        num_range += 1
        criterion = nn.CrossEntropyLoss()

        # train valid test all people
        root_path = os.getcwd()
        save_name = "BCICIV"
        save_path = os.path.join(root_path, "thesaved", str(num_subject), args.savepath)

        if not os.path.exists(save_path):
            os.makedirs(save_path)
        print("source_path: " + str(source_path))
        modelPath = os.path.join(save_path, 'Best_GCN_Model_' + str(save_name) + '.pt')

        (x_train, y_train, x_valid, y_valid, x_test, y_test,
         Xtrain, Xtest, Ytrain, Ytest, source_train, source_valid, target_ali) = BCICIV2Amatdata(path=source_path,
                                                                                                 random_state=args.random_state,
                                                                                                 asubject=num_subject,
                                                                                                 mix=args.mix,
                                                                                                 ifrieman=True)

        train_dataset = TensorDataset(torch.tensor(Xtrain), torch.tensor(Ytrain))
        train_loader = DataLoader(train_dataset, batch_size=300, shuffle=True, pin_memory=True)
        """Test"""
        # A = create_adjacency_matrix(22)
        # A = torch.from_numpy(A)
        # A = A.to(torch.float32)
        # model = Net((22, 1000), A)
        model = Net()
        model.load_state_dict(torch.load(modelPath))  # 载入训练过的最好的模型
        if args.strategy == 0:
            acc, loss, kappa = test(model, train_loader, criterion, device)
            total_results.append(acc)
            total_kappas.append(kappa)
        elif args.strategy == 1:
            acc, loss, kappa = test(model, test_loader, criterion, device)
            total_results.append(acc)
            total_kappas.append(kappa)
        elif args.strategy == 2:
            pass
        elif args.strategy == 3:
            pass
        elif args.strategy == 4:
            pass
        del model

    #  Accuracy
    acc_result_df = pd.DataFrame(total_results)
    acc_result_df.index = [f"S{idx + 1}" for idx in range(num_range)]
    acc_result_df.loc["Avg."] = acc_result_df.mean()

    #  Kappa
    kappa_result_df = pd.DataFrame(total_kappas)
    kappa_result_df.index = [f"S{idx + 1}" for idx in range(num_range)]
    kappa_result_df.loc["Avg."] = kappa_result_df.mean()

    result_df = pd.merge(
        acc_result_df, kappa_result_df, left_index=True, right_index=True, how="inner"
    )
    result_df.columns = ["Acc.", "Kappa"]

    result_df['Acc.'] = result_df['Acc.'].apply(lambda x: format(x, '.3f'))
    result_df['Kappa'] = result_df['Kappa'].apply(lambda x: format(x, '.3f'))

    print("\n\n")
    print("=" * 20)
    print("=" * 6, " Result ", "=" * 6)
    print(result_df)
    print("=" * 20)
    print("=" * 20)
    print("\n\n")

    print('Total time: {:.2f} m'.format((time.time() - starttime) / 60))


if __name__ == "__main__":
    main()
    # runbestmodel()
    os._exit(0)
