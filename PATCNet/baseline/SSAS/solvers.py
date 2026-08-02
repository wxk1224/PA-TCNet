import network
from dataloader import *
from torch.utils.data import TensorDataset, DataLoader
import torch.nn as nn
import lr_schedule
import utils
import torch.nn.functional as F
from modules import PseudoLabeledData, load_seed, load_seed_iv, split_data, z_score, normalize, load_seed_for_domain
import numpy as np
import adversarial
from utils import ConditionalEntropyLoss, augment, LabelSmooth, init_weights, discrepancy
from models import EMA
from cmd_1 import CMD
from sklearn.metrics import confusion_matrix
from sklearn.metrics import roc_auc_score
from sklearn.metrics import f1_score
from sklearn.preprocessing import label_binarize
import lmmd
import Adver_network
from new_network import MLPBase, feat_bottleneck, feat_classifier


def test_suda(loader, model): # Single-Source Doamin Adaption

    '''
        单源于只有一个整体的model, 可跑基础DANN basline
    '''

    start_test = True
    with torch.no_grad():
        # get iterate data
        iter_test = iter(loader["test"])
        for i in range(len(loader['test'])):
            # get sample and label
            # data = iter_test.next()
            data = next(iter_test)
            inputs = data[0]
            labels = data[1]
            # load in gpu
            inputs = inputs.type(torch.FloatTensor).cuda()
            labels = labels
            # obtain predictions
            _, outputs = model(inputs)
            # concatenate predictions
            if start_test:
                all_output = outputs.float().cpu()
                all_label = labels.float()
                start_test = False
            else:
                all_output = torch.cat((all_output, outputs.float().cpu()), 0)
                all_label = torch.cat((all_label, labels.float()), 0)

    # obtain labels
    _, predictions = torch.max(all_output, 1)
    # calculate accuracy for all examples
    accuracy = torch.sum(torch.squeeze(predictions).float() == all_label).item() / float(all_label.size()[0])

    y_true = all_label.cpu().data.numpy()
    y_pred = predictions.cpu().data.numpy()
    labels = np.unique(y_true)

    # Binarize ytest with shape (n_samples, n_classes)
    ytest = label_binarize(y_true, classes=labels)
    ypreds = label_binarize(y_pred, classes=labels)

    f1 = f1_score(y_true, y_pred, average='macro')
    auc = roc_auc_score(ytest, ypreds, average='macro', multi_class='ovr')
    matrix = confusion_matrix(y_true, y_pred)

    return accuracy, f1, auc, matrix


def test_muda(dataset_test, netA,netB,netC,args): # Multi-source
    start_test = True
    features = None

    '''
    多源需要对网络架构精细拆解出多个Net
    '''

    with torch.no_grad():
        for batch_idx, data in enumerate(dataset_test):
            Tx = data['Tx']
            Ty = data['Ty']
            Tx = Tx.float().cuda()
          
            feats = netB(netA(Tx))
            outputs = netC(feats)

            # 拼接所有批次的预测结果和真实标签
            if start_test:
                all_output = outputs.float().cpu() # 预测结果
                all_label = Ty.float() # 真实标签
                features = feats.float().cpu() # 特征
                start_test = False
            else:
                all_output = torch.cat((all_output, outputs.float().cpu()), 0)
                all_label = torch.cat((all_label, Ty.float()), 0)
                features = np.concatenate((features, feats.float().cpu()), 0)
            '''
            可以使用list拼接法减少IO
            all_outputs_list = []
            all_labels_list = []
            features_list = []

            with torch.no_grad():
                for batch_idx, data in enumerate(dataset_test):
                    # ...
                    all_outputs_list.append(outputs.float().cpu())
                    all_labels_list.append(Ty.float())
                    features_list.append(feats.float().cpu().numpy()) # 统一转 numpy
                    
            # 循环结束，一次性拼接（只发生一次内存拷贝）
            all_output = torch.cat(all_outputs_list, dim=0)
            all_label = torch.cat(all_labels_list, dim=0)
            features = np.concatenate(features_list, axis=0)
            '''
            

            # obtain labels
        _, predictions = torch.max(all_output, 1)
        # calculate accuracy for all examples
        accuracy = torch.sum(torch.squeeze(predictions).float() == all_label).item() / float(all_label.size()[0])

        y_true = all_label.cpu().data.numpy()
        y_pred = predictions.cpu().data.numpy()
        labels = np.unique(y_true)

        # Binarize ytest with shape (n_samples, n_classes)
        ytest = label_binarize(y_true, classes=labels)
        ypreds = label_binarize(y_pred, classes=labels)

        f1 = f1_score(y_true, y_pred, average='macro')
        auc = roc_auc_score(ytest, ypreds, average='macro', multi_class='ovr')
        matrix = confusion_matrix(y_true, y_pred)

        return accuracy, f1, auc, matrix, features, y_pred

def new_SSDA(args):#Select Source Domain Algorithm(SSDA)
    """
    Parameters:
        @args: arguments
    通过对抗学习来最大化分布差异性和最小化领域标签的交叉熵损失, 
    从而训练出具有领域差异性的特征，
    再有这些特征对目标域数据分类，
    得到的分类标签的比例即是源域数据的权重矩阵，
    输出经过权重矩阵的源域数据卖给下一阶段的训练做准备。
    
    书写代码的第一步: 将数据处理的过程中标签Y改为领域标签,
    书写代码的第二步：给模型添加梯度反转层，为分布最大化做准备,注意，是在将为过后的特征上添加梯度反转层
    书写代码的第三步：输出训练好的特征,使用test_muda进行分类,
    得到分类标签后,还要添加一个函数Label conversion algorithm(LCA)，这个函数是将分类标签转化成权重矩阵，
    得到新的源域数据后,则是使用MFA_LR模型来进行训练。
    """
    # --------------------------
    # Prepare data
    # --------------------------
    # Load SEED and SEED-IV data
    if args.dataset in ["seed", "seed-iv"]:
        '''
        print("DATA:", args.dataset, " SESSION:", args.session)
        # Load imagined speech data
        if args.dataset == "seed":
            X, Y, ture_Y = load_seed_for_domain(args.file_path, session=args.session, feature="de_LDS")
        else:
            # [1 session]
            if args.mixed_sessions == 'per_session':
                X, Y = load_seed_iv(args.file_path, session=args.session)
            # [3 sessions]
            elif args.mixed_sessions == 'mixed':
                X1, Y1 = load_seed_iv(args.file_path, session=1)
                X2, Y2 = load_seed_iv(args.file_path, session=2)
                X3, Y3 = load_seed_iv(args.file_path, session=3)

                X = {}
                Y = {}
                for key in X1.keys():
                    X1[key], _, _ = z_score(X1[key])
                    X2[key], _, _ = z_score(X2[key])
                    X3[key], _, _ = z_score(X3[key])

                    X[key] = np.concatenate((X1[key], X2[key], X3[key]), axis=0)
                    Y[key] = np.concatenate((Y1[key], Y2[key], Y3[key]), axis=0)
            else:
                print("Option [mixed_sessions] is not valid.")
                exit(-1)

        # select target subject
        trg_subj = args.target - 1
        # Target data
        Tx = np.array(X[trg_subj])
        Ty = np.array(Y[trg_subj])

        # subjects
        subject_ids = X.keys()
        num_domains = len(subject_ids)
        '''
        
        # [Option 1]: Evaluation over all target domain
        Vx = Tx
        Vy = Ty

        '''
        def z_score(X):
            mean = np.mean(X, axis=0)
            std = np.std(X, axis=0)
            z = (mean - X) / (std+0.000000001)
            return z, mean, std

        def normalize(X, mean, std):
            z = (mean - X) / (std+0.0000001)
            return z
        '''
        Tx, m, std = z_score(Tx)
        Vx = normalize(Vx, mean=m, std=std)

        # Log
        # print("Target subject:", trg_subj)
        # print("Tx:", Tx.shape, " Ty:", Ty.shape)
        # print("Vx:", Vx.shape, " Vy:", Vy.shape)
        # print("Num. domains:", num_domains)
        # print("Data were succesfully loaded")

        # 数据格式 data[ids]
        train_loader = UnalignedDataLoader_domain()
        train_loader.initialize(num_domains, X, ture_Y,Y, Tx, Ty, trg_subj, args.batch_size, args.batch_size, shuffle_testing=True, drop_last_testing=True)
        datasets = train_loader.load_data()
    
        test_loader = UnalignedDataLoaderTesting()
        test_loader.initialize(Vx, Vy, 200, shuffle_testing=False, drop_last_testing=False)
        dataset_test = test_loader.load_data()

    else:
        print("This dataset does not exist.")
        exit(-1)

    # 封装的CrossEntropyLoss，可直接用nn.CrossEntropyLoss(label_smoothing=0.1)代替
    criterion = LabelSmooth(num_class=args.num_class).to(args.device)
    '''
    class LabelSmooth(nn.Module):
        def __init__(self,
                    num_class: int,
                    alpha: Optional[float] = 0.1,
                    device: Optional[str] = "cuda"):
            super(LabelSmooth, self).__init__()
            self.num_class = num_class
            self.alpha = alpha
            self.logsoftmax = nn.LogSoftmax(dim=1)
            self.device = device

        def forward(self,
                    inputs: torch.Tensor,
                    targets: torch.Tensor) -> torch.Tensor:
            log_probs = self.logsoftmax(inputs)
            targets = torch.zeros(log_probs.size()).to(self.device).scatter_(1, targets.unsqueeze(1), 1)
            targets = (1 - self.alpha) * targets + self.alpha / self.num_class
            loss = (-targets * log_probs).sum(dim=1)
            return loss.mean()
    '''
   
    # --------------------------
    # Create Deep Neural Network
    # --------------------------
    # For synthetic dataset
    if args.dataset in ["seed", "seed-iv"]:
        # Define Neural Network
        # 2790 for SEED
        # 620 for SEED-IV
        input_size = 2790 if args.dataset == "seed" else 620   # windows_size=9
        hidden_size = 320

        model = network.DFN(input_size=input_size, hidden_size=hidden_size, bottleneck_dim=args.bottleneck_dim, class_num=args.num_class2, radius=args.radius).cuda()

        # Initialize the model
        netA = MLPBase(input_size=input_size, hidden_size = hidden_size).to(args.device)
        # netA.apply(init_weights)
        netB = feat_bottleneck(hidden_size=hidden_size, bottleneck_dim=args.bottleneck_dim).to(args.device)
        # netB.apply(init_weights)

        netC = feat_classifier(bottleneck_dim=args.bottleneck_dim, class_num=args.num_class).to(args.device)
        # netC.apply(init_weights)
        netD = feat_classifier(bottleneck_dim=args.bottleneck_dim, class_num=args.num_class2).to(args.device)#领域判别器
        # netD.apply(init_weights)

    else:
        print("A neural network for this dataset has not been selected yet.")
        exit(-1)

    param_group = []
    param_group_A = []
    param_group_B = []
    param_group_C = []
    param_group_D = []
    learning_rate = args.lr_a

    # 设置倍率
    for k, v in netA.named_parameters():
        param_group += [{'params': v,  "lr_mult": 1, 'decay_mult': 2}]
        param_group_A += [{'params': v,  "lr_mult": 1, 'decay_mult': 2}]
    for k, v in netB.named_parameters():
        param_group += [{'params': v, "lr_mult": 1, 'decay_mult': 2}]
        param_group_B += [{'params': v,  "lr_mult": 1, 'decay_mult': 2}]
    for k, v in netC.named_parameters():
        param_group += [{'params': v, "lr_mult": 1, 'decay_mult': 2}]
        param_group_C += [{'params': v,  "lr_mult": 1, 'decay_mult': 2}]
    for k, v in netD.named_parameters():
        param_group += [{'params': v, "lr_mult": 1, 'decay_mult': 2}]
        param_group_D += [{'params': v,  "lr_mult": 1, 'decay_mult': 2}]
        
    # optimizer = optim.SGD(param_group, momentum=0.9, weight_decay=5e-4, nesterov=True)
    # optimizer = torch.optim.SGD(param_group, lr=args.lr_a, momentum=0.9, weight_decay=0.0005)

    optimizer_A = torch.optim.SGD(param_group_A, lr=args.lr_a, momentum=0.9, weight_decay=0.0005)
    optimizer_B = torch.optim.SGD(param_group_B, lr=args.lr_a, momentum=0.9, weight_decay=0.0005)
    optimizer_C = torch.optim.SGD(param_group_C, lr=args.lr_a, momentum=0.9, weight_decay=0.0005)
    optimizer_D = torch.optim.SGD(param_group_D, lr=args.lr_a, momentum=0.9, weight_decay=0.0005)
    # Begin Training

    log_total_loss = []

    for i in range(args.max_iter1):
        for batch_idx, data in enumerate(datasets):
            # get the source batches

            x_src = list()
            y_src = list()
            ture_y_src = list()
            index = 0

            # 从字典里把第 domain_idx 个受试者的数据拿出来
            for domain_idx in range(num_domains - 1):
                # keys 可能是 'Sx1', 'Sx2', ... 'Sx14'
                tmp_x = data['Sx' + str(domain_idx + 1)].float().cuda()

                # 拿出该受试者的“任务标签”（比如：情绪分类 - 快乐/悲伤）
                tmp_y = data['Sy' + str(domain_idx + 1)].long().cuda()
                tmp_yy = np.squeeze(tmp_y)

                labels = torch.from_numpy(np.array([[index] * args.batch_size]).T).type(torch.FloatTensor).flatten().long().cuda()
                '''
                给同一个源域, 制造batch_size个同样的标签
                labels = torch.from_numpy(A).type(torch.FloatTensor).flatten().long().cuda()

                A = np.array(B).T  # T可以去掉, 因为已经展平
                B = [ [index] * args.batch_size ]

                index 相当于 ids 代表受试者， *batch_size 相当于复制

                @ 可用以下代码实现替代
                labels = torch.full((args.batch_size,), index, dtype=torch.long, device='cuda')
                
                shape: (batch_size, ), content: index

                '''

                x_src.append(tmp_x)
                y_src.append(labels)
                ture_y_src.append(tmp_yy)

                index += 1
           
            x_trg = data['Tx'].float().cuda()
           
            netA.train(True)
            netB.train(True)
            netC.train(True)
            netD.train(True)

            # obtain schedule for learning rate
            optimizer_A = lr_schedule.inv_lr_scheduler(optimizer_A, i, lr=args.lr_a)

            # 创建了，但是没有使用
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer_A, 'min',factor=0.35,verbose=1,min_lr=0.1,patience=5)
            optimizer_B = lr_schedule.inv_lr_scheduler(optimizer_B, i, lr=args.lr_a)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer_B, 'min',factor=0.35,verbose=1,min_lr=0.1,patience=5)
            optimizer_C = lr_schedule.inv_lr_scheduler(optimizer_C, i, lr=args.lr_a)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer_C, 'min',factor=0.35,verbose=1,min_lr=0.1,patience=5)
            optimizer_D = lr_schedule.inv_lr_scheduler(optimizer_D, i, lr=args.lr_a)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer_D, 'min',factor=0.35,verbose=1,min_lr=0.1,patience=5)


            # Get features target
            features_target = netB(netA(x_trg))
        
            pred_src_domain = []
            pred_src_class = []

            # coral_loss - 0
            mmd_b_loss = 0 
           
            for domain_idx in range(num_domains - 1):
                
                # 1. 基础特征提取
                features_source = netB(netA(x_src[domain_idx]))
                # 2. 域判别 
                outputs_source_domain = netD(features_source) 
                # 3. 情绪分类
                output_source_class = netC(features_source) 
                # 4. 对抗性特征生成（这个替代features_source经过了反转层）
                features_s_Adver = Adver_network.ReverseLayerF.apply(features_source, args.gamma) 

                pred_src_domain.append(outputs_source_domain)
                pred_src_class.append(output_source_class)

                # 5. MMD 距离计算
                mmd_b_loss += utils.marginal(features_s_Adver, features_target) # 对抗特征 与 目标域特征

            pred_source_domain = torch.cat(pred_src_domain, dim=0)
            pred_source_class = torch.cat(pred_src_class, dim=0)
            labels_source = torch.cat(y_src, dim=0)
            class_labells_source = torch.cat(ture_y_src,dim = 0)

            # [COARSE-grained training loss]

            domain_classifier_loss = criterion(pred_source_domain, labels_source.flatten())
            class_classifier_loss = criterion(pred_source_class, class_labells_source.flatten())
           
          
            MMD_loss = 0.5*mmd_b_loss
           
            total_loss = domain_classifier_loss + class_classifier_loss + MMD_loss 
            # 使得领域的可分性增强，分布拉大，还需要添加一个真实标签的模糊

            # Reset gradients
            # optimizer.zero_grad()
            optimizer_A.zero_grad()
            optimizer_B.zero_grad()
            optimizer_C.zero_grad()
            optimizer_D.zero_grad()

            # Compute gradients
            # [normal]
            total_loss.backward()

            # [Update weights]
            # classifier
            # optimizer.step()
            optimizer_A.step()
            optimizer_B.step()
            optimizer_C.step()
            optimizer_D.step()


        # set model to test
        netA.train(False)
        netB.train(False)
        netC.train(False)
        netD.train(False)

        # calculate accuracy performance
        best_acc, features, labels = test_muda(dataset_test, netA,netB,netD,args)
        # print("预测标签:",labels)
        count_num = zhanbi(labels,args)
        
        save_path = f'E:/Research/MFA_LR_tsne/count/{trg_subj}'
        os.makedirs(save_path, exist_ok=True)
        file_name = f'count_num_{trg_subj}_{i}.mat'
        file_path = os.path.join(save_path, file_name)
        # np.save(file_path, count_num)
        io.savemat(file_path,{"count_num":count_num})
       
        
        log_str = "iter: {:04f}, \t 总损失: {:.4f}".format(i, total_loss)
        args.log_file.write(log_str)
        args.log_file.flush()
        print(log_str)
        log_total_loss.append(total_loss.data)
        netD.to(args.device).train()
    return X, ture_Y, Y, model, log_total_loss, count_num, netD







def NEW_DGMA(X, Y, Domain_label, count_num, netF, args):
    """
    Parameters:
        @args: arguments
    """
    # lmmd_loss_instance = lmmd.LMMD_loss()  # 创建 LMMD_loss 类的实例
    # --------------------------
    # Prepare data
    # --------------------------
    # select target subject
    trg_subj = args.target - 1
    count_domain = 0
    for i in range(len(X)): 
        X[i] = count_num[i] * X[i] 
    # Target data
    Tx = np.array(X[trg_subj])
    Ty = np.array(Y[trg_subj])
    subject_ids = X.keys()
    num_domains = len(subject_ids)
    Vx = Tx
    Vy = Ty

    # Standardize target data
    Tx, m, std = z_score(Tx)
    Vx = normalize(Vx, mean=m, std=std)

    print("Target subject:", trg_subj)
    print("Tx:", Tx.shape, " Ty:", Ty.shape)
    print("Vx:", Vx.shape, " Vy:", Vy.shape)
    print("Num. domains:", num_domains)
    print("Data were succesfully loaded")

    train_loader = UnalignedDataLoader_domain()
    train_loader.initialize(num_domains, X, Y, Domain_label, Tx, Ty, trg_subj, args.batch_size, args.batch_size, shuffle_testing=True, drop_last_testing=True)
    datasets = train_loader.load_data()
    # Test dataset
    test_loader = UnalignedDataLoaderTesting()
    test_loader.initialize(Vx, Vy, 200, shuffle_testing=False, drop_last_testing=False)
    dataset_test = test_loader.load_data()

    
    criterion = LabelSmooth(num_class=args.num_class).to(args.device)
    # --------------------------
    # Create Deep Neural Network
    # --------------------------
    # For synthetic dataset
    if args.dataset in ["seed", "seed-iv"]:
        # Define Neural Network
        # 2790 for SEED
        # 620 for SEED-IV
        input_size = 2790 if args.dataset == "seed" else 620   # windows_size=9
        hidden_size = 320


        # Initialize the model
        netA = MLPBase(input_size=input_size, hidden_size = hidden_size).to(args.device)
        # netA.apply(init_weights)
        netB = feat_bottleneck(hidden_size=hidden_size, bottleneck_dim=args.bottleneck_dim).to(args.device)
        # netB.apply(init_weights)
        netC = feat_classifier(bottleneck_dim=args.bottleneck_dim, class_num=args.num_class).to(args.device)#分类器
        # netC.apply(init_weights)
        netD = feat_classifier(bottleneck_dim=args.bottleneck_dim, class_num=args.num_class2).to(args.device)#领域判别器，目标是获取一个性能强大的领域分类器
        # netD.apply(init_weights)
    else:
        print("A neural network for this dataset has not been selected yet.")
        exit(-1)


    # param_group = []
    # learning_rate = args.lr_a
    # for k, v in netA.named_parameters():
    #     param_group += [{'params': v,  "lr_mult": 1, 'decay_mult': 2}]
    # for k, v in netB.named_parameters():
    #     param_group += [{'params': v, "lr_mult": 1, 'decay_mult': 2}]
    # for k, v in netC.named_parameters():
    #     param_group += [{'params': v, "lr_mult": 1, 'decay_mult': 2}]
    # for k, v in netD.named_parameters():
    #     param_group += [{'params': v, "lr_mult": 1, 'decay_mult': 2}]
    # # optimizer = optim.SGD(param_group, momentum=0.9, weight_decay=5e-4, nesterov=True)
    # optimizer = torch.optim.SGD(param_group, lr=args.lr_a, momentum=0.9, weight_decay=0.0005)
    param_group = []
    param_group_A = []
    param_group_B = []
    param_group_C = []
    param_group_D = []
    learning_rate = args.lr_a
    for k, v in netA.named_parameters():
        param_group += [{'params': v,  "lr_mult": 1, 'decay_mult': 2}]
        param_group_A += [{'params': v,  "lr_mult": 1, 'decay_mult': 2}]
    for k, v in netB.named_parameters():
        param_group += [{'params': v, "lr_mult": 1, 'decay_mult': 2}]
        param_group_B += [{'params': v,  "lr_mult": 1, 'decay_mult': 2}]
    for k, v in netC.named_parameters():
        param_group += [{'params': v, "lr_mult": 1, 'decay_mult': 2}]
        param_group_C += [{'params': v,  "lr_mult": 1, 'decay_mult': 2}]
    for k, v in netD.named_parameters():
        param_group += [{'params': v, "lr_mult": 1, 'decay_mult': 2}]
        param_group_D += [{'params': v,  "lr_mult": 1, 'decay_mult': 2}]
    # optimizer = optim.SGD(param_group, momentum=0.9, weight_decay=5e-4, nesterov=True)
    # optimizer = torch.optim.SGD(param_group, lr=args.lr_a, momentum=0.9, weight_decay=0.0005)
    optimizer_A = torch.optim.SGD(param_group_A, lr=args.lr_a, momentum=0.9, weight_decay=0.0005)
    optimizer_B = torch.optim.SGD(param_group_B, lr=args.lr_a, momentum=0.9, weight_decay=0.0005)
    optimizer_C = torch.optim.SGD(param_group_C, lr=args.lr_a, momentum=0.9, weight_decay=0.0005)
    optimizer_D = torch.optim.SGD(param_group_D, lr=args.lr_a, momentum=0.9, weight_decay=0.0005)

 
    log_total_loss = []
    final_acc = 0
    for i in range(args.max_iter2):

        for batch_idx, data in enumerate(datasets):
            # get the source batches
            x_src = list()
            y_src = list()
            Dy_src = list()
            # new_shape = (args.batch_size, 62, 9 * 5)
            index = 0
            #列表存储每个源域的批次数据
            for domain_idx in range(num_domains - 1):

                tmp_x = data['Sx' + str(domain_idx + 1)].float().cuda()
                tmp_y = data['Sy' + str(domain_idx + 1)].long().cuda()
                domain_labels = torch.from_numpy(np.array([[index] * args.batch_size]).T).type(torch.FloatTensor).flatten().long().cuda()
                x_src.append(tmp_x)
                y_src.append(tmp_y)
                Dy_src.append(domain_labels)
                index += 1
            # get the target batch 把验证集拿出来 ,在这里调用augment函数来使得src和trg变成切空间特征    
            # 注意，下一步是运行到sugment处，然后查看且空间的维度，来改变神经网络的降维数
            # 主要是消极和中性的类别无法区分，那么就需要采用一些特殊的手段：
            # 比如在第一阶段的训练中将happy分类拿走，包括目标域中被分为happy的数据，然后对其他数据再进行重新训练测试
            # 问题在于，如何确定所有类别中：哪两种类别易于混淆呢？怎么获取最差的两类？
            # 问题在于：如何在预训练后将混淆的两类区分开 第一种做法是：CSP来扩大两者的差距？==》可用cspNet
            x_trg = data['Tx'].float().cuda()
            # x_trgg = x_trg.view(*new_shape)
            # x_trg = augment(x_trgg).cuda()
            # Enable model to train
            netA.train(True)
            netB.train(True)
            netC.train(True)
            netD.train(True)
            netF.train(True)

            # obtain schedule for learning rate
            # optimizer = lr_schedule.inv_lr_scheduler(optimizer, i, lr=args.lr_a)
            # scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min',factor=0.35,verbose=1,min_lr=0.1,patience=5)
            # optimizer = lr_schedule.inv_lr_scheduler(optimizer, i, lr=args.lr_a)
            # scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min',factor=0.35,verbose=1,min_lr=0.1,patience=5)
            optimizer_A = lr_schedule.inv_lr_scheduler(optimizer_A, i, lr=args.lr_a)
            optimizer_B = lr_schedule.inv_lr_scheduler(optimizer_B, i, lr=args.lr_a)
            optimizer_C = lr_schedule.inv_lr_scheduler(optimizer_C, i, lr=args.lr_a)
            optimizer_D = lr_schedule.inv_lr_scheduler(optimizer_D, i, lr=args.lr_a)            
            # Get features target
            # features_target, outputs_target = model(x_trg)
            features_target = netB(netA(x_trg))
            outputs_target = netC(features_target)
            # 目标域预测标签
            pseu_labels_target = torch.argmax(outputs_target, dim=1)


            pred_src_domain_D = []
            pred_src_domain_F = []
            pred_src_class = []
            pred_src = []
            coral_loss = 0
            mmd_b_loss = 0 
            mmd_t_loss = 0
            loss_lmmd_2 = 0
            for domain_idx in range(num_domains  - 1):
    
                features_source = netB(netA(x_src[domain_idx]))
                features_s_Adver = Adver_network.ReverseLayerF.apply(features_source, args.gamma)#用这个替代features_source经过了反转层
                outputs_source_domain_D = netD(features_s_Adver)
                outputs_source_domain_F = netF(features_source)
                output_source_class = netC(features_source)
                pred_src_domain_D.append(outputs_source_domain_D)
                pred_src_domain_F.append(outputs_source_domain_F)
                pred_src_class.append(output_source_class)
                # coral_loss = utils.CORAL_loss(features_source, features_target)
                mmd_b_loss += utils.marginal(features_source,features_target)
                mmd_t_loss += utils.conditional(
                    features_source,
                    features_target,
                    y_src[domain_idx].reshape((args.batch_size, 1)),
                    torch.nn.functional.softmax(outputs_target,dim = 1),
                    2.0,
                    5,
                    None)
            # 将每个源域的标签拼接起来
            pred_source_domain_D = torch.cat(pred_src_domain_D, dim=0)
            pred_source_domain_F = torch.cat(pred_src_domain_F, dim=0)
            pred_source_class = torch.cat(pred_src_class, dim=0)
            labels_source = torch.cat(y_src, dim=0)
            Domain_labels_source = torch.cat(Dy_src, dim=0)
            # 交叉熵损失
            # classifier_loss = nn.CrossEntropyLoss()(pred_source, labels_source)
            classifier_loss = criterion(pred_source_class, labels_source.flatten())
            Adver_domain_labels_loss = criterion(pred_source_domain_D, Domain_labels_source.flatten())
            same_domain_loss = discrepancy(pred_source_domain_D,pred_source_domain_F)

            
            MMD_loss = 0.5*mmd_b_loss + 0.5*mmd_t_loss
            # MMD_loss = loss_lmmd_2
            total_loss = classifier_loss + Adver_domain_labels_loss + MMD_loss + same_domain_loss #一个交叉熵加上CMD、SM的领域自适应损失，再加上一个目标域的损失

            # 重置梯度
            # optimizer.zero_grad()
            # total_loss.backward()
            # optimizer.step()
            # optimizer.zero_grad()
            optimizer_A.zero_grad()
            optimizer_B.zero_grad()
            optimizer_C.zero_grad()
            optimizer_D.zero_grad()

            # Compute gradients
            # [normal]
            total_loss.backward()

            # [Update weights]
            # classifier
            # optimizer.step()
            optimizer_A.step()
            optimizer_B.step()
            optimizer_C.step()
            optimizer_D.step()
        # 模型转变test
        netA.train(False)
        netB.train(False)
        netC.train(False)
        netD.train(False)

        # 计算准确率及其他指标
        acc, best_f1, best_auc, best_mat, features, labels = test_muda(dataset_test, netA,netB,netC,args)
        log_str = "iter: {:05d}, \t accuracy: {:.4f} \t f1: {:.4f} \t auc: {:.4f}".format(i, acc, best_f1, best_auc)
       
        args.log_file.write(log_str)
        args.log_file.flush()
        print(log_str)
        log_total_loss.append(total_loss.data)

    return X, Y, acc, best_f1, best_auc, best_mat,  log_total_loss