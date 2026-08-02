# -*- coding: utf-8 -*-
"""
Created on Mon Sep 2, 18:17:29 2019

@author: JIAN
"""
import torch
import numpy as np
import torch.optim as optim
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from scipy.integrate import simps
from mne.time_frequency import psd_array_multitaper
import matplotlib.gridspec as gridspec
# from CompactCNN import CompactCNN
from EEGConformerG4 import Conformer
from bciciv2a.LoaderBCICIV2a import BCICIV2Amatdataloader2D
from bciciv2a.general_processor_BCICIV_mat_TE import Utils as UtilsmatTE

plt.rcParams.update({'font.size': 12})

torch.cuda.empty_cache()
torch.manual_seed(0)


class FeatureVis:
    def __init__(self, model):
        self.model = model
        self.model.eval()

    def generate_heatmap(self, allsignals, sampleidx, subid, samplelabel, multichannelsignal, likelihood):
        """
        input:
            allsignals: all the signals in the batch 每个batch中的所有信号
            sampleidx: the index of the sample 样本索引
            subid: the ID of the subject 被试编号
            samplelabel: the ground truth label of the sample 样本的标签
            multichannelsignal: the signals from all channels for the sample 样本全部通道的信号
            likelihood: the likelihood of the sample to be classified into alert and drowsy state
            样本被分为警觉和嗜睡状态的可能性，原文中的任务为识别司机驾驶是否为 清醒 还是 昏昏欲睡
            那么我们自己的任务为4分类 左 右 脚 舌
        """
        # 相关性谁大选谁（对于二分类来说）
        # if likelihood[0] > likelihood[1]:
        #     state = 0
        # else:
        #     state = 1
        # 得到最大的类别的位置，后边能用到
        likelihoodlist = likelihood.tolist()
        state = likelihoodlist.index(max(likelihoodlist))

        if samplelabel == 0:
            labelstr = 'Left'
        elif samplelabel == 1:
            labelstr = 'Right'
        elif samplelabel == 2:
            labelstr = 'Foot'
        else:
            labelstr = 'Tongue'

        # 画布宽度为14英寸 高度为6英寸
        fig = plt.figure(figsize=(28, 12))
        # 顶部中央放置一个标签
        fig.suptitle('Subject:' + str(int(subid)) + '   ' + 'Label:' + labelstr
                     + '   $P_{Left}=$' + str(round(likelihood[0], 2))
                     + '   $P_{Right}=$' + str(round(likelihood[1], 2))
                     + '   $P_{Foot}=$' + str(round(likelihood[2], 2))
                     + '   $P_{Tongue}=$' + str(round(likelihood[3], 2))
                     )  # , fontsize=12)

        # devide the figure layout
        # 创建一个grid网格图形，2列3行，可以存放多个子图
        gridlayout = gridspec.GridSpec(ncols=2, nrows=3, figure=fig, wspace=0.2, hspace=0.5)
        # 在网格中创建一个子图，占据前两行，第一列的位置
        axis0 = fig.add_subplot(gridlayout[0:2, 0])
        # 占据第三行
        axis1 = fig.add_subplot(gridlayout[2, 0])
        # 占据前三行，第二列
        axis2 = fig.add_subplot(gridlayout[0:3, 1])

        # do some preparations 准备一下
        # 获得某个样本的信号
        rawsignal = allsignals[sampleidx].cpu().detach().numpy().squeeze()
        # 通道数
        channelnum = multichannelsignal.shape[0]
        # 样本长度
        samplelength = multichannelsignal.shape[1]
        # 信号中的最大值
        maxvalue = np.max(np.abs(rawsignal))
        # 卷积核长度
        convkernelLength = self.model.kernelLength

        # calculate the heatmap for the sample 为样本计算热力图
        # 通过model也就是自定义的网路，以此运行里面的结构来计算 conv batch 最后激活函数
        # 计算了所有的信号
        source = self.model.conv(allsignals)
        source = self.model.batch(source)
        source = torch.nn.ELU()(source)

        # 得到运行结束后的激活结果 取出其中特定的一个信号
        activations = source[sampleidx].cpu().detach().numpy().squeeze()
        # 得到最大的类别(也就是训练出来的类别)的权重
        weights = self.model.fc.weight[state].cpu().detach().numpy().squeeze()
        # 得到cam Class Activation Mapping 计算激活后的结果与权重的乘积
        cam = np.matmul(weights, activations)
        # 得到长度为samplelength的零元素数组 热力图
        heatmap = np.zeros(samplelength)
        # 计算卷积长度一半
        halfkerlength = int(convkernelLength / 2)
        # 首先这个CAM的内容（权重*运行结果）放入到热力图当中 [32:(1000 - 32 + 1)] 这个长度应该是网络训练后自动计算好的
        heatmap[halfkerlength:(samplelength - halfkerlength + 1)] = cam

        # 将热力图前边和后边空缺部分填充：空缺为头或尾的平均值
        for i in range(halfkerlength - 1):
            heatmap[i] = heatmap[halfkerlength] * i / (halfkerlength - 1)
        for i in range((samplelength - halfkerlength), samplelength):
            heatmap[i] = heatmap[halfkerlength] * (samplelength - halfkerlength + 1 - i) / halfkerlength

        # 将热力图标准化
        heatmap = (heatmap - np.mean(heatmap)) / np.sqrt(np.sum(heatmap ** 2) / samplelength)

        # calculate the band power components
        # 计算多窗功率谱密度，psd，返回存储的频率值 freqs， 输入时域信号，自适应选择带宽
        psd, freqs = psd_array_multitaper(rawsignal, 250, adaptive=True, normalization='full', verbose=0)
        freq_res = freqs[1] - freqs[0]  # 计算出频率间隔，这里应该都是相同的
        bandpowers = np.zeros(4)

        # 产生一个bool数组，每个元素对应频率是否在范围[1, 4]内，可以用作筛选Alpha波段
        idx_band = np.logical_and(freqs >= 1, freqs <= 4)
        # 计算特定频率范围内的频带功率，并将结果存储在bandpowers当中
        bandpowers[0] = simps(psd[idx_band], dx=freq_res)
        idx_band = np.logical_and(freqs >= 4, freqs <= 8)
        bandpowers[1] = simps(psd[idx_band], dx=freq_res)
        idx_band = np.logical_and(freqs >= 8, freqs <= 12)
        bandpowers[2] = simps(psd[idx_band], dx=freq_res)
        idx_band = np.logical_and(freqs >= 12, freqs <= 30)
        bandpowers[3] = simps(psd[idx_band], dx=freq_res)

        # 计算总能量 dx为积分的步长，freq_res是频率分辨率，及频率轴上相邻频率值的间隔
        totalpower = simps(psd, dx=freq_res)
        if totalpower < 0.00000001:
            bandpowers = np.zeros(4)
        else:
            bandpowers /= totalpower

        barx = np.arange(1, 5)  # 【1，2，3，4】
        # 绘制一个条形图，x轴由barx决定，高度y由bandpowers数组中的功率谱值决定，这代表频带功率在不同频带上的分布
        axis1.bar(barx, bandpowers)
        # 设置xy轴的范围
        axis1.set_xlim([0, 5])
        axis1.set_ylim([0, 0.8])
        # 标签
        axis1.set_ylabel("Relative power")
        # 设置刻度
        axis1.set_xticks([1, 2, 3, 4])
        axis1.set_xticklabels(['Delta', 'Theta', 'Alpha', 'Beta'])

        # draw the heatmap
        # 绘制样本长度
        xx = np.arange(1, (samplelength + 1))
        axis0.set_xticks([])
        axis0.set_ylim([-maxvalue - 10, maxvalue + 10])
        axis0.set_xlim([0, (samplelength + 1)])
        axis0.set_ylabel("mV")
        # 将信号索引与信号拼接 并且让索引与信号对应
        points = np.array([xx, rawsignal]).T.reshape(-1, 1, 2)
        # 将相邻的数据点结合成线段（用于表示线段？），存储在segments数组中
        segments = np.concatenate([points[:-1], points[1:]], axis=1)
        # 将数据归一化到
        norm = plt.Normalize(vmin=-1, vmax=1)
        # 创建了一组线段的集合 segments表示需要连接的线段，每个数据点由两个值，表示x和y坐标
        # camp 表示颜色映射方案
        lc = LineCollection(segments, cmap='viridis', norm=norm)
        # 将标准化好后的heatmap放入集合中
        lc.set_array(heatmap)
        lc.set_linewidth(2)
        # 将多条线段放入坐标轴中
        axis0.add_collection(lc)
        # 为图像加入颜色条 lc表示多条线段的集合，ax表示坐标轴位置，指定颜色条在水平方向显示
        fig.colorbar(lc, ax=axis0, orientation="horizontal", ticks=[-1, -0.5, 0, 0.5, 1])

        # draw all the signals
        # 计算多通道信号的第98%分位数
        thespan = np.percentile(multichannelsignal, 98)

        # 为多通道信号创建刻度位置 间隔为thespan
        yttics = np.zeros(channelnum)
        for i in range(channelnum):
            yttics[i] = i * thespan

        # 在位置三设置xy轴
        axis2.set_ylim([-thespan, thespan * channelnum])
        axis2.set_xlim([0, samplelength + 1])

        # 脑电位置 需要自定义（BCICIV2a）
        labels = ['Fp1', 'Fp2', 'F7', 'F3', 'Fz', 'F4', 'F8', 'FT7', 'FC3', 'FCZ', 'FC4', 'FT8', 'T3', 'C3', 'Cz', 'C4',
                  'T4', 'TP7', 'CP3', 'CPz', 'CP4', 'TP8', 'T5', 'P3', 'PZ', 'P4', 'T6', 'O1', 'Oz', 'O2']

        # 设置会话操作的焦点
        plt.sca(axis2)
        plt.yticks(yttics, labels)

        # 创建热力图1
        heatmap1 = np.zeros((channelnum, samplelength)) - 1
        # 复制热力图到热力图1倒数第二行
        heatmap1[-2, :] = heatmap
        # 由创建了一个xx，也就是样本序列
        xx = np.arange(1, samplelength + 1)
        # 对每个通道数据操作
        for i in range(0, channelnum):
            # 增加偏移量避免不同通道的数据重叠
            y = multichannelsignal[i, :] + thespan * i
            # 绘制导数图？
            dydx = heatmap1[i, :]
            # 将序列与单个通道匹配
            points = np.array([xx, y]).T.reshape(-1, 1, 2)
            # segments 是存储线段的数据，以便在绘图中显示连接的线段，一个是除了最后的数据点，还有一个是除了第一个数据点，组合创建了相连的数据点
            segments = np.concatenate([points[:-1], points[1:]], axis=1)

            norm = plt.Normalize(-1, 1)
            lc = LineCollection(segments, cmap='viridis', norm=norm)
            # dydx 表示要更新线段集合 lc 的颜色映射数据，通常这个数组将用于决定线段的颜色
            lc.set_array(dydx)
            lc.set_linewidth(2)
            axis2.add_collection(lc)


def run():
    # 文件地址
    # filename = r'dataset.mat'

    # tmp = sio.loadmat(filename)
    # xdata = np.array(tmp['EEGsample'])  # 得到原数据
    # label = np.array(tmp['substate'])  # 得到标签
    # subIdx = np.array(tmp['subindex'])  # 得到哪个人id
    # label.astype(int)
    # subIdx.astype(int)
    # 这里看出sample就是每次运行的结果，反映到BCICIV数据集即每4s为一个sample
    # samplenum = label.shape[0]

    # xdata 原始数据 包含所有人的
    # label 每个人的标签

    channelnum = 22
    classes = 4
    subjnum = 9
    samplelength = 1000

    lr = 5e-5  # for smalle net
    sf = 250
    batch_size = 64
    n_epoch = 100

    # ydata = np.zeros(samplenum, dtype=np.longlong)

    # for i in range(samplenum):
    #     ydata[i] = label[i]
    # ydata 标签数据

    selectedchan = [22]  # 选择的通道
    # rawx = xdata
    # rawx 是 xdata 的副本，也就是没有处理过的x

    # xdata = xdata[:, selectedchan, :]  # 全选即可
    # 得到了xdata现在都是自己需要的通道了 其实和 rawx 和 xdata 一模一样
    # channelnum = len(selectedchan)

    #  you can set the subject id here
    for i in range(2, 3):
        # 选择哪个被试作为测试集
        # trainindx = np.where(subIdx != i)[0]
        # xtrain = xdata[trainindx]
        # x_train = xtrain.reshape(xtrain.shape[0], 1, channelnum, samplelength * sf)
        # y_train = ydata[trainindx]
        # 从xdata中取出了当作被试的训练数据x_train
        # x_train为训练数据
        #
        # testindx = np.where(subIdx == i)[0]
        #
        # xtest = xdata[testindx]
        # rawxdata = rawx[testindx]
        # x_test = xtest.reshape(xtest.shape[0], 1, channelnum, samplelength * sf)
        # y_test = ydata[testindx]

        # 这个可以从自己的数据提取
        # train = TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train))
        # train_loader = DataLoader(train, batch_size=batch_size, shuffle=True)
        # 自己的数据集提取方法
        source_path = "..\\..\\OwnDataset\\BCICIV2a\\mat\\TE\\oriprocessed\\blackman\\"
        x_train, y_train, xtest, ytest = UtilsmatTE.loadLOSO(subjects=[2],
                                                             base_path=source_path,
                                                             aug=0)
        y_test = ytest
        rawxdata = xtest
        train_loader, valid_loader, test_loader = BCICIV2Amatdataloader2D(path=source_path,
                                                                          batch_size=32,
                                                                          random_state=21,
                                                                          asubject=2,
                                                                          aug=0,
                                                                          addBase=False,
                                                                          newaxis=True,
                                                                          squeeze=False,
                                                                          mix=1)
        # 自己的Net
        my_net = Conformer().double().cuda()
        #
        optimizer = optim.Adam(my_net.parameters(), lr=lr)
        loss_class = torch.nn.CrossEntropyLoss().cuda()

        for p in my_net.parameters():
            p.requires_grad = True

        for epoch in range(n_epoch):
            for j, data in enumerate(train_loader, 0):
                inputs, labels = data
                input_data = inputs.cuda()
                class_label = labels.cuda().long()
                my_net.zero_grad()
                my_net.train()
                class_output = my_net(input_data)
                err_s_label = loss_class(class_output, class_label)
                err = err_s_label
                err.backward()
                optimizer.step()
            print("step: " + str(epoch))

        my_net.train(False)
        with torch.no_grad():
            x_test = torch.DoubleTensor(xtest).cuda()
            answer = my_net(x_test)
            probs = np.exp(answer.cpu().numpy())
            sampleVis = FeatureVis(my_net)

            #  you can set the sample index here
            sampleidx = 1
            sampleVis.generate_heatmap(allsignals=x_test,
                                       sampleidx=sampleidx,
                                       subid=i,
                                       samplelabel=y_test[sampleidx],
                                       multichannelsignal=rawxdata[sampleidx],
                                       likelihood=probs[sampleidx])


if __name__ == '__main__':
    run()
