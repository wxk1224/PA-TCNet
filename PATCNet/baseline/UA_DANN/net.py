import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class GRL(torch.autograd.Function):
    """
    梯度反转层 (Gradient Reversal Layer)
    在正向传播时充当恒等变换，在反向传播时将梯度乘以负常数 -alpha。
    """
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        output = grad_output.neg() * ctx.alpha
        return output, None

class MCDropout(nn.Dropout):
    """
    蒙特卡洛 Dropout (MC Dropout)
    强制在训练和评估 (eval) 模式下均保持 Dropout 开启，用于不确定性采样。
    """
    def forward(self, input):
        return F.dropout(input, self.p, True, self.inplace)

class FeatureExtractor(nn.Module):
    """
    特征提取器 G_f: 提取域不变深度特征 f_i
    """
    def __init__(self, input_dim, hidden_dim, feature_dim, dropout_p=0.2):
        super(FeatureExtractor, self).__init__()
        self.net = nn.Sequential(
            nn.BatchNorm1d(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            MCDropout(p=dropout_p),
            nn.Linear(hidden_dim, feature_dim),
            nn.ReLU(),
            MCDropout(p=dropout_p)
        )

    def forward(self, x):
        return self.net(x)

class BayesianLinear(nn.Module):
    """
    贝叶斯线性层，使用变分推断近似参数后验分布。
    假设先验 p(w) 为标准正态分布，后验 q(w) 为高斯分布。
    """
    def __init__(self, in_features, out_features):
        super(BayesianLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        
        # 权重后验 q(W) 的均值和对数方差相关参数 (rho)
        self.weight_mu = nn.Parameter(torch.Tensor(out_features, in_features).uniform_(-0.2, 0.2))
        self.weight_rho = nn.Parameter(torch.Tensor(out_features, in_features).uniform_(-5, -4))
        
        # 偏置后验 q(b) 的均值和对数方差相关参数 (rho)
        self.bias_mu = nn.Parameter(torch.Tensor(out_features).uniform_(-0.2, 0.2))
        self.bias_rho = nn.Parameter(torch.Tensor(out_features).uniform_(-5, -4))
        
    def forward(self, x, sample=True):
        # 计算标准差 sigma = log(1 + exp(rho))
        weight_sigma = torch.log1p(torch.exp(self.weight_rho))
        bias_sigma = torch.log1p(torch.exp(self.bias_rho))
        
        if self.training or sample:
            # 重参数化技巧: W = mu + sigma * epsilon
            weight_epsilon = torch.randn_like(weight_sigma)
            bias_epsilon = torch.randn_like(bias_sigma)
            
            weight = self.weight_mu + weight_sigma * weight_epsilon
            bias = self.bias_mu + bias_sigma * bias_epsilon
        else:
            weight = self.weight_mu
            bias = self.bias_mu
            
        # 计算当前批次的先验 KL 散度 KL(q(w)||p(w))，在损失函数阶段调用
        self.kl_loss = self._compute_kl(self.weight_mu, weight_sigma) + \
                       self._compute_kl(self.bias_mu, bias_sigma)
                       
        return F.linear(x, weight, bias)
        
    def _compute_kl(self, mu, sigma):
        # 计算高斯后验与标准正态先验之间的 KL 散度
        return 0.5 * torch.sum(mu**2 + sigma**2 - torch.log(sigma**2) - 1)

class LabelClassifier(nn.Module):
    """
    标签分类器 G_y: 包含 BNN 的分类模块，输出概率分布
    """
    def __init__(self, feature_dim, num_classes):
        super(LabelClassifier, self).__init__()
        self.bayesian_linear = BayesianLinear(feature_dim, num_classes)
        self.activation = nn.Tanh()
        self.bn = nn.BatchNorm1d(num_classes)
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x, sample=True):
        x = self.bayesian_linear(x, sample=sample)
        x = self.activation(x)
        x = self.bn(x)
        p = self.softmax(x)
        return p

class DomainDiscriminator(nn.Module):
    """
    基础域判别器结构 (2层带 ReLU 的映射)
    """
    def __init__(self, input_dim, hidden_dim):
        super(DomainDiscriminator, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2) # 输出源域(0)和目标域(1)的预测概率
        )

    def forward(self, x):
        return self.net(x)

class UADAAN(nn.Module):
    """
    UA-DAAN 完整网络结构
    """
    def __init__(self, input_dim, num_classes, feature_dim=256, domain_hidden_dim=128, dropout_p=0.5):
        super(UADAAN, self).__init__()
        self.num_classes = num_classes
        
        # 1. 特征提取器 G_f
        self.feature_extractor = FeatureExtractor(
            input_dim=input_dim, 
            hidden_dim=512, 
            feature_dim=feature_dim, 
            dropout_p=dropout_p
        )
        
        # 2. 标签分类器 G_y (BNN)
        self.label_classifier = LabelClassifier(
            feature_dim=feature_dim, 
            num_classes=num_classes
        )
        
        # 3. 全局域判别器 G_d
        self.global_domain_discriminator = DomainDiscriminator(
            input_dim=feature_dim, 
            hidden_dim=domain_hidden_dim
        )
        
        # 4. 局部域判别器 G_d^c (每个类别一个独立的判别器支路)
        self.local_domain_discriminators = nn.ModuleList([
            DomainDiscriminator(input_dim=feature_dim, hidden_dim=domain_hidden_dim)
            for _ in range(num_classes)
        ])

    def forward(self, x, alpha, sample=True):
        # 提取域不变特征 f_i
        f_i = self.feature_extractor(x)
        
        # 标签分类与概率预测 (若为测试阶段需执行 T 次以计算不确定性)
        p_i = self.label_classifier(f_i, sample=sample)
        
        # 梯度反转
        f_i_reverse = GRL.apply(f_i, alpha)
        
        # 全局域预测
        p_id = self.global_domain_discriminator(f_i_reverse)
        
        # 局部域预测
        p_id_c = []
        for c in range(self.num_classes):
            # 将类别概率乘入反转特征中: p_i^c * f_i
            f_i_c = p_i[:, c].unsqueeze(1) * f_i_reverse
            p_id_c.append(self.local_domain_discriminators[c](f_i_c))
            
        # p_id_c: list of size C, each element is (batch_size, 2)
        return p_i, p_id, p_id_c, f_i

    def get_kl_loss(self):
        """获取分类器中贝叶斯层的 KL 散度"""
        return self.label_classifier.bayesian_linear.kl_loss
