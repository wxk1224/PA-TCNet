class EMA:
    def __init__(self, model, decay, device):
        self.model = model
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        self.device = device

    def register(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone().to(self.device)

    def update(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                assert name in self.shadow
                # if name == 'classifier.dense.bias' or name == 'classifier.dense.weight'
                new_average = ((1.0 - self.decay) * param.data +
                               self.decay * self.shadow[name])
                self.shadow[name] = new_average.clone().to(self.device)

    def apply_shadow(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                assert name in self.shadow
                self.backup[name] = param.data
                param.data = self.shadow[name].to(self.device)

    def restore(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                assert name in self.backup
                param.data = self.backup[name]
        self.backup = {}
