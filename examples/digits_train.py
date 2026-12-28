#!/usr/bin/env python3
"""Trains the small network of examples/digits.cu, and writes digits_weights.h. Only needed if you want to change the network.

    pip install torch numpy
    python3 digits_train.py folder      the folder for the MNIST digits. they are downloaded if they are not there

It takes about a minute on a GPU, and longer on a CPU.
"""
import gzip, os, sys, time, urllib.request
import numpy as np, torch
from torch import nn
from torch.nn import functional as F

folder = sys.argv[1] if len(sys.argv) > 1 else 'mnist'
here = os.path.dirname(os.path.abspath(__file__))
os.makedirs(folder, exist_ok=True)
torch.manual_seed(1)
torch.set_default_device('cuda' if torch.cuda.is_available() else 'cpu')

def load(name, header):
    path = os.path.join(folder, name)
    if not os.path.exists(path):
        print('downloading', name)
        data = urllib.request.urlopen(f'https://ossci-datasets.s3.amazonaws.com/mnist/{name}.gz').read()
        open(path, 'wb').write(gzip.decompress(data))
    return torch.from_numpy(np.fromfile(path, np.uint8)[header:].copy()).to(torch.get_default_device())

x, y = load('train-images-idx3-ubyte', 16).view(-1, 1, 28, 28).float() / 255, load('train-labels-idx1-ubyte', 8).long()
testX, testY = load('t10k-images-idx3-ubyte', 16).view(-1, 1, 28, 28).float() / 255, load('t10k-labels-idx1-ubyte', 8).long()

# the last 5000 training digits choose nothing here, but show if it learns or only remembers. the test digits are used once, at the end
x, checkX, y, checkY = x[:-5000], x[-5000:], y[:-5000], y[-5000:]

class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Conv2d(1, 8, 5, padding=2)
        self.second = nn.Conv2d(8, 16, 5, padding=2)
        self.answer = nn.Linear(16 * 7 * 7, 10)
    def forward(self, x):
        x = F.max_pool2d(F.relu(self.first(x)), 2)
        x = F.max_pool2d(F.relu(self.second(x)), 2)
        return self.answer(F.dropout(x.flatten(1), 0.3, self.training))

def change(x):
    """a mouse does not draw like a pen: turn, lean, resize, and make lines thicker or thinner"""
    n = len(x)
    r = lambda a: (torch.rand(n) * 2 - 1) * a
    angle, lean, sx, sy = r(0.25), r(0.25), 1 + r(0.15), 1 + r(0.15)
    c, s = torch.cos(angle), torch.sin(angle)
    move = torch.stack([torch.stack([c * sx, -s * sy + lean, r(0.1)], 1), torch.stack([s * sx, c * sy, r(0.1)], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(move, x.shape, align_corners=False), align_corners=False)
    kind = torch.rand(n)
    thick, thin = F.max_pool2d(x, 3, 1, 1), -F.max_pool2d(-x, 3, 1, 1)
    much = (torch.rand(n) * 0.8).view(-1, 1, 1, 1)
    x = torch.where((kind < 0.35).view(-1, 1, 1, 1), x + much * (thick - x), x)
    return torch.where((kind > 0.85).view(-1, 1, 1, 1), x + 0.5 * much * (thin - x), x)

def right(net, x, y):
    net.eval()
    with torch.no_grad(): found = sum((net(a).argmax(1) == b).sum().item() for a, b in zip(x.split(1000), y.split(1000)))
    net.train()
    return found / len(y)

net = Network()
epochs, size = 12, 128
steps = epochs * (len(x) // size)
optimizer = torch.optim.AdamW(net.parameters(), 4e-3, weight_decay=1e-2)
plan = torch.optim.lr_scheduler.OneCycleLR(optimizer, 4e-3, steps)
start = time.time()
for epoch in range(epochs):
    order = torch.randperm(len(x))
    for k in range(len(x) // size):
        pick = order[k * size:(k + 1) * size]
        loss = F.cross_entropy(net(change(x[pick])), y[pick])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        plan.step()
    if epoch % 4 == 3: print(f'round {epoch + 1}: {100 * right(net, checkX, checkY):.2f} % of digits it has not seen, {time.time() - start:.0f} s', flush=True)

# written with 5 digits, and tested like that
with torch.no_grad():
    for p in net.parameters(): p.copy_(torch.tensor([float(f'{v:.5g}') for v in p.flatten().tolist()]).view(p.shape))
result = right(net, testX, testY)
print(f'test: {100 * result:.2f} %')

with open(os.path.join(here, 'digits_weights.h'), 'w') as f:
    f.write(f'''// made by digits_train.py: the numbers that the network of digits.cu learned from 55 000 digits of MNIST.
// PyTorch recognizes {100 * result:.2f} % of the 10 000 test digits with them
#pragma once
''')
    # x is the fastest direction, in PyTorch the last one: the order in memory is the same
    for name, p, shape in (('firstWeights', net.first.weight, '5 x 5 x 1 x 8'), ('firstBias', net.first.bias, '8'), ('secondWeights', net.second.weight, '5 x 5 x 8 x 16'),
                           ('secondBias', net.second.bias, '16'), ('answerWeights', net.answer.weight, '784 x 10'), ('answerBias', net.answer.bias, '10')):
        v = [f'{a:.5g}' for a in p.detach().flatten().tolist()]
        v = [(a if '.' in a or 'e' in a else a + '.0') + 'f' for a in v]
        f.write(f'\nstatic const float {name}[{len(v)}] = { "{" } // {shape}\n')
        for i in range(0, len(v), 16): f.write(', '.join(v[i:i + 16]) + ',\n')
        f.write('};\n')
