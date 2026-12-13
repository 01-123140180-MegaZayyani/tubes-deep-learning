#!/usr/bin/env python3 -u
# Reproduksi: "mixup: Beyond Empirical Risk Minimization" (Zhang dkk., ICLR 2018)
# CIFAR-10, PreAct ResNet-18. Sumber kode: facebookresearch/mixup-cifar10 (CC-BY-NC),
# model (PreActBlock/ResNet) disalin apa adanya dari models/resnet.py repo tersebut.
# Perubahan hanya untuk kompatibilitas PyTorch modern, logging, dan resume.
#
#   mixup (alpha=1) : python train.py --name mixup_a1 --alpha 1 --seed 1
#   ERM (baseline)  : python train.py --name erm      --alpha 0 --seed 1
#   lanjut (resume) : tambahkan --resume pada perintah yang sama
import argparse
import csv
import json
import os
import time

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision.datasets as datasets
import torchvision.transforms as transforms

parser = argparse.ArgumentParser(description='mixup CIFAR-10 (PreAct ResNet-18)')
parser.add_argument('--lr', default=0.1, type=float, help='learning rate awal')
parser.add_argument('--resume', '-r', action='store_true', help='lanjut dari checkpoint')
parser.add_argument('--name', default='0', type=str, help='nama run')
parser.add_argument('--seed', default=1, type=int, help='random seed')
parser.add_argument('--batch-size', default=128, type=int)
parser.add_argument('--epoch', default=200, type=int, help='total epoch')
parser.add_argument('--no-augment', dest='augment', action='store_false')
parser.add_argument('--decay', default=1e-4, type=float, help='weight decay')
parser.add_argument('--alpha', default=1., type=float, help='alpha mixup (0 = ERM)')
parser.add_argument('--data-root', default='./data', type=str)
parser.add_argument('--workers', default=2, type=int)
parser.add_argument('--save-every', default=5, type=int, help='simpan checkpoint tiap N epoch')
args = parser.parse_args()

use_cuda = torch.cuda.is_available()
device = torch.device('cuda' if use_cuda else 'cpu')

# ------------------------------------------------ Model (dari repo asli)
def conv3x3(in_planes, out_planes, stride=1):
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=1, bias=False)


class PreActBlock(nn.Module):
    '''Pre-activation version of the BasicBlock.'''
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super(PreActBlock, self).__init__()
        self.bn1 = nn.BatchNorm2d(in_planes)
        self.conv1 = conv3x3(in_planes, planes, stride)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv2 = conv3x3(planes, planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1,
                          stride=stride, bias=False))

    def forward(self, x):
        out = F.relu(self.bn1(x))
        shortcut = self.shortcut(out)
        out = self.conv1(out)
        out = self.conv2(F.relu(self.bn2(out)))
        out += shortcut
        return out


class ResNet(nn.Module):
    def __init__(self, block, num_blocks, num_classes=10):
        super(ResNet, self).__init__()
        self.in_planes = 64
        self.conv1 = conv3x3(3, 64)
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)
        self.linear = nn.Linear(512 * block.expansion, num_classes)

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x, lin=0, lout=5):
        out = x
        if lin < 1 and lout > -1:
            out = self.conv1(out)
            out = self.bn1(out)
            out = F.relu(out)
        if lin < 2 and lout > 0:
            out = self.layer1(out)
        if lin < 3 and lout > 1:
            out = self.layer2(out)
        if lin < 4 and lout > 2:
            out = self.layer3(out)
        if lin < 5 and lout > 3:
            out = self.layer4(out)
        if lout > 4:
            out = F.avg_pool2d(out, 4)
            out = out.view(out.size(0), -1)
            out = self.linear(out)
        return out


def ResNet18():  # = PreAct ResNet-18
    return ResNet(PreActBlock, [2, 2, 2, 2])


# ------------------------------------------------------------ Seed
torch.manual_seed(args.seed)
np.random.seed(args.seed)   # lambda mixup memakai np.random
if use_cuda:
    torch.cuda.manual_seed_all(args.seed)

# ------------------------------------------------------------ Data
print('==> Preparing data..')
norm = transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
if args.augment:
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(), norm])
else:
    transform_train = transforms.Compose([transforms.ToTensor(), norm])
transform_test = transforms.Compose([transforms.ToTensor(), norm])

trainset = datasets.CIFAR10(root=args.data_root, train=True, download=True,
                            transform=transform_train)
trainloader = torch.utils.data.DataLoader(
    trainset, batch_size=args.batch_size, shuffle=True, num_workers=args.workers)
testset = datasets.CIFAR10(root=args.data_root, train=False, download=True,
                           transform=transform_test)
testloader = torch.utils.data.DataLoader(
    testset, batch_size=100, shuffle=False, num_workers=args.workers)

# ----------------------------------------------------------- Model
print('==> Building model..')
net = ResNet18().to(device)
if use_cuda:
    cudnn.benchmark = True
    print('Using CUDA:', torch.cuda.get_device_name(0))

criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(net.parameters(), lr=args.lr, momentum=0.9,
                      weight_decay=args.decay)

os.makedirs('results', exist_ok=True)
os.makedirs('checkpoint', exist_ok=True)
tag = 'PreActResNet18_%s_%d' % (args.name, args.seed)
logname = 'results/log_%s.csv' % tag
ckpt_last = 'checkpoint/last_%s.pt' % tag
HEADER = ['epoch', 'lr', 'train_loss', 'train_acc', 'test_loss', 'test_acc',
          'epoch_seconds']

best_acc = 0.0
start_epoch = 0
test_acc_history = []

if args.resume:
    assert os.path.isfile(ckpt_last), 'Tidak ada checkpoint: ' + ckpt_last
    print('==> Resuming from checkpoint..')
    state = torch.load(ckpt_last, map_location=device, weights_only=False)
    net.load_state_dict(state['net'])
    optimizer.load_state_dict(state['optimizer'])
    best_acc = state['best_acc']
    start_epoch = state['epoch'] + 1
    test_acc_history = state['test_acc_history']
    torch.set_rng_state(state['rng_state'].cpu())
    np.random.set_state(state['np_rng_state'])
    # buang baris log setelah epoch checkpoint agar tidak dobel
    kept = []
    if os.path.exists(logname):
        with open(logname) as f:
            rows = list(csv.reader(f))
        kept = [r for r in rows[1:] if r and int(r[0]) <= state['epoch']]
    with open(logname, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        w.writerows(kept)
elif not os.path.exists(logname):
    with open(logname, 'w', newline='') as f:
        csv.writer(f).writerow(HEADER)
else:  # run baru dengan nama sama: mulai log dari awal
    with open(logname, 'w', newline='') as f:
        csv.writer(f).writerow(HEADER)


# ----------------------------------------------------------- Mixup
def mixup_data(x, y, alpha=1.0):
    '''Returns mixed inputs, pairs of targets, and lambda'''
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1
    index = torch.randperm(x.size(0), device=x.device)
    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


def set_learning_rate(optimizer, epoch):
    """LR dibagi 10 setelah epoch 100 dan 150 (setara kode asli)."""
    lr = args.lr
    if epoch > 100:
        lr /= 10
    if epoch > 150:
        lr /= 10
    for g in optimizer.param_groups:
        g['lr'] = lr
    return lr



def train():
    net.train()
    train_loss, correct, total = 0.0, 0.0, 0

    for batch_idx, (inputs, targets) in enumerate(trainloader):
        inputs, targets = inputs.to(device), targets.to(device)

        if args.alpha > 0:
            # Mixup
            inputs, targets_a, targets_b, lam = mixup_data(
                inputs, targets, args.alpha
            )

            outputs = net(inputs)
            loss = mixup_criterion(
                criterion, outputs, targets_a, targets_b, lam
            )

            _, predicted = torch.max(outputs.data, 1)
            correct += (
                lam * predicted.eq(targets_a).sum().item()
                + (1 - lam) * predicted.eq(targets_b).sum().item()
            )

        else:
            # ERM tanpa Mixup
            outputs = net(inputs)
            loss = criterion(outputs, targets)

            _, predicted = torch.max(outputs.data, 1)
            correct += predicted.eq(targets).sum().item()

        train_loss += loss.item()
        total += targets.size(0)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    return train_loss / (batch_idx + 1), 100. * correct / total


def test():
    net.eval()
    test_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for batch_idx, (inputs, targets) in enumerate(testloader):
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = net(inputs)
            test_loss += criterion(outputs, targets).item()
            _, predicted = torch.max(outputs.data, 1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
    return test_loss / (batch_idx + 1), 100. * correct / total


def save_checkpoint(epoch):
    torch.save({'net': net.state_dict(), 'optimizer': optimizer.state_dict(),
                'best_acc': best_acc, 'epoch': epoch,
                'test_acc_history': test_acc_history,
                'rng_state': torch.get_rng_state(),
                'np_rng_state': np.random.get_state()}, ckpt_last)


print('==> Start: %s | alpha=%s | decay=%s | epoch %d..%d'
      % (tag, args.alpha, args.decay, start_epoch, args.epoch - 1))
for epoch in range(start_epoch, args.epoch):
    t0 = time.time()
    lr = set_learning_rate(optimizer, epoch)
    train_loss, train_acc = train()
    test_loss, test_acc = test()
    test_acc_history.append(test_acc)
    best_acc = max(best_acc, test_acc)
    if (epoch + 1) % args.save_every == 0 or epoch == args.epoch - 1:
        save_checkpoint(epoch)
    sec = time.time() - t0
    with open(logname, 'a', newline='') as f:
        csv.writer(f).writerow([epoch, lr, '%.5f' % train_loss, '%.3f' % train_acc,
                                '%.5f' % test_loss, '%.3f' % test_acc, '%.1f' % sec])
    print('Epoch %3d | lr %.4f | train loss %.3f acc %.2f%% | '
          'test loss %.3f acc %.2f%% | %.0fs'
          % (epoch, lr, train_loss, train_acc, test_loss, test_acc, sec))

last10 = test_acc_history[-10:]
summary = {
    'run': tag, 'name': args.name, 'seed': args.seed,
    'alpha': args.alpha, 'weight_decay': args.decay, 'epochs': args.epoch,
    'final_test_acc': test_acc_history[-1],
    'final_test_error': 100 - test_acc_history[-1],
    'median_last10_test_acc': float(np.median(last10)),
    'median_last10_test_error': float(100 - np.median(last10)),
    'best_test_acc': best_acc,
}
with open('results/summary_%s.json' % tag, 'w') as f:
    json.dump(summary, f, indent=2)
print(json.dumps(summary, indent=2))
