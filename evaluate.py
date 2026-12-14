import argparse
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms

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

def evaluate_weights(weights_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    testset = torchvision.datasets.CIFAR10(root="./data", train=False, download=True, transform=transform_test)
    testloader = torch.utils.data.DataLoader(testset, batch_size=100, shuffle=False, num_workers=2)

    model = ResNet18().to(device)
    ckpt = torch.load(weights_path, map_location=device)
    state_dict = ckpt["net"] if isinstance(ckpt, dict) and "net" in ckpt else ckpt
    state_dict = {k.replace("module.", "", 1): v for k, v in state_dict.items()}
    model.load_state_dict(state_dict)
    model.eval()

    criterion = nn.CrossEntropyLoss()
    test_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for inputs, targets in testloader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            test_loss += criterion(outputs, targets).item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

    acc = 100.0 * correct / total
    print(f"Evaluasi Bobot: {weights_path}")
    print(f"Test Loss: {test_loss / len(testloader):.4f} | Test Accuracy: {acc:.2f}% | Test Error: {100.0 - acc:.2f}%")

def plot_curves():
    experiments = {
        "ERM (alpha=0.0, WD=1e-4)": "results/log_PreActResNet18_erm_1.csv",
        "Mixup (alpha=0.2, WD=1e-4)": "results/log_PreActResNet18_exp1_alpha02_1.csv",
        "Mixup (alpha=1.0, WD=5e-4)": "results/log_PreActResNet18_exp2_wd5e4_1.csv",
        "Mixup (alpha=1.0, WD=1e-4)": "results/log_PreActResNet18_mixup_a1_1.csv",
        "Mixup + Cosine LR (alpha=1.0)": "results/log_PreActResNet18_mixup_cosine_1.csv",
    }
    plt.figure(figsize=(11.5, 4.8))
    plt.subplot(1, 2, 1)
    for label, path in experiments.items():
        if os.path.exists(path):
            df = pd.read_csv(path)
            df.columns = [c.strip().replace(" ", "_") for c in df.columns]
            plt.plot(df["epoch"], df["test_acc"], label=label)
    plt.title("Test Accuracy per Epoch (CIFAR-10)")
    plt.xlabel("Epoch")
    plt.ylabel("Test Accuracy (%)")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(fontsize=8)

    plt.subplot(1, 2, 2)
    for label, path in experiments.items():
        if os.path.exists(path):
            df = pd.read_csv(path)
            df.columns = [c.strip().replace(" ", "_") for c in df.columns]
            plt.plot(df["epoch"], df["test_loss"], label=label)
    plt.title("Test Loss per Epoch (CIFAR-10)")
    plt.xlabel("Epoch")
    plt.ylabel("Test Loss")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig("results/learning_curves.png", dpi=300)
    print("Grafik disimpan ke results/learning_curves.png")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="results/PreActResNet18_exp3_a1_1_weights.pt", type=str)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    evaluate_weights(args.weights)
    if args.plot:
        plot_curves()
