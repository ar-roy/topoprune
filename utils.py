import torchvision
import torchvision.models as torchmodels
import torchvision.transforms as transforms
import torch
import torch.nn as nn
import numpy as np
import time
from tqdm import tqdm

from argparse import ArgumentTypeError
from prefetch_generator import BackgroundGenerator
import os
import csv
import pickle


def get_features_torchvision(args, proxy_network=None, train=True, only_targets=False):
    # Most torchvision networks are trained on ImageNet, which typically expects inputs of size 224x224
    # Also use ImageNet normalization even for cifar inputs since networks trained on ImageNet
    preprocess = transforms.Compose([
        transforms.Resize(256),  # Resize smaller edge to 256
        transforms.CenterCrop(224),  # Crop center 224x224
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    print(f"Loading {args.dataset} train set...")
    if args.dataset.lower() == "cifar10":
        trainset = torchvision.datasets.CIFAR10(root='./data', train=train,
                                               download=True, transform=preprocess)
    elif args.dataset.lower() == 'cifar100':
        trainset = torchvision.datasets.CIFAR100(root='./data', train=train,
                                                download=True, transform=preprocess)
    elif args.dataset.lower() == 'imagenet':
        trainset = torchvision.datasets.ImageFolder(root='/local/a/imagenet/imagenet2012/train',
                                                    transform=preprocess)

    trainloader = torch.utils.data.DataLoader(trainset, batch_size=512,
                                              shuffle=False, num_workers=5)

    # Load torchvision network (default is resnet50)
    print(f"Loading pre-trained {proxy_network.lower() if proxy_network is not None else 'resnet50'} model...")
    if proxy_network is None:
        # Use ResNet50 as baseline network if no small proxy network given
        weights = torchmodels.ResNet50_Weights.IMAGENET1K_V2
        model = torchmodels.resnet50(weights=weights)
    elif proxy_network.lower() == 'resnet18':
        weights = torchmodels.ResNet18_Weights.IMAGENET1K_V1
        model = torchmodels.resnet18(weights=weights)
    elif proxy_network.lower() == 'resnet50':
        weights = torchmodels.ResNet50_Weights.IMAGENET1K_V2
        model = torchmodels.resnet50(weights=weights)
    elif proxy_network.lower() == 'resnet101':
        weights = torchmodels.ResNet101_Weights.IMAGENET1K_V2
        model = torchmodels.resnet101(weights=weights)
    elif proxy_network.lower() == 'efficientnet_b0':
        weights = torchmodels.EfficientNet_B0_Weights.IMAGENET1K_V1
        model = torchmodels.efficientnet_b0(weights=weights)
    elif proxy_network.lower() == 'efficientnet_v2_m':
        weights = torchmodels.EfficientNet_V2_M_Weights.IMAGENET1K_V1
        model = torchmodels.efficientnet_v2_m(weights=weights)
    elif proxy_network.lower() == 'swin_v2_t':
        weights = torchmodels.Swin_V2_T_Weights.IMAGENET1K_V1
        model = torchmodels.swin_v2_t(weights=weights)
    elif proxy_network.lower() == 'swin_v2_b':
        weights = torchmodels.Swin_V2_B_Weights.IMAGENET1K_V1
        model = torchmodels.swin_v2_b(weights=weights)
    elif proxy_network.lower() == 'vit_l_16':
        weights = torchmodels.ViT_L_16_Weights.IMAGENET1K_V1
        model = torchmodels.vit_l_16(weights=weights)


    # Extract penultimate layer features
    # replace the 'fc' layer with an Identity layer to grab its input.
    model.fc = nn.Identity()
    model = model.to(args.device)
    model.eval()

    all_features = []
    all_targets = []
    start_time = time.time()
    with torch.no_grad():
        for data in tqdm(trainloader, desc="Penultimate Layer Feature Extraction"):
            inputs, labels = data
            inputs = inputs.to(args.device)
            # labels = labels.to(args.device) # Labels needed on CPU for numpy conversion later

            if only_targets:
                feature = None
                all_features.append(feature)
            else:
                feature = model(inputs)
                all_features.append(feature.cpu().numpy())  # Move features to CPU before converting to numpy
            all_targets.append(labels.numpy())

    # Concatenate all batches
    if only_targets:
        features = all_features
    else:
        features = np.concatenate(all_features, axis=0)
        print(f"Feature extraction finished. Shape: {features.shape}")
    targets = np.concatenate(all_targets, axis=0)
    end_time = time.time()
    print(f"Time taken for feature extraction: {end_time - start_time:.2f} seconds")

    return features, targets


def float_or_none(val):
    if val.lower() == 'none':
        return None
    else:
        return float(val)


def int_or_none(val):
    if val.lower() == 'none':
        return None
    else:
        return int(val)


def str_or_none(val):
    if val.lower() == 'none':
        return None
    else:
        return str(val)


def str_to_bool(v):
    # Handle boolean type in arguments.
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise ArgumentTypeError('Boolean value expected.')


class WeightedSubset(torch.utils.data.Subset):
    def __init__(self, dataset, indices, weights) -> None:
        self.dataset = dataset
        assert len(indices) == len(weights)
        self.indices = indices
        self.weights = weights

    def __getitem__(self, idx):
        if isinstance(idx, list):
            return self.dataset[[self.indices[i] for i in idx]], self.weights[[i for i in idx]]
        return self.dataset[self.indices[idx]], self.weights[idx]


def train(train_loader, network, criterion, optimizer, scheduler, epoch, args, rec, if_weighted: bool = False):
    """Train for one epoch on the training set"""
    batch_time = AverageMeter('Time', ':6.3f')
    losses = AverageMeter('Loss', ':.4e')
    top1 = AverageMeter('Acc@1', ':6.2f')

    # switch to train mode
    network.train()

    end = time.time()
    print(len(train_loader))
    for i, contents in enumerate(train_loader):
        optimizer.zero_grad()
        if if_weighted:
            target = contents[0][1].to(args.device)
            input = contents[0][0].to(args.device)

            # Compute output
            output = network(input)
            weights = contents[1].to(args.device).requires_grad_(False)
            loss = torch.sum(criterion(output, target) * weights) / torch.sum(weights)
        else:
            target = contents[1].to(args.device)
            input = contents[0].to(args.device)

            # Compute output
            output = network(input)
            loss = criterion(output, target).mean()

        # Measure accuracy and record loss
        prec1 = accuracy(output.data, target, topk=(1,))[0]
        losses.update(loss.data.item(), input.size(0))
        top1.update(prec1.item(), input.size(0))

        # Compute gradient and do SGD step
        loss.backward()
        optimizer.step()
        scheduler.step()

        # Measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()

        if i % args.print_freq == 0:
            print('Epoch: [{0}][{1}/{2}]\t'
                  'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
                  'Loss {loss.val:.4f} ({loss.avg:.4f})\t'
                  'Prec@1 {top1.val:.3f} ({top1.avg:.3f})'.format(
                epoch, i, len(train_loader), batch_time=batch_time,
                loss=losses, top1=top1))
    # wirter.add_scalars("Loss", losses, batch_time)

    record_train_stats(rec, epoch, losses.avg, top1.avg, optimizer.state_dict()['param_groups'][0]['lr'])


def train_loss(train_loader, network, criterion, optimizer, scheduler, epoch, args, rec, if_weighted: bool = False):
    """Train for one epoch on the training set"""
    batch_time = AverageMeter('Time', ':6.3f')
    losses = AverageMeter('Loss', ':.4e')
    top1 = AverageMeter('Acc@1', ':6.2f')

    # switch to train mode
    network.train()

    end = time.time()
    print(len(train_loader))
    for i, contents in enumerate(train_loader):
        optimizer.zero_grad()
        if if_weighted:
            target = contents[0][1].to(args.device)
            input = contents[0][0].to(args.device)

            # Compute output
            output = network(input)
            weights = contents[1].to(args.device).requires_grad_(False)
            loss = torch.sum(criterion(output, target) * weights) / torch.sum(weights)
        else:
            target = contents[1].to(args.device)
            input = contents[0].to(args.device)

            # Compute output
            output = network(input)
            loss = criterion(output, target).mean()

        # Measure accuracy and record loss
        prec1 = accuracy(output.data, target, topk=(1,))[0]
        losses.update(loss.data.item(), input.size(0))
        top1.update(prec1.item(), input.size(0))

        # Compute gradient and do SGD step
        loss.backward()
        optimizer.step()
        scheduler.step()

        # Measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()

        if i % args.print_freq == 0:
            print('Epoch: [{0}][{1}/{2}]\t'
                  'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
                  'Loss {loss.val:.4f} ({loss.avg:.4f})\t'
                  'Prec@1 {top1.val:.3f} ({top1.avg:.3f})'.format(
                epoch, i, len(train_loader), batch_time=batch_time,
                loss=losses, top1=top1))
    # wirter.add_scalars("Loss", losses, batch_time)

    record_train_stats(rec, epoch, losses.avg, top1.avg, optimizer.state_dict()['param_groups'][0]['lr'])
    return losses.avg


def test(test_loader, network, criterion, epoch, args, rec):
    batch_time = AverageMeter('Time', ':6.3f')
    losses = AverageMeter('Loss', ':.4e')
    top1 = AverageMeter('Acc@1', ':6.2f')

    # Switch to evaluate mode
    network.eval()
    network.no_grad = True

    end = time.time()
    for i, (input, target) in enumerate(test_loader):
        target = target.to(args.device)
        input = input.to(args.device)

        # Compute output
        with torch.no_grad():
            output = network(input)

            loss = criterion(output, target).mean()
        # Measure accuracy and record loss
        prec1 = accuracy(output.data, target, topk=(1,))[0]
        losses.update(loss.data.item(), input.size(0))
        top1.update(prec1.item(), input.size(0))

        # Measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()

        if i % args.print_freq == 0:
            print('Test: [{0}/{1}]\t'
                  'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
                  'Loss {loss.val:.4f} ({loss.avg:.4f})\t'
                  'Prec@1 {top1.val:.3f} ({top1.avg:.3f})'.format(
                i, len(test_loader), batch_time=batch_time, loss=losses,
                top1=top1))

    print(' * Prec@1 {top1.avg:.3f}'.format(top1=top1))

    network.no_grad = False

    record_test_stats(rec, epoch, losses.avg, top1.avg)
    return top1.avg


class AverageMeter(object):
    """Computes and stores the average and current value"""

    def __init__(self, name, fmt=':f'):
        self.name = name
        self.fmt = fmt
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def __str__(self):
        fmtstr = '{name} {val' + self.fmt + '} ({avg' + self.fmt + '})'
        return fmtstr.format(**self.__dict__)


def accuracy(output, target, topk=(1,)):
    """Computes the accuracy over the k top predictions for the specified values of k"""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res


def save_checkpoint(state, path, epoch, prec):
    print("=> Saving checkpoint for epoch %d, with Prec@1 %f." % (epoch, prec))
    torch.save(state, path)


def init_recorder():
    from types import SimpleNamespace
    rec = SimpleNamespace()
    rec.train_step = []
    rec.train_loss = []
    rec.train_acc = []
    rec.lr = []
    rec.test_step = []
    rec.test_loss = []
    rec.test_acc = []
    rec.ckpts = []
    return rec


def record_train_stats(rec, step, loss, acc, lr):
    rec.train_step.append(step)
    rec.train_loss.append(loss)
    rec.train_acc.append(acc)
    rec.lr.append(lr)
    return rec


def record_test_stats(rec, step, loss, acc):
    rec.test_step.append(step)
    rec.test_loss.append(loss)
    rec.test_acc.append(acc)
    return rec


def record_ckpt(rec, step):
    rec.ckpts.append(step)
    return rec


class DataLoaderX(torch.utils.data.DataLoader):
    def __iter__(self):
        return BackgroundGenerator(super().__iter__())


def save_important_statistics(args, dict, name):
    os.makedirs(os.path.join(args.save_path, 'csv'), exist_ok=True)
    with open(os.path.join(args.save_path, 'csv', 'Config_' + name + '_' + args.checkpoint_name + '.csv'), 'w',
              newline='') as f:
        w = csv.writer(f)
        for key in dict:
            w.writerow([key, str(dict[key])])
    return


def save_dicts_for_analyses(args, dict):
    os.makedirs(os.path.join(args.save_path, 'results_analyses'), exist_ok=True)
    with open(os.path.join(args.save_path, 'results_analyses',
                           args.model_name[:-3] + '_eps{eps}_frac{frac}'.format(eps=args.eps,
                                                                                frac=args.fraction) + '.pickle'),
              'wb') as fw:
        pickle.dump(dict, fw, protocol=pickle.HIGHEST_PROTOCOL)